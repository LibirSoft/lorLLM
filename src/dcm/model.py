"""Top-level DCMModel wrapping a frozen LLM, Dynamic LoRA, and Memory Writer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from dcm.config import ExperimentConfig, ModelConfig
from dcm.dynamic_lora import (
    DynamicLoRALinear,
    DynamicMemoryState,
    inject_dynamic_lora,
)
from dcm.memory_writer import build_memory_writer


_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_torch_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    dtype = _DTYPE_MAP.get(dtype_name.lower())
    if dtype is None:
        raise ValueError(f"Unsupported dtype: {dtype_name!r}")
    if device.type == "cpu" and dtype in {torch.bfloat16, torch.float16}:
        return torch.float32
    if (
        device.type == "cuda"
        and dtype == torch.bfloat16
        and (
            torch.cuda.get_device_capability(device)[0] < 8
            or (
                hasattr(torch.cuda, "is_bf16_supported")
                and not torch.cuda.is_bf16_supported(including_emulation=False)
            )
        )
    ):
        return torch.float16
    return dtype


def load_base_model_and_tokenizer(
    model_cfg: ModelConfig, device: torch.device
) -> tuple[AutoModelForCausalLM, Any]:
    """Load the base HuggingFace CausalLM and tokenizer onto the target device."""
    torch_dtype = resolve_torch_dtype(model_cfg.dtype, device)
    tokenizer = AutoTokenizer.from_pretrained(model_cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kwargs: dict[str, Any] = {"dtype": torch_dtype}
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            model_cfg.model_name,
            use_kernels=False,
            **load_kwargs,
        )
    except TypeError:
        try:
            base_model = AutoModelForCausalLM.from_pretrained(
                model_cfg.model_name,
                dtype=torch_dtype,
            )
        except TypeError:
            base_model = AutoModelForCausalLM.from_pretrained(
                model_cfg.model_name,
                torch_dtype=torch_dtype,
            )
    if getattr(base_model, "use_kernels", False):
        base_model.use_kernels = False
    base_model.to(device)
    base_model.eval()
    return base_model, tokenizer


def _apply_layer_input_norms(
    base_model: nn.Module, hidden_states: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, ...]:
    """Apply each decoder layer's frozen input_layernorm to its input hidden state."""
    layers = getattr(getattr(base_model, "model", None), "layers", None)
    if layers is None or len(layers) != len(hidden_states) - 1:
        return hidden_states

    normed: list[torch.Tensor] = []
    for i, layer in enumerate(layers):
        hs = hidden_states[i]
        if hasattr(layer, "input_layernorm"):
            hs = layer.input_layernorm(hs)
        normed.append(hs)
    normed.append(hidden_states[-1])
    return tuple(normed)


class DCMModel(nn.Module):
    """Combines frozen base LLM, Static LoRA, Dynamic LoRA, and PerceiverMemoryWriter."""

    def __init__(self, base_model: nn.Module, cfg: ExperimentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.base_model = base_model
        self.manager, self.target_specs = inject_dynamic_lora(base_model, cfg.lora)

        hidden_size = int(base_model.config.hidden_size)
        num_model_layers = int(base_model.config.num_hidden_layers)
        self.writer = build_memory_writer(
            hidden_size=hidden_size,
            num_model_layers=num_model_layers,
            target_specs=self.target_specs,
            dynamic_rank=cfg.lora.dynamic_rank,
            dynamic_mode=cfg.lora.dynamic_mode,
            writer_cfg=cfg.writer,
        )
        device = next(base_model.parameters()).device
        self.writer.to(device=device, dtype=torch.float32)

    @property
    def device(self) -> torch.device:
        return next(self.writer.parameters()).device

    def adapter_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for module in self.base_model.modules():
            if isinstance(module, DynamicLoRALinear):
                for p in (module.static_A, module.static_B, module.dynamic_A_fixed):
                    if p is not None and p.requires_grad:
                        params.append(p)
        return params

    def writer_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.writer.parameters() if p.requires_grad]

    def trainable_parameters(self, include_writer: bool = True) -> list[nn.Parameter]:
        params = self.adapter_parameters()
        if include_writer:
            params.extend(self.writer_parameters())
        return params

    def encode_chunk_hidden_states(
        self,
        chunk_input_ids: torch.Tensor,
        chunk_attention_mask: torch.Tensor,
        apply_input_layernorm: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Run frozen base model (without LoRA) to extract per-layer chunk representations."""
        with torch.no_grad(), self.manager.base_only():
            outputs = self.base_model(
                input_ids=chunk_input_ids,
                attention_mask=chunk_attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            hidden_states = outputs.hidden_states
            if apply_input_layernorm:
                hidden_states = _apply_layer_input_norms(self.base_model, hidden_states)
        return hidden_states

    def _encode_chunk_with_hooks(
        self,
        chunk_input_ids: torch.Tensor,
        chunk_attention_mask: torch.Tensor,
        apply_input_layernorm: bool = False,
        capture_mlp_inputs: bool = True,
        capture_outputs: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Run frozen base model and capture target pre-hook inputs and/or post-hook outputs."""
        hidden_size = int(self.base_model.config.hidden_size)
        mlp_names = (
            {
                sp.name
                for sp in self.target_specs
                if "mlp." in sp.suffix and sp.in_features == hidden_size
            }
            if capture_mlp_inputs
            else set()
        )
        out_names = {sp.name for sp in self.target_specs} if capture_outputs else set()
        captured_inputs: dict[str, torch.Tensor] = {}
        captured_outputs: dict[str, torch.Tensor] = {}
        hooks: list[Any] = []
        if mlp_names or out_names:
            for module in self.base_model.modules():
                if not isinstance(module, DynamicLoRALinear):
                    continue
                if module.module_name in mlp_names:
                    def _pre_hook(
                        _mod: nn.Module,
                        inp: tuple[Any, ...],
                        name: str = module.module_name,
                    ) -> None:
                        if inp and isinstance(inp[0], torch.Tensor):
                            captured_inputs[name] = inp[0].detach()

                    hooks.append(module.register_forward_pre_hook(_pre_hook))
                if module.module_name in out_names:
                    def _fwd_hook(
                        _mod: nn.Module,
                        _inp: tuple[Any, ...],
                        out: Any,
                        name: str = module.module_name,
                    ) -> None:
                        if isinstance(out, torch.Tensor):
                            captured_outputs[name] = out.detach()

                    hooks.append(module.register_forward_hook(_fwd_hook))
        try:
            with torch.no_grad(), self.manager.base_only():
                outputs = self.base_model(
                    input_ids=chunk_input_ids,
                    attention_mask=chunk_attention_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                hidden_states = outputs.hidden_states
                if apply_input_layernorm:
                    hidden_states = _apply_layer_input_norms(
                        self.base_model, hidden_states
                    )
        finally:
            for hook in hooks:
                hook.remove()
        return hidden_states, captured_inputs, captured_outputs

    def encode_chunk_with_target_inputs(
        self,
        chunk_input_ids: torch.Tensor,
        chunk_attention_mask: torch.Tensor,
        apply_input_layernorm: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, torch.Tensor]]:
        """Run frozen base model and capture exact pre-hook inputs for MLP targets."""
        hidden_states, captured_inputs, _ = self._encode_chunk_with_hooks(
            chunk_input_ids,
            chunk_attention_mask,
            apply_input_layernorm=apply_input_layernorm,
            capture_mlp_inputs=True,
            capture_outputs=False,
        )
        return hidden_states, captured_inputs

    def write_memory(
        self,
        chunk_input_ids: torch.Tensor,
        chunk_attention_mask: torch.Tensor,
        prev_memory: Optional[DynamicMemoryState] = None,
        capacity_limit: Optional[int] = None,
        is_pure_distractor: Optional[torch.Tensor] = None,
        goal_input_ids: Optional[torch.Tensor] = None,
        goal_attention_mask: Optional[torch.Tensor] = None,
        chunk_idx: int = 0,
        write_mode_override: Optional[torch.Tensor] = None,
    ) -> DynamicMemoryState:
        """Encode a context chunk (optionally prefixed by a goal) and return updated DynamicMemoryState."""
        apply_norm = bool(
            self.cfg.writer.use_input_layernorm
            and self.cfg.writer.writer_type in {"direct_kv", "compact_hyper"}
        )
        need_target_inputs = bool(
            self.cfg.writer.writer_type in {"direct_kv", "compact_hyper"}
            and any("mlp." in sp.suffix for sp in self.target_specs)
        )
        need_target_outputs = bool(
            self.cfg.writer.writer_type == "direct_kv"
            and self.cfg.writer.use_target_outputs
        )

        goal_len = 0
        enc_ids = chunk_input_ids
        enc_mask = chunk_attention_mask
        if goal_input_ids is not None and goal_attention_mask is not None and goal_input_ids.shape[1] > 0:
            goal_len = int(goal_input_ids.shape[1])
            enc_ids = torch.cat([goal_input_ids.to(chunk_input_ids.device), chunk_input_ids], dim=1)
            enc_mask = torch.cat([goal_attention_mask.to(chunk_attention_mask.device), chunk_attention_mask], dim=1)

        def _extract_goal_and_slice(
            hs_tuple: tuple[torch.Tensor, ...],
        ) -> tuple[tuple[torch.Tensor, ...], Optional[torch.Tensor]]:
            if goal_len <= 0 or goal_attention_mask is None:
                return hs_tuple, None
            g_last = hs_tuple[-1][:, :goal_len, :].float()
            g_m = goal_attention_mask.to(device=g_last.device, dtype=torch.float32)
            g_pool = (g_last * g_m.unsqueeze(-1)).sum(dim=1) / g_m.sum(dim=1, keepdim=True).clamp_min(1.0)
            sliced = tuple(h[:, goal_len:, :] for h in hs_tuple)
            return sliced, g_pool

        if need_target_inputs or need_target_outputs:
            hidden_states, target_inputs, target_outputs = self._encode_chunk_with_hooks(
                enc_ids,
                enc_mask,
                apply_input_layernorm=apply_norm,
                capture_mlp_inputs=need_target_inputs,
                capture_outputs=need_target_outputs,
            )
            hidden_states, goal_hidden = _extract_goal_and_slice(hidden_states)
            if goal_len > 0:
                target_inputs = {k: v[:, goal_len:, :] for k, v in target_inputs.items()}
                target_outputs = {k: v[:, goal_len:, :] for k, v in target_outputs.items()}
            writer_kwargs: dict[str, Any] = {
                "prev_memory": prev_memory,
                "capacity_limit": capacity_limit,
                "target_inputs": target_inputs if need_target_inputs else None,
                "is_pure_distractor": is_pure_distractor,
            }
            if self.cfg.writer.writer_type == "direct_kv":
                writer_kwargs["target_outputs"] = target_outputs if need_target_outputs else None
                writer_kwargs["goal_hidden"] = goal_hidden
                writer_kwargs["chunk_idx"] = chunk_idx
                writer_kwargs["write_mode_override"] = write_mode_override
            return self.writer(
                hidden_states,
                chunk_attention_mask,
                **writer_kwargs,
            )
        hidden_states = self.encode_chunk_hidden_states(
            enc_ids,
            enc_mask,
            apply_input_layernorm=apply_norm,
        )
        hidden_states, goal_hidden = _extract_goal_and_slice(hidden_states)
        if self.cfg.writer.writer_type in {"direct_kv", "compact_hyper"}:
            extra_kw: dict[str, Any] = {}
            if self.cfg.writer.writer_type == "direct_kv":
                extra_kw["goal_hidden"] = goal_hidden
                extra_kw["chunk_idx"] = chunk_idx
                extra_kw["write_mode_override"] = write_mode_override
            return self.writer(
                hidden_states,
                chunk_attention_mask,
                prev_memory=prev_memory,
                capacity_limit=capacity_limit,
                is_pure_distractor=is_pure_distractor,
                **extra_kw,
            )
        if capacity_limit is not None:
            return self.writer(
                hidden_states,
                chunk_attention_mask,
                prev_memory=prev_memory,
                capacity_limit=capacity_limit,
            )
        return self.writer(hidden_states, chunk_attention_mask, prev_memory=prev_memory)

    def forward_with_memory(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        memory: DynamicMemoryState,
        **kwargs: Any,
    ) -> Any:
        """Run base_model forward pass with DynamicMemoryState active."""
        with self.manager.with_memory(memory):
            return self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                **kwargs,
            )

    @torch.no_grad()
    def forward_teacher_topk(
        self,
        full_input_ids: torch.Tensor,
        full_attention_mask: torch.Tensor,
        full_labels: torch.Tensor,
        top_k: int = 256,
        chunk_batch_size: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract compact top-k Teacher logits ONLY at shifted answer token positions."""
        top_vals_list: list[torch.Tensor] = []
        top_idx_list: list[torch.Tensor] = []
        targets_list: list[torch.Tensor] = []
        total_b = full_input_ids.shape[0]
        # Avoid giant [B, L, vocab_size] allocations on large models (e.g. Qwen3-8B)
        # by projecting lm_head ONLY on valid answer token hidden states.
        backbone = getattr(self.base_model, "model", None)
        lm_head = getattr(self.base_model, "lm_head", None)
        use_masked_head = backbone is not None and lm_head is not None
        hidden_size = int(getattr(self.base_model.config, "hidden_size", 0))
        eff_bsz = min(max(1, chunk_batch_size), 2) if hidden_size >= 2048 else max(1, chunk_batch_size)

        with self.manager.base_only():
            for start in range(0, total_b, eff_bsz):
                end = min(total_b, start + eff_bsz)
                shift_labels = full_labels[start:end, 1:]
                mask = shift_labels != -100
                if not bool(mask.any().item()):
                    continue
                if use_masked_head:
                    body_out = backbone(
                        input_ids=full_input_ids[start:end],
                        attention_mask=full_attention_mask[start:end],
                        use_cache=False,
                    )
                    valid_hidden = body_out.last_hidden_state[:, :-1, :][mask]
                    valid_logits = lm_head(valid_hidden).float()
                else:
                    out = self.base_model(
                        input_ids=full_input_ids[start:end],
                        attention_mask=full_attention_mask[start:end],
                        use_cache=False,
                    )
                    valid_logits = out.logits[:, :-1, :][mask].float()
                valid_targets = shift_labels[mask]
                if valid_logits.shape[0] == 0:
                    continue
                k_eff = min(int(top_k), valid_logits.shape[-1])
                vals, idx = torch.topk(valid_logits, k=k_eff, dim=-1)
                top_vals_list.append(vals)
                top_idx_list.append(idx)
                targets_list.append(valid_targets)
        if not top_vals_list:
            raise ValueError("Teacher batch contains zero valid answer tokens.")
        return (
            torch.cat(top_vals_list, dim=0),
            torch.cat(top_idx_list, dim=0),
            torch.cat(targets_list, dim=0),
        )

    def enable_student_gradient_checkpointing(self) -> None:
        """Enable gradient checkpointing on frozen base LLM for Phase 2 multi-chunk VRAM safety."""
        ckpt_kwargs = {
            "use_reentrant": False,
            "context_fn": self.manager.checkpoint_context_fn,
        }
        if hasattr(self.base_model, "gradient_checkpointing_enable"):
            self.base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=ckpt_kwargs
            )
        if hasattr(self.base_model, "enable_input_require_grads"):
            self.base_model.enable_input_require_grads()

    def forward_teacher(
        self,
        full_input_ids: torch.Tensor,
        full_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute frozen Teacher logits on full context (both Static and Dynamic LoRA off)."""
        with torch.no_grad(), self.manager.base_only():
            outputs = self.base_model(
                input_ids=full_input_ids,
                attention_mask=full_attention_mask,
                use_cache=False,
            )
        return outputs.logits

    def forward_student(
        self,
        query_input_ids: torch.Tensor,
        query_attention_mask: torch.Tensor,
        memory: Optional[DynamicMemoryState],
        enable_static: bool = True,
    ) -> torch.Tensor:
        """Compute Student logits on local query using Static LoRA and Dynamic Memory."""
        with self.manager.with_memory(memory, enable_static=enable_static):
            outputs = self.base_model(
                input_ids=query_input_ids,
                attention_mask=query_attention_mask,
                use_cache=False,
            )
        return outputs.logits

    def forward_student_masked(
        self,
        query_input_ids: torch.Tensor,
        query_attention_mask: torch.Tensor,
        query_labels: torch.Tensor,
        memory: Optional[DynamicMemoryState],
        enable_static: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Student logits ONLY at shifted valid label positions (saves full-seq lm_head VRAM)."""
        shift_labels = query_labels[:, 1:]
        mask = shift_labels != -100
        if not bool(mask.any().item()):
            raise ValueError("Student batch contains zero valid target tokens.")
        backbone = getattr(self.base_model, "model", None)
        lm_head = getattr(self.base_model, "lm_head", None)
        with self.manager.with_memory(memory, enable_static=enable_static):
            if backbone is not None and lm_head is not None:
                body_out = backbone(
                    input_ids=query_input_ids,
                    attention_mask=query_attention_mask,
                    use_cache=False,
                )
                valid_hidden = body_out.last_hidden_state[:, :-1, :][mask]
                valid_logits = lm_head(valid_hidden).float()
            else:
                outputs = self.base_model(
                    input_ids=query_input_ids,
                    attention_mask=query_attention_mask,
                    use_cache=False,
                )
                valid_logits = outputs.logits[:, :-1, :][mask].float()
        return valid_logits, shift_labels[mask], mask

    @torch.no_grad()
    def generate_with_memory(
        self,
        prompt_input_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        memory: Optional[DynamicMemoryState],
        max_new_tokens: int = 32,
        enable_static: bool = True,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Greedy-generate answer tokens while holding DynamicMemoryState fixed."""
        if memory is None and not enable_static:
            ctx = self.manager.base_only()
        else:
            ctx = self.manager.with_memory(memory, enable_static=enable_static)

        with ctx:
            generated = self.base_model.generate(
                input_ids=prompt_input_ids,
                attention_mask=prompt_attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            )
        return generated[:, prompt_input_ids.shape[1] :]

    def adapter_state_dict(self) -> dict[str, dict[str, torch.Tensor]]:
        state: dict[str, dict[str, torch.Tensor]] = {}
        for module in self.base_model.modules():
            if isinstance(module, DynamicLoRALinear):
                layer_sd: dict[str, torch.Tensor] = {}
                if module.static_A is not None:
                    layer_sd["static_A"] = module.static_A.detach().cpu()
                if module.static_B is not None:
                    layer_sd["static_B"] = module.static_B.detach().cpu()
                if module.dynamic_A_fixed is not None:
                    layer_sd["dynamic_A_fixed"] = module.dynamic_A_fixed.detach().cpu()
                state[module.module_name] = layer_sd
        return state

    def load_adapter_state_dict(
        self, state: dict[str, dict[str, torch.Tensor]]
    ) -> None:
        for module in self.base_model.modules():
            if isinstance(module, DynamicLoRALinear) and module.module_name in state:
                layer_sd = state[module.module_name]
                if module.static_A is not None and "static_A" in layer_sd:
                    module.static_A.data.copy_(layer_sd["static_A"].to(self.device))
                if module.static_B is not None and "static_B" in layer_sd:
                    module.static_B.data.copy_(layer_sd["static_B"].to(self.device))
                if (
                    module.dynamic_A_fixed is not None
                    and "dynamic_A_fixed" in layer_sd
                ):
                    module.dynamic_A_fixed.data.copy_(
                        layer_sd["dynamic_A_fixed"].to(self.device)
                    )

    def save_checkpoint(
        self, path: str | Path, extra: Optional[dict[str, Any]] = None
    ) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "config": self.cfg.to_dict(),
            "writer": self.writer.state_dict(),
            "adapters": self.adapter_state_dict(),
        }
        if extra:
            payload["extra"] = extra
        torch.save(payload, out_path)

    def load_checkpoint(
        self, path: str | Path, strict: bool = True
    ) -> dict[str, Any]:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        writer_sd = payload["writer"]
        if strict:
            self.writer.load_state_dict(writer_sd, strict=True)
        else:
            cur_sd = self.writer.state_dict()
            compatible = {
                k: v
                for k, v in writer_sd.items()
                if k in cur_sd and cur_sd[k].shape == v.shape
            }
            if (
                "suffix_emb.weight" in writer_sd
                and "suffix_emb.weight" in cur_sd
                and writer_sd["suffix_emb.weight"].shape != cur_sd["suffix_emb.weight"].shape
                and writer_sd["suffix_emb.weight"].shape[1] == cur_sd["suffix_emb.weight"].shape[1]
                and hasattr(self.writer, "suffix_to_id")
            ):
                old_targets = (
                    payload.get("config", {}).get("lora", {}).get("target_modules")
                )
                if isinstance(old_targets, list):
                    old_unique = sorted(set(old_targets))
                    if len(old_unique) == writer_sd["suffix_emb.weight"].shape[0]:
                        merged_emb = cur_sd["suffix_emb.weight"].detach().clone()
                        transferred: list[str] = []
                        for old_idx, old_sfx in enumerate(old_unique):
                            if old_sfx in self.writer.suffix_to_id:
                                new_idx = self.writer.suffix_to_id[old_sfx]
                                merged_emb[new_idx].copy_(
                                    writer_sd["suffix_emb.weight"][old_idx].to(
                                        device=merged_emb.device, dtype=merged_emb.dtype
                                    )
                                )
                                transferred.append(old_sfx)
                        if transferred:
                            compatible["suffix_emb.weight"] = merged_emb
                            print(f"[DCM] Transferred suffix_emb rows for {transferred}")
            skipped = [k for k in writer_sd if k not in compatible]
            res = self.writer.load_state_dict(compatible, strict=False)
            print(
                f"[DCM] Warm-start loaded {len(compatible)} tensors "
                f"(missing={len(res.missing_keys)}, skipped_shape={len(skipped)})"
            )
        self.load_adapter_state_dict(payload["adapters"])
        return payload.get("extra", {})
