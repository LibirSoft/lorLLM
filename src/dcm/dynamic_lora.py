"""Differentiable Static + Dynamic LoRA linear layers and session memory state."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import math
import re
from typing import Any, Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from dcm.config import LoRAConfig


_LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.")


@dataclass(frozen=True)
class TargetModuleSpec:
    """Metadata describing a wrapped linear projection in the base LLM."""

    name: str
    layer_idx: int
    suffix: str
    in_features: int
    out_features: int
    dynamic_rank: int = 0


@dataclass
class DynamicLayerState:
    """Per-layer session memory tensors for a batch of conversations."""

    B: Optional[torch.Tensor]  # (batch, out_features, r_cur)
    A: Optional[torch.Tensor] = None  # (batch, r_cur, in_features)
    K_bank: Optional[torch.Tensor] = None  # (batch, r_cur, in_features) raw unit keys
    V_raw: Optional[torch.Tensor] = None  # (batch, out_features, r_cur) unclipped persistent values
    usage: Optional[torch.Tensor] = None  # (batch, r_cur) content weights in [0, 1]
    age: Optional[torch.Tensor] = None  # (batch, r_cur) chunk age for tie-break eviction
    E_bank: Optional[torch.Tensor] = None  # (batch, r_cur, erase_key_dim) centered erase keys
    cand_e: Optional[torch.Tensor] = None  # ephemeral (batch, r_cand, erase_key_dim) for L_match
    cand_alpha_key: Optional[torch.Tensor] = None  # ephemeral (batch, r_cand, seq_len) for L_match
    cand_k_tilde: Optional[torch.Tensor] = None  # ephemeral (batch, r_cand, in_feat) for L_orth / L_center
    replace_r_mat: Optional[torch.Tensor] = None  # ephemeral (batch, r_old, r_cand) atomic replace scores
    replace_logit_mat: Optional[torch.Tensor] = None  # ephemeral (batch, r_old, r_cand) FP32 replace logits
    replace_sim_e: Optional[torch.Tensor] = None  # ephemeral (batch, r_old, r_cand) conflict cosine sims
    replace_rate: Optional[float] = None  # ephemeral scalar fraction of old slots hard-replaced
    slot_chunk_id: Optional[torch.Tensor] = None  # ephemeral int64 (batch, r_cur) provenance chunk index
    slot_orig_idx: Optional[torch.Tensor] = None  # ephemeral int64 (batch, r_cur) provenance candidate slot idx
    prev_slot_chunk_id: Optional[torch.Tensor] = None  # ephemeral int64 (batch, r_old) pre-update row provenance
    prev_slot_orig_idx: Optional[torch.Tensor] = None  # ephemeral int64 (batch, r_old) pre-update row orig idx


class DynamicMemoryState:
    """Mutable per-session Dynamic Context Matrix state across target layers."""

    def __init__(
        self,
        layers: Optional[dict[str, DynamicLayerState]] = None,
        write_sparsity: Optional[torch.Tensor] = None,
        write_budget_loss: Optional[torch.Tensor] = None,
        attn_repel_loss: Optional[torch.Tensor] = None,
        key_orth_loss: Optional[torch.Tensor] = None,
        key_attn_entropy_loss: Optional[torch.Tensor] = None,
        gate_bimodal_loss: Optional[torch.Tensor] = None,
        distractor_gate_loss: Optional[torch.Tensor] = None,
        erase_collateral_loss: Optional[torch.Tensor] = None,
        min_write_loss: Optional[torch.Tensor] = None,
        latent_state: Optional[torch.Tensor] = None,
        attn_diversity_loss: Optional[torch.Tensor] = None,
        write_gate_logits: Optional[torch.Tensor] = None,
        write_mode: Optional[torch.Tensor] = None,
    ) -> None:
        self.layers: dict[str, DynamicLayerState] = layers or {}
        self.write_sparsity: Optional[torch.Tensor] = write_sparsity
        self.write_budget_loss: Optional[torch.Tensor] = write_budget_loss
        self.attn_repel_loss: Optional[torch.Tensor] = attn_repel_loss
        self.key_orth_loss: Optional[torch.Tensor] = key_orth_loss
        self.key_attn_entropy_loss: Optional[torch.Tensor] = key_attn_entropy_loss
        self.gate_bimodal_loss: Optional[torch.Tensor] = gate_bimodal_loss
        self.distractor_gate_loss: Optional[torch.Tensor] = distractor_gate_loss
        self.erase_collateral_loss: Optional[torch.Tensor] = erase_collateral_loss
        self.min_write_loss: Optional[torch.Tensor] = min_write_loss
        self.latent_state: Optional[torch.Tensor] = latent_state
        self.attn_diversity_loss: Optional[torch.Tensor] = attn_diversity_loss
        self.write_gate_logits: Optional[torch.Tensor] = write_gate_logits
        self.write_mode: Optional[torch.Tensor] = write_mode

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def memory_bytes(self) -> int:
        total = 0
        for state in self.layers.values():
            if state.B is not None:
                total += state.B.numel() * state.B.element_size()
            if state.A is not None:
                total += state.A.numel() * state.A.element_size()
        return total

    def memory_mib(self) -> float:
        return self.memory_bytes() / (1024.0 * 1024.0)

    def persistent_memory_bytes(self) -> int:
        total = 0
        for state in self.layers.values():
            if state.K_bank is not None and state.V_raw is not None:
                total += state.K_bank.numel() * state.K_bank.element_size()
                total += state.V_raw.numel() * state.V_raw.element_size()
            else:
                if state.B is not None:
                    total += state.B.numel() * state.B.element_size()
                if state.A is not None:
                    total += state.A.numel() * state.A.element_size()
        return total

    def persistent_memory_mib(self) -> float:
        return self.persistent_memory_bytes() / (1024.0 * 1024.0)

    def strip_ephemeral(self, keep_provenance: bool = False) -> "DynamicMemoryState":
        """Return a copy holding ONLY persistent (K_bank, V_raw) tensors (plus optional slot_chunk_id)."""
        return DynamicMemoryState(
            layers={
                name: DynamicLayerState(
                    B=None,
                    A=None,
                    K_bank=st.K_bank,
                    V_raw=st.V_raw,
                    slot_chunk_id=st.slot_chunk_id if keep_provenance else None,
                    slot_orig_idx=st.slot_orig_idx if keep_provenance else None,
                )
                for name, st in self.layers.items()
            }
        )

    def detach(self) -> "DynamicMemoryState":
        return DynamicMemoryState(
            {
                name: DynamicLayerState(
                    B=st.B.detach() if st.B is not None else None,
                    A=st.A.detach() if st.A is not None else None,
                    K_bank=st.K_bank.detach() if st.K_bank is not None else None,
                    V_raw=st.V_raw.detach() if st.V_raw is not None else None,
                    usage=st.usage.detach() if st.usage is not None else None,
                    age=st.age.detach() if st.age is not None else None,
                    E_bank=st.E_bank.detach() if st.E_bank is not None else None,
                )
                for name, st in self.layers.items()
            },
            write_sparsity=self.write_sparsity.detach()
            if self.write_sparsity is not None
            else None,
            write_budget_loss=self.write_budget_loss.detach()
            if self.write_budget_loss is not None
            else None,
            attn_repel_loss=self.attn_repel_loss.detach()
            if self.attn_repel_loss is not None
            else None,
            key_orth_loss=self.key_orth_loss.detach()
            if self.key_orth_loss is not None
            else None,
            key_attn_entropy_loss=self.key_attn_entropy_loss.detach()
            if self.key_attn_entropy_loss is not None
            else None,
            gate_bimodal_loss=self.gate_bimodal_loss.detach()
            if self.gate_bimodal_loss is not None
            else None,
            distractor_gate_loss=self.distractor_gate_loss.detach()
            if self.distractor_gate_loss is not None
            else None,
            erase_collateral_loss=self.erase_collateral_loss.detach()
            if self.erase_collateral_loss is not None
            else None,
            min_write_loss=self.min_write_loss.detach()
            if self.min_write_loss is not None
            else None,
            latent_state=self.latent_state.detach()
            if self.latent_state is not None
            else None,
            attn_diversity_loss=self.attn_diversity_loss.detach()
            if self.attn_diversity_loss is not None
            else None,
        )

    def to(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "DynamicMemoryState":
        return DynamicMemoryState(
            {
                name: DynamicLayerState(
                    B=st.B.to(device=device, dtype=dtype)
                    if st.B is not None
                    else None,
                    A=st.A.to(device=device, dtype=dtype)
                    if st.A is not None
                    else None,
                    K_bank=st.K_bank.to(device=device, dtype=dtype)
                    if st.K_bank is not None
                    else None,
                    V_raw=st.V_raw.to(device=device, dtype=dtype)
                    if st.V_raw is not None
                    else None,
                    usage=st.usage.to(device=device, dtype=dtype)
                    if st.usage is not None
                    else None,
                    age=st.age.to(device=device, dtype=dtype)
                    if st.age is not None
                    else None,
                    E_bank=st.E_bank.to(device=device, dtype=dtype)
                    if st.E_bank is not None
                    else None,
                    slot_chunk_id=st.slot_chunk_id.to(device=device)
                    if st.slot_chunk_id is not None
                    else None,
                    slot_orig_idx=st.slot_orig_idx.to(device=device)
                    if st.slot_orig_idx is not None
                    else None,
                )
                for name, st in self.layers.items()
            },
            write_sparsity=self.write_sparsity.to(device=device)
            if self.write_sparsity is not None
            else None,
            write_budget_loss=self.write_budget_loss.to(device=device)
            if self.write_budget_loss is not None
            else None,
            attn_repel_loss=self.attn_repel_loss.to(device=device)
            if self.attn_repel_loss is not None
            else None,
            key_orth_loss=self.key_orth_loss.to(device=device)
            if self.key_orth_loss is not None
            else None,
            key_attn_entropy_loss=self.key_attn_entropy_loss.to(device=device)
            if self.key_attn_entropy_loss is not None
            else None,
            gate_bimodal_loss=self.gate_bimodal_loss.to(device=device)
            if self.gate_bimodal_loss is not None
            else None,
            distractor_gate_loss=self.distractor_gate_loss.to(device=device)
            if self.distractor_gate_loss is not None
            else None,
            erase_collateral_loss=self.erase_collateral_loss.to(device=device)
            if self.erase_collateral_loss is not None
            else None,
            min_write_loss=self.min_write_loss.to(device=device)
            if self.min_write_loss is not None
            else None,
            latent_state=self.latent_state.to(device=device, dtype=dtype)
            if self.latent_state is not None
            else None,
            attn_diversity_loss=self.attn_diversity_loss.to(device=device)
            if self.attn_diversity_loss is not None
            else None,
        )

    def mean_b_norm(self) -> float:
        norms = [
            st.B.detach().float().norm(dim=(-2, -1)).mean().item()
            for st in self.layers.values()
            if st.B is not None
        ]
        if not norms:
            return 0.0
        return sum(norms) / len(norms)

    def mean_usage(self) -> float:
        usages = [
            st.usage.detach().float().sum(dim=-1).mean().item()
            for st in self.layers.values()
            if st.usage is not None
        ]
        if not usages:
            return 0.0
        return sum(usages) / len(usages)

    def repeat_interleave(self, repeats: int) -> "DynamicMemoryState":
        """Differentiably expand each chunk's state across Q questions per chunk."""
        if repeats <= 1:
            return self
        return DynamicMemoryState(
            {
                name: DynamicLayerState(
                    B=st.B.repeat_interleave(repeats, dim=0)
                    if st.B is not None
                    else None,
                    A=st.A.repeat_interleave(repeats, dim=0)
                    if st.A is not None
                    else None,
                    K_bank=st.K_bank.repeat_interleave(repeats, dim=0)
                    if st.K_bank is not None
                    else None,
                    V_raw=st.V_raw.repeat_interleave(repeats, dim=0)
                    if st.V_raw is not None
                    else None,
                    usage=st.usage.repeat_interleave(repeats, dim=0)
                    if st.usage is not None
                    else None,
                    age=st.age.repeat_interleave(repeats, dim=0)
                    if st.age is not None
                    else None,
                    E_bank=st.E_bank.repeat_interleave(repeats, dim=0)
                    if st.E_bank is not None
                    else None,
                )
                for name, st in self.layers.items()
            },
            write_sparsity=self.write_sparsity,
            write_budget_loss=self.write_budget_loss,
            attn_repel_loss=self.attn_repel_loss,
            key_orth_loss=self.key_orth_loss,
            key_attn_entropy_loss=self.key_attn_entropy_loss,
            gate_bimodal_loss=self.gate_bimodal_loss,
            distractor_gate_loss=self.distractor_gate_loss,
            erase_collateral_loss=self.erase_collateral_loss,
            min_write_loss=self.min_write_loss,
            latent_state=self.latent_state.repeat_interleave(repeats, dim=0)
            if self.latent_state is not None
            else None,
            attn_diversity_loss=self.attn_diversity_loss,
        )

    def roll_batch(self, shift: int = 1) -> "DynamicMemoryState":
        """Roll memory states along batch dim to pair questions with a wrong chunk."""
        return DynamicMemoryState(
            {
                name: DynamicLayerState(
                    B=torch.roll(st.B, shifts=shift, dims=0)
                    if st.B is not None
                    else None,
                    A=torch.roll(st.A, shifts=shift, dims=0)
                    if st.A is not None
                    else None,
                    K_bank=torch.roll(st.K_bank, shifts=shift, dims=0)
                    if st.K_bank is not None
                    else None,
                    V_raw=torch.roll(st.V_raw, shifts=shift, dims=0)
                    if st.V_raw is not None
                    else None,
                    usage=torch.roll(st.usage, shifts=shift, dims=0)
                    if st.usage is not None
                    else None,
                    age=torch.roll(st.age, shifts=shift, dims=0)
                    if st.age is not None
                    else None,
                    E_bank=torch.roll(st.E_bank, shifts=shift, dims=0)
                    if st.E_bank is not None
                    else None,
                )
                for name, st in self.layers.items()
            },
            write_sparsity=self.write_sparsity,
            write_budget_loss=self.write_budget_loss,
            attn_repel_loss=self.attn_repel_loss,
            key_orth_loss=self.key_orth_loss,
            key_attn_entropy_loss=self.key_attn_entropy_loss,
            gate_bimodal_loss=self.gate_bimodal_loss,
            distractor_gate_loss=self.distractor_gate_loss,
            erase_collateral_loss=self.erase_collateral_loss,
            min_write_loss=self.min_write_loss,
            latent_state=torch.roll(self.latent_state, shifts=shift, dims=0)
            if self.latent_state is not None
            else None,
            attn_diversity_loss=self.attn_diversity_loss,
        )


class _ManagerStateContext:
    """Reusable context manager that restores a captured DynamicLoRAManager state."""

    def __init__(
        self,
        manager: "DynamicLoRAManager",
        mode: str,
        memory: Optional[DynamicMemoryState],
        enable_static: bool,
    ) -> None:
        self.manager = manager
        self.mode = mode
        self.memory = memory
        self.enable_static = enable_static
        self._prev: Optional[tuple[str, Optional[DynamicMemoryState], bool]] = None

    def __enter__(self) -> None:
        self._prev = (self.manager.mode, self.manager.memory, self.manager.enable_static)
        self.manager.mode = self.mode
        self.manager.memory = self.memory
        self.manager.enable_static = self.enable_static

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        assert self._prev is not None
        self.manager.mode, self.manager.memory, self.manager.enable_static = self._prev
        self._prev = None


class DynamicLoRAManager:
    """Controls active execution mode (base/teacher vs. student with memory)."""

    def __init__(self) -> None:
        self.mode: str = "student"  # "base" or "student"
        self.memory: Optional[DynamicMemoryState] = None
        self.enable_static: bool = True
        self.record_resonance: bool = False
        self._resonance_ratios: list[torch.Tensor] = []

    @contextmanager
    def capture_resonance(self) -> Iterator[list[torch.Tensor]]:
        """Record per-layer last-token ||dyn_out|| / (||base_out|| + 1e-6) ratios with zero extra passes."""
        prev = self.record_resonance
        buf: list[torch.Tensor] = []
        self._resonance_ratios = buf
        self.record_resonance = True
        try:
            yield buf
        finally:
            self.record_resonance = prev
            self._resonance_ratios = []

    @contextmanager
    def base_only(self) -> Iterator[None]:
        """Temporarily disable both Static and Dynamic LoRA branches."""
        prev_mode = self.mode
        prev_memory = self.memory
        prev_static = self.enable_static
        self.mode = "base"
        self.memory = None
        self.enable_static = False
        try:
            yield
        finally:
            self.mode = prev_mode
            self.memory = prev_memory
            self.enable_static = prev_static

    @contextmanager
    def with_memory(
        self,
        memory: Optional[DynamicMemoryState],
        enable_static: bool = True,
    ) -> Iterator[None]:
        """Temporarily activate student mode with the supplied DynamicMemoryState."""
        prev_mode = self.mode
        prev_memory = self.memory
        prev_static = self.enable_static
        self.mode = "student"
        self.memory = memory
        self.enable_static = enable_static
        try:
            yield
        finally:
            self.mode = prev_mode
            self.memory = prev_memory
            self.enable_static = prev_static

    def checkpoint_context_fn(self) -> tuple[Any, Any]:
        """PyTorch checkpoint context_fn capturing active memory for recomputation."""
        recompute_ctx = _ManagerStateContext(
            self,
            mode=self.mode,
            memory=self.memory,
            enable_static=self.enable_static,
        )
        return nullcontext(), recompute_ctx


class DynamicLoRALinear(nn.Module):
    """Linear wrapper computing W_base x + static LoRA(x) + dynamic LoRA(x)."""

    def __init__(
        self,
        base_layer: nn.Linear,
        module_name: str,
        lora_cfg: LoRAConfig,
        manager: DynamicLoRAManager,
        dynamic_rank_override: Optional[int] = None,
    ) -> None:
        super().__init__()
        if lora_cfg.dynamic_mode not in {"fixed_a", "dynamic_ab"}:
            raise ValueError(f"Unsupported dynamic_mode: {lora_cfg.dynamic_mode!r}")

        self.base_layer = base_layer
        for param in self.base_layer.parameters():
            param.requires_grad_(False)

        self.module_name = module_name
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.static_rank = lora_cfg.static_rank
        self.dynamic_rank = int(dynamic_rank_override or lora_cfg.dynamic_rank)
        self.dynamic_mode = lora_cfg.dynamic_mode
        self.manager = manager

        self.static_scale = (
            float(lora_cfg.static_alpha) / self.static_rank
            if self.static_rank > 0
            else 0.0
        )
        self.dynamic_scale = float(lora_cfg.dynamic_alpha) / float(lora_cfg.dynamic_rank)

        if self.static_rank > 0:
            self.static_A = nn.Parameter(
                torch.empty(self.static_rank, self.in_features, dtype=torch.float32)
            )
            self.static_B = nn.Parameter(
                torch.zeros(self.out_features, self.static_rank, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.static_A, a=math.sqrt(5))
        else:
            self.register_parameter("static_A", None)
            self.register_parameter("static_B", None)

        if self.dynamic_mode == "fixed_a":
            self.dynamic_A_fixed = nn.Parameter(
                torch.empty(self.dynamic_rank, self.in_features, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.dynamic_A_fixed, a=math.sqrt(5))
        else:
            self.register_parameter("dynamic_A_fixed", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self.manager.mode == "base":
            return out

        if self.manager.enable_static and self.static_rank > 0:
            static_h = F.linear(x, self.static_A.to(dtype=x.dtype))
            static_out = F.linear(static_h, self.static_B.to(dtype=x.dtype))
            out = out + self.static_scale * static_out

        memory = self.manager.memory
        if memory is not None and self.module_name in memory.layers:
            layer_state = memory.layers[self.module_name]
            B_t = layer_state.B.to(device=x.device, dtype=x.dtype)
            if x.dim() == 2:
                x_seq = x.unsqueeze(1)
                squeeze_out = True
            else:
                x_seq = x
                squeeze_out = False

            batch_size = x_seq.shape[0]
            if B_t.shape[0] == 1 and batch_size > 1:
                B_t = B_t.expand(batch_size, -1, -1)

            if self.dynamic_mode == "fixed_a":
                h = F.linear(x_seq, self.dynamic_A_fixed.to(dtype=x.dtype))
            else:
                if layer_state.A is None:
                    raise ValueError(
                        f"DynamicMemoryState missing A matrix for {self.module_name}"
                    )
                A_t = layer_state.A.to(device=x.device, dtype=x.dtype)
                if A_t.shape[0] == 1 and batch_size > 1:
                    A_t = A_t.expand(batch_size, -1, -1)
                h = torch.einsum("bti,bri->btr", x_seq, A_t)

            dyn_out = torch.einsum("btr,bor->bto", h, B_t)
            if squeeze_out:
                dyn_out = dyn_out.squeeze(1)
            if self.manager.record_resonance:
                with torch.no_grad():
                    if dyn_out.dim() == 3:
                        d_last = dyn_out[:, -1, :].float().norm(dim=-1)
                        b_last = out[:, -1, :].float().norm(dim=-1)
                    else:
                        d_last = dyn_out.float().norm(dim=-1)
                        b_last = out.float().norm(dim=-1)
                    self.manager._resonance_ratios.append(
                        (self.dynamic_scale * d_last) / (b_last + 1e-6)
                    )
            out = out + self.dynamic_scale * dyn_out

        return out


def _extract_layer_idx(module_name: str) -> int:
    match = _LAYER_IDX_RE.search(module_name)
    if match:
        return int(match.group(1))
    return -1


def _match_suffix(module_name: str, suffixes: list[str]) -> Optional[str]:
    for sfx in suffixes:
        if module_name == sfx or module_name.endswith(f".{sfx}"):
            return sfx
    return None


def _get_parent_and_child(root: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def inject_dynamic_lora(
    model: nn.Module, lora_cfg: LoRAConfig
) -> tuple[DynamicLoRAManager, list[TargetModuleSpec]]:
    """Freeze base model weights and replace target nn.Linear layers with DynamicLoRALinear."""
    for param in model.parameters():
        param.requires_grad_(False)

    manager = DynamicLoRAManager()
    specs: list[TargetModuleSpec] = []
    allowed_layers = (
        set(lora_cfg.layer_indices) if lora_cfg.layer_indices is not None else None
    )

    candidates = list(model.named_modules())
    for name, module in candidates:
        if not isinstance(module, nn.Linear):
            continue
        matched_suffix = _match_suffix(name, lora_cfg.target_modules)
        if matched_suffix is None:
            continue
        layer_idx = _extract_layer_idx(name)
        if allowed_layers is not None and layer_idx not in allowed_layers:
            continue

        mod_rank = (
            int(lora_cfg.dynamic_rank_by_module.get(matched_suffix, lora_cfg.dynamic_rank))
            if lora_cfg.dynamic_rank_by_module is not None
            else int(lora_cfg.dynamic_rank)
        )
        wrapped = DynamicLoRALinear(
            base_layer=module,
            module_name=name,
            lora_cfg=lora_cfg,
            manager=manager,
            dynamic_rank_override=mod_rank,
        )
        # Keep newly created trainable parameters on the same device as the wrapped layer.
        wrapped.to(device=module.weight.device)
        parent, child_name = _get_parent_and_child(model, name)
        setattr(parent, child_name, wrapped)

        specs.append(
            TargetModuleSpec(
                name=name,
                layer_idx=layer_idx,
                suffix=matched_suffix,
                in_features=module.in_features,
                out_features=module.out_features,
                dynamic_rank=mod_rank,
            )
        )

    if not specs:
        raise ValueError(
            f"No nn.Linear layers matched target_modules={lora_cfg.target_modules!r}"
        )

    specs.sort(key=lambda s: (s.layer_idx, s.name))
    return manager, specs
