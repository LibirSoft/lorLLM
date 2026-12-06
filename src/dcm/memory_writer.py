"""Perceiver/Cross-Attention Memory Writer mapping chunk hidden states to Dynamic LoRA."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from dcm.config import WriterConfig
from dcm.dynamic_lora import DynamicLayerState, DynamicMemoryState, TargetModuleSpec


def _sanitize_key(text: str) -> str:
    return text.replace(".", "__")


class PerceiverMemoryWriter(nn.Module):
    """Generates and recurrently updates Dynamic Context Matrix states from chunk hidden states."""

    def __init__(
        self,
        hidden_size: int,
        num_model_layers: int,
        target_specs: Sequence[TargetModuleSpec],
        dynamic_rank: int,
        dynamic_mode: str,
        writer_cfg: WriterConfig,
    ) -> None:
        super().__init__()
        if dynamic_mode not in {"fixed_a", "dynamic_ab"}:
            raise ValueError(f"Unsupported dynamic_mode: {dynamic_mode!r}")

        self.hidden_size = hidden_size
        self.num_model_layers = num_model_layers
        self.target_specs = list(target_specs)
        self.dynamic_rank = dynamic_rank
        self.dynamic_mode = dynamic_mode
        self.writer_dim = writer_cfg.writer_dim
        self.max_memory_norm = writer_cfg.max_memory_norm
        self.use_last_layer_hs = writer_cfg.use_last_layer_hs

        unique_suffixes = sorted({spec.suffix for spec in self.target_specs})
        self.suffix_to_id = {sfx: idx for idx, sfx in enumerate(unique_suffixes)}

        self.kv_norm = nn.LayerNorm(hidden_size)
        self.kv_proj = nn.Linear(hidden_size, self.writer_dim)
        if self.use_last_layer_hs:
            self.last_kv_norm = nn.LayerNorm(hidden_size)
            self.last_kv_proj = nn.Linear(hidden_size, self.writer_dim)
        else:
            self.last_kv_norm = None
            self.last_kv_proj = None

        self.base_queries = nn.Parameter(
            torch.randn(1, dynamic_rank, self.writer_dim) * 0.02
        )
        # Index 0 is reserved as fallback for layers without numeric index (-1).
        self.layer_emb = nn.Embedding(num_model_layers + 1, self.writer_dim)
        self.suffix_emb = nn.Embedding(len(unique_suffixes), self.writer_dim)
        nn.init.normal_(self.layer_emb.weight, std=0.02)
        nn.init.normal_(self.suffix_emb.weight, std=0.02)

        self.q_norm = nn.LayerNorm(self.writer_dim)
        self.k_norm = nn.LayerNorm(self.writer_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.writer_dim,
            num_heads=writer_cfg.num_heads,
            dropout=writer_cfg.dropout,
            batch_first=True,
        )
        self.cross_ffn_norm = nn.LayerNorm(self.writer_dim)
        self.cross_ffn = nn.Sequential(
            nn.Linear(self.writer_dim, self.writer_dim * 4),
            nn.GELU(),
            nn.Dropout(writer_cfg.dropout),
            nn.Linear(self.writer_dim * 4, self.writer_dim),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.writer_dim,
            nhead=writer_cfg.num_heads,
            dim_feedforward=self.writer_dim * 4,
            dropout=writer_cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.latent_blocks = nn.TransformerEncoder(
            encoder_layer,
            num_layers=writer_cfg.num_layers,
            enable_nested_tensor=False,
        )
        self.out_norm = nn.LayerNorm(self.writer_dim)

        # Group target indices by (suffix, in_features, out_features) for batched projection heads.
        self._group_specs: list[tuple[str, int, int, list[int]]] = []
        grouped_indices: dict[tuple[str, int, int], list[int]] = defaultdict(list)
        for idx, spec in enumerate(self.target_specs):
            grouped_indices[(spec.suffix, spec.in_features, spec.out_features)].append(
                idx
            )

        self.b_heads = nn.ModuleDict()
        self.b_gates = nn.ModuleDict()
        self.a_heads = nn.ModuleDict()
        self.a_gates = nn.ModuleDict()

        b_std = (
            writer_cfg.b_init_scale
            if self.dynamic_mode == "dynamic_ab"
            else writer_cfg.init_scale
        )

        for (sfx, in_feat, out_feat), indices in grouped_indices.items():
            head_key = _sanitize_key(f"{sfx}__{in_feat}x{out_feat}")
            self._group_specs.append((head_key, in_feat, out_feat, indices))

            b_proj = nn.Linear(self.writer_dim, out_feat)
            nn.init.normal_(b_proj.weight, std=b_std)
            nn.init.zeros_(b_proj.bias)
            self.b_heads[head_key] = b_proj

            b_gate = nn.Linear(self.writer_dim, 1)
            nn.init.zeros_(b_gate.weight)
            nn.init.constant_(b_gate.bias, writer_cfg.gate_init_bias)
            self.b_gates[head_key] = b_gate

            if self.dynamic_mode == "dynamic_ab":
                a_proj = nn.Linear(self.writer_dim, in_feat)
                nn.init.normal_(a_proj.weight, std=writer_cfg.a_init_scale)
                nn.init.zeros_(a_proj.bias)
                self.a_heads[head_key] = a_proj

                a_gate = nn.Linear(self.writer_dim, 1)
                nn.init.zeros_(a_gate.weight)
                nn.init.constant_(a_gate.bias, writer_cfg.gate_init_bias)
                self.a_gates[head_key] = a_gate

        layer_ids = [
            spec.layer_idx + 1 if 0 <= spec.layer_idx < num_model_layers else 0
            for spec in self.target_specs
        ]
        suffix_ids = [self.suffix_to_id[spec.suffix] for spec in self.target_specs]
        self.register_buffer(
            "target_layer_ids", torch.tensor(layer_ids, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "target_suffix_ids",
            torch.tensor(suffix_ids, dtype=torch.long),
            persistent=False,
        )

    def _gather_target_hidden_states(
        self, hidden_states_by_layer: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """Stack per-target hidden states into shape (B, N_targets, T_c, hidden_size)."""
        num_hs = len(hidden_states_by_layer)
        per_target: list[torch.Tensor] = []
        for spec in self.target_specs:
            if 0 <= spec.layer_idx and spec.layer_idx + 1 < num_hs:
                per_target.append(hidden_states_by_layer[spec.layer_idx + 1])
            else:
                per_target.append(hidden_states_by_layer[-1])
        return torch.stack(per_target, dim=1)

    def _apply_norm_cap(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.max_memory_norm is None:
            return tensor
        norm = tensor.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        scale = torch.clamp(self.max_memory_norm / norm, max=1.0)
        return tensor * scale

    def forward(
        self,
        hidden_states_by_layer: Sequence[torch.Tensor],
        chunk_attention_mask: torch.Tensor,
        prev_memory: Optional[DynamicMemoryState] = None,
    ) -> DynamicMemoryState:
        """Encode chunk hidden states into a new or recurrently updated DynamicMemoryState."""
        # Shape: (B, N_targets, T_c, hidden_size)
        target_hs = self._gather_target_hidden_states(hidden_states_by_layer)
        batch_size, num_targets, seq_len, _ = target_hs.shape
        device = self.base_queries.device

        target_hs = target_hs.to(device=device, dtype=torch.float32)
        kv = self.kv_proj(self.kv_norm(target_hs))
        if self.use_last_layer_hs and self.last_kv_norm is not None and self.last_kv_proj is not None:
            last_hs = (
                hidden_states_by_layer[-1]
                .to(device=device, dtype=torch.float32)
                .unsqueeze(1)
                .expand(-1, num_targets, -1, -1)
            )
            kv = kv + self.last_kv_proj(self.last_kv_norm(last_hs))
        kv_flat = kv.reshape(batch_size * num_targets, seq_len, self.writer_dim)

        # Build query tokens with per-layer and per-module-type conditioning.
        cond_emb = self.layer_emb(self.target_layer_ids) + self.suffix_emb(
            self.target_suffix_ids
        )  # (N_targets, writer_dim)
        queries = self.base_queries.unsqueeze(1) + cond_emb.unsqueeze(0).unsqueeze(
            2
        )  # (1, N_targets, r_d, writer_dim)
        queries = queries.expand(batch_size, -1, -1, -1).reshape(
            batch_size * num_targets, self.dynamic_rank, self.writer_dim
        )

        # Mask out padding tokens in chunk_attention_mask (True = ignore for MultiheadAttention).
        valid_mask = chunk_attention_mask.to(device=device).bool()
        if not torch.all(valid_mask.any(dim=1)):
            raise ValueError("Every chunk in batch must contain at least one valid token.")
        key_padding_mask = (
            (~valid_mask)
            .unsqueeze(1)
            .expand(-1, num_targets, -1)
            .reshape(batch_size * num_targets, seq_len)
        )

        attn_out, _ = self.cross_attn(
            query=self.q_norm(queries),
            key=self.k_norm(kv_flat),
            value=self.k_norm(kv_flat),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        slots = queries + attn_out
        slots = slots + self.cross_ffn(self.cross_ffn_norm(slots))
        slots = self.latent_blocks(slots)
        slots = self.out_norm(slots).reshape(
            batch_size, num_targets, self.dynamic_rank, self.writer_dim
        )

        next_layers: dict[str, DynamicLayerState] = {}
        for head_key, _, _, indices in self._group_specs:
            idx_tensor = torch.tensor(indices, device=device, dtype=torch.long)
            group_slots = slots.index_select(1, idx_tensor)  # (B, G, r_d, D_w)

            # delta_B: (B, G, r_d, out_features) -> (B, G, out_features, r_d)
            delta_B = self.b_heads[head_key](group_slots).transpose(-1, -2)
            # gate_B: (B, G, r_d, 1) -> (B, G, 1, r_d)
            gate_B = torch.sigmoid(self.b_gates[head_key](group_slots)).transpose(-1, -2)

            if self.dynamic_mode == "dynamic_ab":
                delta_A = self.a_heads[head_key](group_slots)  # (B, G, r_d, in_features)
                gate_A = torch.sigmoid(self.a_gates[head_key](group_slots))  # (B, G, r_d, 1)
            else:
                delta_A = None
                gate_A = None

            for local_i, spec_idx in enumerate(indices):
                spec = self.target_specs[spec_idx]
                db_i = delta_B[:, local_i]  # (B, out_features, r_d)
                gb_i = gate_B[:, local_i]  # (B, 1, r_d)

                if prev_memory is not None and spec.name in prev_memory.layers:
                    prev_st = prev_memory.layers[spec.name]
                    b_next = gb_i * prev_st.B.to(device=device, dtype=torch.float32) + db_i
                else:
                    b_next = db_i
                b_next = self._apply_norm_cap(b_next)

                if self.dynamic_mode == "dynamic_ab":
                    assert delta_A is not None and gate_A is not None
                    da_i = delta_A[:, local_i]
                    ga_i = gate_A[:, local_i]
                    if (
                        prev_memory is not None
                        and spec.name in prev_memory.layers
                        and prev_memory.layers[spec.name].A is not None
                    ):
                        prev_a = prev_memory.layers[spec.name].A.to(
                            device=device, dtype=torch.float32
                        )
                        a_next = ga_i * prev_a + da_i
                    else:
                        a_next = da_i
                    a_next = self._apply_norm_cap(a_next)
                else:
                    a_next = None

                next_layers[spec.name] = DynamicLayerState(B=b_next, A=a_next)

        return DynamicMemoryState(next_layers)


class DirectKVMemoryWriter(nn.Module):
    """Full-dimensional Key-Value Memory Writer with position-diverse attention routing."""

    def __init__(
        self,
        hidden_size: int,
        num_model_layers: int,
        target_specs: Sequence[TargetModuleSpec],
        dynamic_rank: int,
        dynamic_mode: str,
        writer_cfg: WriterConfig,
    ) -> None:
        super().__init__()
        if dynamic_mode not in {"fixed_a", "dynamic_ab"}:
            raise ValueError(f"Unsupported dynamic_mode: {dynamic_mode!r}")

        self.hidden_size = hidden_size
        self.num_model_layers = num_model_layers
        self.target_specs = list(target_specs)
        self.dynamic_rank = dynamic_rank
        self.dynamic_mode = dynamic_mode
        self.writer_dim = writer_cfg.writer_dim
        self.max_memory_norm = writer_cfg.max_memory_norm
        self.val_mixer_layers = writer_cfg.val_mixer_layers
        self.bidir_chunk_layers = writer_cfg.bidir_chunk_layers
        self.whitened_keys = writer_cfg.whitened_keys
        self.use_input_layernorm = writer_cfg.use_input_layernorm

        unique_suffixes = sorted({spec.suffix for spec in self.target_specs})
        self.suffix_to_id = {sfx: idx for idx, sfx in enumerate(unique_suffixes)}

        self.in_norm = nn.LayerNorm(hidden_size)
        self.last_norm = nn.LayerNorm(hidden_size)
        self.router_key_proj = nn.Linear(hidden_size * 2, self.writer_dim)
        self.router_q_norm = nn.LayerNorm(self.writer_dim)
        self.router_k_norm = nn.LayerNorm(self.writer_dim)

        self.base_queries = nn.Parameter(
            torch.randn(1, dynamic_rank, self.writer_dim) * 0.02
        )
        self.layer_emb = nn.Embedding(num_model_layers + 1, self.writer_dim)
        self.suffix_emb = nn.Embedding(len(unique_suffixes), self.writer_dim)
        nn.init.normal_(self.layer_emb.weight, std=0.02)
        nn.init.normal_(self.suffix_emb.weight, std=0.02)

        # Position-diverse Gaussian prior across normalized token positions [0, 1].
        anchors = torch.linspace(0.0, 1.0, dynamic_rank).clamp(0.02, 0.98)
        self.pos_logit_mu = nn.Parameter(torch.logit(anchors))
        self.pos_log_sigma = nn.Parameter(
            torch.full((dynamic_rank,), math.log(max(1e-3, writer_cfg.pos_prior_init_scale)))
        )

        if self.bidir_chunk_layers > 0:
            self.chunk_bidir_in = nn.Linear(hidden_size, self.writer_dim)
            self.chunk_bidir_norm_in = nn.LayerNorm(self.writer_dim)
            chunk_encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.writer_dim,
                nhead=writer_cfg.num_heads,
                dim_feedforward=self.writer_dim * 4,
                dropout=writer_cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.chunk_bidir_encoder = nn.TransformerEncoder(
                chunk_encoder_layer,
                num_layers=self.bidir_chunk_layers,
                enable_nested_tensor=False,
            )
            self.chunk_bidir_norm_out = nn.LayerNorm(self.writer_dim)
            self.chunk_bidir_out = nn.Linear(self.writer_dim, hidden_size)
            nn.init.zeros_(self.chunk_bidir_out.weight)
            nn.init.zeros_(self.chunk_bidir_out.bias)
        else:
            self.chunk_bidir_in = None
            self.chunk_bidir_norm_in = None
            self.chunk_bidir_encoder = None
            self.chunk_bidir_norm_out = None
            self.chunk_bidir_out = None

        if self.val_mixer_layers > 0:
            self.slot_pos_emb = nn.Parameter(
                torch.randn(1, 1, dynamic_rank, self.writer_dim) * 0.02
            )
            self.val_in_proj = nn.Linear(hidden_size * 2, self.writer_dim)
            self.val_in_norm = nn.LayerNorm(self.writer_dim)
            val_encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.writer_dim,
                nhead=writer_cfg.num_heads,
                dim_feedforward=self.writer_dim * 4,
                dropout=writer_cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.val_mixer = nn.TransformerEncoder(
                val_encoder_layer,
                num_layers=self.val_mixer_layers,
                enable_nested_tensor=False,
            )
            self.val_mixer_norm = nn.LayerNorm(self.writer_dim)
            self.prop_q = nn.Linear(self.writer_dim, self.writer_dim)
            self.prop_k = nn.Linear(self.writer_dim, self.writer_dim)
        else:
            self.slot_pos_emb = None
            self.val_in_proj = None
            self.val_in_norm = None
            self.val_mixer = None
            self.val_mixer_norm = None
            self.prop_q = None
            self.prop_k = None

        self._group_specs: list[tuple[str, int, int, list[int]]] = []
        grouped_indices: dict[tuple[str, int, int], list[int]] = defaultdict(list)
        for idx, spec in enumerate(self.target_specs):
            grouped_indices[(spec.suffix, spec.in_features, spec.out_features)].append(idx)

        self.key_mlps = nn.ModuleDict()
        self.key_projs = nn.ModuleDict()
        self.key_log_scales = nn.ParameterDict()
        self.key_ridge_logits = nn.ParameterDict()
        self.val_mlps = nn.ModuleDict()
        self.val_skip_scales = nn.ParameterDict()
        self.val_prop_scales = nn.ParameterDict()
        self.b_gates = nn.ModuleDict()
        self.a_gates = nn.ModuleDict()

        for (sfx, in_feat, out_feat), indices in grouped_indices.items():
            head_key = _sanitize_key(f"{sfx}__{in_feat}x{out_feat}")
            self._group_specs.append((head_key, in_feat, out_feat, indices))

            if self.val_mixer_layers > 0:
                val_out = nn.Linear(self.writer_dim, out_feat)
                nn.init.normal_(val_out.weight, std=writer_cfg.b_init_scale)
                nn.init.zeros_(val_out.bias)
                self.val_mlps[head_key] = val_out
                if out_feat == hidden_size:
                    self.val_prop_scales[head_key] = nn.Parameter(
                        torch.full((1,), float(writer_cfg.val_prop_init))
                    )
            else:
                val_in = nn.Linear(hidden_size * 2, self.writer_dim)
                val_out = nn.Linear(self.writer_dim, out_feat)
                nn.init.normal_(val_out.weight, std=writer_cfg.b_init_scale)
                nn.init.zeros_(val_out.bias)
                self.val_mlps[head_key] = nn.Sequential(val_in, nn.GELU(), val_out)

            if out_feat == hidden_size:
                self.val_skip_scales[head_key] = nn.Parameter(
                    torch.full((1,), float(writer_cfg.val_skip_init))
                )

            b_gate = nn.Linear(hidden_size * 2, 1)
            nn.init.zeros_(b_gate.weight)
            nn.init.constant_(b_gate.bias, writer_cfg.gate_init_bias)
            self.b_gates[head_key] = b_gate

            if self.dynamic_mode == "dynamic_ab":
                if in_feat == hidden_size:
                    k_in = nn.Linear(hidden_size, self.writer_dim)
                    k_out = nn.Linear(self.writer_dim, hidden_size)
                    nn.init.zeros_(k_out.weight)
                    nn.init.zeros_(k_out.bias)
                    self.key_mlps[head_key] = nn.Sequential(k_in, nn.GELU(), k_out)
                else:
                    k_proj = nn.Linear(hidden_size, in_feat)
                    nn.init.normal_(k_proj.weight, std=writer_cfg.a_init_scale)
                    nn.init.zeros_(k_proj.bias)
                    self.key_projs[head_key] = k_proj

                init_scale = float(writer_cfg.key_scale_init) / math.sqrt(in_feat)
                self.key_log_scales[head_key] = nn.Parameter(
                    torch.full((1,), math.log(max(1e-5, init_scale)))
                )
                if self.whitened_keys:
                    ridge_delta = max(1e-3, float(writer_cfg.key_ridge_init) - 0.02)
                    self.key_ridge_logits[head_key] = nn.Parameter(
                        torch.full((1,), math.log(math.expm1(ridge_delta)))
                    )

                a_gate = nn.Linear(hidden_size, 1)
                nn.init.zeros_(a_gate.weight)
                nn.init.constant_(a_gate.bias, writer_cfg.gate_init_bias)
                self.a_gates[head_key] = a_gate

        layer_ids = [
            spec.layer_idx + 1 if 0 <= spec.layer_idx < num_model_layers else 0
            for spec in self.target_specs
        ]
        suffix_ids = [self.suffix_to_id[spec.suffix] for spec in self.target_specs]
        self.register_buffer(
            "target_layer_ids", torch.tensor(layer_ids, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "target_suffix_ids",
            torch.tensor(suffix_ids, dtype=torch.long),
            persistent=False,
        )

    def _gather_layer_inputs(
        self, hidden_states_by_layer: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """Stack input hidden states entering each target decoder layer: (B, N_targets, T_c, D)."""
        num_hs = len(hidden_states_by_layer)
        per_target: list[torch.Tensor] = []
        for spec in self.target_specs:
            if 0 <= spec.layer_idx < num_hs:
                per_target.append(hidden_states_by_layer[spec.layer_idx])
            else:
                per_target.append(hidden_states_by_layer[-1])
        return torch.stack(per_target, dim=1)

    def _apply_norm_cap(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.max_memory_norm is None:
            return tensor
        norm = tensor.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        scale = torch.clamp(self.max_memory_norm / norm, max=1.0)
        return tensor * scale

    def forward(
        self,
        hidden_states_by_layer: Sequence[torch.Tensor],
        chunk_attention_mask: torch.Tensor,
        prev_memory: Optional[DynamicMemoryState] = None,
    ) -> DynamicMemoryState:
        device = self.base_queries.device
        h_in = self._gather_layer_inputs(hidden_states_by_layer).to(
            device=device, dtype=torch.float32
        )
        batch_size, num_targets, seq_len, _ = h_in.shape

        valid_mask = chunk_attention_mask.to(device=device).bool()
        if not torch.all(valid_mask.any(dim=1)):
            raise ValueError("Every chunk in batch must contain at least one valid token.")

        h_in_router = self.in_norm(h_in)
        h_in_key = h_in if self.use_input_layernorm else h_in_router

        h_last = hidden_states_by_layer[-1].to(device=device, dtype=torch.float32)
        h_last_base = self.last_norm(h_last)
        if self.bidir_chunk_layers > 0:
            assert (
                self.chunk_bidir_in is not None
                and self.chunk_bidir_norm_in is not None
                and self.chunk_bidir_encoder is not None
                and self.chunk_bidir_norm_out is not None
                and self.chunk_bidir_out is not None
            )
            c_tok = self.chunk_bidir_norm_in(self.chunk_bidir_in(h_last_base))
            c_out = self.chunk_bidir_encoder(c_tok, src_key_padding_mask=~valid_mask)
            h_last_ctx = self.last_norm(
                h_last_base + self.chunk_bidir_out(self.chunk_bidir_norm_out(c_out))
            )
        else:
            h_last_ctx = h_last_base

        h_last_norm = h_last_ctx.unsqueeze(1).expand(-1, num_targets, -1, -1)

        router_k = self.router_k_norm(
            self.router_key_proj(torch.cat([h_in_router, h_last_norm], dim=-1))
        )  # (B, N, T_c, D_w)
        cond_emb = self.layer_emb(self.target_layer_ids) + self.suffix_emb(
            self.target_suffix_ids
        )
        queries = self.base_queries.unsqueeze(1) + cond_emb.unsqueeze(0).unsqueeze(2)
        queries = queries.expand(batch_size, -1, -1, -1)
        router_q = self.router_q_norm(queries)  # (B, N, r_d, D_w)

        logits = torch.matmul(router_q, router_k.transpose(-1, -2)) / math.sqrt(
            self.writer_dim
        )

        # Normalized token positions [0, 1] for valid tokens + Gaussian anchor bias.
        valid_counts = valid_mask.sum(dim=1, keepdim=True).float()
        rel_pos = (
            (valid_mask.cumsum(dim=1).float() - 1.0)
            / (valid_counts - 1.0).clamp_min(1.0)
        ).clamp(0.0, 1.0)
        mu = torch.sigmoid(self.pos_logit_mu).view(1, 1, self.dynamic_rank, 1)
        sigma = torch.exp(self.pos_log_sigma).view(1, 1, self.dynamic_rank, 1)
        pos_bias = -sigma * (rel_pos.view(batch_size, 1, 1, seq_len) - mu).square()
        logits = logits + pos_bias

        logits = logits.masked_fill(~valid_mask.view(batch_size, 1, 1, seq_len), -1e9)
        alpha = torch.softmax(logits, dim=-1)  # (B, N, r_d, T_c)

        k_pool = torch.einsum("bnrt,bntd->bnrd", alpha, h_in_key)
        v_pool_last = torch.einsum("bnrt,bntd->bnrd", alpha, h_last_norm)

        if self.bidir_chunk_layers > 0:
            self.chunk_bidir_in = nn.Linear(hidden_size, self.writer_dim)
            self.chunk_bidir_norm_in = nn.LayerNorm(self.writer_dim)
            chunk_encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.writer_dim,
                nhead=writer_cfg.num_heads,
                dim_feedforward=self.writer_dim * 4,
                dropout=writer_cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.chunk_bidir_encoder = nn.TransformerEncoder(
                chunk_encoder_layer,
                num_layers=self.bidir_chunk_layers,
                enable_nested_tensor=False,
            )
            self.chunk_bidir_norm_out = nn.LayerNorm(self.writer_dim)
            self.chunk_bidir_out = nn.Linear(self.writer_dim, hidden_size)
            nn.init.zeros_(self.chunk_bidir_out.weight)
            nn.init.zeros_(self.chunk_bidir_out.bias)
        else:
            self.chunk_bidir_in = None
            self.chunk_bidir_norm_in = None
            self.chunk_bidir_encoder = None
            self.chunk_bidir_norm_out = None
            self.chunk_bidir_out = None

        if self.val_mixer_layers > 0:
            assert (
                self.val_in_proj is not None
                and self.val_in_norm is not None
                and self.slot_pos_emb is not None
                and self.val_mixer is not None
                and self.val_mixer_norm is not None
                and self.prop_q is not None
                and self.prop_k is not None
            )
            val_tok = (
                self.val_in_norm(
                    self.val_in_proj(torch.cat([k_pool, v_pool_last], dim=-1))
                )
                + self.slot_pos_emb
            )
            val_flat = val_tok.reshape(
                batch_size * num_targets, self.dynamic_rank, self.writer_dim
            )
            val_mixed = self.val_mixer_norm(self.val_mixer(val_flat)).reshape(
                batch_size, num_targets, self.dynamic_rank, self.writer_dim
            )
            prop_logits = torch.matmul(
                self.prop_q(val_mixed), self.prop_k(val_mixed).transpose(-1, -2)
            ) / math.sqrt(self.writer_dim)
            beta = torch.softmax(prop_logits, dim=-1)
            v_prop = torch.einsum("bnij,bnjd->bnid", beta, v_pool_last)
        else:
            val_mixed = None
            v_prop = None

        next_layers: dict[str, DynamicLayerState] = {}
        for head_key, in_feat, out_feat, indices in self._group_specs:
            idx_tensor = torch.tensor(indices, device=device, dtype=torch.long)
            grp_k = k_pool.index_select(1, idx_tensor)  # (B, G, r_d, D)
            grp_v_last = v_pool_last.index_select(1, idx_tensor)  # (B, G, r_d, D)
            grp_cat = torch.cat([grp_k, grp_v_last], dim=-1)  # (B, G, r_d, 2D)

            if val_mixed is not None and v_prop is not None:
                grp_val_mixed = val_mixed.index_select(1, idx_tensor)
                grp_v_prop = v_prop.index_select(1, idx_tensor)
                val_delta = self.val_mlps[head_key](grp_val_mixed)
                if head_key in self.val_skip_scales:
                    val_delta = val_delta + self.val_skip_scales[head_key] * grp_v_last
                if head_key in self.val_prop_scales:
                    val_delta = val_delta + self.val_prop_scales[head_key] * grp_v_prop
            else:
                val_delta = self.val_mlps[head_key](grp_cat)
                if head_key in self.val_skip_scales:
                    val_delta = val_delta + self.val_skip_scales[head_key] * grp_v_last
            delta_B = val_delta.transpose(-1, -2)  # (B, G, out_feat, r_d)
            gate_B = torch.sigmoid(self.b_gates[head_key](grp_cat)).transpose(-1, -2)

            if self.dynamic_mode == "dynamic_ab":
                if head_key in self.key_mlps:
                    a_raw = grp_k + self.key_mlps[head_key](grp_k)
                else:
                    a_raw = self.key_projs[head_key](grp_k)
                k_unit = F.normalize(a_raw, p=2, dim=-1, eps=1e-6)
                if self.whitened_keys and head_key in self.key_ridge_logits:
                    gram = torch.matmul(k_unit, k_unit.transpose(-1, -2))
                    eye = torch.eye(
                        self.dynamic_rank, device=device, dtype=torch.float32
                    ).view(1, 1, self.dynamic_rank, self.dynamic_rank)
                    ridge = F.softplus(self.key_ridge_logits[head_key]) + 0.02
                    k_orth = torch.linalg.solve(gram + ridge * eye, k_unit)
                    delta_A = k_orth * torch.exp(self.key_log_scales[head_key])
                else:
                    delta_A = k_unit * torch.exp(self.key_log_scales[head_key])
                gate_A = torch.sigmoid(self.a_gates[head_key](grp_k))
            else:
                delta_A = None
                gate_A = None

            for local_i, spec_idx in enumerate(indices):
                spec = self.target_specs[spec_idx]
                db_i = delta_B[:, local_i]
                gb_i = gate_B[:, local_i]

                if prev_memory is not None and spec.name in prev_memory.layers:
                    prev_st = prev_memory.layers[spec.name]
                    b_next = gb_i * prev_st.B.to(device=device, dtype=torch.float32) + db_i
                else:
                    b_next = db_i
                b_next = self._apply_norm_cap(b_next)

                if self.dynamic_mode == "dynamic_ab":
                    assert delta_A is not None and gate_A is not None
                    da_i = delta_A[:, local_i]
                    ga_i = gate_A[:, local_i]
                    if (
                        prev_memory is not None
                        and spec.name in prev_memory.layers
                        and prev_memory.layers[spec.name].A is not None
                    ):
                        prev_a = prev_memory.layers[spec.name].A.to(
                            device=device, dtype=torch.float32
                        )
                        a_next = ga_i * prev_a + da_i
                    else:
                        a_next = da_i
                    a_next = self._apply_norm_cap(a_next)
                else:
                    a_next = None

                next_layers[spec.name] = DynamicLayerState(B=b_next, A=a_next)

        return DynamicMemoryState(next_layers)


def build_memory_writer(
    hidden_size: int,
    num_model_layers: int,
    target_specs: Sequence[TargetModuleSpec],
    dynamic_rank: int,
    dynamic_mode: str,
    writer_cfg: WriterConfig,
) -> nn.Module:
    """Instantiate the configured Memory Writer architecture."""
    if writer_cfg.writer_type == "direct_kv":
        return DirectKVMemoryWriter(
            hidden_size=hidden_size,
            num_model_layers=num_model_layers,
            target_specs=target_specs,
            dynamic_rank=dynamic_rank,
            dynamic_mode=dynamic_mode,
            writer_cfg=writer_cfg,
        )
    if writer_cfg.writer_type == "perceiver":
        return PerceiverMemoryWriter(
            hidden_size=hidden_size,
            num_model_layers=num_model_layers,
            target_specs=target_specs,
            dynamic_rank=dynamic_rank,
            dynamic_mode=dynamic_mode,
            writer_cfg=writer_cfg,
        )
    raise ValueError(f"Unsupported writer_type: {writer_cfg.writer_type!r}")
