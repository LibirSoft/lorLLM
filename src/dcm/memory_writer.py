"""Perceiver/Cross-Attention Memory Writer mapping chunk hidden states to Dynamic LoRA."""

from __future__ import annotations

from collections import defaultdict
from typing import Optional, Sequence

import torch
import torch.nn as nn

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
