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
        self.stage3a_write_gate = bool(writer_cfg.stage3a_write_gate)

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

        if self.stage3a_write_gate:
            self.write_gate_step_norm = nn.LayerNorm(hidden_size)
            self.write_gate_goal_norm = nn.LayerNorm(hidden_size)
            self.write_gate_step_proj = nn.Linear(hidden_size, 128)
            self.write_gate_goal_proj = nn.Linear(hidden_size, 128)
            wg_out = nn.Linear(128, 3)
            nn.init.normal_(wg_out.weight, std=0.01)
            # Bias gently toward FREE (index 1) at warm-start so behavior matches B5 before gate supervision
            wg_out.bias.data.copy_(torch.tensor([0.0, 1.5, 0.0], dtype=torch.float32))
            self.write_gate_mlp = nn.Sequential(
                nn.Linear(128 * 3, 128),
                nn.GELU(),
                wg_out,
            )
        else:
            self.write_gate_step_norm = None
            self.write_gate_goal_norm = None
            self.write_gate_step_proj = None
            self.write_gate_goal_proj = None
            self.write_gate_mlp = None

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
        target_inputs: Optional[dict[str, torch.Tensor]] = None,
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


def _safe_linalg_solve(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve lhs @ X = rhs, offloading to CPU on pre-Ampere GPUs (e.g. T4 sm_75) lacking cuSOLVER kernels."""
    if lhs.is_cuda and torch.cuda.get_device_capability(lhs.device) < (8, 0):
        return torch.linalg.solve(lhs.cpu(), rhs.cpu()).to(lhs.device)
    return torch.linalg.solve(lhs, rhs)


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
        if writer_cfg.recurrence_mode not in {"legacy", "slot_bank", "kv_bank"}:
            raise ValueError(
                f"Unsupported recurrence_mode: {writer_cfg.recurrence_mode!r}"
            )

        self.hidden_size = hidden_size
        self.num_model_layers = num_model_layers
        self.target_specs = list(target_specs)
        self.dynamic_rank = dynamic_rank
        self.bank_slots = dynamic_rank
        max_spec_rank = max(
            (spec.dynamic_rank for spec in self.target_specs if spec.dynamic_rank > 0),
            default=dynamic_rank,
        )
        self.num_write_queries = max(
            int(writer_cfg.num_write_queries or dynamic_rank), max_spec_rank
        )
        self.dynamic_mode = dynamic_mode
        self.writer_dim = writer_cfg.writer_dim
        self.max_memory_norm = writer_cfg.max_memory_norm
        self.val_mixer_layers = writer_cfg.val_mixer_layers
        self.bidir_chunk_layers = writer_cfg.bidir_chunk_layers
        self.whitened_keys = writer_cfg.whitened_keys
        self.use_input_layernorm = writer_cfg.use_input_layernorm
        self.recurrence_mode = writer_cfg.recurrence_mode
        self.per_layer_film = bool(writer_cfg.per_layer_film)
        self.salience_threshold = float(writer_cfg.salience_threshold)
        self.eviction_age_penalty = float(writer_cfg.eviction_age_penalty)
        self.erase_key_dim = max(0, int(writer_cfg.erase_key_dim))
        self.use_intra_dedup = bool(writer_cfg.use_intra_dedup)
        self.folded_key_metric_rank = max(0, int(writer_cfg.folded_key_metric_rank))
        self.decoupled_key_router = bool(writer_cfg.decoupled_key_router)
        self.erase_key_value_free = bool(writer_cfg.erase_key_value_free)
        self.write_budget_target = writer_cfg.write_budget_target
        self.write_budget_weight = float(writer_cfg.write_budget_weight)
        self.attn_repel_weight = float(writer_cfg.attn_repel_weight)
        self.chunk_write_topk = (
            int(writer_cfg.chunk_write_topk)
            if writer_cfg.chunk_write_topk is not None
            else None
        )
        self.learnable_router_temp = bool(writer_cfg.learnable_router_temp)
        self.router_temp_init = max(0.2, float(writer_cfg.router_temp_init))
        self.attn_repel_normalized = bool(writer_cfg.attn_repel_normalized)
        self.key_orth_weight = float(writer_cfg.key_orth_weight)
        self.key_orth_margin = float(writer_cfg.key_orth_margin)
        self.key_attn_entropy_weight = float(writer_cfg.key_attn_entropy_weight)
        self.gate_bimodal_weight = float(writer_cfg.gate_bimodal_weight)
        self.key_metric_gain_init_std = max(
            0.0, float(writer_cfg.key_metric_gain_init_std)
        )
        self.key_ridge_floor = max(1e-4, float(writer_cfg.key_ridge_floor))
        self.write_budget_pre_topk = bool(writer_cfg.write_budget_pre_topk)
        self.distractor_gate_weight = float(writer_cfg.distractor_gate_weight)
        self.erase_deadzone_margin = max(0.0, float(writer_cfg.erase_deadzone_margin))
        self.erase_use_projected_keys = bool(writer_cfg.erase_use_projected_keys)
        self.erase_collateral_weight = float(writer_cfg.erase_collateral_weight)
        self.val_span_conv_kernel = int(writer_cfg.val_span_conv_kernel)
        self.gate_leaky_slope = max(0.0, float(writer_cfg.gate_leaky_slope))
        self.min_write_target = writer_cfg.min_write_target
        self.min_write_weight = float(writer_cfg.min_write_weight)
        self.use_target_outputs = bool(writer_cfg.use_target_outputs)
        self.selection_temp = float(writer_cfg.selection_temp_start)
        self.selection_noise_std = max(0.0, float(writer_cfg.selection_noise_std))
        self.selection_noise_active = False
        self.diversity_beta_v = float(writer_cfg.diversity_beta_v)
        self.diversity_beta_up = float(writer_cfg.diversity_beta_up)
        self.importance_hidden_dim = max(32, int(writer_cfg.importance_hidden_dim))
        # Stage 2B options
        self.kv_use_ema_centering = bool(writer_cfg.kv_use_ema_centering)
        self.kv_ema_decay = float(writer_cfg.kv_ema_decay)
        self.kv_center_gamma_max = float(writer_cfg.kv_center_gamma_max)
        self.kv_center_gamma_ramp_steps = int(writer_cfg.kv_center_gamma_ramp_steps)
        self.kv_metric_rank = int(writer_cfg.kv_metric_rank)
        self.kv_conflict_ema_centering = bool(writer_cfg.kv_conflict_ema_centering)
        self.kv_atomic_replace = bool(writer_cfg.kv_atomic_replace)
        self.kv_atomic_k_rep_v = int(writer_cfg.kv_atomic_k_rep_v)
        self.kv_atomic_k_rep_up = int(writer_cfg.kv_atomic_k_rep_up)
        self.kv_atomic_temp = float(writer_cfg.kv_atomic_temp_start)
        self.kv_atomic_match_threshold = float(writer_cfg.kv_atomic_match_threshold)
        # Stage 3A options
        self.stage3a_write_gate = bool(writer_cfg.stage3a_write_gate)
        self.stage3a_pin_quota_v = int(writer_cfg.stage3a_pin_quota_v)
        self.stage3a_pin_quota_up = int(writer_cfg.stage3a_pin_quota_up)
        self.kv_tau_max = float(writer_cfg.kv_tau_max)
        self.kv_replace_logit_bce = bool(writer_cfg.kv_replace_logit_bce)
        self.register_buffer(
            "kv_center_ramp_factor",
            torch.tensor(1.0 if self.kv_center_gamma_ramp_steps <= 0 else 0.0, dtype=torch.float32),
            persistent=True,
        )

        unique_suffixes = sorted({spec.suffix for spec in self.target_specs})
        self.suffix_to_id = {sfx: idx for idx, sfx in enumerate(unique_suffixes)}

        self.in_norm = nn.LayerNorm(hidden_size)
        self.last_norm = nn.LayerNorm(hidden_size)
        self.router_key_proj = nn.Linear(hidden_size * 2, self.writer_dim)
        self.router_q_norm = nn.LayerNorm(self.writer_dim)
        self.router_k_norm = nn.LayerNorm(self.writer_dim)
        if self.decoupled_key_router:
            self.key_router_v_norm = nn.LayerNorm(hidden_size)
            self.key_router_v_proj = nn.Linear(hidden_size, self.writer_dim)
            nn.init.zeros_(self.key_router_v_proj.weight)
            nn.init.zeros_(self.key_router_v_proj.bias)
            self.key_router_q_proj = nn.Linear(self.writer_dim, self.writer_dim)
            nn.init.zeros_(self.key_router_q_proj.weight)
            nn.init.zeros_(self.key_router_q_proj.bias)
            self.key_router_k_proj = nn.Linear(hidden_size * 2, self.writer_dim)
            self.key_router_k_norm = nn.LayerNorm(self.writer_dim)
        else:
            self.key_router_v_norm = None
            self.key_router_v_proj = None
            self.key_router_q_proj = None
            self.key_router_k_proj = None
            self.key_router_k_norm = None

        if self.learnable_router_temp:
            self.router_log_temp: Optional[nn.Parameter] = nn.Parameter(
                torch.full((1,), math.log(self.router_temp_init))
            )
            self.key_router_log_temp: Optional[nn.Parameter] = (
                nn.Parameter(torch.full((1,), math.log(self.router_temp_init)))
                if self.decoupled_key_router
                else None
            )
        else:
            self.router_log_temp = None
            self.key_router_log_temp = None

        self.base_queries = nn.Parameter(
            torch.randn(1, self.num_write_queries, self.writer_dim) * 0.02
        )
        self.layer_emb = nn.Embedding(num_model_layers + 1, self.writer_dim)
        self.suffix_emb = nn.Embedding(len(unique_suffixes), self.writer_dim)
        nn.init.normal_(self.layer_emb.weight, std=0.02)
        nn.init.normal_(self.suffix_emb.weight, std=0.02)

        # Position-diverse Gaussian prior across normalized token positions [0, 1].
        anchors = torch.linspace(0.0, 1.0, self.num_write_queries).clamp(0.02, 0.98)
        self.pos_logit_mu = nn.Parameter(torch.logit(anchors))
        self.pos_log_sigma = nn.Parameter(
            torch.full(
                (self.num_write_queries,),
                math.log(max(1e-3, writer_cfg.pos_prior_init_scale)),
            )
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

        if self.val_span_conv_kernel > 1:
            groups = max(1, math.gcd(hidden_size, 16))
            self.val_span_conv = nn.Conv1d(
                hidden_size,
                hidden_size,
                kernel_size=self.val_span_conv_kernel,
                padding=self.val_span_conv_kernel // 2,
                groups=groups,
            )
            nn.init.zeros_(self.val_span_conv.weight)
            nn.init.zeros_(self.val_span_conv.bias)
        else:
            self.val_span_conv = None

        if self.val_mixer_layers > 0:
            self.slot_pos_emb = nn.Parameter(
                torch.randn(1, 1, self.num_write_queries, self.writer_dim) * 0.02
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
        self._group_ranks: dict[str, int] = {}
        grouped_indices: dict[tuple[str, int, int], list[int]] = defaultdict(list)
        for idx, spec in enumerate(self.target_specs):
            grouped_indices[(spec.suffix, spec.in_features, spec.out_features)].append(idx)

        self.key_mlps = nn.ModuleDict()
        self.key_projs = nn.ModuleDict()
        self.key_ctx_projs = nn.ModuleDict()
        self.key_film_projs = nn.ModuleDict()
        self.val_film_projs = nn.ModuleDict()
        self.key_log_scales = nn.ParameterDict()
        self.key_ridge_logits = nn.ParameterDict()
        self.layer_key_scale_deltas = nn.ParameterDict()
        self.layer_ridge_deltas = nn.ParameterDict()
        self.erase_theta_logits = nn.ParameterDict()
        self.erase_tau_logits = nn.ParameterDict()
        self.erase_key_in_norms = nn.ModuleDict()
        self.erase_key_skips = nn.ModuleDict()
        self.erase_key_projs = nn.ModuleDict()
        self.key_metric_u = nn.ParameterDict()
        self.key_metric_v = nn.ParameterDict()
        self.key_metric_gains = nn.ParameterDict()
        self.val_mlps = nn.ModuleDict()
        self.val_skip_scales = nn.ParameterDict()
        self.val_base_skip_scales = nn.ParameterDict()
        self.val_prop_scales = nn.ParameterDict()
        self.b_gates = nn.ModuleDict()
        self.a_gates = nn.ModuleDict()
        self.importance_k_projs = nn.ModuleDict()
        self.importance_v_norms = nn.ModuleDict()
        self.importance_v_projs = nn.ModuleDict()
        self.importance_norm_proj = nn.ModuleDict()
        self.importance_out = nn.ModuleDict()
        self.conflict_k_norm = nn.ModuleDict()
        self.conflict_k_skip = nn.ModuleDict()
        self.conflict_k_mlp = nn.ModuleDict()
        self.update_v_theta_logits = nn.ParameterDict()
        self.update_v_tau_logits = nn.ParameterDict()
        self.kv_center_gamma_logits = nn.ParameterDict()
        self.kv_metric_u = nn.ParameterDict()
        self.kv_metric_gains = nn.ParameterDict()

        theta_clamped = min(max(float(writer_cfg.erase_theta_init), 0.05), 0.95)
        tau_clamped = max(1.1, float(writer_cfg.erase_tau_init))
        u_theta_clamped = min(max(float(writer_cfg.update_v_theta_init), 0.05), 0.95)
        u_tau_clamped = max(1.1, float(writer_cfg.update_v_tau_init))

        for (sfx, in_feat, out_feat), indices in grouped_indices.items():
            head_key = _sanitize_key(f"{sfx}__{in_feat}x{out_feat}")
            num_group_layers = len(indices)
            self._group_specs.append((head_key, in_feat, out_feat, indices))
            spec0 = self.target_specs[indices[0]]
            r_grp = spec0.dynamic_rank if spec0.dynamic_rank > 0 else dynamic_rank
            self._group_ranks[head_key] = r_grp
            if r_grp < self.num_write_queries:
                slot_idx = torch.linspace(0, self.num_write_queries - 1, r_grp).round().long()
                self.register_buffer(f"_slot_idx_{head_key}", slot_idx, persistent=False)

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
                if self.per_layer_film:
                    val_film = nn.Linear(self.writer_dim, self.writer_dim * 2)
                    nn.init.zeros_(val_film.weight)
                    nn.init.zeros_(val_film.bias)
                    self.val_film_projs[head_key] = val_film

            if out_feat == hidden_size:
                self.val_skip_scales[head_key] = nn.Parameter(
                    torch.full((1,), float(writer_cfg.val_skip_init))
                )
            if self.use_target_outputs:
                base_skip_val = (
                    float(writer_cfg.val_base_skip_init) if "v_proj" in sfx else 0.0
                )
                self.val_base_skip_scales[head_key] = nn.Parameter(
                    torch.full((1, num_group_layers, 1, 1), base_skip_val)
                )

            b_gate = nn.Linear(hidden_size * 2, 1)
            if self.chunk_write_topk is not None:
                nn.init.normal_(b_gate.weight, std=1e-3)
            else:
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
                    if self.per_layer_film:
                        k_film = nn.Linear(self.writer_dim, self.writer_dim * 2)
                        nn.init.zeros_(k_film.weight)
                        nn.init.zeros_(k_film.bias)
                        self.key_film_projs[head_key] = k_film
                else:
                    k_proj = nn.Linear(hidden_size, in_feat)
                    nn.init.normal_(k_proj.weight, std=writer_cfg.a_init_scale)
                    nn.init.zeros_(k_proj.bias)
                    self.key_projs[head_key] = k_proj

                if self.per_layer_film:
                    k_ctx = nn.Linear(hidden_size, in_feat)
                    nn.init.zeros_(k_ctx.weight)
                    nn.init.zeros_(k_ctx.bias)
                    self.key_ctx_projs[head_key] = k_ctx
                    self.layer_key_scale_deltas[head_key] = nn.Parameter(
                        torch.zeros(1, num_group_layers, 1, 1)
                    )
                    self.layer_ridge_deltas[head_key] = nn.Parameter(
                        torch.zeros(1, num_group_layers, 1, 1)
                    )

                init_scale = float(writer_cfg.key_scale_init) / math.sqrt(in_feat)
                self.key_log_scales[head_key] = nn.Parameter(
                    torch.full((1,), math.log(max(1e-5, init_scale)))
                )
                if self.whitened_keys:
                    ridge_delta = max(
                        1e-3, float(writer_cfg.key_ridge_init) - self.key_ridge_floor
                    )
                    self.key_ridge_logits[head_key] = nn.Parameter(
                        torch.full((1,), math.log(math.expm1(ridge_delta)))
                    )

                a_gate = nn.Linear(hidden_size, 1)
                nn.init.zeros_(a_gate.weight)
                nn.init.constant_(a_gate.bias, writer_cfg.gate_init_bias)
                self.a_gates[head_key] = a_gate

                if self.recurrence_mode == "slot_bank":
                    if self.folded_key_metric_rank > 0:
                        u_param = nn.Parameter(
                            torch.empty(in_feat, self.folded_key_metric_rank)
                        )
                        v_param = nn.Parameter(
                            torch.empty(in_feat, self.folded_key_metric_rank)
                        )
                        nn.init.orthogonal_(u_param)
                        nn.init.orthogonal_(v_param)
                        self.key_metric_u[head_key] = u_param
                        self.key_metric_v[head_key] = v_param
                        gains_param = nn.Parameter(
                            torch.zeros(num_group_layers, self.folded_key_metric_rank)
                        )
                        if self.key_metric_gain_init_std > 0.0:
                            nn.init.normal_(
                                gains_param, mean=0.0, std=self.key_metric_gain_init_std
                            )
                        self.key_metric_gains[head_key] = gains_param
                    self.erase_theta_logits[head_key] = nn.Parameter(
                        torch.full(
                            (1, num_group_layers, 1, 1),
                            math.log(theta_clamped / (1.0 - theta_clamped)),
                        )
                    )
                    self.erase_tau_logits[head_key] = nn.Parameter(
                        torch.full(
                            (1, num_group_layers, 1, 1),
                            math.log(math.expm1(tau_clamped - 1.0)),
                        )
                    )
                    if self.erase_key_dim > 0:
                        e_in_dim = hidden_size if self.erase_key_value_free else hidden_size * 2
                        if self.erase_key_value_free:
                            self.erase_key_in_norms[head_key] = nn.LayerNorm(hidden_size)
                        e_hidden = min(self.writer_dim, 256)
                        e_skip = nn.Linear(e_in_dim, self.erase_key_dim, bias=False)
                        nn.init.orthogonal_(e_skip.weight)
                        self.erase_key_skips[head_key] = e_skip
                        e_in = nn.Linear(e_in_dim, e_hidden, bias=False)
                        e_out = nn.Linear(e_hidden, self.erase_key_dim, bias=False)
                        nn.init.normal_(e_out.weight, std=0.02)
                        self.erase_key_projs[head_key] = nn.Sequential(e_in, nn.Tanh(), e_out)

                if self.recurrence_mode == "kv_bank":
                    imp_dim = self.importance_hidden_dim
                    self.importance_k_projs[head_key] = nn.Linear(in_feat, imp_dim)
                    self.importance_v_norms[head_key] = nn.LayerNorm(out_feat)
                    self.importance_v_projs[head_key] = nn.Linear(out_feat, imp_dim)
                    self.importance_norm_proj[head_key] = nn.Linear(1, imp_dim)
                    imp_out = nn.Linear(imp_dim, 1)
                    nn.init.normal_(imp_out.weight, std=0.02)
                    nn.init.zeros_(imp_out.bias)
                    self.importance_out[head_key] = imp_out

                    e_dim = max(16, self.erase_key_dim)
                    self.conflict_k_norm[head_key] = nn.LayerNorm(in_feat)
                    c_skip = nn.Linear(in_feat, e_dim, bias=False)
                    nn.init.orthogonal_(c_skip.weight)
                    self.conflict_k_skip[head_key] = c_skip
                    c_hidden = min(self.writer_dim, 256)
                    c_in = nn.Linear(in_feat, c_hidden, bias=False)
                    c_out = nn.Linear(c_hidden, e_dim, bias=False)
                    nn.init.normal_(c_out.weight, std=0.02)
                    self.conflict_k_mlp[head_key] = nn.Sequential(c_in, nn.GELU(), c_out)

                    self.erase_theta_logits[head_key] = nn.Parameter(
                        torch.full(
                            (1, num_group_layers, 1, 1),
                            math.log(theta_clamped / (1.0 - theta_clamped)),
                        )
                    )
                    self.erase_tau_logits[head_key] = nn.Parameter(
                        torch.full(
                            (1, num_group_layers, 1, 1),
                            math.log(math.expm1(tau_clamped - 1.0)),
                        )
                    )
                    self.update_v_theta_logits[head_key] = nn.Parameter(
                        torch.full(
                            (1, num_group_layers, 1, 1),
                            math.log(u_theta_clamped / (1.0 - u_theta_clamped)),
                        )
                    )
                    self.update_v_tau_logits[head_key] = nn.Parameter(
                        torch.full(
                            (1, num_group_layers, 1, 1),
                            math.log(math.expm1(u_tau_clamped - 1.0)),
                        )
                    )
                    if self.kv_use_ema_centering or self.kv_conflict_ema_centering:
                        self.register_buffer(
                            f"key_ema_mean_{head_key}",
                            torch.zeros(1, num_group_layers, 1, in_feat, dtype=torch.float32),
                            persistent=True,
                        )
                        self.register_buffer(
                            f"key_ema_ready_{head_key}",
                            torch.tensor(False, dtype=torch.bool),
                            persistent=True,
                        )
                    if self.kv_use_ema_centering:
                        g_init = min(max(self.kv_center_gamma_max, 0.05), 0.95)
                        self.kv_center_gamma_logits[head_key] = nn.Parameter(
                            torch.full(
                                (1, num_group_layers, 1, 1),
                                math.log(g_init / (1.0 - g_init)),
                            )
                        )
                    if self.kv_metric_rank > 0:
                        u_kv = nn.Parameter(torch.empty(in_feat, self.kv_metric_rank))
                        nn.init.orthogonal_(u_kv)
                        self.kv_metric_u[head_key] = u_kv
                        self.kv_metric_gains[head_key] = nn.Parameter(
                            torch.zeros(num_group_layers, self.kv_metric_rank)
                        )
                    if self.kv_conflict_ema_centering:
                        self.register_buffer(
                            f"conflict_ema_mean_{head_key}",
                            torch.zeros(1, num_group_layers, 1, e_dim, dtype=torch.float32),
                            persistent=True,
                        )
                        self.register_buffer(
                            f"conflict_ema_ready_{head_key}",
                            torch.tensor(False, dtype=torch.bool),
                            persistent=True,
                        )

        if self.stage3a_write_gate:
            self.write_gate_step_norm = nn.LayerNorm(hidden_size)
            self.write_gate_goal_norm = nn.LayerNorm(hidden_size)
            self.write_gate_step_proj = nn.Linear(hidden_size, 128)
            self.write_gate_goal_proj = nn.Linear(hidden_size, 128)
            wg_out = nn.Linear(128, 3)
            nn.init.normal_(wg_out.weight, std=0.01)
            # Bias gently toward FREE (index 1) at warm-start so behavior matches B5 before gate supervision
            wg_out.bias.data.copy_(torch.tensor([0.0, 1.5, 0.0], dtype=torch.float32))
            self.write_gate_mlp = nn.Sequential(
                nn.Linear(128 * 3, 128),
                nn.GELU(),
                wg_out,
            )
        else:
            self.write_gate_step_norm = None
            self.write_gate_goal_norm = None
            self.write_gate_step_proj = None
            self.write_gate_goal_proj = None
            self.write_gate_mlp = None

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
        self,
        hidden_states_by_layer: Sequence[torch.Tensor],
        target_inputs: Optional[dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Stack input hidden states entering each target decoder layer: (B, N_targets, T_c, D)."""
        num_hs = len(hidden_states_by_layer)
        per_target: list[torch.Tensor] = []
        for spec in self.target_specs:
            if target_inputs is not None and spec.name in target_inputs:
                per_target.append(target_inputs[spec.name])
            elif 0 <= spec.layer_idx < num_hs:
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

    @staticmethod
    def _apply_seq_with_optional_film(
        seq: nn.Module,
        inp: torch.Tensor,
        film_proj: Optional[nn.Module],
        grp_cond: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if film_proj is None or grp_cond is None or not isinstance(seq, nn.Sequential):
            return seq(inp)
        h = F.gelu(seq[0](inp))
        gamma, beta = film_proj(grp_cond).chunk(2, dim=-1)
        h = (1.0 + gamma) * h + beta
        return seq[2](h)

    @staticmethod
    def _split_router_key_proj(
        proj: nn.Linear,
        h_in_router: torch.Tensor,
        h_last_ctx: torch.Tensor,
        hidden_size: int,
    ) -> torch.Tensor:
        """Memory-efficient split projection equivalent to linear(cat([h_in_router, h_last_ctx], -1))."""
        proj_in = F.linear(
            h_in_router,
            proj.weight[:, :hidden_size],
            proj.bias,
        )
        proj_last = F.linear(
            h_last_ctx,
            proj.weight[:, hidden_size:],
            None,
        ).unsqueeze(1)
        return proj_in + proj_last

    def new_stage2_parameter_names(self) -> set[str]:
        """Return parameter names belonging to Stage 2/3A selection, gate & conflict/erase heads."""
        prefixes = ("importance_", "write_gate_", "conflict_", "erase_", "update_v_", "kv_metric_", "kv_center_")
        return {n for n, _ in self.named_parameters() if n.startswith(prefixes)}

    def stage2b_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Partition writer parameters into LR / clipping groups."""
        groups: dict[str, list[nn.Parameter]] = {
            "new_s2b": [],
            "conflict": [],
            "importance": [],
            "write_gate": [],
            "pretrained": [],
        }
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith(("kv_metric_", "kv_center_")):
                groups["new_s2b"].append(param)
            elif name.startswith(("conflict_", "erase_", "update_v_")):
                groups["conflict"].append(param)
            elif name.startswith("write_gate_"):
                groups["write_gate"].append(param)
            elif name.startswith("importance_"):
                groups["importance"].append(param)
            else:
                groups["pretrained"].append(param)
        return groups

    def set_center_ramp_factor(self, factor: float) -> None:
        self.kv_center_ramp_factor.fill_(float(min(max(factor, 0.0), 1.0)))

    def _transform_kv_keys(
        self,
        head_key: str,
        K_raw: torch.Tensor,
        update_ema: bool = False,
        ema_active_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Apply optional training-EMA centering + low-rank SPD folded metric P = I + Q diag(g) Q^T."""
        z = K_raw
        if self.kv_use_ema_centering or self.kv_conflict_ema_centering:
            mu = getattr(self, f"key_ema_mean_{head_key}")
            ready = getattr(self, f"key_ema_ready_{head_key}")
            if update_ema and self.training:
                if ema_active_mask is None:
                    batch_mean: Optional[torch.Tensor] = K_raw.detach().mean(dim=(0, 2), keepdim=True)
                elif bool(ema_active_mask.any().item()):
                    batch_mean = K_raw.detach()[ema_active_mask].mean(dim=(0, 2), keepdim=True)
                else:
                    batch_mean = None
                if batch_mean is not None:
                    if not bool(ready.item()):
                        mu.copy_(batch_mean)
                        ready.fill_(True)
                    else:
                        mu.mul_(self.kv_ema_decay).add_(batch_mean, alpha=1.0 - self.kv_ema_decay)
            if self.kv_use_ema_centering:
                gamma_eff = torch.sigmoid(self.kv_center_gamma_logits[head_key]) * self.kv_center_ramp_factor.detach()
                mu_snap = mu.detach().clone()
                z = K_raw - gamma_eff * mu_snap

        if self.kv_metric_rank > 0 and head_key in self.kv_metric_u:
            Q, _ = torch.linalg.qr(self.kv_metric_u[head_key].float(), mode="reduced")  # (D, r_m)
            raw_g = self.kv_metric_gains[head_key].float()  # (G, r_m)
            # Smoothly bounded in (-0.95, 1.0), exact 0 at raw_g == 0 -> exact identity warm-start
            g = torch.where(raw_g >= 0.0, torch.tanh(raw_g), 0.95 * torch.tanh(raw_g))
            zQ = torch.einsum("bgrd,dm->bgrm", z, Q)
            Pz = z + torch.einsum("bgrm,gm,dm->bgrd", zQ, g, Q)
            K_tilde = F.normalize(Pz, p=2, dim=-1, eps=1e-6)
            return K_tilde, Q, g

        if self.kv_use_ema_centering:
            return F.normalize(z, p=2, dim=-1, eps=1e-6), None, None
        return K_raw, None, None

    def derive_read_ab(
        self, head_key: str, K_next: torch.Tensor, V_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Derive whitened read-time A (with optional folded metric P) and capped B from (K_bank, V_raw)."""
        r_cur = K_next.shape[2]
        device = K_next.device
        K_tilde, Q, g = self._transform_kv_keys(head_key, K_next, update_ema=False)
        gram = torch.matmul(K_tilde, K_tilde.transpose(-1, -2))
        eye = torch.eye(r_cur, device=device, dtype=torch.float32).view(
            1, 1, r_cur, r_cur
        )
        ridge_logit = self.key_ridge_logits[head_key].view(1, 1, 1, 1)
        if head_key in self.layer_ridge_deltas:
            ridge_logit = ridge_logit + self.layer_ridge_deltas[head_key]
        ridge = F.softplus(ridge_logit) + self.key_ridge_floor
        scale = self.key_log_scales[head_key].view(1, 1, 1, 1)
        if head_key in self.layer_key_scale_deltas:
            scale = scale + self.layer_key_scale_deltas[head_key]
        A_tilde = _safe_linalg_solve(gram + ridge * eye, K_tilde)
        if Q is not None and g is not None:
            # Fold P = I + Q diag(g) Q^T on the right so query path stays pure linear Delta W = B A
            AQ = torch.einsum("bgrd,dm->bgrm", A_tilde, Q)
            A_folded = A_tilde + torch.einsum("bgrm,gm,dm->bgrd", AQ, g, Q)
        else:
            A_folded = A_tilde
        A_next = self._apply_norm_cap(A_folded * torch.exp(scale))
        B_next = self._apply_norm_cap(V_raw)
        return A_next, B_next

    def select_thin_memory(
        self,
        single_chunk_mem: DynamicMemoryState,
        r_v: int,
        r_up: int,
    ) -> DynamicMemoryState:
        """Question-agnostic thin-memory selection from a single chunk's candidates (for L_thin)."""
        device = self.base_queries.device
        out_layers: dict[str, DynamicLayerState] = {}
        for head_key, _in_feat, _out_feat, indices in self._group_specs:
            r_keep = r_v if "v_proj" in head_key else r_up
            beta = self.diversity_beta_v if "v_proj" in head_key else self.diversity_beta_up
            K_grp = torch.stack(
                [single_chunk_mem.layers[self.target_specs[i].name].K_bank.to(device=device, dtype=torch.float32) for i in indices],
                dim=1,
            )
            V_grp = torch.stack(
                [single_chunk_mem.layers[self.target_specs[i].name].V_raw.to(device=device, dtype=torch.float32) for i in indices],
                dim=1,
            )
            if r_keep < K_grp.shape[2]:
                p_grp = self._score_importance(head_key, K_grp, V_grp)
                K_div, _, _ = self._transform_kv_keys(head_key, K_grp, update_ema=False)
                K_thin, V_thin = self._greedy_st_select(
                    K_grp, V_grp, p_grp, r_keep=r_keep, beta=beta, K_div=K_div
                )
            else:
                K_thin, V_thin = K_grp, V_grp
            A_thin, B_thin = self.derive_read_ab(head_key, K_thin, V_thin)
            for local_i, spec_idx in enumerate(indices):
                spec = self.target_specs[spec_idx]
                out_layers[spec.name] = DynamicLayerState(
                    B=B_thin[:, local_i],
                    A=A_thin[:, local_i],
                    K_bank=K_thin[:, local_i],
                    V_raw=V_thin[:, local_i],
                )
        return DynamicMemoryState(layers=out_layers)

    @torch.no_grad()
    def calibrate_stage2b_buffers(
        self,
        k_samples_by_head: dict[str, list[torch.Tensor]],
        target_fp_quantile: float = 0.995,
    ) -> dict[str, dict[str, float]]:
        """Calibrate key EMA means, PCA metric basis U, conflict EMA means, and erase thresholds."""
        stats: dict[str, dict[str, float]] = {}
        for head_key, _in_feat, _out_feat, _indices in self._group_specs:
            samples = k_samples_by_head.get(head_key, [])
            if not samples:
                continue
            # Each sample: (B, G, R, D) -> cat along batch -> (N_chunks, G, R, D)
            K_all = torch.cat(samples, dim=0).float()
            n_chunks, n_grp, r_s, dim = K_all.shape
            mu_k = K_all.mean(dim=(0, 2), keepdim=True)  # (1, G, 1, D)
            if hasattr(self, f"key_ema_mean_{head_key}"):
                getattr(self, f"key_ema_mean_{head_key}").copy_(mu_k)
                getattr(self, f"key_ema_ready_{head_key}").fill_(True)

            # Initialize shared folded metric U from top-r PCA of centered keys (gains remain 0 -> exact identity)
            if self.kv_metric_rank > 0 and head_key in self.kv_metric_u:
                centered = (K_all - mu_k).reshape(-1, dim)
                if centered.shape[0] > 8192:
                    step = max(1, centered.shape[0] // 8192)
                    centered = centered[::step]
                _, _, vh = torch.linalg.svd(centered, full_matrices=False)
                u_pca = vh[: self.kv_metric_rank].T.contiguous()  # (D, r_m)
                self.kv_metric_u[head_key].copy_(u_pca)
                self.kv_metric_gains[head_key].zero_()

            # Calibrate conflict EMA mean & re-calibrate erase_theta from unrelated chunk pairs
            theta_mean = float(torch.sigmoid(self.erase_theta_logits[head_key]).mean().item())
            if self.kv_conflict_ema_centering and hasattr(self, f"conflict_ema_mean_{head_key}"):
                k_in_c = K_all - mu_k
                kn = self.conflict_k_norm[head_key](k_in_c)
                u_all = self.conflict_k_skip[head_key](kn) + self.conflict_k_mlp[head_key](kn)
                mu_e = u_all.mean(dim=(0, 2), keepdim=True)  # (1, G, 1, D_e)
                getattr(self, f"conflict_ema_mean_{head_key}").copy_(mu_e)
                getattr(self, f"conflict_ema_ready_{head_key}").fill_(True)

                e_all = F.normalize(u_all - mu_e, p=2, dim=-1, eps=1e-6)  # (N_chunks, G, R, D_e)
                # Compute unrelated pairwise max similarities across adjacent chunk pairs (2i vs 2i+1)
                n_pairs = min(n_chunks // 2, 128)
                if n_pairs >= 4:
                    e_a = e_all[: 2 * n_pairs : 2]  # (P, G, R, D_e)
                    e_b = e_all[1 : 2 * n_pairs : 2]
                    sim_unrel = torch.matmul(e_a, e_b.transpose(-1, -2))  # (P, G, R, R)
                    max_sim = sim_unrel.max(dim=-1).values  # (P, G, R)
                    # Per-layer high quantile so unrelated FP rate starts <= 0.5%
                    per_layer_q = torch.quantile(
                        max_sim.permute(1, 0, 2).reshape(n_grp, -1),
                        target_fp_quantile,
                        dim=-1,
                    )
                    new_theta = (per_layer_q + 0.03).clamp(0.55, 0.94).view(1, n_grp, 1, 1)
                    self.erase_theta_logits[head_key].copy_(
                        torch.log(new_theta / (1.0 - new_theta))
                    )
                    theta_mean = float(new_theta.mean().item())

            stats[head_key] = {
                "mu_k_norm": float(mu_k.norm(dim=-1).mean().item()),
                "calibrated_theta": theta_mean,
            }
        return stats

    def derive_memory_read_views(self, mem: DynamicMemoryState) -> DynamicMemoryState:
        """Re-derive read-time (A, B) from stripped persistent (K_bank, V_raw) state."""
        device = self.base_queries.device
        out_layers: dict[str, DynamicLayerState] = {}
        for head_key, _in_feat, _out_feat, indices in self._group_specs:
            K_grp = torch.stack(
                [
                    mem.layers[self.target_specs[i].name].K_bank.to(
                        device=device, dtype=torch.float32
                    )
                    for i in indices
                ],
                dim=1,
            )
            V_grp = torch.stack(
                [
                    mem.layers[self.target_specs[i].name].V_raw.to(
                        device=device, dtype=torch.float32
                    )
                    for i in indices
                ],
                dim=1,
            )
            A_grp, B_grp = self.derive_read_ab(head_key, K_grp, V_grp)
            for local_i, spec_idx in enumerate(indices):
                spec = self.target_specs[spec_idx]
                out_layers[spec.name] = DynamicLayerState(
                    B=B_grp[:, local_i],
                    A=A_grp[:, local_i],
                    K_bank=K_grp[:, local_i],
                    V_raw=V_grp[:, local_i],
                )
        return DynamicMemoryState(layers=out_layers)

    def _score_importance(
        self, head_key: str, K_in: torch.Tensor, V_in: torch.Tensor
    ) -> torch.Tensor:
        V_t = V_in.transpose(-1, -2)  # (B, G, M, out_feat)
        # Smooth norm sqrt(||v||^2 + eps) avoids d||v||/dv = 0/0 singularity at v == 0
        v_norm_smooth = torch.sqrt(V_t.square().sum(dim=-1, keepdim=True) + 1e-6)
        v_lognorm = torch.log1p(v_norm_smooth)
        h = F.gelu(
            self.importance_k_projs[head_key](K_in)
            + self.importance_v_projs[head_key](
                self.importance_v_norms[head_key](V_t)
            )
            + self.importance_norm_proj[head_key](v_lognorm)
        )
        return torch.sigmoid(self.importance_out[head_key](h)).squeeze(-1)

    def _project_conflict_keys(
        self,
        head_key: str,
        K_in: torch.Tensor,
        update_ema: bool = False,
        ema_active_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.kv_conflict_ema_centering and hasattr(self, f"key_ema_mean_{head_key}"):
            mu_k = getattr(self, f"key_ema_mean_{head_key}").detach().clone()
            k_in_c = K_in - mu_k
        else:
            k_in_c = K_in
        kn = self.conflict_k_norm[head_key](k_in_c)
        u = self.conflict_k_skip[head_key](kn) + self.conflict_k_mlp[head_key](kn)
        if self.kv_conflict_ema_centering and hasattr(self, f"conflict_ema_mean_{head_key}"):
            mu_e = getattr(self, f"conflict_ema_mean_{head_key}")
            ready_e = getattr(self, f"conflict_ema_ready_{head_key}")
            if update_ema and self.training:
                if ema_active_mask is None:
                    batch_mean_e: Optional[torch.Tensor] = u.detach().mean(dim=(0, 2), keepdim=True)
                elif bool(ema_active_mask.any().item()):
                    batch_mean_e = u.detach()[ema_active_mask].mean(dim=(0, 2), keepdim=True)
                else:
                    batch_mean_e = None
                if batch_mean_e is not None:
                    if not bool(ready_e.item()):
                        mu_e.copy_(batch_mean_e)
                        ready_e.fill_(True)
                    else:
                        mu_e.mul_(self.kv_ema_decay).add_(batch_mean_e, alpha=1.0 - self.kv_ema_decay)
            u = u - mu_e.detach().clone()
        return F.normalize(u, p=2, dim=-1, eps=1e-6)

    def _greedy_st_select_with_idx(
        self,
        K_pool: torch.Tensor,
        V_pool: torch.Tensor,
        p_pool: torch.Tensor,
        r_keep: int,
        beta: float,
        K_div: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_grp, m_tot, _ = K_pool.shape
        device = K_pool.device
        T = max(0.02, float(self.selection_temp))
        if self.training and self.selection_noise_active and self.selection_noise_std > 0.0:
            scores_base = p_pool + torch.empty_like(p_pool).uniform_(
                -self.selection_noise_std, self.selection_noise_std
            )
        else:
            scores_base = p_pool
        K_sim = K_div if K_div is not None else K_pool
        C2 = torch.matmul(K_sim, K_sim.transpose(-1, -2)).square()
        avail = torch.ones((bsz, n_grp, m_tot), device=device, dtype=torch.bool)
        max_sim2 = torch.zeros((bsz, n_grp, m_tot), device=device, dtype=torch.float32)
        z_rows: list[torch.Tensor] = []
        idx_rows: list[torch.Tensor] = []
        for step_idx in range(r_keep):
            cur_scores = scores_base if (step_idx == 0 or beta <= 0.0) else scores_base - beta * max_sim2
            masked_scores = cur_scores.masked_fill(~avail, -1e4)
            z_soft = torch.softmax(masked_scores / T, dim=-1)
            idx = cur_scores.masked_fill(~avail, -1e9).argmax(dim=-1)
            z_hard = F.one_hot(idx, num_classes=m_tot).to(dtype=z_soft.dtype)
            z_st = z_hard + (z_soft - z_soft.detach())
            z_rows.append(z_st)
            idx_rows.append(idx)
            if step_idx + 1 < r_keep:
                avail = avail & (z_hard < 0.5)
                sel_sim2 = torch.gather(
                    C2, 2, idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, m_tot)
                ).squeeze(2)
                max_sim2 = torch.maximum(max_sim2, sel_sim2)
        Z = torch.stack(z_rows, dim=2)
        sel_idx = torch.stack(idx_rows, dim=2)  # (B, G, r_keep)
        K_next = torch.matmul(Z, K_pool)
        V_next = torch.matmul(V_pool, Z.transpose(-1, -2))
        return K_next, V_next, sel_idx

    def _greedy_st_select(
        self,
        K_pool: torch.Tensor,
        V_pool: torch.Tensor,
        p_pool: torch.Tensor,
        r_keep: int,
        beta: float,
        K_div: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        K_next, V_next, _ = self._greedy_st_select_with_idx(
            K_pool, V_pool, p_pool, r_keep=r_keep, beta=beta, K_div=K_div
        )
        return K_next, V_next

    def _atomic_replace_kv_full(
        self,
        head_key: str,
        K_old: torch.Tensor,
        V_old: torch.Tensor,
        p_old: torch.Tensor,
        k_cand: torch.Tensor,
        v_cand: torch.Tensor,
        p_new: torch.Tensor,
        e_cand: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """1-to-1 differentiable atomic in-place replacement with unmatched dummy & 1-step protection."""
        bsz, n_grp, r_old, _ = K_old.shape
        q_new = k_cand.shape[2]
        device = K_old.device

        e_old = self._project_conflict_keys(head_key, K_old, update_ema=False)
        sim_e = torch.matmul(e_old, e_cand.transpose(-1, -2))  # (B, G, R_old, Q_new)
        theta = torch.sigmoid(self.erase_theta_logits[head_key])
        tau = F.softplus(self.erase_tau_logits[head_key]) + 1.0
        if self.kv_tau_max > 0.0:
            tau = tau.clamp(max=self.kv_tau_max)
        M_ij = self._deadzone_erase_gate(sim_e, theta, tau)

        v_old_t = V_old.transpose(-1, -2)
        v_new_t = v_cand.transpose(-1, -2)
        v_old_u = v_old_t / torch.sqrt(v_old_t.square().sum(dim=-1, keepdim=True) + 1e-6)
        v_new_u = v_new_t / torch.sqrt(v_new_t.square().sum(dim=-1, keepdim=True) + 1e-6)
        sim_v = torch.matmul(v_old_u, v_new_u.transpose(-1, -2))
        u_theta = torch.sigmoid(self.update_v_theta_logits[head_key])
        u_tau = F.softplus(self.update_v_tau_logits[head_key]) + 1.0
        if self.kv_tau_max > 0.0:
            u_tau = u_tau.clamp(max=self.kv_tau_max)
        logit_m = tau * (sim_e - theta)
        logit_u = u_tau * (u_theta - sim_v)
        replace_logit_mat = torch.minimum(logit_m, logit_u)
        D_ij = torch.sigmoid(logit_u)

        C_ij = torch.sigmoid(8.0 * (p_new.unsqueeze(-2) - p_old.unsqueeze(-1) + 0.15))
        R_ij = M_ij * D_ij * C_ij  # (B, G, R_old, Q_new)

        k_rep = self.kv_atomic_k_rep_v if "v_proj" in head_key else self.kv_atomic_k_rep_up
        k_rep = min(k_rep, r_old, q_new)
        thresh = float(self.kv_atomic_match_threshold)

        # Forward: hard greedy 1-to-1 matching above threshold, at most k_rep pairs
        Z_hard = torch.zeros_like(R_ij)
        row_avail = torch.ones((bsz, n_grp, r_old), device=device, dtype=torch.bool)
        col_avail = torch.ones((bsz, n_grp, q_new), device=device, dtype=torch.bool)
        b_idx = torch.arange(bsz, device=device).view(bsz, 1)
        g_idx = torch.arange(n_grp, device=device).view(1, n_grp)

        with torch.no_grad():
            for _ in range(k_rep):
                pair_avail = row_avail.unsqueeze(-1) & col_avail.unsqueeze(-2)
                masked = R_ij.masked_fill(~pair_avail, -1.0)
                flat_max, flat_idx = masked.view(bsz, n_grp, -1).max(dim=-1)
                valid = flat_max >= thresh
                if not bool(valid.any().item()):
                    break
                ri = flat_idx // q_new
                cj = flat_idx % q_new
                Z_hard[b_idx, g_idx, ri, cj] = torch.where(
                    valid, torch.ones_like(flat_max), Z_hard[b_idx, g_idx, ri, cj]
                )
                row_avail[b_idx, g_idx, ri] = row_avail[b_idx, g_idx, ri] & (~valid)
                col_avail[b_idx, g_idx, cj] = col_avail[b_idx, g_idx, cj] & (~valid)

        # Backward: smooth 1-to-1 soft matching with zero-logit unmatched slack option
        T_a = max(0.02, float(self.kv_atomic_temp))
        logits = (R_ij - thresh) / T_a
        zero_col = torch.zeros((bsz, n_grp, r_old, 1), device=device, dtype=logits.dtype)
        zero_row = torch.zeros((bsz, n_grp, 1, q_new), device=device, dtype=logits.dtype)
        p_row = torch.softmax(torch.cat([logits, zero_col], dim=-1), dim=-1)[..., :-1]
        p_col = torch.softmax(torch.cat([logits, zero_row], dim=-2), dim=-2)[..., :-1, :]
        Z_soft = p_row * p_col

        Z_st = Z_hard + (Z_soft - Z_soft.detach())
        d_i = Z_st.sum(dim=-1)  # forward: exact {0, 1}
        K_old_star = (1.0 - d_i.unsqueeze(-1)) * K_old + torch.einsum("bgij,bgjd->bgid", Z_st, k_cand)
        V_old_star = (1.0 - d_i.unsqueeze(-2)) * V_old + torch.einsum("bgij,bgdj->bgdi", Z_st, v_cand)

        d_hard = Z_hard.sum(dim=-1) > 0.5
        u_hard = Z_hard.sum(dim=-2) > 0.5
        # Protect replaced slots for this step; NO blanket erase on unmatched old slots; mask consumed new candidates
        p_old_adj = torch.where(d_hard, torch.full_like(p_old, 2.0), p_old)
        p_new_adj = torch.where(u_hard, torch.full_like(p_new, -1.0), p_new)
        replace_rate = float(d_hard.float().mean().item())
        return K_old_star, V_old_star, p_old_adj, p_new_adj, R_ij, replace_logit_mat, sim_e, Z_hard, replace_rate

    def _atomic_replace_kv(
        self,
        head_key: str,
        K_old: torch.Tensor,
        V_old: torch.Tensor,
        p_old: torch.Tensor,
        k_cand: torch.Tensor,
        v_cand: torch.Tensor,
        p_new: torch.Tensor,
        e_cand: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        K_old_star, V_old_star, p_old_adj, p_new_adj, R_ij, _rl, sim_e, _zh, replace_rate = (
            self._atomic_replace_kv_full(
                head_key, K_old, V_old, p_old, k_cand, v_cand, p_new, e_cand
            )
        )
        return K_old_star, V_old_star, p_old_adj, p_new_adj, R_ij, sim_e, replace_rate

    def _deadzone_erase_gate(
        self, sim: torch.Tensor, theta: torch.Tensor, tau: torch.Tensor
    ) -> torch.Tensor:
        raw_m = torch.sigmoid(tau * (sim - theta))
        if self.erase_deadzone_margin > 0.0:
            m_floor = torch.sigmoid(-tau * self.erase_deadzone_margin)
            return F.relu(raw_m - m_floor) / (1.0 - m_floor).clamp_min(1e-4)
        return raw_m

    def _update_kv_partition(
        self,
        head_key: str,
        K_old: torch.Tensor,
        V_old: torch.Tensor,
        cid_old: torch.Tensor,
        oid_old: torch.Tensor,
        k_cand: torch.Tensor,
        v_cand: torch.Tensor,
        e_cand: torch.Tensor,
        cid_cand: torch.Tensor,
        oid_cand: torch.Tensor,
        r_keep: int,
        beta: float,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        float,
    ]:
        """Run atomic/legacy conflict-replace + greedy ST selection on a bank partition."""
        p_old = self._score_importance(head_key, K_old, V_old)
        p_new = self._score_importance(head_key, k_cand, v_cand)

        if self.kv_atomic_replace:
            (
                K_old_eff,
                V_old_eff,
                p_old_adj,
                p_new_adj,
                replace_r_mat,
                replace_logit_mat,
                replace_sim_e,
                Z_hard,
                replace_rate_val,
            ) = self._atomic_replace_kv_full(
                head_key, K_old, V_old, p_old, k_cand, v_cand, p_new, e_cand
            )
            d_hard = Z_hard.sum(dim=-1) > 0.5
            cj = Z_hard.argmax(dim=-1)
            cid_old_eff = torch.where(d_hard, torch.gather(cid_cand, 2, cj), cid_old)
            oid_old_eff = torch.where(d_hard, torch.gather(oid_cand, 2, cj), oid_old)
            K_pool = torch.cat([K_old_eff, k_cand], dim=2)
            V_pool = torch.cat([V_old_eff, v_cand], dim=3)
            p_pool = torch.cat([p_old_adj, p_new_adj], dim=2)
            cid_pool = torch.cat([cid_old_eff, cid_cand], dim=2)
            oid_pool = torch.cat([oid_old_eff, oid_cand], dim=2)
        else:
            e_old = self._project_conflict_keys(head_key, K_old, update_ema=False)
            sim_e = torch.matmul(e_old, e_cand.transpose(-1, -2))
            theta = torch.sigmoid(self.erase_theta_logits[head_key])
            tau = F.softplus(self.erase_tau_logits[head_key]) + 1.0
            if self.kv_tau_max > 0.0:
                tau = tau.clamp(max=self.kv_tau_max)
            g_match = self._deadzone_erase_gate(sim_e, theta, tau)

            v_old_u = F.normalize(V_old.transpose(-1, -2), p=2, dim=-1, eps=1e-6)
            v_new_u = F.normalize(v_cand.transpose(-1, -2), p=2, dim=-1, eps=1e-6)
            sim_v = torch.matmul(v_old_u, v_new_u.transpose(-1, -2))
            u_theta = torch.sigmoid(self.update_v_theta_logits[head_key])
            u_tau = F.softplus(self.update_v_tau_logits[head_key]) + 1.0
            if self.kv_tau_max > 0.0:
                u_tau = u_tau.clamp(max=self.kv_tau_max)
            logit_m = tau * (sim_e - theta)
            logit_u = u_tau * (u_theta - sim_v)
            replace_logit_mat = torch.minimum(logit_m, logit_u)
            g_update = torch.sigmoid(logit_u)

            e_mat = g_match * g_update
            c_old_max, best_j = e_mat.max(dim=-1)
            p_match_new = torch.gather(p_new, -1, best_j)
            accept_gate = torch.sigmoid(8.0 * (p_match_new - p_old + 0.15))
            eff_erase = c_old_max * accept_gate
            p_old_adj = p_old * (1.0 - eff_erase)

            c_new_max, best_i = e_mat.max(dim=-2)
            p_old_matched = torch.gather(p_old, -1, best_i)
            replace_boost = torch.sigmoid(12.0 * (c_new_max - 0.5)) * F.relu(
                p_old_matched + 0.05 - p_new
            )
            p_new_adj = (p_new + replace_boost).clamp(max=1.0)
            replace_r_mat = e_mat * torch.sigmoid(
                8.0 * (p_new.unsqueeze(-2) - p_old.unsqueeze(-1) + 0.15)
            )
            replace_sim_e = sim_e
            replace_rate_val = float(eff_erase.detach().mean().item())

            K_pool = torch.cat([K_old, k_cand], dim=2)
            V_pool = torch.cat([V_old, v_cand], dim=3)
            p_pool = torch.cat([p_old_adj, p_new_adj], dim=2)
            cid_pool = torch.cat([cid_old, cid_cand], dim=2)
            oid_pool = torch.cat([oid_old, oid_cand], dim=2)

        K_pool_div = (
            self._transform_kv_keys(head_key, K_pool, update_ema=False)[0]
            if (self.kv_use_ema_centering or self.kv_metric_rank > 0)
            else None
        )
        K_next, V_next, sel_idx = self._greedy_st_select_with_idx(
            K_pool, V_pool, p_pool, r_keep=r_keep, beta=beta, K_div=K_pool_div
        )
        cid_next = torch.gather(cid_pool, 2, sel_idx)
        oid_next = torch.gather(oid_pool, 2, sel_idx)
        return (
            K_next,
            V_next,
            cid_next,
            oid_next,
            replace_r_mat,
            replace_logit_mat,
            replace_sim_e,
            replace_rate_val,
        )

    def forward(
        self,
        hidden_states_by_layer: Sequence[torch.Tensor],
        chunk_attention_mask: torch.Tensor,
        prev_memory: Optional[DynamicMemoryState] = None,
        capacity_limit: Optional[int] = None,
        target_inputs: Optional[dict[str, torch.Tensor]] = None,
        is_pure_distractor: Optional[torch.Tensor] = None,
        target_outputs: Optional[dict[str, torch.Tensor]] = None,
        goal_hidden: Optional[torch.Tensor] = None,
        chunk_idx: int = 0,
        write_mode_override: Optional[torch.Tensor] = None,
    ) -> DynamicMemoryState:
        device = self.base_queries.device
        h_in = self._gather_layer_inputs(
            hidden_states_by_layer, target_inputs=target_inputs
        ).to(device=device, dtype=torch.float32)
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

        valid_f = valid_mask.float()
        valid_denom = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_in_mean = (
            (h_in_key * valid_f.view(batch_size, 1, seq_len, 1)).sum(dim=2, keepdim=True)
            / valid_denom.view(batch_size, 1, 1, 1)
        )
        h_last_mean = (
            (h_last_ctx * valid_f.unsqueeze(-1)).sum(dim=1, keepdim=True)
            / valid_denom.unsqueeze(-1)
        )

        # Stage 3A: goal-conditioned SKIP (0) / FREE (1) / PIN (2) write gate
        write_gate_logits: Optional[torch.Tensor] = None
        write_mode: Optional[torch.Tensor] = None
        ema_active_mask: Optional[torch.Tensor] = None
        if self.stage3a_write_gate:
            assert (
                self.write_gate_step_norm is not None
                and self.write_gate_goal_norm is not None
                and self.write_gate_step_proj is not None
                and self.write_gate_goal_proj is not None
                and self.write_gate_mlp is not None
            )
            h_step_g = self.write_gate_step_proj(self.write_gate_step_norm(h_last_mean.squeeze(1)))
            if goal_hidden is not None:
                h_goal_g = self.write_gate_goal_proj(
                    self.write_gate_goal_norm(goal_hidden.to(device=device, dtype=torch.float32))
                )
            else:
                h_goal_g = torch.zeros_like(h_step_g)
            gate_feat = torch.cat([h_step_g, h_goal_g, h_step_g * h_goal_g], dim=-1)
            write_gate_logits = self.write_gate_mlp(gate_feat)  # (B, 3): [SKIP, FREE, PIN]
            if write_mode_override is not None:
                write_mode = write_mode_override.to(device=device, dtype=torch.long)
            else:
                write_mode = write_gate_logits.argmax(dim=-1)
            ema_active_mask = write_mode != 0

        router_k = self.router_k_norm(
            self._split_router_key_proj(
                self.router_key_proj, h_in_router, h_last_ctx, self.hidden_size
            )
        )  # (B, N, T_c, D_w)

        cond_emb = self.layer_emb(self.target_layer_ids) + self.suffix_emb(
            self.target_suffix_ids
        )
        queries = self.base_queries.unsqueeze(1) + cond_emb.unsqueeze(0).unsqueeze(2)
        queries = queries.expand(batch_size, -1, -1, -1)
        router_q = self.router_q_norm(queries)  # (B, N, Q, D_w)

        logits = torch.matmul(router_q, router_k.transpose(-1, -2)) / math.sqrt(
            self.writer_dim
        )
        if self.router_log_temp is not None:
            logits = logits * torch.exp(self.router_log_temp.clamp(-1.0, 2.5))

        # Normalized token positions [0, 1] for valid tokens + Gaussian anchor bias.
        valid_counts = valid_mask.sum(dim=1, keepdim=True).float()
        rel_pos = (
            (valid_mask.cumsum(dim=1).float() - 1.0)
            / (valid_counts - 1.0).clamp_min(1.0)
        ).clamp(0.0, 1.0)
        mu = torch.sigmoid(self.pos_logit_mu).view(1, 1, self.num_write_queries, 1)
        sigma = torch.exp(self.pos_log_sigma).view(1, 1, self.num_write_queries, 1)
        pos_bias = -sigma * (rel_pos.view(batch_size, 1, 1, seq_len) - mu).square()
        logits = logits + pos_bias

        logits_masked = logits.masked_fill(~valid_mask.view(batch_size, 1, 1, seq_len), -1e9)
        alpha = torch.softmax(logits_masked, dim=-1)  # (B, N, Q, T_c)

        if self.val_span_conv is not None:
            mask_f = valid_f.unsqueeze(-1)
            h_masked = h_last_ctx * mask_f
            h_conv = self.val_span_conv(h_masked.transpose(1, 2)).transpose(1, 2)
            h_last_val = h_last_ctx + h_conv * mask_f
        else:
            h_last_val = h_last_ctx

        v_pool_last = torch.einsum("bnrt,btd->bnrd", alpha, h_last_val)
        if self.decoupled_key_router:
            assert (
                self.key_router_v_norm is not None
                and self.key_router_v_proj is not None
                and self.key_router_q_proj is not None
                and self.key_router_k_proj is not None
                and self.key_router_k_norm is not None
            )
            q_key_delta = self.key_router_v_proj(
                self.key_router_v_norm(v_pool_last)
            ) + self.key_router_q_proj(router_q)
            k_key = self.key_router_k_norm(
                self._split_router_key_proj(
                    self.key_router_k_proj, h_in_router, h_last_ctx, self.hidden_size
                )
            )
            k_dot = torch.matmul(q_key_delta, k_key.transpose(-1, -2)) / math.sqrt(
                self.writer_dim
            )
            if self.key_router_log_temp is not None:
                k_dot = k_dot * torch.exp(self.key_router_log_temp.clamp(-1.0, 2.5))
            logits_key = logits + k_dot
            logits_key = logits_key.masked_fill(
                ~valid_mask.view(batch_size, 1, 1, seq_len), -1e9
            )
            alpha_key = torch.softmax(logits_key, dim=-1)
            k_pool = torch.einsum("bnrt,bntd->bnrd", alpha_key, h_in_key)
        else:
            alpha_key = None
            k_pool = torch.einsum("bnrt,bntd->bnrd", alpha, h_in_key)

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
                batch_size * num_targets, self.num_write_queries, self.writer_dim
            )
            val_mixed = self.val_mixer_norm(self.val_mixer(val_flat)).reshape(
                batch_size, num_targets, self.num_write_queries, self.writer_dim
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
        sparsity_terms: list[torch.Tensor] = []
        budget_terms: list[torch.Tensor] = []
        repel_terms: list[torch.Tensor] = []
        orth_terms: list[torch.Tensor] = []
        entropy_terms: list[torch.Tensor] = []
        bimodal_terms: list[torch.Tensor] = []
        distractor_terms: list[torch.Tensor] = []
        collateral_terms: list[torch.Tensor] = []
        min_write_terms: list[torch.Tensor] = []

        for head_key, in_feat, out_feat, indices in self._group_specs:
            idx_tensor = torch.tensor(indices, device=device, dtype=torch.long)
            r_grp = self._group_ranks[head_key]
            slot_idx = getattr(self, f"_slot_idx_{head_key}", None)
            grp_k = k_pool.index_select(1, idx_tensor)  # (B, G, Q, D)
            grp_v_last = v_pool_last.index_select(1, idx_tensor)  # (B, G, Q, D)
            if slot_idx is not None:
                grp_k = grp_k.index_select(2, slot_idx)
                grp_v_last = grp_v_last.index_select(2, slot_idx)
            grp_cat = torch.cat([grp_k, grp_v_last], dim=-1)  # (B, G, r_grp, 2D)
            grp_cond = cond_emb.index_select(0, idx_tensor).view(
                1, len(indices), 1, self.writer_dim
            )

            if val_mixed is not None and v_prop is not None:
                grp_val_mixed = val_mixed.index_select(1, idx_tensor)
                grp_v_prop = v_prop.index_select(1, idx_tensor)
                if slot_idx is not None:
                    grp_val_mixed = grp_val_mixed.index_select(2, slot_idx)
                    grp_v_prop = grp_v_prop.index_select(2, slot_idx)
                val_delta = self.val_mlps[head_key](grp_val_mixed)
                if head_key in self.val_skip_scales:
                    val_delta = val_delta + self.val_skip_scales[head_key] * grp_v_last
                if head_key in self.val_prop_scales:
                    val_delta = val_delta + self.val_prop_scales[head_key] * grp_v_prop
            else:
                val_delta = self._apply_seq_with_optional_film(
                    self.val_mlps[head_key],
                    grp_cat,
                    self.val_film_projs[head_key]
                    if head_key in self.val_film_projs
                    else None,
                    grp_cond if self.per_layer_film else None,
                )
                if head_key in self.val_skip_scales:
                    val_delta = val_delta + self.val_skip_scales[head_key] * grp_v_last
            if (
                self.use_target_outputs
                and target_outputs is not None
                and head_key in self.val_base_skip_scales
            ):
                grp_y = torch.stack(
                    [target_outputs[self.target_specs[i].name] for i in indices],
                    dim=1,
                ).to(device=device, dtype=torch.float32)
                alpha_grp_val = alpha.index_select(1, idx_tensor)
                if slot_idx is not None:
                    alpha_grp_val = alpha_grp_val.index_select(2, slot_idx)
                v_pool_base = torch.einsum("bgqt,bgtd->bgqd", alpha_grp_val, grp_y)
                val_delta = val_delta + self.val_base_skip_scales[head_key] * v_pool_base
            delta_B = val_delta.transpose(-1, -2)  # (B, G, out_feat, r_grp)

            if self.recurrence_mode == "slot_bank":
                if self.dynamic_mode != "dynamic_ab" or not self.whitened_keys:
                    raise ValueError(
                        "recurrence_mode='slot_bank' requires dynamic_mode='dynamic_ab' and whitened_keys=True"
                    )
                if head_key in self.key_mlps:
                    k_res = self._apply_seq_with_optional_film(
                        self.key_mlps[head_key],
                        grp_k,
                        self.key_film_projs[head_key]
                        if head_key in self.key_film_projs
                        else None,
                        grp_cond if self.per_layer_film else None,
                    )
                    a_raw = grp_k + k_res
                else:
                    a_raw = self.key_projs[head_key](grp_k)
                if head_key in self.key_ctx_projs:
                    a_raw = a_raw + self.key_ctx_projs[head_key](grp_v_last)

                if self.folded_key_metric_rank > 0 and head_key in self.key_metric_u:
                    u_hat = F.normalize(self.key_metric_u[head_key], p=2, dim=0, eps=1e-6)
                    v_hat = F.normalize(self.key_metric_v[head_key], p=2, dim=0, eps=1e-6)
                    gains = 3.0 * torch.tanh(self.key_metric_gains[head_key])  # (G, r_p)
                    u_scaled = u_hat.unsqueeze(0) * gains.unsqueeze(1)  # (G, D, r_p)
                    cross_uv = (u_scaled * v_hat.unsqueeze(0)).sum(dim=(1, 2))
                    utu = torch.matmul(u_scaled.transpose(1, 2), u_scaled)
                    vtv = torch.matmul(v_hat.transpose(0, 1), v_hat)
                    quad_uv = (utu * vtv.unsqueeze(0)).sum(dim=(1, 2))
                    frob_sq = (float(in_feat) + 2.0 * cross_uv + quad_uv).clamp_min(1e-6)
                    gamma_rms = math.sqrt(float(in_feat)) / torch.sqrt(frob_sq)
                    av = torch.einsum("bgqd,dr->bgqr", a_raw, v_hat)
                    a_proj = a_raw + torch.einsum("bgqr,gdr->bgqd", av, u_scaled)
                else:
                    u_scaled = None
                    v_hat = None
                    gamma_rms = None
                    a_proj = a_raw

                k_cand = F.normalize(a_proj, p=2, dim=-1, eps=1e-6)  # (B, G, Q, in_feat)
                v_cand = delta_B  # (B, G, out_feat, Q)

                w_raw = torch.sigmoid(self.b_gates[head_key](grp_cat)).squeeze(-1)  # (B, G, Q)
                sparsity_terms.append(w_raw.mean())
                w_hat_hard = F.relu(w_raw - self.salience_threshold) / max(
                    1e-4, 1.0 - self.salience_threshold
                )
                if self.training and self.gate_leaky_slope > 0.0:
                    below = (w_raw <= self.salience_threshold).to(w_raw.dtype)
                    w_hat = w_hat_hard + (self.gate_leaky_slope * below) * (
                        w_raw - w_raw.detach()
                    )
                else:
                    w_hat = w_hat_hard

                # Order candidates left-to-right by position prior for causal intra-chunk dedup.
                mu = self.pos_logit_mu.detach()
                if slot_idx is not None:
                    mu = mu.index_select(0, slot_idx)
                pos_order = torch.argsort(mu)
                k_cand = k_cand.index_select(2, pos_order)
                v_cand = v_cand.index_select(3, pos_order)
                w_hat = w_hat.index_select(2, pos_order)

                if self.erase_key_dim > 0 and head_key in self.erase_key_projs:
                    if self.erase_key_value_free:
                        if self.erase_use_projected_keys and in_feat == self.hidden_size:
                            grp_erase_src = a_proj - a_proj.mean(dim=2, keepdim=True)
                        else:
                            grp_erase_src = grp_k - h_in_mean.index_select(1, idx_tensor)
                        grp_e_in = self.erase_key_in_norms[head_key](grp_erase_src)
                    else:
                        grp_k_centered = grp_k - h_in_mean.index_select(1, idx_tensor)
                        grp_v_centered = grp_v_last - h_last_mean.unsqueeze(1)
                        grp_e_in = torch.cat([grp_k_centered, grp_v_centered], dim=-1)
                    e_raw = self.erase_key_skips[head_key](grp_e_in) + self.erase_key_projs[head_key](grp_e_in)
                    e_cand = F.normalize(
                        e_raw,
                        p=2,
                        dim=-1,
                        eps=1e-6,
                    )
                    e_cand = e_cand.index_select(2, pos_order)
                else:
                    e_cand = None

                match_cand = e_cand if e_cand is not None else k_cand

                theta = torch.sigmoid(self.erase_theta_logits[head_key])  # (1, G, 1, 1)
                tau = F.softplus(self.erase_tau_logits[head_key]) + 1.0  # (1, G, 1, 1)
                if self.use_intra_dedup:
                    q_count = match_cand.shape[2]
                    sim_intra = torch.matmul(match_cand, match_cand.transpose(-1, -2))  # (B, G, Q, Q)
                    upper = torch.triu(
                        torch.ones(q_count, q_count, device=device, dtype=torch.bool),
                        diagonal=1,
                    ).view(1, 1, q_count, q_count)
                    intra_match = w_hat.unsqueeze(-2) * self._deadzone_erase_gate(
                        sim_intra, theta, tau
                    )
                    intra_match = intra_match.masked_fill(~upper, 0.0)
                    e_intra = intra_match.max(dim=-1).values  # (B, G, Q)
                    w_cand = w_hat * (1.0 - e_intra)
                else:
                    w_cand = w_hat

                if self.write_budget_target is not None and self.write_budget_pre_topk:
                    chunk_writes_pre = w_hat.sum(dim=-1)  # (B, G)
                    budget_terms.append(
                        F.relu(chunk_writes_pre - float(self.write_budget_target))
                        .square()
                        .mean()
                    )
                if self.distractor_gate_weight > 0.0 and is_pure_distractor is not None:
                    dist_mask = is_pure_distractor.to(device=device, dtype=torch.bool)
                    if dist_mask.any():
                        distractor_terms.append(w_hat[dist_mask].square().mean())

                alpha_grp = alpha.index_select(1, idx_tensor)
                alpha_key_grp = (
                    alpha_key if alpha_key is not None else alpha
                ).index_select(1, idx_tensor)
                if slot_idx is not None:
                    alpha_grp = alpha_grp.index_select(2, slot_idx)
                    alpha_key_grp = alpha_key_grp.index_select(2, slot_idx)
                alpha_grp = alpha_grp.index_select(2, pos_order)
                alpha_key_grp = alpha_key_grp.index_select(2, pos_order)
                if (
                    self.chunk_write_topk is not None
                    and 0 < self.chunk_write_topk < w_cand.shape[-1]
                ):
                    k_keep = self.chunk_write_topk
                    top_c = torch.topk(w_cand, k=k_keep, dim=-1).indices  # (B, G, k_keep)
                    k_cand = torch.gather(
                        k_cand, 2, top_c.unsqueeze(-1).expand(-1, -1, -1, in_feat)
                    )
                    v_cand = torch.gather(
                        v_cand, 3, top_c.unsqueeze(2).expand(-1, -1, out_feat, -1)
                    )
                    w_cand = torch.gather(w_cand, 2, top_c)
                    if e_cand is not None:
                        e_cand = torch.gather(
                            e_cand,
                            2,
                            top_c.unsqueeze(-1).expand(-1, -1, -1, self.erase_key_dim),
                        )
                    alpha_grp = torch.gather(
                        alpha_grp, 2, top_c.unsqueeze(-1).expand(-1, -1, -1, seq_len)
                    )
                    alpha_key_grp = torch.gather(
                        alpha_key_grp,
                        2,
                        top_c.unsqueeze(-1).expand(-1, -1, -1, seq_len),
                    )
                if self.min_write_target is not None and self.min_write_weight > 0.0:
                    if is_pure_distractor is not None:
                        factual_mask = ~is_pure_distractor.to(device=device, dtype=torch.bool)
                    else:
                        factual_mask = torch.ones(
                            w_cand.shape[0], device=device, dtype=torch.bool
                        )
                    if factual_mask.any():
                        chunk_writes = w_cand[factual_mask].sum(dim=-1)
                        min_write_terms.append(
                            F.relu(float(self.min_write_target) - chunk_writes)
                            .square()
                            .mean()
                        )

                if self.write_budget_target is not None and not self.write_budget_pre_topk:
                    chunk_writes = w_cand.sum(dim=-1)  # (B, G)
                    budget_terms.append(
                        F.relu(chunk_writes - float(self.write_budget_target)).square().mean()
                    )
                if self.attn_repel_weight > 0.0 and w_cand.shape[-1] > 1:
                    a_unit = F.normalize(alpha_grp, p=2, dim=-1, eps=1e-6)
                    cos_mat = torch.matmul(a_unit, a_unit.transpose(-1, -2))
                    w_pair = w_cand.unsqueeze(-1) * w_cand.unsqueeze(-2)
                    q_cnt = w_cand.shape[-1]
                    eye_q = torch.eye(q_cnt, device=device, dtype=torch.bool).view(
                        1, 1, q_cnt, q_cnt
                    )
                    off_diag = (w_pair * cos_mat).masked_fill(eye_q, 0.0)
                    if self.attn_repel_normalized:
                        denom = (
                            w_pair.masked_fill(eye_q, 0.0)
                            .sum(dim=(-2, -1))
                            .clamp_min(1e-4)
                        )
                    else:
                        denom = float(q_cnt * (q_cnt - 1))
                    repel_terms.append((off_diag.sum(dim=(-2, -1)) / denom).mean())
                if self.key_attn_entropy_weight > 0.0:
                    ent = -(
                        alpha_key_grp * alpha_key_grp.clamp_min(1e-8).log()
                    ).sum(dim=-1) / math.log(max(2, seq_len))
                    entropy_terms.append(
                        (
                            (ent * w_cand).sum(dim=-1)
                            / w_cand.sum(dim=-1).clamp_min(1e-4)
                        ).mean()
                    )
                if self.gate_bimodal_weight > 0.0:
                    bimodal_terms.append((4.0 * w_cand * (1.0 - w_cand)).mean())
                cand_age = torch.zeros_like(w_cand)

                first_name = self.target_specs[indices[0]].name
                has_prev = (
                    prev_memory is not None
                    and first_name in prev_memory.layers
                    and prev_memory.layers[first_name].K_bank is not None
                    and prev_memory.layers[first_name].usage is not None
                )
                if has_prev:
                    assert prev_memory is not None
                    K_old = torch.stack(
                        [
                            prev_memory.layers[self.target_specs[i].name].K_bank.to(
                                device=device, dtype=torch.float32
                            )
                            for i in indices
                        ],
                        dim=1,
                    )
                    V_old = torch.stack(
                        [
                            prev_memory.layers[self.target_specs[i].name].B.to(
                                device=device, dtype=torch.float32
                            )
                            for i in indices
                        ],
                        dim=1,
                    )
                    u_old = torch.stack(
                        [
                            prev_memory.layers[self.target_specs[i].name].usage.to(
                                device=device, dtype=torch.float32
                            )
                            for i in indices
                        ],
                        dim=1,
                    )
                    age_old = torch.stack(
                        [
                            prev_memory.layers[self.target_specs[i].name].age.to(
                                device=device, dtype=torch.float32
                            )
                            if prev_memory.layers[self.target_specs[i].name].age is not None
                            else torch.zeros_like(u_old[:, 0])
                            for i in indices
                        ],
                        dim=1,
                    )
                    use_e_bank = (
                        e_cand is not None
                        and prev_memory.layers[first_name].E_bank is not None
                    )
                    if use_e_bank:
                        E_old = torch.stack(
                            [
                                prev_memory.layers[self.target_specs[i].name].E_bank.to(
                                    device=device, dtype=torch.float32
                                )
                                for i in indices
                            ],
                            dim=1,
                        )
                        sim_cross = torch.matmul(E_old, e_cand.transpose(-1, -2))  # (B, G, R, Q)
                        E_pool: Optional[torch.Tensor] = torch.cat([E_old, e_cand], dim=2)
                    else:
                        sim_cross = torch.matmul(K_old, k_cand.transpose(-1, -2))  # (B, G, R, Q)
                        E_pool = None
                    cross_match = w_cand.unsqueeze(-2) * self._deadzone_erase_gate(
                        sim_cross, theta, tau
                    )
                    e_bank = cross_match.max(dim=-1).values  # (B, G, R)
                    if self.erase_collateral_weight > 0.0:
                        e_bank_collat = (
                            w_cand.detach().unsqueeze(-2)
                            * self._deadzone_erase_gate(sim_cross, theta, tau)
                        ).max(dim=-1).values
                        u_old_det = u_old.detach()
                        collateral_terms.append(
                            (
                                (u_old_det * e_bank_collat).sum(dim=-1)
                                / u_old_det.sum(dim=-1).clamp_min(1e-4)
                            ).mean()
                        )
                    u_prime = (1.0 - e_bank) * u_old
                    age_prime = age_old + 1.0

                    K_pool = torch.cat([K_old, k_cand], dim=2)
                    V_pool = torch.cat([V_old, v_cand], dim=3)
                    u_pool = torch.cat([u_prime, w_cand], dim=2)
                    age_pool = torch.cat([age_prime, cand_age], dim=2)
                else:
                    K_pool = k_cand
                    V_pool = v_cand
                    u_pool = w_cand
                    age_pool = cand_age
                    E_pool = e_cand

                r_eff = (
                    min(r_grp, int(capacity_limit))
                    if capacity_limit is not None
                    else r_grp
                )
                if K_pool.shape[2] > r_eff:
                    p_pool = torch.where(
                        u_pool > 1e-6,
                        u_pool - self.eviction_age_penalty * age_pool,
                        -1.0 - age_pool,
                    )
                    top_idx = torch.topk(p_pool, k=r_eff, dim=-1).indices  # (B, G, r_eff)
                    K_next = torch.gather(
                        K_pool, 2, top_idx.unsqueeze(-1).expand(-1, -1, -1, in_feat)
                    )
                    V_next = torch.gather(
                        V_pool, 3, top_idx.unsqueeze(2).expand(-1, -1, out_feat, -1)
                    )
                    u_next = torch.gather(u_pool, 2, top_idx)
                    age_next = torch.gather(age_pool, 2, top_idx)
                    E_next = (
                        torch.gather(
                            E_pool, 2, top_idx.unsqueeze(-1).expand(-1, -1, -1, self.erase_key_dim)
                        )
                        if E_pool is not None
                        else None
                    )
                else:
                    K_next, V_next, u_next, age_next = K_pool, V_pool, u_pool, age_pool
                    E_next = E_pool

                r_cur = K_next.shape[2]
                gram = torch.matmul(K_next, K_next.transpose(-1, -2))
                if self.key_orth_weight > 0.0 and r_cur > 1:
                    eye_r = torch.eye(r_cur, device=device, dtype=torch.bool).view(
                        1, 1, r_cur, r_cur
                    )
                    u_pair = (u_next.unsqueeze(-1) * u_next.unsqueeze(-2)).masked_fill(
                        eye_r, 0.0
                    )
                    excess = F.relu(
                        gram.abs() - float(self.key_orth_margin)
                    ).square().masked_fill(eye_r, 0.0)
                    orth_terms.append(
                        (
                            (u_pair * excess).sum(dim=(-2, -1))
                            / u_pair.sum(dim=(-2, -1)).clamp_min(1e-4)
                        ).mean()
                    )
                eye = torch.eye(r_cur, device=device, dtype=torch.float32).view(
                    1, 1, r_cur, r_cur
                )
                ridge_logit = self.key_ridge_logits[head_key].view(1, 1, 1, 1)
                if head_key in self.layer_ridge_deltas:
                    ridge_logit = ridge_logit + self.layer_ridge_deltas[head_key]
                ridge = F.softplus(ridge_logit) + self.key_ridge_floor
                u_col = u_next.unsqueeze(-1)
                scale = self.key_log_scales[head_key].view(1, 1, 1, 1)
                if head_key in self.layer_key_scale_deltas:
                    scale = scale + self.layer_key_scale_deltas[head_key]
                A_tilde = _safe_linalg_solve(
                    u_col * gram + ridge * eye, u_col * K_next
                )
                if u_scaled is not None and v_hat is not None and gamma_rms is not None:
                    au = torch.einsum("bgrd,gdc->bgrc", A_tilde, u_scaled)
                    A_folded = A_tilde + torch.einsum("bgrc,dc->bgrd", au, v_hat)
                    A_next = A_folded * gamma_rms.view(1, -1, 1, 1) * torch.exp(scale)
                else:
                    A_next = A_tilde * torch.exp(scale)
                B_next = self._apply_norm_cap(V_next)
                A_next = self._apply_norm_cap(A_next)

                for local_i, spec_idx in enumerate(indices):
                    spec = self.target_specs[spec_idx]
                    next_layers[spec.name] = DynamicLayerState(
                        B=B_next[:, local_i],
                        A=A_next[:, local_i],
                        K_bank=K_next[:, local_i],
                        usage=u_next[:, local_i],
                        age=age_next[:, local_i],
                        E_bank=E_next[:, local_i] if E_next is not None else None,
                    )
                continue

            if self.recurrence_mode == "kv_bank":
                if self.dynamic_mode != "dynamic_ab" or not self.whitened_keys:
                    raise ValueError(
                        "recurrence_mode='kv_bank' requires dynamic_mode='dynamic_ab' and whitened_keys=True"
                    )
                if head_key in self.key_mlps:
                    k_res = self._apply_seq_with_optional_film(
                        self.key_mlps[head_key],
                        grp_k,
                        self.key_film_projs[head_key]
                        if head_key in self.key_film_projs
                        else None,
                        grp_cond if self.per_layer_film else None,
                    )
                    a_raw = grp_k + k_res
                else:
                    a_raw = self.key_projs[head_key](grp_k)
                if head_key in self.key_ctx_projs:
                    a_raw = a_raw + self.key_ctx_projs[head_key](grp_v_last)

                k_cand = F.normalize(a_raw, p=2, dim=-1, eps=1e-6)  # (B, G, r_grp, in_feat)
                v_cand = delta_B  # (B, G, out_feat, r_grp) unclipped

                alpha_key_grp = (
                    alpha_key if alpha_key is not None else alpha
                ).index_select(1, idx_tensor)
                if slot_idx is not None:
                    alpha_key_grp = alpha_key_grp.index_select(2, slot_idx)
                # Update key EMA once per chunk on fresh candidates (skipping SKIP items), then project conflict keys
                k_cand_tilde, _, _ = self._transform_kv_keys(
                    head_key, k_cand, update_ema=True, ema_active_mask=ema_active_mask
                )
                e_cand = self._project_conflict_keys(
                    head_key, k_cand, update_ema=True, ema_active_mask=ema_active_mask
                )

                n_grp_local = len(indices)
                cid_cand = torch.full(
                    (batch_size, n_grp_local, r_grp),
                    int(chunk_idx),
                    device=device,
                    dtype=torch.long,
                )
                oid_cand = (
                    torch.arange(r_grp, device=device, dtype=torch.long)
                    .view(1, 1, r_grp)
                    .expand(batch_size, n_grp_local, r_grp)
                    .clone()
                )

                first_name = self.target_specs[indices[0]].name
                has_prev = (
                    prev_memory is not None
                    and first_name in prev_memory.layers
                    and prev_memory.layers[first_name].K_bank is not None
                    and prev_memory.layers[first_name].V_raw is not None
                )
                replace_r_mat: Optional[torch.Tensor] = None
                replace_logit_mat: Optional[torch.Tensor] = None
                replace_sim_e: Optional[torch.Tensor] = None
                replace_rate_val: Optional[float] = None
                prev_cid_grp: Optional[torch.Tensor] = None
                prev_oid_grp: Optional[torch.Tensor] = None
                beta = self.diversity_beta_v if "v_proj" in head_key else self.diversity_beta_up

                if not has_prev:
                    if self.stage3a_write_gate:
                        pin_q = min(
                            self.stage3a_pin_quota_v if "v_proj" in head_key else self.stage3a_pin_quota_up,
                            max(1, r_grp - 1),
                        )
                        p_cand = self._score_importance(head_key, k_cand, v_cand)
                        K_div0 = (
                            self._transform_kv_keys(head_key, k_cand, update_ema=False)[0]
                            if (self.kv_use_ema_centering or self.kv_metric_rank > 0)
                            else None
                        )
                        K_pin0, V_pin0, sel_pin0 = self._greedy_st_select_with_idx(
                            k_cand, v_cand, p_cand, r_keep=pin_q, beta=beta, K_div=K_div0
                        )
                        # Place unpicked candidates' unit keys into initial WRK [pin_q : r_grp]
                        # with exact ZERO values and cid=-1 (0.0 stale read contribution, 0 extra bytes!).
                        # On the first FREE write, `wrk_is_empty` bypasses _update_kv_partition so zero
                        # vectors NEVER enter LayerNorm / _score_importance / _atomic_replace_kv!
                        picked_mask = torch.zeros(
                            (batch_size, n_grp_local, r_grp), device=device, dtype=torch.bool
                        )
                        picked_mask.scatter_(2, sel_pin0, True)
                        rem_scores = p_cand.masked_fill(picked_mask, -1e9)
                        sel_wrk0 = torch.topk(rem_scores, k=r_grp - pin_q, dim=-1).indices
                        K_wrk0 = torch.gather(
                            k_cand, 2, sel_wrk0.unsqueeze(-1).expand(-1, -1, -1, in_feat)
                        ).detach()
                        V_wrk0 = torch.zeros(
                            (batch_size, n_grp_local, out_feat, r_grp - pin_q),
                            device=device,
                            dtype=v_cand.dtype,
                        )
                        K_next = torch.cat([K_pin0, K_wrk0], dim=2)
                        V_next = torch.cat([V_pin0, V_wrk0], dim=3)
                        cid_pin0 = torch.gather(cid_cand, 2, sel_pin0)
                        cid_wrk0 = torch.full(
                            (batch_size, n_grp_local, r_grp - pin_q),
                            -1,
                            device=device,
                            dtype=torch.long,
                        )
                        cid_next = torch.cat([cid_pin0, cid_wrk0], dim=2)
                        sel_all0 = torch.cat([sel_pin0, sel_wrk0], dim=2)
                        oid_next = torch.gather(oid_cand, 2, sel_all0)
                    else:
                        K_next = k_cand
                        V_next = v_cand
                        cid_next = cid_cand
                        oid_next = oid_cand
                else:
                    assert prev_memory is not None
                    K_old = torch.stack(
                        [
                            prev_memory.layers[self.target_specs[i].name].K_bank.to(
                                device=device, dtype=torch.float32
                            )
                            for i in indices
                        ],
                        dim=1,
                    )
                    V_old = torch.stack(
                        [
                            prev_memory.layers[self.target_specs[i].name].V_raw.to(
                                device=device, dtype=torch.float32
                            )
                            for i in indices
                        ],
                        dim=1,
                    )
                    if prev_memory.layers[first_name].slot_chunk_id is not None:
                        cid_old = torch.stack(
                            [
                                prev_memory.layers[self.target_specs[i].name].slot_chunk_id.to(
                                    device=device, dtype=torch.long
                                )
                                for i in indices
                            ],
                            dim=1,
                        )
                        oid_old = torch.stack(
                            [
                                prev_memory.layers[self.target_specs[i].name].slot_orig_idx.to(
                                    device=device, dtype=torch.long
                                )
                                for i in indices
                            ],
                            dim=1,
                        )
                    else:
                        cid_old = torch.full(
                            (batch_size, n_grp_local, K_old.shape[2]),
                            -1,
                            device=device,
                            dtype=torch.long,
                        )
                        oid_old = (
                            torch.arange(K_old.shape[2], device=device, dtype=torch.long)
                            .view(1, 1, K_old.shape[2])
                            .expand(batch_size, n_grp_local, K_old.shape[2])
                            .clone()
                        )
                    prev_cid_grp = cid_old
                    prev_oid_grp = oid_old

                    if self.stage3a_write_gate:
                        assert write_mode is not None
                        pin_q = min(
                            self.stage3a_pin_quota_v if "v_proj" in head_key else self.stage3a_pin_quota_up,
                            max(1, r_grp - 1),
                        )
                        wrk_q = r_grp - pin_q
                        K_old_pin, K_old_wrk = K_old[:, :, :pin_q], K_old[:, :, pin_q:]
                        V_old_pin, V_old_wrk = V_old[:, :, :, :pin_q], V_old[:, :, :, pin_q:]
                        cid_old_pin, cid_old_wrk = cid_old[:, :, :pin_q], cid_old[:, :, pin_q:]
                        oid_old_pin, oid_old_wrk = oid_old[:, :, :pin_q], oid_old[:, :, pin_q:]

                        # Default SKIP (mode 0): keep K_old, V_old bit-identical
                        K_next = K_old
                        V_next = V_old
                        cid_next = cid_old
                        oid_next = oid_old
                        replace_r_mat = torch.zeros(
                            (batch_size, n_grp_local, r_grp, r_grp), device=device, dtype=torch.float32
                        )
                        replace_logit_mat = torch.full(
                            (batch_size, n_grp_local, r_grp, r_grp), -20.0, device=device, dtype=torch.float32
                        )
                        replace_sim_e = torch.zeros(
                            (batch_size, n_grp_local, r_grp, r_grp), device=device, dtype=torch.float32
                        )
                        rep_rates: list[float] = []

                        m_free = write_mode == 1
                        if bool(m_free.any().item()):
                            wrk_is_empty = V_old_wrk.detach().abs().amax(dim=(1, 2, 3)) < 1e-6
                            m_free_init = m_free & wrk_is_empty
                            m_free_upd = m_free & (~wrk_is_empty)

                            if bool(m_free_init.any().item()):
                                # First FREE write into empty WRK: select directly from k_cand/v_cand!
                                p_new_f = self._score_importance(head_key, k_cand, v_cand)
                                K_div_f = (
                                    self._transform_kv_keys(head_key, k_cand, update_ema=False)[0]
                                    if (self.kv_use_ema_centering or self.kv_metric_rank > 0)
                                    else None
                                )
                                K_wrk_i, V_wrk_i, sel_wrk_i = self._greedy_st_select_with_idx(
                                    k_cand, v_cand, p_new_f, r_keep=wrk_q, beta=beta, K_div=K_div_f
                                )
                                cid_wrk_i = torch.gather(cid_cand, 2, sel_wrk_i)
                                oid_wrk_i = torch.gather(oid_cand, 2, sel_wrk_i)
                                K_fi_full = torch.cat([K_old_pin, K_wrk_i], dim=2)
                                V_fi_full = torch.cat([V_old_pin, V_wrk_i], dim=3)
                                cid_fi_full = torch.cat([cid_old_pin, cid_wrk_i], dim=2)
                                oid_fi_full = torch.cat([oid_old_pin, oid_wrk_i], dim=2)
                                mfi4 = m_free_init.view(batch_size, 1, 1, 1)
                                mfi3 = m_free_init.view(batch_size, 1, 1)
                                K_next = torch.where(mfi4, K_fi_full, K_next)
                                V_next = torch.where(mfi4, V_fi_full, V_next)
                                cid_next = torch.where(mfi3, cid_fi_full, cid_next)
                                oid_next = torch.where(mfi3, oid_fi_full, oid_next)

                            if bool(m_free_upd.any().item()):
                                (
                                    K_wrk_new,
                                    V_wrk_new,
                                    cid_wrk_new,
                                    oid_wrk_new,
                                    r_wrk,
                                    rl_wrk,
                                    se_wrk,
                                    rr_wrk,
                                ) = self._update_kv_partition(
                                    head_key,
                                    K_old_wrk,
                                    V_old_wrk,
                                    cid_old_wrk,
                                    oid_old_wrk,
                                    k_cand,
                                    v_cand,
                                    e_cand,
                                    cid_cand,
                                    oid_cand,
                                    r_keep=wrk_q,
                                    beta=beta,
                                )
                                K_free_full = torch.cat([K_old_pin, K_wrk_new], dim=2)
                                V_free_full = torch.cat([V_old_pin, V_wrk_new], dim=3)
                                cid_free_full = torch.cat([cid_old_pin, cid_wrk_new], dim=2)
                                oid_free_full = torch.cat([oid_old_pin, oid_wrk_new], dim=2)
                                mf4 = m_free_upd.view(batch_size, 1, 1, 1)
                                mf3 = m_free_upd.view(batch_size, 1, 1)
                                K_next = torch.where(mf4, K_free_full, K_next)
                                V_next = torch.where(mf4, V_free_full, V_next)
                                cid_next = torch.where(mf3, cid_free_full, cid_next)
                                oid_next = torch.where(mf3, oid_free_full, oid_next)
                                r_pad_f = torch.cat(
                                    [torch.zeros((batch_size, n_grp_local, pin_q, r_grp), device=device, dtype=r_wrk.dtype), r_wrk],
                                    dim=2,
                                )
                                rl_pad_f = torch.cat(
                                    [torch.full((batch_size, n_grp_local, pin_q, r_grp), -20.0, device=device, dtype=rl_wrk.dtype), rl_wrk],
                                    dim=2,
                                )
                                se_pad_f = torch.cat(
                                    [torch.zeros((batch_size, n_grp_local, pin_q, r_grp), device=device, dtype=se_wrk.dtype), se_wrk],
                                    dim=2,
                                )
                                replace_r_mat = torch.where(mf4, r_pad_f, replace_r_mat)
                                replace_logit_mat = torch.where(mf4, rl_pad_f, replace_logit_mat)
                                replace_sim_e = torch.where(mf4, se_pad_f, replace_sim_e)
                                rep_rates.append(rr_wrk)

                        m_pin = write_mode == 2
                        if bool(m_pin.any().item()):
                            (
                                K_pin_new,
                                V_pin_new,
                                cid_pin_new,
                                oid_pin_new,
                                r_pin,
                                rl_pin,
                                se_pin,
                                rr_pin,
                            ) = self._update_kv_partition(
                                head_key,
                                K_old_pin,
                                V_old_pin,
                                cid_old_pin,
                                oid_old_pin,
                                k_cand,
                                v_cand,
                                e_cand,
                                cid_cand,
                                oid_cand,
                                r_keep=pin_q,
                                beta=beta,
                            )
                            K_pin_full = torch.cat([K_pin_new, K_old_wrk], dim=2)
                            V_pin_full = torch.cat([V_pin_new, V_old_wrk], dim=3)
                            cid_pin_full = torch.cat([cid_pin_new, cid_old_wrk], dim=2)
                            oid_pin_full = torch.cat([oid_pin_new, oid_old_wrk], dim=2)
                            mp4 = m_pin.view(batch_size, 1, 1, 1)
                            mp3 = m_pin.view(batch_size, 1, 1)
                            K_next = torch.where(mp4, K_pin_full, K_next)
                            V_next = torch.where(mp4, V_pin_full, V_next)
                            cid_next = torch.where(mp3, cid_pin_full, cid_next)
                            oid_next = torch.where(mp3, oid_pin_full, oid_next)
                            r_pad_p = torch.cat(
                                [r_pin, torch.zeros((batch_size, n_grp_local, wrk_q, r_grp), device=device, dtype=r_pin.dtype)],
                                dim=2,
                            )
                            rl_pad_p = torch.cat(
                                [rl_pin, torch.full((batch_size, n_grp_local, wrk_q, r_grp), -20.0, device=device, dtype=rl_pin.dtype)],
                                dim=2,
                            )
                            se_pad_p = torch.cat(
                                [se_pin, torch.zeros((batch_size, n_grp_local, wrk_q, r_grp), device=device, dtype=se_pin.dtype)],
                                dim=2,
                            )
                            replace_r_mat = torch.where(mp4, r_pad_p, replace_r_mat)
                            replace_logit_mat = torch.where(mp4, rl_pad_p, replace_logit_mat)
                            replace_sim_e = torch.where(mp4, se_pad_p, replace_sim_e)
                            rep_rates.append(rr_pin)

                        replace_rate_val = sum(rep_rates) / len(rep_rates) if rep_rates else 0.0
                    else:
                        (
                            K_next,
                            V_next,
                            cid_next,
                            oid_next,
                            replace_r_mat,
                            replace_logit_mat,
                            replace_sim_e,
                            replace_rate_val,
                        ) = self._update_kv_partition(
                            head_key,
                            K_old,
                            V_old,
                            cid_old,
                            oid_old,
                            k_cand,
                            v_cand,
                            e_cand,
                            cid_cand,
                            oid_cand,
                            r_keep=r_grp,
                            beta=beta,
                        )

                A_next, B_next = self.derive_read_ab(head_key, K_next, V_next)
                for local_i, spec_idx in enumerate(indices):
                    spec = self.target_specs[spec_idx]
                    next_layers[spec.name] = DynamicLayerState(
                        B=B_next[:, local_i],
                        A=A_next[:, local_i],
                        K_bank=K_next[:, local_i],
                        V_raw=V_next[:, local_i],
                        cand_e=e_cand[:, local_i],
                        cand_alpha_key=alpha_key_grp[:, local_i],
                        cand_k_tilde=k_cand_tilde[:, local_i],
                        replace_r_mat=replace_r_mat[:, local_i] if replace_r_mat is not None else None,
                        replace_logit_mat=replace_logit_mat[:, local_i] if replace_logit_mat is not None else None,
                        replace_sim_e=replace_sim_e[:, local_i] if replace_sim_e is not None else None,
                        replace_rate=replace_rate_val,
                        slot_chunk_id=cid_next[:, local_i],
                        slot_orig_idx=oid_next[:, local_i],
                        prev_slot_chunk_id=prev_cid_grp[:, local_i] if prev_cid_grp is not None else None,
                        prev_slot_orig_idx=prev_oid_grp[:, local_i] if prev_oid_grp is not None else None,
                    )
                continue

            # Legacy single-shot / gated recurrence path (Phase 1 compatibility).
            gate_B = torch.sigmoid(self.b_gates[head_key](grp_cat)).transpose(-1, -2)

            if self.dynamic_mode == "dynamic_ab":
                if head_key in self.key_mlps:
                    a_raw = grp_k + self._apply_seq_with_optional_film(
                        self.key_mlps[head_key],
                        grp_k,
                        self.key_film_projs[head_key]
                        if head_key in self.key_film_projs
                        else None,
                        grp_cond if self.per_layer_film else None,
                    )
                else:
                    a_raw = self.key_projs[head_key](grp_k)
                if head_key in self.key_ctx_projs:
                    a_raw = a_raw + self.key_ctx_projs[head_key](grp_v_last)
                k_unit = F.normalize(a_raw, p=2, dim=-1, eps=1e-6)
                scale = self.key_log_scales[head_key].view(1, 1, 1, 1)
                if head_key in self.layer_key_scale_deltas:
                    scale = scale + self.layer_key_scale_deltas[head_key]
                if self.whitened_keys and head_key in self.key_ridge_logits:
                    gram = torch.matmul(k_unit, k_unit.transpose(-1, -2))
                    eye = torch.eye(
                        r_grp, device=device, dtype=torch.float32
                    ).view(1, 1, r_grp, r_grp)
                    ridge_logit = self.key_ridge_logits[head_key].view(1, 1, 1, 1)
                    if head_key in self.layer_ridge_deltas:
                        ridge_logit = ridge_logit + self.layer_ridge_deltas[head_key]
                    ridge = F.softplus(ridge_logit) + 0.02
                    k_orth = _safe_linalg_solve(gram + ridge * eye, k_unit)
                    delta_A = k_orth * torch.exp(scale)
                else:
                    delta_A = k_unit * torch.exp(scale)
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

        return DynamicMemoryState(
            next_layers,
            write_sparsity=torch.stack(sparsity_terms).mean() if sparsity_terms else None,
            write_budget_loss=torch.stack(budget_terms).mean() if budget_terms else None,
            attn_repel_loss=torch.stack(repel_terms).mean() if repel_terms else None,
            key_orth_loss=torch.stack(orth_terms).mean() if orth_terms else None,
            key_attn_entropy_loss=torch.stack(entropy_terms).mean()
            if entropy_terms
            else None,
            gate_bimodal_loss=torch.stack(bimodal_terms).mean()
            if bimodal_terms
            else None,
            distractor_gate_loss=torch.stack(distractor_terms).mean()
            if distractor_terms
            else None,
            erase_collateral_loss=torch.stack(collateral_terms).mean()
            if collateral_terms
            else None,
            min_write_loss=torch.stack(min_write_terms).mean()
            if min_write_terms
            else None,
            write_gate_logits=write_gate_logits,
            write_mode=write_mode,
        )


def build_memory_writer(
    hidden_size: int,
    num_model_layers: int,
    target_specs: Sequence[TargetModuleSpec],
    dynamic_rank: int,
    dynamic_mode: str,
    writer_cfg: WriterConfig,
) -> nn.Module:
    """Instantiate the configured Memory Writer architecture."""
    if writer_cfg.writer_type == "compact_hyper":
        from dcm.compact_writer import CompactHyperMemoryWriter

        return CompactHyperMemoryWriter(
            hidden_size=hidden_size,
            num_model_layers=num_model_layers,
            target_specs=target_specs,
            dynamic_rank=dynamic_rank,
            dynamic_mode=dynamic_mode,
            writer_cfg=writer_cfg,
        )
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
