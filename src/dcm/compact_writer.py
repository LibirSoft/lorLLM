"""Compact fixed-rank dual-path hypernetwork Memory Writer (Writer -> DeltaW)."""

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


class _PerceiverSlotBlock(nn.Module):
    """Pre-norm Perceiver block: cross-attention to chunk tokens + slot self-attention."""

    def __init__(self, writer_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.cross_q_norm = nn.LayerNorm(writer_dim)
        self.cross_kv_norm = nn.LayerNorm(writer_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=writer_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_ffn_norm = nn.LayerNorm(writer_dim)
        self.cross_ffn = nn.Sequential(
            nn.Linear(writer_dim, writer_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(writer_dim * 2, writer_dim),
        )

        self.self_q_norm = nn.LayerNorm(writer_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=writer_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.self_ffn_norm = nn.LayerNorm(writer_dim)
        self.self_ffn = nn.Sequential(
            nn.Linear(writer_dim, writer_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(writer_dim * 2, writer_dim),
        )

    def forward(
        self,
        slots: torch.Tensor,
        tok_feat: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        q_norm = self.cross_q_norm(slots)
        kv_norm = self.cross_kv_norm(tok_feat)
        cross_out, _ = self.cross_attn(
            query=q_norm,
            key=kv_norm,
            value=kv_norm,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        slots = slots + cross_out
        slots = slots + self.cross_ffn(self.cross_ffn_norm(slots))

        s_norm = self.self_q_norm(slots)
        self_out, _ = self.self_attn(
            query=s_norm,
            key=s_norm,
            value=s_norm,
            need_weights=False,
        )
        slots = slots + self_out
        slots = slots + self.self_ffn(self.self_ffn_norm(slots))
        return slots


class CompactHyperMemoryWriter(nn.Module):
    """Fixed-rank dual-path hypernetwork mapping chunk representations to Dynamic LoRA."""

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
        if dynamic_mode != "dynamic_ab":
            raise ValueError(
                f"CompactHyperMemoryWriter requires dynamic_mode='dynamic_ab', got {dynamic_mode!r}"
            )

        self.hidden_size = hidden_size
        self.num_model_layers = num_model_layers
        self.target_specs = list(target_specs)
        self.dynamic_rank = dynamic_rank
        self.dynamic_mode = dynamic_mode
        self.writer_dim = writer_cfg.writer_dim
        self.attn_dim = 128

        unique_suffixes = sorted({spec.suffix for spec in self.target_specs})
        self.suffix_to_id = {sfx: idx for idx, sfx in enumerate(unique_suffixes)}

        # Shared Bidirectional Chunk Encoder over final-layer hidden states
        self.last_in_norm = nn.LayerNorm(hidden_size)
        self.last_in_proj = nn.Linear(hidden_size, self.writer_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.writer_dim,
            nhead=writer_cfg.num_heads,
            dim_feedforward=self.writer_dim * 4,
            dropout=writer_cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.chunk_bidir_encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=2,
            enable_nested_tensor=False,
        )

        # Per-target token feature fusion
        self.x_in_norm = nn.LayerNorm(hidden_size)
        self.x_in_proj = nn.Linear(hidden_size, self.writer_dim)
        self.tok_norm = nn.LayerNorm(self.writer_dim)

        # Target-conditioned orthogonal queries + learnable positional anchors
        q_init = torch.empty(dynamic_rank, self.writer_dim, dtype=torch.float32)
        nn.init.orthogonal_(q_init)
        self.base_queries = nn.Parameter(
            q_init.view(1, 1, dynamic_rank, self.writer_dim)
        )
        init_mu = torch.linspace(0.05, 0.95, dynamic_rank, dtype=torch.float32)
        self.pos_logit_mu = nn.Parameter(torch.logit(init_mu))
        self.pos_log_sigma = nn.Parameter(
            torch.full((dynamic_rank,), math.log(12.0), dtype=torch.float32)
        )
        self.layer_emb = nn.Embedding(num_model_layers + 1, self.writer_dim)
        self.suffix_emb = nn.Embedding(len(unique_suffixes), self.writer_dim)
        nn.init.normal_(self.layer_emb.weight, std=0.02)
        nn.init.normal_(self.suffix_emb.weight, std=0.02)

        num_perceiver_layers = max(1, int(writer_cfg.num_layers))
        self.perceiver_blocks = nn.ModuleList(
            [
                _PerceiverSlotBlock(
                    writer_dim=self.writer_dim,
                    num_heads=writer_cfg.num_heads,
                    dropout=writer_cfg.dropout,
                )
                for _ in range(num_perceiver_layers)
            ]
        )

        # Recurrent gated latent state + carry-over retain gate
        self.state_gate = nn.Linear(self.writer_dim * 2, self.writer_dim)
        nn.init.zeros_(self.state_gate.weight)
        nn.init.constant_(self.state_gate.bias, writer_cfg.state_gate_bias_init)
        self.out_norm = nn.LayerNorm(self.writer_dim)

        self.retain_gate = nn.Linear(self.writer_dim * 2, 1)
        nn.init.zeros_(self.retain_gate.weight)
        nn.init.constant_(self.retain_gate.bias, writer_cfg.retain_gate_bias_init)

        # Dual-path soft attention pooling projections + value LayerNorms
        self.key_q_proj = nn.Linear(self.writer_dim, self.attn_dim)
        self.key_k_proj = nn.Linear(self.writer_dim, self.attn_dim)
        self.val_q_proj = nn.Linear(self.writer_dim, self.attn_dim)
        self.val_k_proj = nn.Linear(self.writer_dim, self.attn_dim)
        self.v_last_norm = nn.LayerNorm(hidden_size)
        self.v_layer_norm = nn.LayerNorm(hidden_size)
        self.v_bidir_norm = nn.LayerNorm(self.writer_dim)

        # Grouped output heads by (suffix, in_features, out_features) + per-layer FiLM
        self._group_specs: list[tuple[str, int, int, list[int]]] = []
        grouped_indices: dict[tuple[str, int, int], list[int]] = defaultdict(list)
        for idx, spec in enumerate(self.target_specs):
            grouped_indices[(spec.suffix, spec.in_features, spec.out_features)].append(idx)

        self.a_heads = nn.ModuleDict()
        self.a_hyper_scales = nn.ParameterDict()
        self.a_log_scales = nn.ParameterDict()
        self.layer_a_scale_deltas = nn.ParameterDict()
        self.b_heads = nn.ModuleDict()
        self.val_last_projs = nn.ModuleDict()
        self.val_layer_projs = nn.ModuleDict()
        self.b_film_gamma = nn.ParameterDict()
        self.b_log_scales = nn.ParameterDict()
        self.b_gates = nn.ModuleDict()
        self.key_ridge_logits = nn.ParameterDict()

        for (sfx, in_feat, out_feat), indices in grouped_indices.items():
            head_key = _sanitize_key(f"{sfx}__{in_feat}x{out_feat}")
            num_grp = len(indices)
            self._group_specs.append((head_key, in_feat, out_feat, indices))

            a_proj = nn.Linear(self.writer_dim, in_feat)
            nn.init.normal_(a_proj.weight, std=writer_cfg.a_init_scale)
            nn.init.zeros_(a_proj.bias)
            self.a_heads[head_key] = a_proj

            self.a_hyper_scales[head_key] = nn.Parameter(
                torch.tensor(0.1, dtype=torch.float32)
            )
            self.a_log_scales[head_key] = nn.Parameter(
                torch.tensor(0.0, dtype=torch.float32)
            )
            self.layer_a_scale_deltas[head_key] = nn.Parameter(
                torch.zeros(1, num_grp, 1, 1, dtype=torch.float32)
            )

            b_proj = nn.Linear(self.writer_dim, out_feat, bias=False)
            nn.init.normal_(b_proj.weight, std=writer_cfg.b_init_scale)
            self.b_heads[head_key] = b_proj

            v_last_proj = nn.Linear(hidden_size, out_feat, bias=False)
            nn.init.normal_(v_last_proj.weight, std=writer_cfg.b_init_scale)
            self.val_last_projs[head_key] = v_last_proj

            v_layer_proj = nn.Linear(hidden_size, out_feat, bias=False)
            nn.init.normal_(v_layer_proj.weight, std=writer_cfg.b_init_scale)
            self.val_layer_projs[head_key] = v_layer_proj

            self.b_film_gamma[head_key] = nn.Parameter(
                torch.zeros(1, num_grp, 1, out_feat, dtype=torch.float32)
            )
            self.b_log_scales[head_key] = nn.Parameter(
                torch.full((1, num_grp, dynamic_rank, 1), math.log(0.10), dtype=torch.float32)
            )
            g_proj = nn.Linear(self.writer_dim, 1)
            nn.init.zeros_(g_proj.weight)
            nn.init.zeros_(g_proj.bias)
            self.b_gates[head_key] = g_proj

            self.key_ridge_logits[head_key] = nn.Parameter(
                torch.tensor(-1.5, dtype=torch.float32)
            )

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
        """Stack input hidden states entering each target module: (B, N_targets, T_c, D)."""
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

    def forward(
        self,
        hidden_states_by_layer: Sequence[torch.Tensor],
        chunk_attention_mask: torch.Tensor,
        prev_memory: Optional[DynamicMemoryState] = None,
        capacity_limit: Optional[int] = None,
        target_inputs: Optional[dict[str, torch.Tensor]] = None,
        is_pure_distractor: Optional[torch.Tensor] = None,
    ) -> DynamicMemoryState:
        """Encode chunk into a compact fixed-rank DynamicMemoryState with latent recurrence."""
        del capacity_limit, is_pure_distractor
        device = self.base_queries.device
        X_in = self._gather_layer_inputs(
            hidden_states_by_layer, target_inputs=target_inputs
        ).to(device=device, dtype=torch.float32)
        batch_size, num_targets, seq_len, _ = X_in.shape

        valid_mask = chunk_attention_mask.to(device=device).bool()
        if not torch.all(valid_mask.any(dim=1)):
            raise ValueError("Every chunk in batch must contain at least one valid token.")

        h_last = hidden_states_by_layer[-1].to(device=device, dtype=torch.float32)
        c_in = self.last_in_proj(self.last_in_norm(h_last))
        c_bidir = self.chunk_bidir_encoder(c_in, src_key_padding_mask=~valid_mask)

        x_feat = self.x_in_proj(self.x_in_norm(X_in))
        tok_feat = self.tok_norm(x_feat + c_bidir.unsqueeze(1))  # (B, N_t, T, D_w)
        tok_flat = tok_feat.reshape(batch_size * num_targets, seq_len, self.writer_dim)

        cond_emb = self.layer_emb(self.target_layer_ids) + self.suffix_emb(
            self.target_suffix_ids
        )  # (N_t, D_w)
        queries = self.base_queries + cond_emb.view(1, num_targets, 1, self.writer_dim)
        slots = queries.expand(batch_size, -1, -1, -1).reshape(
            batch_size * num_targets, self.dynamic_rank, self.writer_dim
        )

        key_padding_mask = (
            (~valid_mask)
            .unsqueeze(1)
            .expand(-1, num_targets, -1)
            .reshape(batch_size * num_targets, seq_len)
        )
        for block in self.perceiver_blocks:
            slots = block(slots, tok_flat, key_padding_mask=key_padding_mask)

        u_t = slots.reshape(batch_size, num_targets, self.dynamic_rank, self.writer_dim)

        has_prev_latent = (
            prev_memory is not None and prev_memory.latent_state is not None
        )
        if has_prev_latent:
            assert prev_memory is not None and prev_memory.latent_state is not None
            s_prev = prev_memory.latent_state.to(device=device, dtype=torch.float32)
            state_pair = torch.cat([s_prev, u_t], dim=-1)
            z_gate = torch.sigmoid(self.state_gate(state_pair))
            s_t = self.out_norm((1.0 - z_gate) * s_prev + z_gate * u_t)
            r_gate = torch.sigmoid(self.retain_gate(torch.cat([s_prev, s_t], dim=-1)))
        else:
            s_t = self.out_norm(u_t)
            r_gate = None

        # Dual-path soft attention pooling over chunk tokens with positional anchors
        pad_mask_4d = ~valid_mask.view(batch_size, 1, 1, seq_len)
        scale_attn = 1.0 / math.sqrt(self.attn_dim)
        valid_counts = valid_mask.sum(dim=1, keepdim=True).float()
        rel_pos = (
            (valid_mask.cumsum(dim=1).float() - 1.0)
            / (valid_counts - 1.0).clamp_min(1.0)
        ).clamp(0.0, 1.0)
        mu = torch.sigmoid(self.pos_logit_mu).view(1, 1, self.dynamic_rank, 1)
        sigma = torch.exp(self.pos_log_sigma.clamp(-2.0, 4.0)).view(
            1, 1, self.dynamic_rank, 1
        )
        pos_bias = -sigma * (
            rel_pos.view(batch_size, 1, 1, seq_len) - mu
        ).square()

        kq = self.key_q_proj(s_t) * scale_attn
        kk = self.key_k_proj(tok_feat)
        k_logits = (torch.matmul(kq, kk.transpose(-1, -2)) + pos_bias).masked_fill(
            pad_mask_4d, -1e9
        )
        key_attn_w = torch.softmax(k_logits, dim=-1)  # (B, N_t, r, T)

        w_norm = F.normalize(key_attn_w, p=2, dim=-1, eps=1e-6)
        gram = torch.matmul(w_norm, w_norm.transpose(-1, -2))  # (B, N_t, r, r)
        off_diag = 1.0 - torch.eye(self.dynamic_rank, device=device, dtype=torch.float32)
        div_denom = max(1, self.dynamic_rank * max(1, self.dynamic_rank - 1))
        attn_diversity_loss = ((gram * off_diag).square().sum(dim=(-2, -1)) / div_denom).mean()

        valid_f = valid_mask.float()
        valid_denom = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        x_in_mean = (
            (X_in * valid_f.view(batch_size, 1, seq_len, 1)).sum(dim=2, keepdim=True)
            / valid_denom.view(batch_size, 1, 1, 1)
        )
        X_in_centered = X_in - x_in_mean
        A_direct = torch.einsum("bnrt,bntd->bnrd", key_attn_w, X_in_centered)

        vq = self.val_q_proj(s_t) * scale_attn
        vk = self.val_k_proj(tok_feat)
        v_logits = (torch.matmul(vq, vk.transpose(-1, -2)) + pos_bias).masked_fill(
            pad_mask_4d, -1e9
        )
        val_attn_w = torch.softmax(v_logits, dim=-1)  # (B, N_t, r, T)

        V_direct_last = self.v_last_norm(
            torch.einsum("bnrt,btd->bnrd", val_attn_w, h_last)
        )
        V_direct_layer = self.v_layer_norm(
            torch.einsum("bnrt,bntd->bnrd", val_attn_w, X_in)
        )
        V_bidir = self.v_bidir_norm(
            torch.einsum("bnrt,btd->bnrd", val_attn_w, c_bidir)
        )

        next_layers: dict[str, DynamicLayerState] = {}
        for head_key, in_feat, _out_feat, indices in self._group_specs:
            idx_tensor = torch.tensor(indices, device=device, dtype=torch.long)
            s_grp = s_t.index_select(1, idx_tensor)
            v_last_grp = V_direct_last.index_select(1, idx_tensor)
            v_layer_grp = V_direct_layer.index_select(1, idx_tensor)
            v_bidir_grp = V_bidir.index_select(1, idx_tensor)

            a_hyp_unit = F.normalize(self.a_heads[head_key](s_grp), p=2, dim=-1, eps=1e-6)
            if in_feat == self.hidden_size:
                a_dir_unit = F.normalize(
                    A_direct.index_select(1, idx_tensor), p=2, dim=-1, eps=1e-6
                )
                a_raw = (
                    a_dir_unit
                    + self.a_hyper_scales[head_key].clamp(-1.0, 1.0) * a_hyp_unit
                )
            else:
                a_raw = a_hyp_unit

            log_scale = (
                self.a_log_scales[head_key].view(1, 1, 1, 1)
                + self.layer_a_scale_deltas[head_key]
            ).clamp(-4.0, 4.0)
            a_scale = torch.exp(log_scale)
            a_unit = F.normalize(a_raw, p=2, dim=-1, eps=1e-6)
            gram_k = torch.matmul(a_unit, a_unit.transpose(-1, -2))
            eye_r = torch.eye(self.dynamic_rank, device=device, dtype=torch.float32).view(
                1, 1, self.dynamic_rank, self.dynamic_rank
            )
            ridge = F.softplus(self.key_ridge_logits[head_key]).view(1, 1, 1, 1) + 0.05
            a_orth = torch.linalg.solve(gram_k + ridge * eye_r, a_unit)
            a_chunk = F.normalize(a_orth, p=2, dim=-1, eps=1e-6) * a_scale

            b_raw = (1.0 + self.b_film_gamma[head_key]) * (
                self.b_heads[head_key](v_bidir_grp)
                + self.val_last_projs[head_key](v_last_grp)
                + self.val_layer_projs[head_key](v_layer_grp)
            )
            b_unit = F.normalize(b_raw, p=2, dim=-1, eps=1e-6)
            b_scale = torch.exp(
                self.b_log_scales[head_key].clamp(math.log(0.01), math.log(2.0))
            )
            b_gate = torch.sigmoid(self.b_gates[head_key](v_bidir_grp))
            b_chunk = (b_unit * b_scale * b_gate).transpose(-1, -2)  # (B, G, out_features, r)

            first_name = self.target_specs[indices[0]].name
            has_prev_weights = (
                r_gate is not None
                and prev_memory is not None
                and first_name in prev_memory.layers
                and prev_memory.layers[first_name].A is not None
            )
            if has_prev_weights:
                assert r_gate is not None and prev_memory is not None
                r_grp = r_gate.index_select(1, idx_tensor)  # (B, G, r, 1)
                prev_A = torch.stack(
                    [
                        prev_memory.layers[self.target_specs[i].name].A.to(
                            device=device, dtype=torch.float32
                        )
                        for i in indices
                    ],
                    dim=1,
                )
                prev_B = torch.stack(
                    [
                        prev_memory.layers[self.target_specs[i].name].B.to(
                            device=device, dtype=torch.float32
                        )
                        for i in indices
                    ],
                    dim=1,
                )
                a_group = F.normalize(
                    r_grp * prev_A + (1.0 - r_grp) * a_chunk, p=2, dim=-1, eps=1e-6
                ) * a_scale
                b_group = r_grp.transpose(-1, -2) * prev_B + b_chunk
            else:
                a_group = a_chunk
                b_group = b_chunk

            for local_i, spec_idx in enumerate(indices):
                spec = self.target_specs[spec_idx]
                next_layers[spec.name] = DynamicLayerState(
                    B=b_group[:, local_i],
                    A=a_group[:, local_i],
                )

        return DynamicMemoryState(
            layers=next_layers,
            latent_state=s_t,
            attn_diversity_loss=attn_diversity_loss,
        )
