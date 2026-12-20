"""lorLLM Continuous v7: Zero-Downtime Hypernetwork Fast + Shadow Bridge + Versioned Slow.

Unifies:
  1. ContinuousLoRALinear : Frozen base + immutable versioned Slow_live + optional Slow_shadow override
                            + double-buffered Fast (Fast_frozen + Fast_active) with dual gates
                            (g_scope * g_mode) and explicit KV-cache version tracking.
  2. FastWriter4B         : Zero-backprop recurrent Perceiver+DirectKV Hypernetwork generating
                            rank-r_fast (A_fast, B_fast) weights in a single forward pass (<20 ms)
                            over the last K layers (`v_proj`, `up_proj`), paired with a bounded
                            LiteralCardStore for exact signatures/error codes.
  3. StratifiedEpisodicBuffer: Oracle-free 24/7 trust-filtered replay + disjoint validation buffer
                            (recent + reservoir + critical/rare + high-loss buckets; never pure FIFO).
  4. ShadowBridge         : Zero-downtime online consolidator. Atomically snapshots Fast_active ->
                            Fast_frozen (keeping it live!), runs thin-QR SVD warm-merge + separated-
                            teacher KL micro-consolidation on Slow_shadow (NEVER mutating Slow_live!),
                            verifies regression/norm/NaN gate, and atomically swaps Slow_live.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import random
import re
from typing import Any, Callable, Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dcm.dual_lora import FastPromptGate, compute_masked_ce_kl_loss


_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
V7_DEFAULT_TARGETS: tuple[str, ...] = ("v_proj", "up_proj")


@dataclass(frozen=True)
class LayerSpec:
    name: str
    layer_idx: int
    suffix: str
    in_features: int
    out_features: int


@dataclass
class FastAdapterBundle:
    """Immutable snapshot of generated Fast LoRA weights across target projections.

    Each tensor has shape:
      A: (B, r_fast, in_features) or (r_fast, in_features)
      B: (B, out_features, r_fast) or (out_features, r_fast)
    """

    weights: dict[str, tuple[torch.Tensor, torch.Tensor]]
    scaling: float = 1.0
    latent_state: Optional[torch.Tensor] = None
    bundle_id: int = 0
    scope_gate: Optional[FastPromptGate] = None
    n_events: int = 0

    def detach_clone(self, device: Optional[torch.device] = None) -> "FastAdapterBundle":
        w_copy: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for k, (a, b) in self.weights.items():
            a_c = a.detach().clone()
            b_c = b.detach().clone()
            if device is not None:
                a_c = a_c.to(device)
                b_c = b_c.to(device)
            w_copy[k] = (a_c, b_c)
        lat = self.latent_state.detach().clone() if self.latent_state is not None else None
        if lat is not None and device is not None:
            lat = lat.to(device)
        return FastAdapterBundle(
            weights=w_copy,
            scaling=self.scaling,
            latent_state=lat,
            bundle_id=self.bundle_id,
            scope_gate=self.scope_gate,
            n_events=self.n_events,
        )

    def frobenius_norm(self) -> float:
        total_sq = 0.0
        with torch.no_grad():
            for a, b in self.weights.values():
                a2 = a[0] if a.dim() == 3 else a
                b2 = b[0] if b.dim() == 3 else b
                aa = a2.float() @ a2.float().t()
                bb = b2.float().t() @ b2.float()
                total_sq += (self.scaling ** 2) * max(0.0, float((aa * bb).sum().item()))
        return math.sqrt(total_sq)


@dataclass
class SlowSnapshot:
    """Immutable versioned Slow LoRA state across all ContinuousLoRALinear layers."""

    weights: dict[str, tuple[torch.Tensor, torch.Tensor]]  # name -> (slow_A, slow_B)
    version: int = 0

    def clone_trainable(self, device: torch.device) -> dict[str, tuple[nn.Parameter, nn.Parameter]]:
        out: dict[str, tuple[nn.Parameter, nn.Parameter]] = {}
        for k, (a, b) in self.weights.items():
            pa = nn.Parameter(a.detach().to(device=device, dtype=torch.float32).clone())
            pb = nn.Parameter(b.detach().to(device=device, dtype=torch.float32).clone())
            out[k] = (pa, pb)
        return out

    def frobenius_norm(self, scaling: float) -> float:
        total_sq = 0.0
        with torch.no_grad():
            for a, b in self.weights.values():
                aa = a.float() @ a.float().t()
                bb = b.float().t() @ b.float()
                total_sq += (scaling ** 2) * max(0.0, float((aa * bb).sum().item()))
        return math.sqrt(total_sq)


@dataclass
class AdapterVersionGuard:
    """Tracks live adapter version to detect when prefix KV-cache must be refreshed."""

    current_version: tuple[int, int, int] = (0, 0, 0)  # (slow_ver, frozen_fast_id, active_fast_id)
    cache_hits: int = 0
    cache_invalidations: int = 0
    last_seen_version: Optional[tuple[int, int, int]] = None

    def check_or_invalidate(self, version: tuple[int, int, int]) -> bool:
        """Returns True if prefix KV-cache is still valid for `version`, False if refreshed."""
        self.current_version = version
        if self.last_seen_version is None or self.last_seen_version != version:
            if self.last_seen_version is not None:
                self.cache_invalidations += 1
            self.last_seen_version = version
            return False
        self.cache_hits += 1
        return True


def _apply_lora_term(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scaling: float,
    gate: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    """Compute gate * scaling * (x @ A^T @ B^T) supporting both unbatched (r,D) and batched (B,r,D) LoRA."""
    if isinstance(gate, (int, float)) and float(gate) == 0.0:
        return torch.zeros(
            (*x.shape[:-1], b.shape[-2]), device=x.device, dtype=x.dtype
        )

    x_f = x.to(a.dtype)
    if a.dim() == 2:
        h = F.linear(x_f, a)
        d = F.linear(h, b) * float(scaling)
    elif a.dim() == 3:
        # Batched per-example hypernetwork weights: a=(B, r, D_in), b=(B, D_out, r)
        if x_f.dim() == 2:
            h = torch.bmm(a, x_f.unsqueeze(-1)).squeeze(-1)  # (B, r)
            d = torch.bmm(b, h.unsqueeze(-1)).squeeze(-1) * float(scaling)
        else:
            # x_f: (B, T, D_in)
            h = torch.einsum("btd,brd->btr", x_f, a)
            d = torch.einsum("btr,bor->bto", h, b) * float(scaling)
    else:
        raise ValueError(f"Unexpected LoRA A rank: {a.shape}")

    if isinstance(gate, torch.Tensor):
        g = gate.view(-1, *([1] * (d.dim() - 1))) if gate.dim() == 1 else gate
        d = d * g.to(device=d.device, dtype=d.dtype)
    else:
        d = d * float(gate)
    return d.to(x.dtype)


class ContinuousLoRALinear(nn.Module):
    """Frozen linear projection + immutable versioned Slow + double-buffered gated Fast.

    Never mutates live Slow weights during shadow consolidation: ShadowBridge passes explicit
    `slow_override` tensors (Slow_shadow or frozen teacher Slow_live) while live inference reads
    its own immutable `(slow_A, slow_B)` snapshot.
    """

    def __init__(
        self,
        base: nn.Linear,
        r_slow: int = 12,
        alpha_slow: float = 24.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(base)}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r_slow = int(r_slow)
        self.alpha_slow = float(alpha_slow)
        self.slow_scaling = self.alpha_slow / float(self.r_slow)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()

        device = base.weight.device
        # Immutable live Slow buffers (swapped atomically by ShadowBridge)
        self.register_buffer(
            "slow_A", torch.empty((self.r_slow, self.in_features), device=device, dtype=torch.float32)
        )
        self.register_buffer(
            "slow_B", torch.zeros((self.out_features, self.r_slow), device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.slow_A, a=math.sqrt(5))
        self.slow_version: int = 0

        # Per-forward execution bindings (never mutate slow_A/slow_B!)
        self.slow_enabled: bool = True
        self.slow_override: Optional[tuple[torch.Tensor, torch.Tensor]] = None

        self.fast_frozen: Optional[tuple[torch.Tensor, torch.Tensor, float]] = None
        self.fast_active: Optional[tuple[torch.Tensor, torch.Tensor, float]] = None
        self.g_scope_frozen: float | torch.Tensor = 1.0
        self.g_scope_active: float | torch.Tensor = 1.0
        self.g_mode: float | torch.Tensor = 1.0

    def commit_slow_atomic(self, new_a: torch.Tensor, new_b: torch.Tensor, new_version: int) -> None:
        """Atomically publish a validated Slow_shadow candidate into live buffers."""
        with torch.no_grad():
            self.slow_A = new_a.detach().to(device=self.slow_A.device, dtype=torch.float32).clone()
            self.slow_B = new_b.detach().to(device=self.slow_B.device, dtype=torch.float32).clone()
            self.slow_version = int(new_version)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        hx = self.dropout(x)

        if self.slow_enabled:
            sa, sb = self.slow_override if self.slow_override is not None else (self.slow_A, self.slow_B)
            out = out + _apply_lora_term(hx, sa, sb, self.slow_scaling, 1.0)

        if self.fast_frozen is not None:
            fa, fb, fs = self.fast_frozen
            g_eff = self._combine_gates(self.g_scope_frozen, self.g_mode)
            out = out + _apply_lora_term(hx, fa, fb, fs, g_eff)

        if self.fast_active is not None:
            fa, fb, fs = self.fast_active
            g_eff = self._combine_gates(self.g_scope_active, self.g_mode)
            out = out + _apply_lora_term(hx, fa, fb, fs, g_eff)

        return out

    @staticmethod
    def _combine_gates(g1: float | torch.Tensor, g2: float | torch.Tensor) -> float | torch.Tensor:
        if isinstance(g1, torch.Tensor) or isinstance(g2, torch.Tensor):
            return g1 * g2
        return float(g1) * float(g2)


def inject_continuous_lora(
    model: nn.Module,
    r_slow: int = 12,
    alpha_slow: float = 24.0,
    last_n_layers: int = 8,
    targets: Iterable[str] = V7_DEFAULT_TARGETS,
    dropout: float = 0.0,
) -> tuple[list[tuple[str, ContinuousLoRALinear]], list[LayerSpec]]:
    """Wrap target linear projections in the last `last_n_layers` with ContinuousLoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)

    target_set = set(targets)
    candidates: list[tuple[int, str, nn.Module, str, nn.Linear]] = []
    max_layer = -1

    for full_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_set and isinstance(child, nn.Linear):
                key = f"{full_name}.{child_name}" if full_name else child_name
                m = _LAYER_IDX_RE.search(key)
                layer_idx = int(m.group(1)) if m else -1
                max_layer = max(max_layer, layer_idx)
                candidates.append((layer_idx, key, module, child_name, child))

    if not candidates:
        raise RuntimeError(f"No Linear layers matched {sorted(target_set)}")

    min_layer = (max_layer - last_n_layers + 1) if (max_layer >= 0 and last_n_layers > 0) else -1
    wrapped: list[tuple[str, ContinuousLoRALinear]] = []
    specs: list[LayerSpec] = []

    for layer_idx, key, module, child_name, child in candidates:
        if layer_idx >= min_layer:
            wrapper = ContinuousLoRALinear(child, r_slow=r_slow, alpha_slow=alpha_slow, dropout=dropout)
            setattr(module, child_name, wrapper)
            wrapped.append((key, wrapper))
            specs.append(
                LayerSpec(
                    name=key,
                    layer_idx=layer_idx,
                    suffix=child_name,
                    in_features=child.in_features,
                    out_features=child.out_features,
                )
            )

    if not wrapped:
        raise RuntimeError(f"No projections selected with last_n_layers={last_n_layers}")
    return wrapped, specs


def unwrap_continuous_lora(model: nn.Module) -> int:
    restored = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, ContinuousLoRALinear):
                setattr(module, child_name, child.base)
                restored += 1
    for p in model.parameters():
        p.requires_grad_(False)
    return restored


def export_slow_snapshot(wrapped: Sequence[tuple[str, ContinuousLoRALinear]]) -> SlowSnapshot:
    ver = wrapped[0][1].slow_version if wrapped else 0
    return SlowSnapshot(
        weights={
            name: (m.slow_A.detach().cpu().clone(), m.slow_B.detach().cpu().clone())
            for name, m in wrapped
        },
        version=ver,
    )


def bind_execution_state(
    wrapped: Sequence[tuple[str, ContinuousLoRALinear]],
    slow_enabled: bool = True,
    slow_override: Optional[dict[str, tuple[torch.Tensor, torch.Tensor]]] = None,
    fast_frozen: Optional[FastAdapterBundle] = None,
    fast_active: Optional[FastAdapterBundle] = None,
    g_scope_frozen: float | torch.Tensor = 1.0,
    g_scope_active: float | torch.Tensor = 1.0,
    g_mode: float | torch.Tensor = 1.0,
) -> None:
    """Explicitly bind immutable per-forward adapter references (zero mutation of Slow_live!)."""
    for name, m in wrapped:
        m.slow_enabled = slow_enabled
        m.slow_override = slow_override[name] if (slow_override is not None and name in slow_override) else None
        if fast_frozen is not None and name in fast_frozen.weights:
            fa, fb = fast_frozen.weights[name]
            m.fast_frozen = (fa, fb, fast_frozen.scaling)
        else:
            m.fast_frozen = None
        if fast_active is not None and name in fast_active.weights:
            fa, fb = fast_active.weights[name]
            m.fast_active = (fa, fb, fast_active.scaling)
        else:
            m.fast_active = None
        m.g_scope_frozen = g_scope_frozen
        m.g_scope_active = g_scope_active
        m.g_mode = g_mode


# =============================================================================
# 2. FastWriter4B — Zero-Backprop Recurrent Hypernetwork Writer (Qwen3-4B)
# =============================================================================
class _SlotBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.cq = nn.LayerNorm(dim)
        self.ckv = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cfn = nn.LayerNorm(dim)
        self.cff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.sq = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.sfn = nn.LayerNorm(dim)
        self.sff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(
        self,
        slots: torch.Tensor,
        tok_feat: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        out, _ = self.cross(
            query=self.cq(slots),
            key=self.ckv(tok_feat),
            value=self.ckv(tok_feat),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        slots = slots + out
        slots = slots + self.cff(self.cfn(slots))
        s_out, _ = self.self_attn(
            query=self.sq(slots),
            key=self.sq(slots),
            value=self.sq(slots),
            need_weights=False,
        )
        slots = slots + s_out
        slots = slots + self.sff(self.sfn(slots))
        return slots


class FastWriter4B(nn.Module):
    """Lightweight (~5M param) zero-backprop recurrent Hypernetwork for Qwen3-4B Fast LoRA.

    Maps frozen base-model hidden states of live events (PRs, user rules, verified tool outputs)
    to low-rank Fast LoRA weights (A_fast, B_fast) in a single forward pass with GRU-style
    latent recurrence across sequential events in a session.
    """

    def __init__(
        self,
        hidden_size: int,
        num_model_layers: int,
        target_specs: Sequence[LayerSpec],
        r_fast: int = 6,
        writer_dim: int = 192,
        num_heads: int = 4,
        num_blocks: int = 2,
        dropout: float = 0.05,
        init_b_scale: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_model_layers = int(num_model_layers)
        self.target_specs = list(target_specs)
        self.r_fast = int(r_fast)
        self.writer_dim = int(writer_dim)
        self.attn_dim = 64

        unique_suffixes = sorted({s.suffix for s in self.target_specs})
        self.suffix_to_id = {s: i for i, s in enumerate(unique_suffixes)}

        # Shared bidirectional context encoder over last-layer frozen hidden states
        self.in_norm = nn.LayerNorm(self.hidden_size)
        self.in_proj = nn.Linear(self.hidden_size, self.writer_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.writer_dim,
            nhead=num_heads,
            dim_feedforward=self.writer_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.ctx_encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)

        # Orthogonal Perceiver slot queries conditioned on (layer_idx, suffix)
        q_init = torch.empty(self.r_fast, self.writer_dim, dtype=torch.float32)
        nn.init.orthogonal_(q_init)
        self.base_queries = nn.Parameter(q_init.view(1, 1, self.r_fast, self.writer_dim))
        self.layer_emb = nn.Embedding(self.num_model_layers + 1, self.writer_dim)
        self.suffix_emb = nn.Embedding(len(unique_suffixes), self.writer_dim)
        nn.init.normal_(self.layer_emb.weight, std=0.02)
        nn.init.normal_(self.suffix_emb.weight, std=0.02)

        self.blocks = nn.ModuleList(
            [_SlotBlock(self.writer_dim, num_heads, dropout) for _ in range(num_blocks)]
        )

        # Recurrent latent accumulator across streaming events in a live session
        self.state_gate = nn.Linear(self.writer_dim * 2, self.writer_dim)
        nn.init.zeros_(self.state_gate.weight)
        nn.init.constant_(self.state_gate.bias, 0.0)
        self.slot_norm = nn.LayerNorm(self.writer_dim)

        # Attention pooling for DirectKV key extraction from layer inputs
        self.key_q = nn.Linear(self.writer_dim, self.attn_dim)
        self.key_k = nn.Linear(self.writer_dim, self.attn_dim)

        # Grouped output heads by (suffix, in_features, out_features)
        self._groups: list[tuple[str, int, int, list[int]]] = []
        grouped: dict[tuple[str, int, int], list[int]] = defaultdict(list)
        for idx, spec in enumerate(self.target_specs):
            grouped[(spec.suffix, spec.in_features, spec.out_features)].append(idx)

        self.a_heads = nn.ModuleDict()
        self.a_direct_mix = nn.ParameterDict()
        self.a_log_scale = nn.ParameterDict()
        self.key_ridge = nn.ParameterDict()

        self.b_heads = nn.ModuleDict()
        self.b_film = nn.ParameterDict()
        self.b_log_scale = nn.ParameterDict()
        self.b_gate = nn.ModuleDict()

        for (sfx, in_f, out_f), idxs in grouped.items():
            gk = f"{sfx}__{in_f}x{out_f}"
            self._groups.append((gk, in_f, out_f, idxs))
            n_g = len(idxs)

            ah = nn.Linear(self.writer_dim, in_f)
            nn.init.normal_(ah.weight, std=0.02)
            nn.init.zeros_(ah.bias)
            self.a_heads[gk] = ah
            self.a_direct_mix[gk] = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
            self.a_log_scale[gk] = nn.Parameter(torch.zeros(1, n_g, 1, 1, dtype=torch.float32))
            self.key_ridge[gk] = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))

            bh = nn.Linear(self.writer_dim, out_f, bias=False)
            nn.init.normal_(bh.weight, std=0.02)
            self.b_heads[gk] = bh
            self.b_film[gk] = nn.Parameter(torch.zeros(1, n_g, 1, out_f, dtype=torch.float32))
            self.b_log_scale[gk] = nn.Parameter(
                torch.full((1, n_g, self.r_fast, 1), math.log(init_b_scale), dtype=torch.float32)
            )
            bg = nn.Linear(self.writer_dim, 1)
            nn.init.zeros_(bg.weight)
            nn.init.constant_(bg.bias, -0.5)  # starts gentle, opens smoothly during meta-training
            self.b_gate[gk] = bg

        layer_ids = [
            s.layer_idx + 1 if 0 <= s.layer_idx < self.num_model_layers else 0
            for s in self.target_specs
        ]
        suffix_ids = [self.suffix_to_id[s.suffix] for s in self.target_specs]
        self.register_buffer("target_layer_ids", torch.tensor(layer_ids, dtype=torch.long), persistent=False)
        self.register_buffer("target_suffix_ids", torch.tensor(suffix_ids, dtype=torch.long), persistent=False)

    def encode_event(
        self,
        hidden_states: Sequence[torch.Tensor],
        attention_mask: torch.Tensor,
        prev_bundle: Optional[FastAdapterBundle] = None,
        bundle_id: int = 1,
    ) -> FastAdapterBundle:
        """Single forward pass: update recurrent slot latents and emit Fast LoRA (A_fast, B_fast)."""
        device = self.base_queries.device
        h_last = hidden_states[-1].to(device=device, dtype=torch.float32)  # (B, T, D)
        bsz, seq_len, _ = h_last.shape
        valid = attention_mask.to(device=device).bool()
        n_targets = len(self.target_specs)

        tok_feat = self.ctx_encoder(
            self.in_proj(self.in_norm(h_last)),
            src_key_padding_mask=~valid,
        )  # (B, T, D_w)

        cond = self.layer_emb(self.target_layer_ids) + self.suffix_emb(self.target_suffix_ids)  # (N_t, D_w)
        slots = (
            self.base_queries + cond.view(1, n_targets, 1, self.writer_dim)
        ).expand(bsz, -1, -1, -1).reshape(bsz * n_targets, self.r_fast, self.writer_dim)

        tok_rep = tok_feat.unsqueeze(1).expand(-1, n_targets, -1, -1).reshape(
            bsz * n_targets, seq_len, self.writer_dim
        )
        pad_rep = (~valid).unsqueeze(1).expand(-1, n_targets, -1).reshape(bsz * n_targets, seq_len)

        for blk in self.blocks:
            slots = blk(slots, tok_rep, key_padding_mask=pad_rep)

        u_t = slots.reshape(bsz, n_targets, self.r_fast, self.writer_dim)
        if prev_bundle is not None and prev_bundle.latent_state is not None:
            s_prev = prev_bundle.latent_state.to(device=device, dtype=torch.float32)
            z = torch.sigmoid(self.state_gate(torch.cat([s_prev, u_t], dim=-1)))
            s_t = self.slot_norm((1.0 - z) * s_prev + z * u_t)
            n_ev = prev_bundle.n_events + 1
        else:
            s_t = self.slot_norm(u_t)
            n_ev = 1

        # DirectKV attention weights over valid chunk tokens
        kq = self.key_q(s_t) * (1.0 / math.sqrt(self.attn_dim))  # (B, N_t, r, d_a)
        kk = self.key_k(tok_feat)  # (B, T, d_a)
        k_logits = torch.einsum("bnrd,btd->bnrt", kq, kk).masked_fill(
            (~valid).view(bsz, 1, 1, seq_len), -1e9
        )
        k_attn = torch.softmax(k_logits, dim=-1)  # (B, N_t, r, T)

        # Gather centered layer inputs for DirectKV keys
        num_hs = len(hidden_states)
        valid_f = valid.float()
        denom = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        layer_inputs: list[torch.Tensor] = []
        for spec in self.target_specs:
            h_l = hidden_states[spec.layer_idx] if (0 <= spec.layer_idx < num_hs) else hidden_states[-1]
            h_l = h_l.to(device=device, dtype=torch.float32)
            mean_l = (h_l * valid_f.unsqueeze(-1)).sum(dim=1, keepdim=True) / denom.unsqueeze(-1)
            layer_inputs.append(h_l - mean_l)
        x_centered = torch.stack(layer_inputs, dim=1)  # (B, N_t, T, D)
        a_direct_all = torch.einsum("bnrt,bntd->bnrd", k_attn, x_centered)  # (B, N_t, r, D)

        weights: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        eye_r = torch.eye(self.r_fast, device=device, dtype=torch.float32).view(1, 1, self.r_fast, self.r_fast)

        for gk, in_f, _out_f, idxs in self._groups:
            idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
            s_grp = s_t.index_select(1, idx_t)  # (B, G, r, D_w)

            a_hyp = F.normalize(self.a_heads[gk](s_grp), p=2, dim=-1, eps=1e-6)
            if in_f == self.hidden_size:
                a_dir = F.normalize(a_direct_all.index_select(1, idx_t), p=2, dim=-1, eps=1e-6)
                mix = torch.sigmoid(self.a_direct_mix[gk])
                a_raw = mix * a_dir + (1.0 - mix) * a_hyp
            else:
                a_raw = a_hyp

            a_unit = F.normalize(a_raw, p=2, dim=-1, eps=1e-6)
            gram = torch.matmul(a_unit, a_unit.transpose(-1, -2))
            ridge = F.softplus(self.key_ridge[gk]) + 0.05
            a_orth = torch.linalg.solve(gram + ridge * eye_r, a_unit)
            a_scale = torch.exp(self.a_log_scale[gk].clamp(-2.5, 2.5))
            a_grp = F.normalize(a_orth, p=2, dim=-1, eps=1e-6) * a_scale

            b_raw = (1.0 + self.b_film[gk]) * self.b_heads[gk](s_grp)
            b_unit = F.normalize(b_raw, p=2, dim=-1, eps=1e-6)
            b_scale = torch.exp(self.b_log_scale[gk].clamp(math.log(0.005), math.log(1.5)))
            b_g = torch.sigmoid(self.b_gate[gk](s_grp))
            b_grp = (b_unit * b_scale * b_g).transpose(-1, -2)  # (B, G, out_f, r)

            for loc_i, spec_i in enumerate(idxs):
                spec = self.target_specs[spec_i]
                weights[spec.name] = (a_grp[:, loc_i], b_grp[:, loc_i])

        return FastAdapterBundle(
            weights=weights,
            scaling=1.0,
            latent_state=s_t,
            bundle_id=bundle_id,
            n_events=n_ev,
        )


# =============================================================================
# 3. LiteralCardStore & StratifiedEpisodicBuffer (24/7 Oracle-Free)
# =============================================================================
@dataclass
class LiteralCard:
    event_id: str
    scope_tag: str
    text: str  # bounded exact signature / error prefix / literal facts


class LiteralCardStore:
    """Bounded exact provenance cards linked to Fast slots so literal tokens are never blurred."""

    def __init__(self, max_cards: int = 32, max_chars_per_card: int = 240) -> None:
        self.max_cards = int(max_cards)
        self.max_chars_per_card = int(max_chars_per_card)
        self.cards: list[LiteralCard] = []

    def upsert(self, event_id: str, scope_tag: str, text: str) -> None:
        trimmed = text.strip()[: self.max_chars_per_card]
        self.cards = [c for c in self.cards if c.event_id != event_id]
        self.cards.append(LiteralCard(event_id=event_id, scope_tag=scope_tag, text=trimmed))
        if len(self.cards) > self.max_cards:
            self.cards = self.cards[-self.max_cards :]

    def retrieve(self, query: str, top_k: int = 3) -> list[LiteralCard]:
        q_toks = set(re.findall(r"[a-zA-Z0-9_]+", query.lower()))
        if not q_toks or not self.cards:
            return self.cards[-top_k:]
        scored: list[tuple[float, int, LiteralCard]] = []
        for idx, card in enumerate(self.cards):
            c_toks = set(re.findall(r"[a-zA-Z0-9_]+", f"{card.scope_tag} {card.text}".lower()))
            overlap = len(q_toks & c_toks) / max(1.0, math.sqrt(len(c_toks)))
            recency = 0.05 * (idx / max(1, len(self.cards)))
            scored.append((overlap + recency, idx, card))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [c for _, _, c in scored[:top_k]]


TRUSTED_EVENT_SOURCES = frozenset({"user_correction", "accepted_pr", "passing_test", "verified_tool"})
QUARANTINED_EVENT_SOURCES = frozenset({"unverified_model_output", "untrusted_log"})


@dataclass
class EpisodicRecord:
    event_id: str
    source: str
    world_or_scope: str
    tokenized_sft: dict[str, Any]
    prompt_text: str
    is_critical: bool = False
    loss_score: float = 0.0
    step_seen: int = 0


class StratifiedEpisodicBuffer:
    """Bounded 24/7 trust-filtered episodic replay + strictly disjoint validation buffer.

    Never pure FIFO: preserves early-hour skills alongside recent events via 4 buckets:
      - recent        (25%)
      - reservoir     (37.5% — uniform Vitter reservoir across entire 24h stream!)
      - critical_rare (25%)
      - high_loss     (12.5% — highest forgetting-risk examples)
    """

    def __init__(
        self,
        max_replay: int = 512,
        max_val: int = 64,
        val_fraction: float = 0.12,
        seed: int = 42,
    ) -> None:
        self.max_replay = int(max_replay)
        self.max_val = int(max_val)
        self.val_fraction = float(val_fraction)
        self.rng = random.Random(seed)

        self.cap_recent = max(1, int(round(max_replay * 0.25)))
        self.cap_reservoir = max(1, int(round(max_replay * 0.375)))
        self.cap_critical = max(1, int(round(max_replay * 0.25)))
        self.cap_high_loss = max(1, max_replay - self.cap_recent - self.cap_reservoir - self.cap_critical)

        self.recent: list[EpisodicRecord] = []
        self.reservoir: list[EpisodicRecord] = []
        self.critical: list[EpisodicRecord] = []
        self.high_loss: list[EpisodicRecord] = []
        self.val_records: list[EpisodicRecord] = []

        self.total_accepted: int = 0
        self.total_quarantined: int = 0
        self._val_ids: set[str] = set()

    def accept_event(self, record: EpisodicRecord) -> str:
        """Filter untrusted events and route trusted ones into either disjoint val or replay buckets."""
        if record.source not in TRUSTED_EVENT_SOURCES:
            self.total_quarantined += 1
            return "quarantined"

        self.total_accepted += 1
        # Route a small disjoint fraction into isolated rollback-validation set (never used in replay!)
        should_val = (
            self.max_val > 0
            and (len(self.val_records) < min(8, self.max_val) or self.rng.random() < self.val_fraction)
            and record.event_id not in self._val_ids
        )
        if should_val:
            if len(self.val_records) < self.max_val:
                self.val_records.append(record)
                self._val_ids.add(record.event_id)
            else:
                j = self.rng.randint(0, self.total_accepted - 1)
                if j < self.max_val:
                    old = self.val_records[j]
                    self._val_ids.discard(old.event_id)
                    self.val_records[j] = record
                    self._val_ids.add(record.event_id)
            return "val"

        # 1) Recent ring
        self.recent.append(record)
        if len(self.recent) > self.cap_recent:
            self.recent = self.recent[-self.cap_recent :]

        # 2) Uniform reservoir across all history (prevents 24h FIFO wipeout!)
        if len(self.reservoir) < self.cap_reservoir:
            self.reservoir.append(record)
        else:
            j = self.rng.randint(0, self.total_accepted - 1)
            if j < self.cap_reservoir:
                self.reservoir[j] = record

        # 3) Critical / rare bucket
        if record.is_critical:
            if len(self.critical) < self.cap_critical:
                self.critical.append(record)
            else:
                j = self.rng.randint(0, len(self.critical) - 1)
                self.critical[j] = record

        # 4) High-loss / forgetting-risk bucket
        if len(self.high_loss) < self.cap_high_loss:
            self.high_loss.append(record)
        else:
            min_i = min(range(len(self.high_loss)), key=lambda i: self.high_loss[i].loss_score)
            if record.loss_score >= self.high_loss[min_i].loss_score:
                self.high_loss[min_i] = record

        return "replay"

    def all_replay_unique(self) -> list[EpisodicRecord]:
        seen: dict[str, EpisodicRecord] = {}
        for bucket in (self.recent, self.reservoir, self.critical, self.high_loss):
            for rec in bucket:
                if rec.event_id not in self._val_ids:
                    seen[rec.event_id] = rec
        return list(seen.values())

    def sample_replay(self, n: int) -> list[EpisodicRecord]:
        pool = self.all_replay_unique()
        if not pool:
            return []
        if len(pool) >= n:
            return self.rng.sample(pool, n)
        return [self.rng.choice(pool) for _ in range(n)]

    def stats(self) -> dict[str, int]:
        return {
            "replay_unique": len(self.all_replay_unique()),
            "val_count": len(self.val_records),
            "total_accepted": self.total_accepted,
            "total_quarantined": self.total_quarantined,
        }


# =============================================================================
# 4. ShadowBridge — Zero-Downtime Double-Buffered Online Consolidator
# =============================================================================
def _svd_merge_pair(
    slow_a: torch.Tensor,
    slow_b: torch.Tensor,
    slow_scaling: float,
    fast_a: torch.Tensor,
    fast_b: torch.Tensor,
    fast_scaling: float,
    r_slow: int,
    gamma: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Exact thin-QR truncated rank-r_slow SVD merge of (Slow + gamma * Fast)."""
    with torch.no_grad():
        fa = fast_a[0] if fast_a.dim() == 3 else fast_a
        fb = fast_b[0] if fast_b.dim() == 3 else fast_b
        b_cat = torch.cat(
            [
                slow_b.detach().float() * float(slow_scaling),
                fb.detach().float() * (float(gamma) * float(fast_scaling)),
            ],
            dim=1,
        )
        a_cat = torch.cat([slow_a.detach().float(), fa.detach().float()], dim=0)

        q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
        q_a, r_a = torch.linalg.qr(a_cat.t(), mode="reduced")
        m_small = r_b @ r_a.t()
        u_m, s_m, vh_m = torch.linalg.svd(m_small, full_matrices=False)

        total_sq = float((s_m * s_m).sum().item())
        k = min(int(r_slow), int(s_m.shape[0]))
        kept_sq = float((s_m[:k] * s_m[:k]).sum().item())
        rel_err = math.sqrt(max(0.0, total_sq - kept_sq)) / math.sqrt(total_sq) if total_sq > 1e-12 else 0.0

        s_keep = s_m[:k]
        u_r = u_m[:, :k]
        vh_r = vh_m[:k, :]

        new_b = torch.zeros_like(slow_b, dtype=torch.float32)
        new_a = torch.empty_like(slow_a, dtype=torch.float32)
        nn.init.kaiming_uniform_(new_a, a=math.sqrt(5))

        active = s_keep > 1e-8
        n_active = int(active.sum().item())
        if n_active > 0:
            sqrt_s = torch.sqrt(s_keep[:n_active])
            inv_sqrt_scale = 1.0 / math.sqrt(max(float(slow_scaling), 1e-8))
            new_b[:, :n_active] = ((q_b @ u_r[:, :n_active]) * sqrt_s.unsqueeze(0)) * inv_sqrt_scale
            new_a[:n_active, :] = (sqrt_s.unsqueeze(1) * (vh_r[:n_active, :] @ q_a.t())) * inv_sqrt_scale

        return new_a, new_b, rel_err


def project_fast_bundle_orthogonal_to_slow(
    bundle: FastAdapterBundle,
    wrapped: Sequence[tuple[str, ContinuousLoRALinear]],
    svd_tol: float = 1e-5,
) -> FastAdapterBundle:
    """Re-project Fast_active orthogonal to newly committed Slow_live to prevent double application."""
    out_w: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for name, m in wrapped:
            if name not in bundle.weights:
                continue
            fa, fb = bundle.weights[name]
            fa_c = fa.detach().clone()
            fb_c = fb.detach().clone()

            sb_norm = float(m.slow_B.float().norm().item())
            if sb_norm > 1e-6:
                u_in, s_in, _ = torch.linalg.svd(m.slow_A.detach().float().t(), full_matrices=False)
                keep_in = s_in > svd_tol
                if bool(keep_in.any()):
                    q_in = u_in[:, keep_in].to(device=fa_c.device, dtype=fa_c.dtype)
                    fa_c = fa_c - (fa_c @ q_in) @ q_in.t()

                u_out, s_out, _ = torch.linalg.svd(m.slow_B.detach().float(), full_matrices=False)
                keep_out = s_out > svd_tol
                if bool(keep_out.any()):
                    q_out = u_out[:, keep_out].to(device=fb_c.device, dtype=fb_c.dtype)
                    if fb_c.dim() == 2:
                        fb_c = fb_c - q_out @ (q_out.t() @ fb_c)
                    else:
                        fb_c = fb_c - torch.einsum("ok,bkr->bor", q_out, torch.einsum("ok,bor->bkr", q_out, fb_c))

            out_w[name] = (fa_c, fb_c)

    return FastAdapterBundle(
        weights=out_w,
        scaling=bundle.scaling,
        latent_state=bundle.latent_state,
        bundle_id=bundle.bundle_id,
        scope_gate=bundle.scope_gate,
        n_events=bundle.n_events,
    )


@dataclass
class BridgeCommitReport:
    committed: bool
    reason: str
    new_slow_version: int
    svd_mean_trunc_err: float
    ce_start: float
    ce_end: float
    kl_new_end: float
    kl_replay_end: float
    val_loss_before: Optional[float]
    val_loss_after: Optional[float]
    steps_run: int


class ShadowBridge:
    """Zero-downtime online consolidator transferring Fast_frozen -> Slow_live via Slow_shadow."""

    def __init__(
        self,
        wrapped: list[tuple[str, ContinuousLoRALinear]],
        svd_gamma: float = 0.0,
        micro_steps: int = 8,
        lr: float = 2e-4,
        kl_weight_new: float = 0.3,
        kl_weight_replay: float = 0.5,
        temperature: float = 1.0,
        max_val_loss_regression: float = 0.35,
        max_slow_norm: float = 25.0,
        grad_clip: float = 1.0,
    ) -> None:
        self.wrapped = wrapped
        self.svd_gamma = float(svd_gamma)
        self.micro_steps = int(micro_steps)
        self.lr = float(lr)
        self.kl_weight_new = float(kl_weight_new)
        self.kl_weight_replay = float(kl_weight_replay)
        self.temperature = float(temperature)
        self.max_val_loss_regression = float(max_val_loss_regression)
        self.max_slow_norm = float(max_slow_norm)
        self.grad_clip = float(grad_clip)

        self.commits_accepted: int = 0
        self.commits_rejected: int = 0

    @torch.no_grad()
    def _eval_paired_val_loss(
        self,
        model: nn.Module,
        val_batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        slow_override: Optional[dict[str, tuple[torch.Tensor, torch.Tensor]]],
    ) -> Optional[float]:
        if not val_batches:
            return None
        bind_execution_state(
            self.wrapped,
            slow_enabled=True,
            slow_override=slow_override,
            fast_frozen=None,
            fast_active=None,
        )
        model.eval()
        losses: list[float] = []
        for input_ids, attention_mask, labels in val_batches:
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            _, ce_v, _ = compute_masked_ce_kl_loss(logits, None, labels, kl_weight=0.0)
            losses.append(ce_v)
        return sum(losses) / max(1, len(losses))

    def consolidate_snapshot(
        self,
        model: nn.Module,
        fast_frozen: FastAdapterBundle,
        new_batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        replay_batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        val_batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        device: torch.device,
        guard: Optional[AdapterVersionGuard] = None,
    ) -> BridgeCommitReport:
        """Run isolated Slow_shadow consolidation without ever mutating Slow_live until atomic commit."""
        live_ver = self.wrapped[0][1].slow_version if self.wrapped else 0
        if not new_batches:
            return BridgeCommitReport(
                committed=False,
                reason="no_verified_new_batches",
                new_slow_version=live_ver,
                svd_mean_trunc_err=0.0,
                ce_start=0.0,
                ce_end=0.0,
                kl_new_end=0.0,
                kl_replay_end=0.0,
                val_loss_before=None,
                val_loss_after=None,
                steps_run=0,
            )

        # 1) Create isolated trainable Slow_shadow via exact thin-QR SVD warm-merge (Slow_live untouched!)
        shadow_params_map: dict[str, tuple[nn.Parameter, nn.Parameter]] = {}
        shadow_params_list: list[nn.Parameter] = []
        trunc_errs: list[float] = []

        for name, m in self.wrapped:
            if self.svd_gamma > 0.0 and name in fast_frozen.weights:
                fa, fb = fast_frozen.weights[name]
                na, nb, err = _svd_merge_pair(
                    slow_a=m.slow_A,
                    slow_b=m.slow_B,
                    slow_scaling=m.slow_scaling,
                    fast_a=fa,
                    fast_b=fb,
                    fast_scaling=fast_frozen.scaling,
                    r_slow=m.r_slow,
                    gamma=self.svd_gamma,
                )
                trunc_errs.append(err)
            else:
                na = m.slow_A.detach().float().clone()
                nb = m.slow_B.detach().float().clone()
            pa = nn.Parameter(na.to(device=device, dtype=torch.float32))
            pb = nn.Parameter(nb.to(device=device, dtype=torch.float32))
            shadow_params_map[name] = (pa, pb)
            shadow_params_list.extend([pa, pb])

        mean_trunc = sum(trunc_errs) / max(1, len(trunc_errs))

        # Baseline validation loss on immutable Slow_live
        val_before = self._eval_paired_val_loss(model, val_batches, slow_override=None)

        # 2) Micro-consolidation on Slow_shadow with Separated Frozen Teachers:
        #    New batches    -> Teacher = Base + Slow_live + Fast_frozen
        #    Replay batches -> Teacher = Base + Slow_live (Fast OFF!)
        #    Student        -> Base + Slow_shadow (Fast OFF!)
        optimizer = torch.optim.AdamW(shadow_params_list, lr=self.lr, weight_decay=0.01)
        ce_hist: list[float] = []
        kl_new_hist: list[float] = []
        kl_rep_hist: list[float] = []

        for step in range(self.micro_steps):
            optimizer.zero_grad(set_to_none=True)
            total_sub = 1 + (1 if replay_batches else 0)

            # (a) New verified batch — Teacher = Base + Fast_frozen ONLY (prevents double-counting Slow+Fast!)
            n_ids, n_mask, n_lbl = new_batches[step % len(new_batches)]
            bind_execution_state(
                self.wrapped,
                slow_enabled=False,
                slow_override=None,
                fast_frozen=fast_frozen,
                fast_active=None,
            )
            model.eval()
            with torch.no_grad():
                t_new_logits = model(input_ids=n_ids, attention_mask=n_mask, use_cache=False).logits.detach()

            bind_execution_state(
                self.wrapped,
                slow_enabled=True,
                slow_override=shadow_params_map,
                fast_frozen=None,
                fast_active=None,
            )
            model.train()
            s_new_logits = model(input_ids=n_ids, attention_mask=n_mask, use_cache=False).logits
            loss_new, ce_n, kl_n = compute_masked_ce_kl_loss(
                student_logits=s_new_logits,
                teacher_logits=t_new_logits,
                labels=n_lbl,
                kl_weight=self.kl_weight_new,
                temperature=self.temperature,
            )
            (loss_new / float(total_sub)).backward()
            del t_new_logits, s_new_logits
            ce_hist.append(ce_n)
            kl_new_hist.append(kl_n)

            # (b) Replay anchor batch (Fast strictly OFF in teacher!)
            if replay_batches:
                r_ids, r_mask, r_lbl = replay_batches[step % len(replay_batches)]
                bind_execution_state(
                    self.wrapped,
                    slow_enabled=True,
                    slow_override=None,  # immutable Slow_live ONLY!
                    fast_frozen=None,
                    fast_active=None,
                )
                model.eval()
                with torch.no_grad():
                    t_rep_logits = model(input_ids=r_ids, attention_mask=r_mask, use_cache=False).logits.detach()

                bind_execution_state(
                    self.wrapped,
                    slow_enabled=True,
                    slow_override=shadow_params_map,
                    fast_frozen=None,
                    fast_active=None,
                )
                model.train()
                s_rep_logits = model(input_ids=r_ids, attention_mask=r_mask, use_cache=False).logits
                loss_rep, _, kl_r = compute_masked_ce_kl_loss(
                    student_logits=s_rep_logits,
                    teacher_logits=t_rep_logits,
                    labels=r_lbl,
                    kl_weight=self.kl_weight_replay,
                    temperature=self.temperature,
                )
                (loss_rep / float(total_sub)).backward()
                del t_rep_logits, s_rep_logits
                kl_rep_hist.append(kl_r)

            torch.nn.utils.clip_grad_norm_(shadow_params_list, self.grad_clip)
            optimizer.step()

        # 3) Safety & Rollback Verification Gate before atomic commit
        has_nan = any(
            (not torch.isfinite(pa).all()) or (not torch.isfinite(pb).all())
            for pa, pb in shadow_params_map.values()
        )
        slow_norm_sq = 0.0
        with torch.no_grad():
            for name, m in self.wrapped:
                pa, pb = shadow_params_map[name]
                aa = pa.float() @ pa.float().t()
                bb = pb.float().t() @ pb.float()
                slow_norm_sq += (m.slow_scaling ** 2) * max(0.0, float((aa * bb).sum().item()))
        cand_norm = math.sqrt(slow_norm_sq)

        val_after = self._eval_paired_val_loss(model, val_batches, slow_override=shadow_params_map)
        bind_execution_state(self.wrapped, slow_enabled=True, slow_override=None, fast_frozen=None, fast_active=None)

        reject_reason: Optional[str] = None
        if has_nan:
            reject_reason = "nan_or_inf_weights"
        elif cand_norm > self.max_slow_norm:
            reject_reason = f"norm_overflow({cand_norm:.2f}>{self.max_slow_norm})"
        elif (
            val_before is not None
            and val_after is not None
            and (val_after - val_before) > self.max_val_loss_regression
        ):
            reject_reason = f"val_regression({val_before:.4f}->{val_after:.4f})"

        if reject_reason is not None:
            self.commits_rejected += 1
            return BridgeCommitReport(
                committed=False,
                reason=reject_reason,
                new_slow_version=live_ver,
                svd_mean_trunc_err=round(mean_trunc, 6),
                ce_start=round(ce_hist[0], 4),
                ce_end=round(ce_hist[-1], 4),
                kl_new_end=round(kl_new_hist[-1], 4),
                kl_replay_end=round(kl_rep_hist[-1], 4) if kl_rep_hist else 0.0,
                val_loss_before=round(val_before, 4) if val_before is not None else None,
                val_loss_after=round(val_after, 4) if val_after is not None else None,
                steps_run=self.micro_steps,
            )

        # 4) Atomic Commit (<0.1 ms pointer swap) + KV-cache version bump
        new_ver = live_ver + 1
        for name, m in self.wrapped:
            pa, pb = shadow_params_map[name]
            m.commit_slow_atomic(pa, pb, new_ver)
        self.commits_accepted += 1
        if guard is not None:
            guard.check_or_invalidate((new_ver, 0, 0))

        return BridgeCommitReport(
            committed=True,
            reason="ok",
            new_slow_version=new_ver,
            svd_mean_trunc_err=round(mean_trunc, 6),
            ce_start=round(ce_hist[0], 4),
            ce_end=round(ce_hist[-1], 4),
            kl_new_end=round(kl_new_hist[-1], 4),
            kl_replay_end=round(kl_rep_hist[-1], 4) if kl_rep_hist else 0.0,
            val_loss_before=round(val_before, 4) if val_before is not None else None,
            val_loss_after=round(val_after, 4) if val_after is not None else None,
            steps_run=self.micro_steps,
        )
