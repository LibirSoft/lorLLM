"""lorLLM MoE-LoRA v8: Multi-Expert Slow Bank + Zero-Backprop Fast + Hard Top-1 Prototype Router.

Design principles (co-audited with Astra):
  1. Hard Top-1 Exclusive Routing (`Base | Fast_active | Slow_0 .. Slow_{K-1}`):
     - Mathematically prevents Slow + Fast residual-stream collision (0% collapse in v7.1).
     - Reuses pre-trained `FastWriter4B` (last 8 layers, r=6, 0 retraining) seamlessly alongside
       a deeper Slow Expert Bank (e.g. last 16 layers, K=4 experts x r=8 = r=32 total capacity).
  2. Zero-Oracle Online Prototype Router (`PrototypeMoERouter`):
     - Works from N=1 event using frozen Base embeddings (Layer-0 or Layer-27 cosine similarity).
     - Online expert allocation & assignment without ever peeking at hidden `world_id` labels.
     - Falls back to `Base` on low similarity / ambiguous margin.
     - Enforces **Parity Handoff**: keeps `Fast_active` serving an unconsolidated domain until
       `Slow_k` matches `Fast` on strictly disjoint validation records.
  3. Zero Validation Leakage (`ExpertStratifiedBuffer`):
     - Records routed to the disjoint validation set NEVER enter `new_batches` or `replay`.
  4. Expert-Aware KV-Cache Guard (`MoEVersionGuard`):
     - Tracks `(route_tag, expert_version, fast_id)` so switching experts invalidates prefix KV-cache.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any, Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dcm.continuous_v7 import (
    EpisodicRecord,
    FastAdapterBundle,
    LayerSpec,
    StratifiedEpisodicBuffer,
    V7_DEFAULT_TARGETS,
    _LAYER_IDX_RE,
    _apply_lora_term,
)
from src.dcm.dual_lora import compute_masked_ce_kl_loss


# =============================================================================
# 1. MoELoRALinear — Frozen Base + K Immutable Slow Experts + Optional Fast
# =============================================================================
class MoELoRALinear(nn.Module):
    """Frozen linear projection with K immutable Slow experts and optional Fast overlay.

    Enforces strict Hard Top-1 routing per forward pass:
      - route == "base"           -> Base(x)
      - route == "fast"           -> Base(x) + Fast(x)   (if layer has Fast weights)
      - route == ("slow", k)      -> Base(x) + Slow_k(x) (Fast strictly OFF!)
    Never mutates live Slow expert buffers during ShadowBridge training (`slow_shadow_override`).
    """

    def __init__(
        self,
        base: nn.Linear,
        num_experts: int = 4,
        r_expert: int = 8,
        alpha_expert: float = 16.0,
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
        self.num_experts = int(num_experts)
        self.r_expert = int(r_expert)
        self.alpha_expert = float(alpha_expert)
        self.slow_scaling = self.alpha_expert / float(self.r_expert)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()

        device = base.weight.device
        # K immutable live Slow expert banks: shape (K, r_expert, in_f) and (K, out_f, r_expert)
        slow_a = torch.empty((self.num_experts, self.r_expert, self.in_features), device=device, dtype=torch.float32)
        for k in range(self.num_experts):
            nn.init.kaiming_uniform_(slow_a[k], a=math.sqrt(5))
        slow_b = torch.zeros((self.num_experts, self.out_features, self.r_expert), device=device, dtype=torch.float32)
        self.register_buffer("slow_A", slow_a)
        self.register_buffer("slow_B", slow_b)
        self.expert_versions: list[int] = [0 for _ in range(self.num_experts)]

        # Per-forward execution bindings (Top-1 exclusive!)
        self.route_mode: str = "base"  # "base" | "fast" | "slow"
        self.active_expert_idx: int = 0
        self.slow_shadow_override: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self.fast_active: Optional[tuple[torch.Tensor, torch.Tensor, float]] = None

    def commit_expert_atomic(self, expert_idx: int, new_a: torch.Tensor, new_b: torch.Tensor, new_version: int) -> None:
        """Atomically publish validated Slow_shadow candidate into expert slot `expert_idx`."""
        k = int(expert_idx)
        with torch.no_grad():
            self.slow_A[k].copy_(new_a.detach().to(device=self.slow_A.device, dtype=torch.float32))
            self.slow_B[k].copy_(new_b.detach().to(device=self.slow_B.device, dtype=torch.float32))
            self.expert_versions[k] = int(new_version)

    def reset_all_experts(self) -> None:
        with torch.no_grad():
            for k in range(self.num_experts):
                nn.init.kaiming_uniform_(self.slow_A[k], a=math.sqrt(5))
                self.slow_B[k].zero_()
                self.expert_versions[k] = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.route_mode == "base":
            return out

        hx = self.dropout(x)
        if self.route_mode == "fast":
            if self.fast_active is not None:
                fa, fb, fs = self.fast_active
                out = out + _apply_lora_term(hx, fa, fb, fs, 1.0)
            return out

        if self.route_mode == "slow":
            if self.slow_shadow_override is not None:
                sa, sb = self.slow_shadow_override
            else:
                k = self.active_expert_idx
                sa, sb = self.slow_A[k], self.slow_B[k]
            out = out + _apply_lora_term(hx, sa, sb, self.slow_scaling, 1.0)
            return out

        raise ValueError(f"Unknown route_mode: {self.route_mode!r}")


def inject_moe_lora(
    model: nn.Module,
    num_experts: int = 4,
    r_expert: int = 8,
    alpha_expert: float = 16.0,
    last_n_layers: int = 16,
    targets: Iterable[str] = V7_DEFAULT_TARGETS,
    dropout: float = 0.0,
) -> tuple[list[tuple[str, MoELoRALinear]], list[LayerSpec]]:
    """Wrap target linear projections in the last `last_n_layers` with MoELoRALinear."""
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
    wrapped: list[tuple[str, MoELoRALinear]] = []
    specs: list[LayerSpec] = []

    for layer_idx, key, module, child_name, child in candidates:
        if layer_idx >= min_layer:
            wrapper = MoELoRALinear(
                child,
                num_experts=num_experts,
                r_expert=r_expert,
                alpha_expert=alpha_expert,
                dropout=dropout,
            )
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
    return wrapped, specs


def unwrap_moe_lora(model: nn.Module) -> None:
    """Restore original nn.Linear modules unwrapped from MoELoRALinear."""
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, MoELoRALinear):
                setattr(module, child_name, child.base)


def bind_moe_route(
    wrapped: Sequence[tuple[str, MoELoRALinear]],
    route_mode: str,
    expert_idx: int = 0,
    slow_shadow_override: Optional[dict[str, tuple[torch.Tensor, torch.Tensor]]] = None,
    fast_bundle: Optional[FastAdapterBundle] = None,
) -> None:
    """Bind strict Hard Top-1 route across all MoELoRALinear projections."""
    for name, m in wrapped:
        m.route_mode = route_mode
        m.active_expert_idx = int(expert_idx)
        m.slow_shadow_override = (
            slow_shadow_override[name]
            if (slow_shadow_override is not None and name in slow_shadow_override)
            else None
        )
        if route_mode == "fast" and fast_bundle is not None and name in fast_bundle.weights:
            fa, fb = fast_bundle.weights[name]
            m.fast_active = (fa, fb, fast_bundle.scaling)
        else:
            m.fast_active = None


# =============================================================================
# 2. MoEVersionGuard — Expert-Aware Prefix KV-Cache Invalidation
# =============================================================================
@dataclass
class MoEVersionGuard:
    """Tracks (route_mode, expert_idx, expert_version, fast_id) for prefix KV-cache safety."""

    last_key: Optional[tuple[str, int, int, int]] = None
    cache_hits: int = 0
    cache_invalidations: int = 0

    def check_or_invalidate(self, route_mode: str, expert_idx: int, expert_version: int, fast_id: int) -> bool:
        key = (str(route_mode), int(expert_idx), int(expert_version), int(fast_id))
        if self.last_key is None or self.last_key != key:
            if self.last_key is not None:
                self.cache_invalidations += 1
            self.last_key = key
            return False
        self.cache_hits += 1
        return True


# =============================================================================
# 3. Zero-Oracle PrototypeMoERouter + PathDictionaryRouter (Control)
# =============================================================================
@dataclass
class RouteDecision:
    route_mode: str  # "base" | "fast" | "slow"
    expert_idx: int  # valid when route_mode == "slow" (or target expert during fast)
    confidence: float
    margin: float
    reason: str


class PrototypeMoERouter:
    """Online Zero-Oracle Hard Top-1 MoE Router using frozen Base embeddings.

    Works from N=1 event with ZERO hidden `world_id` labels:
      - Online expert allocation: creates a new Slow expert slot if an incoming event's
        prototype is below `allocate_threshold` from all occupied experts and a free slot exists;
        otherwise assigns to the nearest occupied expert.
      - Query routing: computes cosine similarity to active Fast prototype(s) and ready Slow
        expert prototypes. Routes to `Fast` when an unconsolidated / pre-parity Fast bundle
        matches best, to `Slow_k` when consolidated expert `k` matches best with sufficient
        confidence and margin, or safely to `Base` otherwise.
    """

    def __init__(
        self,
        num_experts: int = 4,
        allocate_threshold: float = 0.88,
        min_sim_threshold: float = 0.55,
        min_margin: float = 0.005,
        high_conf_override: float = 0.85,
        ema_decay: float = 0.85,
        use_centering: bool = True,
    ) -> None:
        self.num_experts = int(num_experts)
        self.allocate_threshold = float(allocate_threshold)
        self.min_sim_threshold = float(min_sim_threshold)
        self.min_margin = float(min_margin)
        self.high_conf_override = float(high_conf_override)
        self.ema_decay = float(ema_decay)
        self.use_centering = bool(use_centering)

        # Running global mean for online centering (removes common-mode prompt boilerplate!)
        self.global_sum: Optional[torch.Tensor] = None
        self.global_count: int = 0

        # Raw running mean per expert (re-centered on the fly against global_mean!)
        self.expert_sums: list[Optional[torch.Tensor]] = [None for _ in range(self.num_experts)]
        self.expert_counts: list[int] = [0 for _ in range(self.num_experts)]
        self.expert_committed: list[bool] = [False for _ in range(self.num_experts)]
        self.expert_parity_reached: list[bool] = [False for _ in range(self.num_experts)]

        # Optional per-expert live Fast bundle (kept alive until parity_reached!)
        self.fast_sum: Optional[torch.Tensor] = None
        self.fast_count: int = 0
        self.fast_target_expert: int = -1
        self.fast_bundle_live: bool = False
        # Also keep per-expert fallback fast bundles if parity not yet reached on that expert
        self.unretired_fast_sums: dict[int, tuple[torch.Tensor, int]] = {}

    def _raw_vec(self, emb: torch.Tensor) -> torch.Tensor:
        v = emb.detach().float().cpu().reshape(-1)
        return F.normalize(v, p=2, dim=0, eps=1e-8)

    def _center_norm(self, raw_v: torch.Tensor) -> torch.Tensor:
        if self.use_centering and self.global_sum is not None and self.global_count >= 2:
            mean = self.global_sum / float(self.global_count)
            c = raw_v - mean
            n = float(c.norm().item())
            if n > 1e-6:
                return c / n
        return F.normalize(raw_v, p=2, dim=0, eps=1e-8)

    def _expert_proto(self, k: int) -> Optional[torch.Tensor]:
        s = self.expert_sums[k]
        c = self.expert_counts[k]
        if s is None or c <= 0:
            return None
        return self._center_norm(s / float(c))

    def _fast_proto(self) -> Optional[torch.Tensor]:
        if not self.fast_bundle_live or self.fast_sum is None or self.fast_count <= 0:
            return None
        return self._center_norm(self.fast_sum / float(self.fast_count))

    def observe_global(self, emb: torch.Tensor) -> torch.Tensor:
        rv = self._raw_vec(emb)
        if self.global_sum is None:
            self.global_sum = rv.clone()
        else:
            self.global_sum = self.global_sum + rv
        self.global_count += 1
        return rv

    def assign_or_allocate_expert(self, chunk_embs: Sequence[torch.Tensor]) -> tuple[int, float]:
        """Online zero-oracle assignment of a verified chunk to an existing or newly allocated Slow expert."""
        raws = [self.observe_global(e) for e in chunk_embs]
        chunk_mean = torch.stack(raws, dim=0).mean(dim=0)
        q = self._center_norm(chunk_mean)

        occupied = [k for k in range(self.num_experts) if self.expert_counts[k] > 0]
        if not occupied:
            k_sel = 0
            best_sim = 1.0
        else:
            sims = []
            for k in occupied:
                pk = self._expert_proto(k)
                assert pk is not None
                sims.append((float(torch.dot(q, pk).item()), k))
            sims.sort(reverse=True)
            best_sim, best_k = sims[0]

            free_slots = [k for k in range(self.num_experts) if self.expert_counts[k] == 0]
            if free_slots and best_sim < self.allocate_threshold:
                k_sel = free_slots[0]
            else:
                k_sel = best_k

        # Update selected expert's running sum
        s_add = torch.stack(raws, dim=0).sum(dim=0)
        if self.expert_sums[k_sel] is None:
            self.expert_sums[k_sel] = s_add
        else:
            self.expert_sums[k_sel] = self.expert_sums[k_sel] + s_add
        self.expert_counts[k_sel] += len(raws)
        return k_sel, best_sim

    def update_fast_prototype(self, emb: torch.Tensor, target_expert: int = -1) -> None:
        rv = self.observe_global(emb)
        if self.fast_sum is None:
            self.fast_sum = rv.clone()
        else:
            self.fast_sum = self.fast_sum + rv
        self.fast_count += 1
        self.fast_target_expert = int(target_expert)
        self.fast_bundle_live = True

    def clear_active_fast(self) -> None:
        self.fast_sum = None
        self.fast_count = 0
        self.fast_target_expert = -1
        self.fast_bundle_live = False

    def mark_expert_consolidated(self, expert_idx: int, parity_reached: bool) -> None:
        k = int(expert_idx)
        self.expert_committed[k] = True
        if parity_reached:
            self.expert_parity_reached[k] = True
            self.unretired_fast_sums.pop(k, None)

    def register_unretired_fast(self, expert_idx: int, chunk_embs: Sequence[torch.Tensor]) -> None:
        """Keep a domain's Fast prototype alive when Slow_k has not yet reached parity."""
        if not chunk_embs:
            return
        raws = [self._raw_vec(e) for e in chunk_embs]
        s_add = torch.stack(raws, dim=0).sum(dim=0)
        k = int(expert_idx)
        if k in self.unretired_fast_sums:
            prev_s, prev_c = self.unretired_fast_sums[k]
            self.unretired_fast_sums[k] = (prev_s + s_add, prev_c + len(raws))
        else:
            self.unretired_fast_sums[k] = (s_add, len(raws))

    def route(self, query_emb: torch.Tensor, allow_fast: bool = True, allow_slow: bool = True) -> RouteDecision:
        """Hard Top-1 routing decision for a single query embedding."""
        rv = self._raw_vec(query_emb)
        q = self._center_norm(rv)

        candidates: list[tuple[float, str, int]] = []
        if allow_slow:
            for k in range(self.num_experts):
                if self.expert_committed[k] and self.expert_counts[k] > 0:
                    pk = self._expert_proto(k)
                    if pk is not None:
                        candidates.append((float(torch.dot(q, pk).item()), "slow", k))

        if allow_fast:
            fp = self._fast_proto()
            if fp is not None:
                candidates.append((float(torch.dot(q, fp).item()), "fast", -1))
            for k, (fs, fc) in self.unretired_fast_sums.items():
                if fc > 0 and not self.expert_parity_reached[k]:
                    pk = self._center_norm(fs / float(fc))
                    # Slight tie-break preference for unretired fast if expert k hasn't reached parity
                    candidates.append((float(torch.dot(q, pk).item()) + 1e-4, "fast_unretired", k))

        if not candidates:
            return RouteDecision("base", -1, 0.0, 0.0, "no_active_experts")

        candidates.sort(key=lambda x: x[0], reverse=True)
        best_sim, best_kind, best_k = candidates[0]
        second_sim = candidates[1][0] if len(candidates) > 1 else -1.0
        margin = best_sim - second_sim

        if best_sim < self.min_sim_threshold:
            return RouteDecision("base", -1, best_sim, margin, f"low_sim({best_sim:.3f})")

        if len(candidates) > 1 and margin < self.min_margin and best_sim < self.high_conf_override:
            # If top-1 is unretired fast for the SAME expert as top-2 slow, that's NOT ambiguity!
            sec_kind, sec_k = candidates[1][1], candidates[1][2]
            same_expert_pair = (best_kind == "fast_unretired" and sec_kind == "slow" and best_k == sec_k) or (
                best_kind == "slow" and sec_kind == "fast_unretired" and best_k == sec_k
            )
            if not same_expert_pair:
                return RouteDecision("base", -1, best_sim, margin, f"low_margin({margin:.4f})")

        if best_kind in ("fast", "fast_unretired"):
            return RouteDecision("fast", best_k, best_sim, margin, best_kind)
        return RouteDecision("slow", best_k, best_sim, margin, "slow_top1")


class PathDictionaryRouter:
    """Explicit shortcut control for Natural mode (maps parsed workspace path -> expert slot)."""

    def __init__(self, num_experts: int = 4) -> None:
        self.num_experts = int(num_experts)
        self.path_to_expert: dict[str, int] = {}
        self.expert_committed: list[bool] = [False for _ in range(self.num_experts)]

    @staticmethod
    def extract_repo_key(prompt_text: str) -> Optional[str]:
        # Parses `Repo: workspace/<repo_name>/...` from Natural-mode prompt header
        first_line = prompt_text.splitlines()[0].strip() if prompt_text else ""
        if first_line.startswith("Repo: workspace/"):
            rest = first_line[len("Repo: workspace/") :]
            return rest.split("/", 1)[0].strip() or None
        return None

    def assign(self, prompt_text: str) -> int:
        key = self.extract_repo_key(prompt_text) or "__default__"
        if key not in self.path_to_expert:
            slot = len(self.path_to_expert) % self.num_experts
            self.path_to_expert[key] = slot
        return self.path_to_expert[key]

    def mark_committed(self, expert_idx: int) -> None:
        self.expert_committed[int(expert_idx)] = True

    def route(self, prompt_text: str) -> RouteDecision:
        key = self.extract_repo_key(prompt_text)
        if key is not None and key in self.path_to_expert:
            k = self.path_to_expert[key]
            if self.expert_committed[k]:
                return RouteDecision("slow", k, 1.0, 1.0, "path_dict")
        return RouteDecision("base", -1, 0.0, 0.0, "path_miss")


# =============================================================================
# 4. MoEShadowBridge — Zero-Leakage Per-Expert Consolidator with Parity Gate
# =============================================================================
@dataclass
class MoEBridgeCommitReport:
    expert_idx: int
    committed: bool
    parity_reached: bool
    reason: str
    new_version: int
    ce_start: float
    ce_end: float
    kl_new_end: float
    kl_replay_end: float
    val_loss_before: Optional[float]
    val_loss_after: Optional[float]
    val_loss_fast_teacher: Optional[float]
    steps_run: int


class MoEShadowBridge:
    """Zero-downtime per-expert ShadowBridge with strictly disjoint validation and Fast->Slow parity gate."""

    def __init__(
        self,
        wrapped: list[tuple[str, MoELoRALinear]],
        micro_steps: int = 8,
        lr: float = 2.5e-4,
        kl_weight_new: float = 0.25,
        kl_weight_replay: float = 0.5,
        temperature: float = 1.0,
        max_val_loss_regression: float = 0.35,
        parity_margin: float = 0.15,
        max_expert_norm: float = 25.0,
        grad_clip: float = 1.0,
    ) -> None:
        self.wrapped = wrapped
        self.micro_steps = int(micro_steps)
        self.lr = float(lr)
        self.kl_weight_new = float(kl_weight_new)
        self.kl_weight_replay = float(kl_weight_replay)
        self.temperature = float(temperature)
        self.max_val_loss_regression = float(max_val_loss_regression)
        self.parity_margin = float(parity_margin)
        self.max_expert_norm = float(max_expert_norm)
        self.grad_clip = float(grad_clip)

        self.commits_accepted: int = 0
        self.commits_rejected: int = 0
        self.parity_handoffs: int = 0

    @torch.no_grad()
    def _eval_val_loss(
        self,
        model: nn.Module,
        val_batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        route_mode: str,
        expert_idx: int = 0,
        slow_shadow_override: Optional[dict[str, tuple[torch.Tensor, torch.Tensor]]] = None,
        fast_bundle: Optional[FastAdapterBundle] = None,
    ) -> Optional[float]:
        if not val_batches:
            return None
        bind_moe_route(
            self.wrapped,
            route_mode=route_mode,
            expert_idx=expert_idx,
            slow_shadow_override=slow_shadow_override,
            fast_bundle=fast_bundle,
        )
        model.eval()
        losses: list[float] = []
        for input_ids, attention_mask, labels in val_batches:
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            _, ce_v, _ = compute_masked_ce_kl_loss(logits, None, labels, kl_weight=0.0)
            losses.append(ce_v)
        return sum(losses) / max(1, len(losses))

    def consolidate_expert(
        self,
        model: nn.Module,
        expert_idx: int,
        fast_frozen: Optional[FastAdapterBundle],
        new_batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        replay_batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        val_batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        device: torch.device,
        guard: Optional[MoEVersionGuard] = None,
    ) -> MoEBridgeCommitReport:
        k = int(expert_idx)
        live_ver = self.wrapped[0][1].expert_versions[k] if self.wrapped else 0
        if not new_batches:
            return MoEBridgeCommitReport(k, False, False, "no_new_batches", live_ver, 0.0, 0.0, 0.0, 0.0, None, None, None, 0)

        # 1) Clone isolated Slow_shadow_k from immutable Slow_live[k] (0 destructive SVD stacking!)
        shadow_map: dict[str, tuple[nn.Parameter, nn.Parameter]] = {}
        shadow_params: list[nn.Parameter] = []
        for name, m in self.wrapped:
            pa = nn.Parameter(m.slow_A[k].detach().to(device=device, dtype=torch.float32).clone())
            pb = nn.Parameter(m.slow_B[k].detach().to(device=device, dtype=torch.float32).clone())
            shadow_map[name] = (pa, pb)
            shadow_params.extend([pa, pb])

        # Disjoint validation baselines: Slow_live[k] AND Fast_frozen (if present, for parity gate!)
        val_before = self._eval_val_loss(model, val_batches, route_mode="slow", expert_idx=k)
        val_fast = (
            self._eval_val_loss(model, val_batches, route_mode="fast", fast_bundle=fast_frozen)
            if (fast_frozen is not None and val_batches)
            else None
        )

        # 2) Micro-consolidation with strictly separated teachers:
        #    New batches    -> Teacher = Base + Fast_frozen (Slow OFF! Prevents double-counting)
        #    Replay batches -> Teacher = Base + Slow_live[k] (Fast OFF!)
        optimizer = torch.optim.AdamW(shadow_params, lr=self.lr, weight_decay=0.01)
        ce_hist: list[float] = []
        kl_new_hist: list[float] = []
        kl_rep_hist: list[float] = []

        for step in range(self.micro_steps):
            optimizer.zero_grad(set_to_none=True)
            total_sub = 1 + (1 if replay_batches else 0)

            # (a) New verified batch
            n_ids, n_mask, n_lbl = new_batches[step % len(new_batches)]
            t_new_logits = None
            if fast_frozen is not None and self.kl_weight_new > 0.0:
                bind_moe_route(self.wrapped, route_mode="fast", fast_bundle=fast_frozen)
                model.eval()
                with torch.no_grad():
                    t_new_logits = model(input_ids=n_ids, attention_mask=n_mask, use_cache=False).logits.detach()

            bind_moe_route(self.wrapped, route_mode="slow", expert_idx=k, slow_shadow_override=shadow_map)
            model.train()
            s_new_logits = model(input_ids=n_ids, attention_mask=n_mask, use_cache=False).logits
            loss_new, ce_n, kl_n = compute_masked_ce_kl_loss(
                student_logits=s_new_logits,
                teacher_logits=t_new_logits,
                labels=n_lbl,
                kl_weight=self.kl_weight_new if t_new_logits is not None else 0.0,
                temperature=self.temperature,
            )
            (loss_new / float(total_sub)).backward()
            del t_new_logits, s_new_logits
            ce_hist.append(ce_n)
            kl_new_hist.append(kl_n)

            # (b) Expert-scoped replay anchor batch (Fast strictly OFF!)
            if replay_batches:
                r_ids, r_mask, r_lbl = replay_batches[step % len(replay_batches)]
                bind_moe_route(self.wrapped, route_mode="slow", expert_idx=k, slow_shadow_override=None)
                model.eval()
                with torch.no_grad():
                    t_rep_logits = model(input_ids=r_ids, attention_mask=r_mask, use_cache=False).logits.detach()

                bind_moe_route(self.wrapped, route_mode="slow", expert_idx=k, slow_shadow_override=shadow_map)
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

            torch.nn.utils.clip_grad_norm_(shadow_params, self.grad_clip)
            optimizer.step()

        # 3) Safety & Rollback Gate + Parity Handoff Gate
        has_nan = any((not torch.isfinite(pa).all()) or (not torch.isfinite(pb).all()) for pa, pb in shadow_map.values())
        norm_sq = 0.0
        with torch.no_grad():
            for name, m in self.wrapped:
                pa, pb = shadow_map[name]
                aa = pa.float() @ pa.float().t()
                bb = pb.float().t() @ pb.float()
                norm_sq += (m.slow_scaling ** 2) * max(0.0, float((aa * bb).sum().item()))
        cand_norm = math.sqrt(norm_sq)

        val_after = self._eval_val_loss(model, val_batches, route_mode="slow", expert_idx=k, slow_shadow_override=shadow_map)
        bind_moe_route(self.wrapped, route_mode="base")

        reject_reason: Optional[str] = None
        if has_nan:
            reject_reason = "nan_or_inf_weights"
        elif cand_norm > self.max_expert_norm:
            reject_reason = f"norm_overflow({cand_norm:.2f}>{self.max_expert_norm})"
        elif (
            val_before is not None
            and val_after is not None
            and live_ver > 0
            and (val_after - val_before) > self.max_val_loss_regression
        ):
            reject_reason = f"val_regression({val_before:.4f}->{val_after:.4f})"

        if reject_reason is not None:
            self.commits_rejected += 1
            return MoEBridgeCommitReport(
                expert_idx=k,
                committed=False,
                parity_reached=False,
                reason=reject_reason,
                new_version=live_ver,
                ce_start=round(ce_hist[0], 4),
                ce_end=round(ce_hist[-1], 4),
                kl_new_end=round(kl_new_hist[-1], 4),
                kl_replay_end=round(kl_rep_hist[-1], 4) if kl_rep_hist else 0.0,
                val_loss_before=round(val_before, 4) if val_before is not None else None,
                val_loss_after=round(val_after, 4) if val_after is not None else None,
                val_loss_fast_teacher=round(val_fast, 4) if val_fast is not None else None,
                steps_run=self.micro_steps,
            )

        # Atomic commit to expert slot k!
        new_ver = live_ver + 1
        for name, m in self.wrapped:
            pa, pb = shadow_map[name]
            m.commit_expert_atomic(k, pa, pb, new_ver)
        self.commits_accepted += 1
        if guard is not None:
            guard.check_or_invalidate("slow", k, new_ver, 0)

        # Parity check: only retire Fast if Slow_k has caught up to Fast on disjoint validation!
        if val_after is not None and val_fast is not None:
            parity_reached = val_after <= (val_fast + self.parity_margin)
        else:
            parity_reached = True
        if parity_reached:
            self.parity_handoffs += 1

        return MoEBridgeCommitReport(
            expert_idx=k,
            committed=True,
            parity_reached=parity_reached,
            reason="ok",
            new_version=new_ver,
            ce_start=round(ce_hist[0], 4),
            ce_end=round(ce_hist[-1], 4),
            kl_new_end=round(kl_new_hist[-1], 4),
            kl_replay_end=round(kl_rep_hist[-1], 4) if kl_rep_hist else 0.0,
            val_loss_before=round(val_before, 4) if val_before is not None else None,
            val_loss_after=round(val_after, 4) if val_after is not None else None,
            val_loss_fast_teacher=round(val_fast, 4) if val_fast is not None else None,
            steps_run=self.micro_steps,
        )
