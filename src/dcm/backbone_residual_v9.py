"""lorLLM v9 Step-0: Frozen Shared Template Backbone + Per-World Zero-Init Residual LoRA.

Provides:
  1. `BackboneResidualLoRALinear`: Wraps a frozen `nn.Linear` with:
       - Shared Backbone LoRA (`backbone_A`, `backbone_B`, rank `r_backbone`)
       - Per-World Residual LoRA (`residual_A`, `residual_B`, rank `r_residual`, zero-init `B`)
     Enforces exact bit-for-bit identity at step 0 (`backbone_residual == backbone`),
     clean stage freezing/unfreezing (`"backbone"` vs `"residual"`), clean eval mode
     toggling (`"base" | "backbone" | "backbone_residual"`), and O(r^2) exact Frobenius
     norm computation & clipping without ever materializing `(out_features, in_features)`.
  2. `inject_backbone_residual_lora`, `unwrap_backbone_residual_lora`,
     `save_backbone_state`, `load_backbone_state`, and batch stage/mode helpers.
  3. `compute_information_ceiling`: Exact analytical ceiling on 2-axis compositional
     worlds given ONLY the `N` observed events in `history_events`.
  4. `BalancedTwoAxisRetriever` & `SharedBM25Retriever`: Fair retrieval baselines with
     zero peeking past `N` events.
  5. `score_generated_tasks` & `batched_greedy_generate`: Deterministic 16-rule AST
     (split into 8 `SERVICE_RULES` + 8 `LAYER_RULES`) + functional unit-test evaluator
     and left-padded batched greedy decoder.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from src.dcm.v2_conventions import (
        ALL_RULES,
        LAYER_RULES,
        SERVICE_RULES,
        check_conventions_ast,
        evaluate_functional_tests,
        extract_python_code,
    )
except ImportError:  # pragma: no cover - when PYTHONPATH=src only
    from dcm.v2_conventions import (
        ALL_RULES,
        LAYER_RULES,
        SERVICE_RULES,
        check_conventions_ast,
        evaluate_functional_tests,
        extract_python_code,
    )

V9_DEFAULT_TARGETS: tuple[str, ...] = ("v_proj", "up_proj")
_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _low_rank_fro_norm_sq(a: torch.Tensor, b: torch.Tensor, scaling: float = 1.0) -> float:
    """Compute exact ||scaling * (B @ A)||_F^2 = scaling^2 * tr((B^T B)(A A^T)) in O(r^2 * (in + out))."""
    with torch.no_grad():
        af = a.detach().float()
        bf = b.detach().float()
        btb = bf.t() @ bf  # (r, r)
        aat = af @ af.t()  # (r, r)
        val = float((btb * aat).sum().item()) * (float(scaling) ** 2)
        return max(0.0, val)


# =============================================================================
# 1. BackboneResidualLoRALinear
# =============================================================================
class BackboneResidualLoRALinear(nn.Module):
    """Frozen linear layer with a Shared Template Backbone LoRA and a Per-World Residual LoRA.

    Forward:
        y = base(x)
            + (backbone_term if backbone_enabled else 0)
            + (residual_term if residual_enabled else 0)

    Guarantees:
      - `base` parameters are permanently frozen (`requires_grad=False`).
      - `backbone_B` and `residual_B` are zero-initialized so adding an untrained adapter is
        exact identity (`backbone_residual == backbone` bit-for-bit after `reset_residual()`).
      - LoRA weights are stored in FP32 for AdamW stability under BF16/FP16 activations.
    """

    def __init__(
        self,
        base: nn.Linear,
        r_backbone: int = 16,
        alpha_backbone: float = 32.0,
        r_residual: int = 8,
        alpha_residual: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(base)}")
        if r_backbone <= 0 or r_residual <= 0:
            raise ValueError(f"LoRA ranks must be positive, got r_backbone={r_backbone}, r_residual={r_residual}")

        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)

        self.r_backbone = int(r_backbone)
        self.alpha_backbone = float(alpha_backbone)
        self.backbone_scaling = self.alpha_backbone / float(self.r_backbone)
        self.backbone_dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()

        self.r_residual = int(r_residual)
        self.alpha_residual = float(alpha_residual)
        self.residual_scaling = self.alpha_residual / float(self.r_residual)
        self.residual_dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()

        self.backbone_enabled: bool = True
        self.residual_enabled: bool = True

        device = base.weight.device
        self.backbone_A = nn.Parameter(
            torch.empty((self.r_backbone, self.in_features), device=device, dtype=torch.float32)
        )
        self.backbone_B = nn.Parameter(
            torch.zeros((self.out_features, self.r_backbone), device=device, dtype=torch.float32)
        )
        self.residual_A = nn.Parameter(
            torch.empty((self.r_residual, self.in_features), device=device, dtype=torch.float32)
        )
        self.residual_B = nn.Parameter(
            torch.zeros((self.out_features, self.r_residual), device=device, dtype=torch.float32)
        )

        self.reset_backbone()
        self.reset_residual()

    def reset_backbone(self) -> None:
        """Kaiming-uniform init `backbone_A`, exact-zero init `backbone_B`."""
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.backbone_A, a=math.sqrt(5))
            nn.init.zeros_(self.backbone_B)

    def reset_residual(self) -> None:
        """Kaiming-uniform init `residual_A`, exact-zero init `residual_B` (step-0 identity)."""
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.residual_A, a=math.sqrt(5))
            nn.init.zeros_(self.residual_B)

    def set_train_stage(self, stage: str) -> list[nn.Parameter]:
        """Toggle trainable parameters and active branches cleanly for Stage 1 or Stage 2."""
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        if stage == "backbone":
            self.backbone_A.requires_grad_(True)
            self.backbone_B.requires_grad_(True)
            self.residual_A.requires_grad_(False)
            self.residual_B.requires_grad_(False)
            self.backbone_enabled = True
            self.residual_enabled = False
            return [self.backbone_A, self.backbone_B]

        if stage == "residual":
            self.backbone_A.requires_grad_(False)
            self.backbone_B.requires_grad_(False)
            self.residual_A.requires_grad_(True)
            self.residual_B.requires_grad_(True)
            self.backbone_enabled = True
            self.residual_enabled = True
            return [self.residual_A, self.residual_B]

        raise ValueError(f"Unknown train stage {stage!r}; expected 'backbone' or 'residual'")

    def set_eval_mode(self, mode: str) -> None:
        """Toggle active branches for evaluation: 'base' | 'backbone' | 'backbone_residual'."""
        if mode == "base":
            self.backbone_enabled = False
            self.residual_enabled = False
        elif mode == "backbone":
            self.backbone_enabled = True
            self.residual_enabled = False
        elif mode == "backbone_residual":
            self.backbone_enabled = True
            self.residual_enabled = True
        else:
            raise ValueError(f"Unknown eval mode {mode!r}; expected 'base', 'backbone', or 'backbone_residual'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.backbone_enabled:
            hb = self.backbone_dropout(x).to(self.backbone_A.dtype)
            db = F.linear(F.linear(hb, self.backbone_A), self.backbone_B) * self.backbone_scaling
            out = out + db.to(out.dtype)
        if self.residual_enabled:
            hr = self.residual_dropout(x).to(self.residual_A.dtype)
            dr = F.linear(F.linear(hr, self.residual_A), self.residual_B) * self.residual_scaling
            out = out + dr.to(out.dtype)
        return out

    def backbone_delta_fro_norm_sq(self, include_scaling: bool = True) -> float:
        s = self.backbone_scaling if include_scaling else 1.0
        return _low_rank_fro_norm_sq(self.backbone_A, self.backbone_B, scaling=s)

    def backbone_delta_fro_norm(self, include_scaling: bool = True) -> float:
        return math.sqrt(self.backbone_delta_fro_norm_sq(include_scaling=include_scaling))

    def residual_delta_fro_norm_sq(self, include_scaling: bool = True) -> float:
        s = self.residual_scaling if include_scaling else 1.0
        return _low_rank_fro_norm_sq(self.residual_A, self.residual_B, scaling=s)

    def residual_delta_fro_norm(self, include_scaling: bool = True) -> float:
        return math.sqrt(self.residual_delta_fro_norm_sq(include_scaling=include_scaling))

    def clip_residual_norm_(self, max_norm: float, include_scaling: bool = True) -> float:
        """Cap exact residual effective delta Frobenius norm <= `max_norm` without materializing `(out, in)`.

        Scales `residual_B` in-place by `max_norm / cur_norm` whenever `cur_norm > max_norm`.
        Returns the post-clip Frobenius norm.
        """
        cur_norm = self.residual_delta_fro_norm(include_scaling=include_scaling)
        if max_norm <= 0.0 or cur_norm <= max_norm:
            return cur_norm
        scale = float(max_norm) / cur_norm
        with torch.no_grad():
            self.residual_B.data.mul_(scale)
        return float(max_norm)


# =============================================================================
# 2. Injection, Unwrap, Stage/Mode Controls, and Backbone Checkpointing
# =============================================================================
def inject_backbone_residual_lora(
    model: nn.Module,
    r_backbone: int = 16,
    alpha_backbone: float = 32.0,
    r_residual: int = 8,
    alpha_residual: float = 16.0,
    last_n_layers: int = 16,
    target_names: Iterable[str] = V9_DEFAULT_TARGETS,
    dropout: float = 0.0,
) -> list[tuple[str, BackboneResidualLoRALinear]]:
    """Freeze `model` and wrap matching `nn.Linear` submodules in the last `last_n_layers`."""
    for p in model.parameters():
        p.requires_grad_(False)

    target_set = set(target_names)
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
        raise RuntimeError(f"No nn.Linear layers matched target_names={sorted(target_set)}")

    min_layer = (max_layer - last_n_layers + 1) if (max_layer >= 0 and last_n_layers > 0) else -1
    wrapped: list[tuple[str, BackboneResidualLoRALinear]] = []

    for layer_idx, key, module, child_name, child in candidates:
        if layer_idx >= min_layer:
            wrapper = BackboneResidualLoRALinear(
                child,
                r_backbone=r_backbone,
                alpha_backbone=alpha_backbone,
                r_residual=r_residual,
                alpha_residual=alpha_residual,
                dropout=dropout,
            )
            setattr(module, child_name, wrapper)
            wrapped.append((key, wrapper))

    if not wrapped:
        raise RuntimeError(
            f"No layers selected with last_n_layers={last_n_layers} (max_layer={max_layer}, candidates={len(candidates)})"
        )
    return wrapped


def unwrap_backbone_residual_lora(model: nn.Module) -> int:
    """Restore all wrapped `BackboneResidualLoRALinear` layers back to their original `nn.Linear`."""
    restored = 0
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, BackboneResidualLoRALinear):
                setattr(module, child_name, child.base)
                restored += 1
    for p in model.parameters():
        p.requires_grad_(False)
    return restored


def set_train_stage(
    wrapped: Sequence[tuple[str, BackboneResidualLoRALinear]],
    stage: str,
) -> list[nn.Parameter]:
    """Set train stage ('backbone' | 'residual') across all wrapped modules and return trainable params."""
    params: list[nn.Parameter] = []
    for _, m in wrapped:
        params.extend(m.set_train_stage(stage))
    return params


def set_eval_mode(
    wrapped: Sequence[tuple[str, BackboneResidualLoRALinear]],
    mode: str,
) -> None:
    """Set eval mode ('base' | 'backbone' | 'backbone_residual') across all wrapped modules."""
    for _, m in wrapped:
        m.set_eval_mode(mode)


def reset_all_residuals(wrapped: Sequence[tuple[str, BackboneResidualLoRALinear]]) -> None:
    """Re-initialize all per-world Residual LoRA modules (Kaiming A, exact-zero B)."""
    for _, m in wrapped:
        m.reset_residual()


def clip_all_residual_norms_(
    wrapped: Sequence[tuple[str, BackboneResidualLoRALinear]],
    max_norm: float,
    include_scaling: bool = True,
) -> dict[str, float]:
    """Apply per-layer Frobenius norm clipping across all wrapped Residual LoRA modules."""
    n_clipped = 0
    sum_sq = 0.0
    max_layer = 0.0
    for _, m in wrapped:
        before = m.residual_delta_fro_norm(include_scaling=include_scaling)
        after = m.clip_residual_norm_(max_norm=max_norm, include_scaling=include_scaling)
        if max_norm > 0.0 and before > max_norm:
            n_clipped += 1
        sum_sq += after * after
        if after > max_layer:
            max_layer = after
    return {
        "residual_delta_fro_norm": round(math.sqrt(sum_sq), 6),
        "max_layer_residual_fro_norm": round(max_layer, 6),
        "n_clipped": float(n_clipped),
    }


def compute_weight_norms(wrapped: Sequence[tuple[str, BackboneResidualLoRALinear]]) -> dict[str, float]:
    """Return global and max-layer Frobenius norms for both Backbone and Residual deltas."""
    b_sq = 0.0
    b_max = 0.0
    r_sq = 0.0
    r_max = 0.0
    for _, m in wrapped:
        bn_sq = m.backbone_delta_fro_norm_sq()
        rn_sq = m.residual_delta_fro_norm_sq()
        b_sq += bn_sq
        r_sq += rn_sq
        b_max = max(b_max, math.sqrt(bn_sq))
        r_max = max(r_max, math.sqrt(rn_sq))
    return {
        "backbone_delta_fro_norm": round(math.sqrt(b_sq), 6),
        "max_layer_backbone_fro_norm": round(b_max, 6),
        "residual_delta_fro_norm": round(math.sqrt(r_sq), 6),
        "max_layer_residual_fro_norm": round(r_max, 6),
    }


def save_backbone_state(
    wrapped: Sequence[tuple[str, BackboneResidualLoRALinear]],
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save frozen Shared Backbone LoRA weights cleanly to disk (CPU FP32 tensors)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    weights: dict[str, dict[str, torch.Tensor]] = {}
    for name, m in wrapped:
        weights[name] = {
            "backbone_A": m.backbone_A.detach().cpu().clone(),
            "backbone_B": m.backbone_B.detach().cpu().clone(),
        }
    payload = {
        "meta": {
            "n_layers": len(wrapped),
            "r_backbone": wrapped[0][1].r_backbone if wrapped else 0,
            "alpha_backbone": wrapped[0][1].alpha_backbone if wrapped else 0.0,
            **(metadata or {}),
        },
        "weights": weights,
    }
    torch.save(payload, out_path)


def load_backbone_state(
    wrapped: Sequence[tuple[str, BackboneResidualLoRALinear]],
    path: str | Path,
) -> dict[str, Any]:
    """Load Shared Backbone LoRA weights into `wrapped` in-place (never touches residual weights)."""
    in_path = Path(path)
    payload = torch.load(in_path, map_location="cpu", weights_only=True)
    weights = payload["weights"]
    wrapped_names = [name for name, _ in wrapped]
    missing = [name for name in wrapped_names if name not in weights]
    if missing:
        raise KeyError(f"Backbone checkpoint {in_path} missing {len(missing)} layer(s), e.g. {missing[:3]}")

    with torch.no_grad():
        for name, m in wrapped:
            st = weights[name]
            if tuple(st["backbone_A"].shape) != tuple(m.backbone_A.shape):
                raise ValueError(
                    f"Shape mismatch for {name}.backbone_A: ckpt={tuple(st['backbone_A'].shape)} vs model={tuple(m.backbone_A.shape)}"
                )
            if tuple(st["backbone_B"].shape) != tuple(m.backbone_B.shape):
                raise ValueError(
                    f"Shape mismatch for {name}.backbone_B: ckpt={tuple(st['backbone_B'].shape)} vs model={tuple(m.backbone_B.shape)}"
                )
            m.backbone_A.data.copy_(st["backbone_A"].to(device=m.backbone_A.device, dtype=m.backbone_A.dtype))
            m.backbone_B.data.copy_(st["backbone_B"].to(device=m.backbone_B.device, dtype=m.backbone_B.dtype))
    return dict(payload.get("meta", {}))


# =============================================================================
# 3. Exact Analytical Information Ceiling
# =============================================================================
def compute_information_ceiling(
    history_events: Sequence[dict[str, Any]],
    test_tasks: Sequence[dict[str, Any]],
    world_rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact analytical rule/service/layer/ALL16 ceiling given ONLY `history_events`.

    Every 2-axis PR deterministically reveals all 8 `SERVICE_RULES` for `e["service"]`
    and all 8 `LAYER_RULES` for `e["layer"]`. For an unseen service (resp. layer), each
    binary rule has independent 0.5 chance under balanced 2-zeros/2-ones worlds:
      - `p_svc = 1.0 if svc in seen_services else 0.5`
      - `p_lay = 1.0 if lay in seen_layers else 0.5`
      - `p_all16 = (1.0 if svc in seen_services else 0.5**8) * (1.0 if lay in seen_layers else 0.5**8)`
    """
    _ = world_rules  # Accepted for API completeness / optional future rule-prior extensions.
    seen_services = {str(e["service"]) for e in history_events}
    seen_layers = {str(e["layer"]) for e in history_events}

    n_svc_rules = len(SERVICE_RULES)
    n_lay_rules = len(LAYER_RULES)
    n_total_rules = n_svc_rules + n_lay_rules
    n_tasks = len(test_tasks)

    if n_tasks == 0:
        return {
            "ceiling_rule_pct": 0.0,
            "ceiling_service_pct": 0.0,
            "ceiling_layer_pct": 0.0,
            "ceiling_all16_pct": 0.0,
            "n_seen_services": len(seen_services),
            "n_seen_layers": len(seen_layers),
            "n_events": len(history_events),
        }

    svc_sum = 0.0
    lay_sum = 0.0
    rule_sum = 0.0
    all16_sum = 0.0
    for task in test_tasks:
        svc_seen = str(task["service"]) in seen_services
        lay_seen = str(task["layer"]) in seen_layers
        p_svc = 1.0 if svc_seen else 0.5
        p_lay = 1.0 if lay_seen else 0.5
        p_rule = (n_svc_rules * p_svc + n_lay_rules * p_lay) / float(n_total_rules)
        p_all16 = (1.0 if svc_seen else (0.5 ** n_svc_rules)) * (1.0 if lay_seen else (0.5 ** n_lay_rules))

        svc_sum += p_svc
        lay_sum += p_lay
        rule_sum += p_rule
        all16_sum += p_all16

    return {
        "ceiling_rule_pct": round(100.0 * rule_sum / n_tasks, 2),
        "ceiling_service_pct": round(100.0 * svc_sum / n_tasks, 2),
        "ceiling_layer_pct": round(100.0 * lay_sum / n_tasks, 2),
        "ceiling_all16_pct": round(100.0 * all16_sum / n_tasks, 2),
        "n_seen_services": len(seen_services),
        "n_seen_layers": len(seen_layers),
        "n_events": len(history_events),
    }


# =============================================================================
# 4. Balanced 2-Axis Retriever & Shared BM25 Retriever
# =============================================================================
class BalancedTwoAxisRetriever:
    """Oracle-world, N-event-bounded 2-axis retriever.

    Given ONLY `history_events` (e.g. `events[:N]` of the current world):
      - For query `(service, layer)`, selects at most 1 PR matching `service == svc`
        and at most 1 PR matching `layer == lay`, preferring strictly distinct PRs.
      - If either axis is missing from `history_events` and `fill_fallback=True`,
        fills remaining slots up to `min(k, len(history_events))` with distinct PRs
        from `history_events` (ZERO peeking past `N` and ZERO cross-world leakage).
    """

    def __init__(self, history_events: Sequence[dict[str, Any]], fill_fallback: bool = True) -> None:
        self.events: list[dict[str, Any]] = list(history_events)
        self.fill_fallback = bool(fill_fallback)

    def retrieve(self, service: str, layer: str, k: int = 2) -> list[dict[str, Any]]:
        if k <= 0 or not self.events:
            return []

        svc_idxs = [i for i, e in enumerate(self.events) if e.get("service") == service]
        lay_idxs = [i for i, e in enumerate(self.events) if e.get("layer") == layer]

        chosen: list[int] = []
        if svc_idxs and lay_idxs:
            # Prefer a strictly distinct (svc_idx, lay_idx) pair whenever possible.
            pair_found = False
            for si in svc_idxs:
                for li in lay_idxs:
                    if si != li:
                        chosen = [si, li]
                        pair_found = True
                        break
                if pair_found:
                    break
            if not pair_found:
                chosen = [svc_idxs[0]]
        elif svc_idxs:
            chosen = [svc_idxs[0]]
        elif lay_idxs:
            chosen = [lay_idxs[0]]

        chosen = chosen[:k]

        if self.fill_fallback:
            target_len = min(k, len(self.events))
            for i in range(len(self.events)):
                if len(chosen) >= target_len:
                    break
                if i not in chosen:
                    chosen.append(i)

        return [self.events[i] for i in chosen]

    def format_context(self, service: str, layer: str, k: int = 2) -> str:
        docs = self.retrieve(service=service, layer=layer, k=k)
        if not docs:
            return ""
        parts = [
            "Reference accepted PRs from this repository (follow the matching `Service` conventions "
            "and matching `Layer` conventions):"
        ]
        for idx, pr in enumerate(docs, start=1):
            svc = pr.get("service", pr.get("domain", "unknown"))
            lay = pr.get("layer", "unknown")
            parts.append(
                f"### Reference PR #{idx} (Service: `{svc}` | Layer: `{lay}`)\n"
                f"```python\n{pr['accepted_code'].strip()}\n```"
            )
        return "\n\n".join(parts)


class SharedBM25Retriever:
    """Standard Okapi BM25 over a shared list of `(index_text, pr_dict)` documents."""

    def __init__(self, docs: Sequence[tuple[str, dict[str, Any]]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs: list[tuple[str, dict[str, Any]]] = list(docs)
        self.k1 = float(k1)
        self.b = float(b)
        self.toks_list: list[list[str]] = [self._tokenize(t) for t, _ in self.docs]
        self.n_docs = max(1, len(self.docs))
        self.avgdl = sum(len(t) for t in self.toks_list) / self.n_docs
        self.df: Counter[str] = Counter()
        self.tfs: list[Counter[str]] = []
        for toks in self.toks_list:
            c = Counter(toks)
            self.tfs.append(c)
            for term in c:
                self.df[term] += 1

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9_]+", text.lower())

    def retrieve(self, query_text: str, top_k: int = 2) -> list[dict[str, Any]]:
        if not self.docs or top_k <= 0:
            return []
        q_toks = self._tokenize(query_text)
        scored: list[tuple[float, int]] = []
        for idx, tf in enumerate(self.tfs):
            dl = len(self.toks_list[idx])
            score = 0.0
            for term in q_toks:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                df = self.df[term]
                idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, self.avgdl)))
                score += idf * (f * (self.k1 + 1.0) / max(1e-8, denom))
            scored.append((score, idx))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [self.docs[idx][1] for _, idx in scored[:top_k]]

    def format_context(self, query_text: str, top_k: int = 2) -> str:
        docs = self.retrieve(query_text, top_k=top_k)
        if not docs:
            return ""
        parts = ["Reference accepted PRs from repository history:"]
        for idx, pr in enumerate(docs, start=1):
            svc = pr.get("service", pr.get("domain", "unknown"))
            lay = pr.get("layer", "unknown")
            parts.append(
                f"### Reference PR #{idx} (Service: `{svc}` | Layer: `{lay}`)\n"
                f"```python\n{pr['accepted_code'].strip()}\n```"
            )
        return "\n\n".join(parts)


# =============================================================================
# 5. Batched Greedy Generation & Deterministic 2-Axis Scoring
# =============================================================================
@torch.no_grad()
def batched_greedy_generate(
    model: Any,
    tok: Any,
    chat_prompts: Sequence[str],
    device: torch.device,
    batch_size: int = 8,
    max_new_tokens: int = 512,
    max_input_tokens: int = 4096,
) -> tuple[list[str], list[int]]:
    """Left-padded batched greedy decoding that ALWAYS restores `tok.padding_side`."""
    if not chat_prompts:
        return [], []

    model.eval()
    prev_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    outputs: list[str] = []
    prompt_lens: list[int] = []

    try:
        for start in range(0, len(chat_prompts), max(1, int(batch_size))):
            sub = list(chat_prompts[start : start + max(1, int(batch_size))])
            enc = tok(
                sub,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_tokens,
                add_special_tokens=False,
            )
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            prompt_lens.extend(int(x) for x in mask.sum(dim=1).cpu().tolist())
            in_len = int(ids.shape[1])

            gen = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                use_cache=True,
            )
            decoded = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
            outputs.extend(txt.strip() for txt in decoded)
    finally:
        tok.padding_side = prev_side

    return outputs, prompt_lens


def score_generated_tasks(
    test_tasks: Sequence[dict[str, Any]],
    raw_outputs: Sequence[str],
    prompt_tokens: Sequence[int],
) -> dict[str, Any]:
    """Deterministically score generated Python modules across all 16 rules (8 Service + 8 Layer) + unit tests."""
    if len(test_tasks) != len(raw_outputs) or len(test_tasks) != len(prompt_tokens):
        raise ValueError(
            f"Length mismatch: tasks={len(test_tasks)}, outputs={len(raw_outputs)}, prompt_tokens={len(prompt_tokens)}"
        )

    n = len(test_tasks)
    if n == 0:
        return {
            "n_tasks": 0,
            "mean_rule_pct": 0.0,
            "mean_service_rule_pct": 0.0,
            "mean_layer_rule_pct": 0.0,
            "mean_all16_pct": 0.0,
            "mean_func_pct": 0.0,
            "mean_parse_pct": 0.0,
            "mean_joint_pct": 0.0,
            "mean_prompt_tokens": 0.0,
            "per_rule_pct": {r: 0.0 for r in ALL_RULES},
        }

    rule_hits: dict[str, int] = {r: 0 for r in ALL_RULES}
    total_rules_passed = 0
    total_rules_possible = 0
    svc_passed = 0
    svc_possible = 0
    lay_passed = 0
    lay_possible = 0
    all16_ok = 0
    func_ok = 0
    parse_ok = 0
    joint_ok = 0

    for task, raw in zip(test_tasks, raw_outputs):
        code = extract_python_code(raw)
        ast_res = check_conventions_ast(code, task["func_name"], task["target_rules"])
        fn_res = evaluate_functional_tests(code, task["func_name"], task["arg2_name"], task["test_cases"])

        rpass = ast_res["rule_pass"]
        for r in ALL_RULES:
            if rpass.get(r, False):
                rule_hits[r] += 1

        total_rules_passed += int(ast_res["n_passed"])
        total_rules_possible += int(ast_res["n_total"])
        svc_passed += sum(1 for r in SERVICE_RULES if rpass.get(r, False))
        svc_possible += len(SERVICE_RULES)
        lay_passed += sum(1 for r in LAYER_RULES if rpass.get(r, False))
        lay_possible += len(LAYER_RULES)

        if ast_res["parse_ok"]:
            parse_ok += 1
        if ast_res["all_passed"]:
            all16_ok += 1
        if fn_res["all_tests_passed"]:
            func_ok += 1
        if ast_res["all_passed"] and fn_res["all_tests_passed"]:
            joint_ok += 1

    return {
        "n_tasks": n,
        "mean_rule_pct": round(100.0 * total_rules_passed / max(1, total_rules_possible), 2),
        "mean_service_rule_pct": round(100.0 * svc_passed / max(1, svc_possible), 2),
        "mean_layer_rule_pct": round(100.0 * lay_passed / max(1, lay_possible), 2),
        "mean_all16_pct": round(100.0 * all16_ok / n, 2),
        "mean_func_pct": round(100.0 * func_ok / n, 2),
        "mean_parse_pct": round(100.0 * parse_ok / n, 2),
        "mean_joint_pct": round(100.0 * joint_ok / n, 2),
        "mean_prompt_tokens": round(sum(prompt_tokens) / float(n), 1),
        "per_rule_pct": {r: round(100.0 * rule_hits[r] / n, 2) for r in ALL_RULES},
    }
