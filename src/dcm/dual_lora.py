#!/usr/bin/env python3
"""Pure-PyTorch Dual-LoRA (Slow + Fast) and Rank-Matched Single-LoRA modules.

Implements:
    W_eff = W_0 + DeltaW_slow + DeltaW_fast

Safeguards enforced by design:
- Frozen base weights (W_0).
- FP32 LoRA parameters with BF16/FP16-safe forward pass (prevents BF16 small-LR underflow).
- Safe Fast reset: Kaiming-uniform re-init of fast_A + zero init of fast_B (never zero both!).
- Exact Frobenius norm diagnostics without materializing (out x in) matrices.
- In-place state export/import that preserves nn.Parameter identities and optimizer states
  (enabling zero-extra-VRAM frozen teacher logit computation and sleep rollback).
- Assistant-only masked CE + KL distillation loss (labels != -100).
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_PROJECTIONS: tuple[str, ...] = (
    "q_proj",
    "v_proj",
    "o_proj",
    "up_proj",
    "down_proj",
)


class SingleLoRALinear(nn.Module):
    """Rank-matched Single-LoRA control wrapper (W_eff = W_0 + DeltaW)."""

    def __init__(
        self,
        base: nn.Linear,
        r: int = 24,
        alpha: float = 48.0,
        dropout: float = 0.05,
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
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()
        self.enabled = True

        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=device, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        h = self.dropout(x).to(self.lora_A.dtype)
        delta = F.linear(F.linear(h, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    def export_state_cpu(self) -> dict[str, torch.Tensor]:
        return {
            "lora_A": self.lora_A.detach().cpu().clone(),
            "lora_B": self.lora_B.detach().cpu().clone(),
        }

    def import_state_cpu(self, state: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.lora_A.data.copy_(state["lora_A"].to(device=self.lora_A.device, dtype=self.lora_A.dtype))
            self.lora_B.data.copy_(state["lora_B"].to(device=self.lora_B.device, dtype=self.lora_B.dtype))

    def delta_frobenius_norm_sq(self) -> float:
        """Exact ||scaling * B @ A||_F^2 = scaling^2 * tr((B^T B)(A A^T))."""
        with torch.no_grad():
            btb = self.lora_B.t() @ self.lora_B
            aat = self.lora_A @ self.lora_A.t()
            val = float((btb * aat).sum().item()) * (self.scaling ** 2)
            return max(0.0, val)


class DualLoRALinear(nn.Module):
    """Dual-LoRA wrapper with independent Slow (consolidative) and Fast (plastic) adapters."""

    def __init__(
        self,
        base: nn.Linear,
        r_slow: int = 16,
        alpha_slow: float = 32.0,
        r_fast: int = 8,
        alpha_fast: float = 16.0,
        dropout: float = 0.05,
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
        self.slow_dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()

        self.r_fast = int(r_fast)
        self.alpha_fast = float(alpha_fast)
        self.fast_scaling = self.alpha_fast / float(self.r_fast)
        self.fast_dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()

        self.slow_enabled = True
        self.fast_enabled = True
        self.fast_gate: float | torch.Tensor = 1.0

        device = base.weight.device
        self.slow_A = nn.Parameter(torch.empty((self.r_slow, self.in_features), device=device, dtype=torch.float32))
        self.slow_B = nn.Parameter(torch.zeros((self.out_features, self.r_slow), device=device, dtype=torch.float32))
        self.fast_A = nn.Parameter(torch.empty((self.r_fast, self.in_features), device=device, dtype=torch.float32))
        self.fast_B = nn.Parameter(torch.zeros((self.out_features, self.r_fast), device=device, dtype=torch.float32))

        self.reset_slow()
        self.reset_fast()

    def reset_slow(self) -> None:
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.slow_A, a=math.sqrt(5))
            nn.init.zeros_(self.slow_B)

    def reset_fast(self) -> None:
        """Safe Fast reset: Kaiming-init A_fast, zero ONLY B_fast so DeltaW_fast=0 with non-zero gradients."""
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.fast_A, a=math.sqrt(5))
            nn.init.zeros_(self.fast_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.slow_enabled:
            hs = self.slow_dropout(x).to(self.slow_A.dtype)
            ds = F.linear(F.linear(hs, self.slow_A), self.slow_B) * self.slow_scaling
            out = out + ds.to(out.dtype)
        if self.fast_enabled:
            gate = self.fast_gate
            if isinstance(gate, torch.Tensor):
                g = gate.view(-1, *([1] * (x.dim() - 1))) if gate.dim() == 1 else gate
                hf = self.fast_dropout(x).to(self.fast_A.dtype)
                df = F.linear(F.linear(hf, self.fast_A), self.fast_B) * self.fast_scaling
                out = out + (df * g.to(device=x.device, dtype=df.dtype)).to(out.dtype)
            elif float(gate) != 0.0:
                hf = self.fast_dropout(x).to(self.fast_A.dtype)
                df = F.linear(F.linear(hf, self.fast_A), self.fast_B) * (self.fast_scaling * float(gate))
                out = out + df.to(out.dtype)
        return out

    def export_state_cpu(self, which: str = "both") -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        if which in ("slow", "both"):
            out["slow_A"] = self.slow_A.detach().cpu().clone()
            out["slow_B"] = self.slow_B.detach().cpu().clone()
        if which in ("fast", "both"):
            out["fast_A"] = self.fast_A.detach().cpu().clone()
            out["fast_B"] = self.fast_B.detach().cpu().clone()
        return out

    def import_state_cpu(self, state: dict[str, torch.Tensor], which: str = "both") -> None:
        with torch.no_grad():
            if which in ("slow", "both") and "slow_A" in state:
                self.slow_A.data.copy_(state["slow_A"].to(device=self.slow_A.device, dtype=self.slow_A.dtype))
                self.slow_B.data.copy_(state["slow_B"].to(device=self.slow_B.device, dtype=self.slow_B.dtype))
            if which in ("fast", "both") and "fast_A" in state:
                self.fast_A.data.copy_(state["fast_A"].to(device=self.fast_A.device, dtype=self.fast_A.dtype))
                self.fast_B.data.copy_(state["fast_B"].to(device=self.fast_B.device, dtype=self.fast_B.dtype))

    def slow_delta_frobenius_norm_sq(self) -> float:
        with torch.no_grad():
            btb = self.slow_B.t() @ self.slow_B
            aat = self.slow_A @ self.slow_A.t()
            val = float((btb * aat).sum().item()) * (self.slow_scaling ** 2)
            return max(0.0, val)

    def fast_delta_frobenius_norm_sq(self) -> float:
        with torch.no_grad():
            btb = self.fast_B.t() @ self.fast_B
            aat = self.fast_A @ self.fast_A.t()
            val = float((btb * aat).sum().item()) * (self.fast_scaling ** 2)
            return max(0.0, val)

    def merge_fast_into_slow_svd(self, gamma: float = 1.0) -> float:
        """Exact thin-QR truncated SVD merge of (DeltaW_slow + gamma * DeltaW_fast) into Slow.

        - Never materializes the full (out_features x in_features) matrix.
        - When Slow is zero and r_fast <= r_slow (1st Sleep), reconstruction error is 0.000000.
        - Any unused zero-singular-value Slow slots get Kaiming-initialized slow_A (with zero slow_B)
          so all r_slow slots receive non-zero gradients during sleep refinement.
        Returns relative Frobenius truncation error in [0, 1].
        """
        if gamma == 0.0:
            return 0.0
        with torch.no_grad():
            b_slow = self.slow_B.float() * self.slow_scaling
            b_fast = self.fast_B.float() * (self.fast_scaling * float(gamma))
            b_cat = torch.cat([b_slow, b_fast], dim=1)  # (out, r_s + r_f)
            a_cat = torch.cat([self.slow_A.float(), self.fast_A.float()], dim=0)  # (r_s + r_f, in)

            if float(b_cat.abs().max().item()) < 1e-12 or float(a_cat.abs().max().item()) < 1e-12:
                return 0.0

            q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
            q_a, r_a = torch.linalg.qr(a_cat.t(), mode="reduced")
            core = r_b @ r_a.t()
            u, s, vh = torch.linalg.svd(core, full_matrices=False)

            r_keep = min(self.r_slow, int(s.numel()))
            s_r = s[:r_keep]
            u_r = u[:, :r_keep]
            vh_r = vh[:r_keep, :]

            total_e = float((s ** 2).sum().item())
            kept_e = float((s_r ** 2).sum().item())
            rel_err = math.sqrt(max(0.0, total_e - kept_e) / max(total_e, 1e-12))

            inv_sqrt_scale = 1.0 / math.sqrt(self.slow_scaling)
            sqrt_s = torch.sqrt(s_r.clamp(min=0.0))
            new_b = torch.zeros_like(self.slow_B, dtype=torch.float32)
            new_a = torch.empty_like(self.slow_A, dtype=torch.float32)
            nn.init.kaiming_uniform_(new_a, a=math.sqrt(5))

            active_mask = s_r > 1e-7
            n_active = int(active_mask.sum().item())
            if n_active > 0:
                new_b[:, :n_active] = ((q_b @ u_r[:, :n_active]) * sqrt_s[:n_active].unsqueeze(0)) * inv_sqrt_scale
                new_a[:n_active, :] = (sqrt_s[:n_active].unsqueeze(1) * (vh_r[:n_active, :] @ q_a.t())) * inv_sqrt_scale

            self.slow_B.data.copy_(new_b.to(device=self.slow_B.device, dtype=self.slow_B.dtype))
            self.slow_A.data.copy_(new_a.to(device=self.slow_A.device, dtype=self.slow_A.dtype))
            return rel_err


def _freeze_all_params(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def inject_single_lora(
    model: nn.Module,
    r: int = 24,
    alpha: float = 48.0,
    dropout: float = 0.05,
    targets: Iterable[str] = TARGET_PROJECTIONS,
) -> list[tuple[str, SingleLoRALinear]]:
    """Replace target nn.Linear submodules with SingleLoRALinear wrappers."""
    _freeze_all_params(model)
    target_set = set(targets)
    wrapped: list[tuple[str, SingleLoRALinear]] = []

    for full_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_set and isinstance(child, nn.Linear):
                wrapper = SingleLoRALinear(child, r=r, alpha=alpha, dropout=dropout)
                setattr(module, child_name, wrapper)
                key = f"{full_name}.{child_name}" if full_name else child_name
                wrapped.append((key, wrapper))

    if not wrapped:
        raise RuntimeError(f"No target Linear layers matched {sorted(target_set)}")
    return wrapped


def inject_dual_lora(
    model: nn.Module,
    r_slow: int = 16,
    alpha_slow: float = 32.0,
    r_fast: int = 8,
    alpha_fast: float = 16.0,
    dropout: float = 0.05,
    targets: Iterable[str] = TARGET_PROJECTIONS,
) -> list[tuple[str, DualLoRALinear]]:
    """Replace target nn.Linear submodules with DualLoRALinear wrappers."""
    _freeze_all_params(model)
    target_set = set(targets)
    wrapped: list[tuple[str, DualLoRALinear]] = []

    for full_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_set and isinstance(child, nn.Linear):
                wrapper = DualLoRALinear(
                    child,
                    r_slow=r_slow,
                    alpha_slow=alpha_slow,
                    r_fast=r_fast,
                    alpha_fast=alpha_fast,
                    dropout=dropout,
                )
                setattr(module, child_name, wrapper)
                key = f"{full_name}.{child_name}" if full_name else child_name
                wrapped.append((key, wrapper))

    if not wrapped:
        raise RuntimeError(f"No target Linear layers matched {sorted(target_set)}")
    return wrapped


def unwrap_lora(model: nn.Module) -> int:
    """Restore original nn.Linear modules in-place so the same base model can be reused cleanly."""
    restored = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, (SingleLoRALinear, DualLoRALinear)):
                setattr(module, child_name, child.base)
                restored += 1
    _freeze_all_params(model)
    return restored


def set_single_mode(
    wrapped: list[tuple[str, SingleLoRALinear]],
    train: bool = True,
    enabled: bool = True,
) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for _, m in wrapped:
        m.enabled = enabled
        m.lora_A.requires_grad_(train)
        m.lora_B.requires_grad_(train)
        if train:
            params.extend([m.lora_A, m.lora_B])
    return params


def set_dual_mode(
    wrapped: list[tuple[str, DualLoRALinear]],
    train_slow: bool,
    train_fast: bool,
    slow_enabled: bool = True,
    fast_enabled: bool = True,
) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for _, m in wrapped:
        m.slow_enabled = slow_enabled
        m.fast_enabled = fast_enabled
        m.slow_A.requires_grad_(train_slow)
        m.slow_B.requires_grad_(train_slow)
        m.fast_A.requires_grad_(train_fast)
        m.fast_B.requires_grad_(train_fast)
        if train_slow:
            params.extend([m.slow_A, m.slow_B])
        if train_fast:
            params.extend([m.fast_A, m.fast_B])
    return params


def reset_dual_fast(wrapped: list[tuple[str, DualLoRALinear]]) -> None:
    for _, m in wrapped:
        m.reset_fast()
        m.fast_gate = 1.0


def set_dual_fast_gate(
    wrapped: list[tuple[str, DualLoRALinear]],
    gate: float | torch.Tensor = 1.0,
) -> None:
    """Set scalar or per-example batch tensor gate g_fast in [0, 1] across all DualLoRA layers."""
    for _, m in wrapped:
        m.fast_gate = gate


class FastPromptGate:
    """Autonomous one-class subspace gate g_fast(x) in (0, 1) with ZERO test-time topic labels.

    Fitted strictly on the active Fast training stream (e.g. T3 Topic-B prompts alone — zero Topic-A data!).
    Uses split-calibrated PCA reconstruction residual on frozen base embeddings so transformer outlier
    channels / shared boilerplate directions never collapse cosine similarity.
    """

    def __init__(self, k_std: float = 4.0, n_components: int = 16, layer_idx: int = 0) -> None:
        self.k_std = float(k_std)
        self.n_components = int(n_components)
        self.layer_idx = int(layer_idx)
        self.mean_vec: torch.Tensor | None = None
        self.basis: torch.Tensor | None = None  # (K, D) orthonormal rows
        self.mean_res: float = 0.0
        self.std_res: float = 0.01
        self.threshold: float = 0.05
        self.sharpness: float = 100.0

    def _residual_norm(self, embs: torch.Tensor) -> torch.Tensor:
        assert self.mean_vec is not None and self.basis is not None
        mu = self.mean_vec.to(device=embs.device, dtype=embs.dtype)
        b = self.basis.to(device=embs.device, dtype=embs.dtype)
        centered = embs - mu
        proj = (centered @ b.t()) @ b
        return (centered - proj).norm(dim=-1)

    def fit(self, embeddings: torch.Tensor) -> dict[str, float]:
        """Fit one-class PCA subspace on 75% of B_train and calibrate residual threshold on held-out 25%."""
        with torch.no_grad():
            embs = embeddings.detach().float().cpu()
            n = int(embs.shape[0])
            if n >= 32:
                n_fit = max(16, int(round(0.75 * n)))
                fit_x = embs[:n_fit]
                cal_x = embs[n_fit:]
            else:
                fit_x = embs
                cal_x = embs

            self.mean_vec = fit_x.mean(dim=0, keepdim=True)
            xc = fit_x - self.mean_vec
            _, _, vh = torch.linalg.svd(xc, full_matrices=False)
            k = min(self.n_components, int(vh.shape[0]), max(1, int(fit_x.shape[0]) - 2))
            self.basis = vh[:k].contiguous()

            cal_res = self._residual_norm(cal_x)
            self.mean_res = float(cal_res.mean().item())
            self.std_res = max(float(cal_res.std(unbiased=False).item()), 1e-4)
            self.threshold = self.mean_res + self.k_std * self.std_res
            # Scale-invariant sharpness: at mean_res -> sigmoid(+2*k_std) >= 0.999; far above threshold -> 0.0
            self.sharpness = 2.0 / max(self.std_res, 1e-4)
            return {
                "n_fit": int(fit_x.shape[0]),
                "n_cal": int(cal_x.shape[0]),
                "n_components": k,
                "layer_idx": self.layer_idx,
                "mean_res": round(self.mean_res, 6),
                "std_res": round(self.std_res, 6),
                "threshold": round(self.threshold, 6),
                "sharpness": round(self.sharpness, 2),
            }

    def score(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (gates in (0, 1), affinity = -residual_norm) where higher affinity = more in-domain."""
        if self.mean_vec is None or self.basis is None:
            raise RuntimeError("FastPromptGate must be fitted before scoring")
        with torch.no_grad():
            embs = embeddings.detach().float()
            res = self._residual_norm(embs)
            gates = torch.sigmoid((self.threshold - res) * self.sharpness)
            return gates, -res


@torch.no_grad()
def extract_base_prompt_embeddings(
    model: nn.Module,
    wrapped: list[tuple[str, DualLoRALinear]],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    layer_idx: int = 0,
) -> torch.Tensor:
    """Extract mean-pooled frozen base prompt embeddings (layer 0 = zero-overhead input embeddings!)."""
    if int(layer_idx) == 0 and hasattr(model, "get_input_embeddings"):
        embed_fn = model.get_input_embeddings()
        if embed_fn is not None:
            h = embed_fn(input_ids).float()
            mask = attention_mask.unsqueeze(-1).float()
            return (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    saved = [(m.slow_enabled, m.fast_enabled) for _, m in wrapped]
    was_training = model.training
    try:
        for _, m in wrapped:
            m.slow_enabled = False
            m.fast_enabled = False
        model.eval()
        position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        try:
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_hidden_states=True,
                use_cache=False,
            )
        except TypeError:
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
        hs = out.hidden_states
        idx = (len(hs) // 2) if layer_idx < 0 else int(layer_idx)
        h = hs[idx].float()  # (B, T, D)
        mask = attention_mask.unsqueeze(-1).float()
        return (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    finally:
        for (_, m), (se, fe) in zip(wrapped, saved):
            m.slow_enabled = se
            m.fast_enabled = fe
        if was_training:
            model.train()


def merge_dual_fast_into_slow_svd(
    wrapped: list[tuple[str, DualLoRALinear]],
    gamma: float = 1.0,
) -> dict[str, float]:
    """Warm-consolidate (DeltaW_slow + gamma * DeltaW_fast) into Slow across all DualLoRA layers."""
    errs = [m.merge_fast_into_slow_svd(gamma=gamma) for _, m in wrapped]
    return {
        "gamma": float(gamma),
        "mean_rel_trunc_err": round(sum(errs) / max(1, len(errs)), 6),
        "max_rel_trunc_err": round(max(errs) if errs else 0.0, 6),
    }


def compute_slow_orthogonal_bases(
    wrapped: list[tuple[str, DualLoRALinear]],
    svd_tol: float = 1e-5,
) -> dict[str, tuple[torch.Tensor | None, torch.Tensor | None]]:
    """Precompute orthonormal input (Q_in) and output (Q_out) subspace bases of frozen Slow."""
    bases: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
    with torch.no_grad():
        for name, m in wrapped:
            if m.slow_delta_frobenius_norm_sq() <= 1e-10:
                bases[name] = (None, None)
                continue
            u_in, s_in, _ = torch.linalg.svd(m.slow_A.detach().float().t(), full_matrices=False)
            keep_in = s_in > svd_tol
            q_in = u_in[:, keep_in].to(device=m.fast_A.device, dtype=m.fast_A.dtype) if bool(keep_in.any()) else None

            u_out, s_out, _ = torch.linalg.svd(m.slow_B.detach().float(), full_matrices=False)
            keep_out = s_out > svd_tol
            q_out = u_out[:, keep_out].to(device=m.fast_B.device, dtype=m.fast_B.dtype) if bool(keep_out.any()) else None

            bases[name] = (q_in, q_out)
    return bases


def project_fast_orthogonal_and_clamp(
    wrapped: list[tuple[str, DualLoRALinear]],
    bases: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] | None = None,
    max_fast_to_slow_ratio: float = 0.0,
) -> dict[str, float]:
    """Enforce double-orthogonality (fast_A _|_ slow_A, fast_B _|_ slow_B) and optional per-layer norm cap."""
    clamped_layers = 0
    with torch.no_grad():
        for name, m in wrapped:
            if bases is not None:
                q_in, q_out = bases.get(name, (None, None))
                if q_in is not None:
                    # fast_A <- fast_A - (fast_A @ Q_in) @ Q_in^T
                    m.fast_A.data.sub_((m.fast_A.data @ q_in) @ q_in.t())
                if q_out is not None:
                    # fast_B <- fast_B - Q_out @ (Q_out^T @ fast_B)
                    m.fast_B.data.sub_(q_out @ (q_out.t() @ m.fast_B.data))

            if max_fast_to_slow_ratio > 0.0:
                slow_norm = math.sqrt(m.slow_delta_frobenius_norm_sq())
                if slow_norm > 1e-6:
                    fast_norm = math.sqrt(m.fast_delta_frobenius_norm_sq())
                    cap = float(max_fast_to_slow_ratio) * slow_norm
                    if fast_norm > cap:
                        m.fast_B.data.mul_(cap / fast_norm)
                        clamped_layers += 1
    return {"clamped_layers": clamped_layers}


def export_single_state(wrapped: list[tuple[str, SingleLoRALinear]]) -> dict[str, dict[str, torch.Tensor]]:
    return {name: m.export_state_cpu() for name, m in wrapped}


def import_single_state(
    wrapped: list[tuple[str, SingleLoRALinear]],
    state: dict[str, dict[str, torch.Tensor]],
) -> None:
    for name, m in wrapped:
        m.import_state_cpu(state[name])


def export_dual_state(
    wrapped: list[tuple[str, DualLoRALinear]],
    which: str = "both",
) -> dict[str, dict[str, torch.Tensor]]:
    return {name: m.export_state_cpu(which=which) for name, m in wrapped}


def import_dual_state(
    wrapped: list[tuple[str, DualLoRALinear]],
    state: dict[str, dict[str, torch.Tensor]],
    which: str = "both",
) -> None:
    for name, m in wrapped:
        m.import_state_cpu(state[name], which=which)


def dual_weight_norms(wrapped: list[tuple[str, DualLoRALinear]]) -> dict[str, float]:
    slow_sq = sum(m.slow_delta_frobenius_norm_sq() for _, m in wrapped)
    fast_sq = sum(m.fast_delta_frobenius_norm_sq() for _, m in wrapped)
    slow_norm = math.sqrt(slow_sq)
    fast_norm = math.sqrt(fast_sq)
    return {
        "slow_delta_l2": round(slow_norm, 6),
        "fast_delta_l2": round(fast_norm, 6),
        "fast_to_slow_ratio": round(fast_norm / max(slow_norm, 1e-8), 6),
    }


def single_weight_norm(wrapped: list[tuple[str, SingleLoRALinear]]) -> float:
    return round(math.sqrt(sum(m.delta_frobenius_norm_sq() for _, m in wrapped)), 6)


def count_trainable_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def compute_masked_ce_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    labels: torch.Tensor,
    kl_weight: float = 0.5,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, float, float]:
    """Causal LM CE + assistant-only masked KL divergence (labels != -100).

    KL is computed strictly on valid assistant answer tokens:
        KL(p_teacher || p_student) = sum p_teacher * (log p_teacher - log p_student) * T^2
    Returns (total_loss, ce_scalar, kl_scalar).
    """
    shift_student = student_logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels != -100

    if not bool(valid.any().item()):
        zero = shift_student.sum() * 0.0
        return zero, 0.0, 0.0

    s_valid = shift_student[valid].float()
    y_valid = shift_labels[valid]
    ce_loss = F.cross_entropy(s_valid, y_valid)

    if teacher_logits is None or kl_weight <= 0.0:
        return ce_loss, float(ce_loss.detach().item()), 0.0

    shift_teacher = teacher_logits[:, :-1, :].contiguous()
    t_valid = shift_teacher[valid].detach().float()

    inv_t = 1.0 / float(temperature)
    log_p_student = F.log_softmax(s_valid * inv_t, dim=-1)
    log_p_teacher = F.log_softmax(t_valid * inv_t, dim=-1)
    p_teacher = log_p_teacher.exp()
    kl_per_token = (p_teacher * (log_p_teacher - log_p_student)).sum(dim=-1)
    kl_loss = kl_per_token.mean() * (float(temperature) ** 2)

    total_loss = ce_loss + float(kl_weight) * kl_loss
    return total_loss, float(ce_loss.detach().item()), float(kl_loss.detach().item())
