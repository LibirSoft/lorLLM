"""Distillation (KL) + Next-Token Prediction losses for Teacher-Student training."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def compute_distillation_and_lm_loss(
    student_logits: torch.Tensor,
    teacher_logits: Optional[torch.Tensor],
    student_labels: torch.Tensor,
    teacher_labels: Optional[torch.Tensor],
    lambda_kd: float = 1.0,
    lambda_lm: float = 1.0,
    temperature: float = 1.0,
    top_k: Optional[int] = 256,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute combined top-k KL distillation and cross-entropy loss on answer tokens."""
    s_shift_logits = student_logits[:, :-1, :]
    s_shift_labels = student_labels[:, 1:]
    s_mask = s_shift_labels != -100

    s_valid = s_shift_logits[s_mask]
    target_ids = s_shift_labels[s_mask]

    if s_valid.shape[0] == 0:
        raise ValueError("Student batch contains zero valid target tokens.")

    lm_loss = F.cross_entropy(s_valid.float(), target_ids)

    if teacher_logits is not None and teacher_labels is not None and lambda_kd > 0.0:
        t_shift_logits = teacher_logits[:, :-1, :]
        t_shift_labels = teacher_labels[:, 1:]
        t_mask = t_shift_labels != -100
        t_valid = t_shift_logits[t_mask]
        t_targets = t_shift_labels[t_mask]

        if s_valid.shape[0] != t_valid.shape[0]:
            raise ValueError(
                f"Teacher/Student valid answer token mismatch: "
                f"student={s_valid.shape[0]} vs teacher={t_valid.shape[0]}"
            )
        if not torch.equal(target_ids, t_targets):
            raise ValueError("Teacher/Student target token IDs are not aligned.")

        temp = float(temperature)
        t_float = t_valid.detach().float()
        s_float = s_valid.float()
        if top_k is not None and 0 < top_k < t_float.shape[-1]:
            t_top, top_idx = torch.topk(t_float, k=top_k, dim=-1)
            s_top = torch.gather(s_float, dim=-1, index=top_idx)
            kd_loss = F.kl_div(
                F.log_softmax(s_top / temp, dim=-1),
                F.softmax(t_top / temp, dim=-1),
                reduction="batchmean",
            ) * (temp * temp)
        else:
            kd_loss = F.kl_div(
                F.log_softmax(s_float / temp, dim=-1),
                F.softmax(t_float / temp, dim=-1),
                reduction="batchmean",
            ) * (temp * temp)
    else:
        kd_loss = s_valid.new_zeros((), dtype=torch.float32)

    total_loss = lambda_kd * kd_loss + lambda_lm * lm_loss
    token_acc = (s_valid.argmax(dim=-1) == target_ids).float().mean().item()

    metrics = {
        "loss": float(total_loss.detach().item()),
        "kd_loss": float(kd_loss.detach().item()),
        "lm_loss": float(lm_loss.detach().item()),
        "token_acc": float(token_acc),
    }
    return total_loss, metrics


def compute_distillation_loss_from_topk(
    student_logits: torch.Tensor,
    student_labels: torch.Tensor,
    teacher_top_vals: Optional[torch.Tensor],
    teacher_top_idx: Optional[torch.Tensor],
    teacher_targets: Optional[torch.Tensor],
    lambda_kd: float = 1.0,
    lambda_lm: float = 1.0,
    temperature: float = 1.0,
    confidence_gated_kd: bool = False,
    tail_token_weight: float = 1.0,
    eos_token_weight: float = 1.0,
    eos_token_id: Optional[int] = None,
    kd_gold_prob_threshold: Optional[float] = None,
    early_span_weighting: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute top-k KL distillation + NTP loss from pre-extracted Teacher top-k tensors."""
    s_shift_logits = student_logits[:, :-1, :]
    s_shift_labels = student_labels[:, 1:]
    s_mask = s_shift_labels != -100

    s_valid = s_shift_logits[s_mask]
    target_ids = s_shift_labels[s_mask]

    if s_valid.shape[0] == 0:
        raise ValueError("Student batch contains zero valid target tokens.")

    is_eos = (
        target_ids == int(eos_token_id)
        if eos_token_id is not None
        else torch.zeros_like(target_ids, dtype=torch.bool)
    )
    if early_span_weighting:
        ans_pos = (torch.cumsum(s_mask.long(), dim=1) - 1)[s_mask]
        tok_w = torch.ones_like(target_ids, dtype=torch.float32)
        tok_w = torch.where((ans_pos == 0) & (~is_eos), 1.2, tok_w)
        tok_w = torch.where((ans_pos >= 1) & (ans_pos <= 4) & (~is_eos), 1.5, tok_w)
        tok_w = tok_w / tok_w.mean().clamp_min(1e-6)
        lm_per_tok = F.cross_entropy(s_valid.float(), target_ids, reduction="none")
        lm_loss = (lm_per_tok * tok_w).mean()
    elif float(tail_token_weight) != 1.0 or float(eos_token_weight) != 1.0:
        prev_valid = torch.cat(
            [torch.zeros_like(s_mask[:, :1]), s_mask[:, :-1]], dim=1
        )
        is_cont = prev_valid[s_mask]
        tok_w = torch.ones_like(target_ids, dtype=torch.float32)
        tok_w = torch.where(is_cont & (~is_eos), float(tail_token_weight), tok_w)
        tok_w = torch.where(is_eos, float(eos_token_weight), tok_w)
        tok_w = tok_w / tok_w.mean().clamp_min(1e-6)
        lm_per_tok = F.cross_entropy(s_valid.float(), target_ids, reduction="none")
        lm_loss = (lm_per_tok * tok_w).mean()
    else:
        tok_w = None
        lm_loss = F.cross_entropy(s_valid.float(), target_ids)

    kd_keep_ratio = 1.0
    if (
        teacher_top_vals is not None
        and teacher_top_idx is not None
        and teacher_targets is not None
        and lambda_kd > 0.0
    ):
        if s_valid.shape[0] != teacher_targets.shape[0]:
            raise ValueError(
                f"Teacher/Student valid answer token mismatch: "
                f"student={s_valid.shape[0]} vs teacher={teacher_targets.shape[0]}"
            )
        if not torch.equal(target_ids, teacher_targets):
            raise ValueError("Teacher/Student target token IDs are not aligned.")

        temp = float(temperature)
        t_top = teacher_top_vals.detach().float()
        s_top = torch.gather(s_valid.float(), dim=-1, index=teacher_top_idx)
        if confidence_gated_kd:
            t_probs = F.softmax(t_top / temp, dim=-1)
            if kd_gold_prob_threshold is not None and float(kd_gold_prob_threshold) > 0.0:
                p_gold = (
                    t_probs * (teacher_top_idx == target_ids.unsqueeze(-1)).to(t_probs.dtype)
                ).sum(dim=-1)
                kd_mask = (p_gold / float(kd_gold_prob_threshold)).clamp(0.0, 1.0)
            else:
                kd_mask = (teacher_top_idx[:, 0] == target_ids).to(dtype=t_top.dtype)
            kl_per_tok = F.kl_div(
                F.log_softmax(s_top / temp, dim=-1),
                t_probs,
                reduction="none",
            ).sum(dim=-1)
            kl_weight = kd_mask * tok_w if tok_w is not None else kd_mask
            kd_loss = (
                (kl_per_tok * kl_weight).sum() / max(1, target_ids.shape[0])
            ) * (temp * temp)
            kd_keep_ratio = float(kd_mask.mean().item())
        elif tok_w is not None:
            kl_per_tok = F.kl_div(
                F.log_softmax(s_top / temp, dim=-1),
                F.softmax(t_top / temp, dim=-1),
                reduction="none",
            ).sum(dim=-1)
            kd_loss = (kl_per_tok * tok_w).mean() * (temp * temp)
        else:
            kd_loss = F.kl_div(
                F.log_softmax(s_top / temp, dim=-1),
                F.softmax(t_top / temp, dim=-1),
                reduction="batchmean",
            ) * (temp * temp)
    else:
        kd_loss = s_valid.new_zeros((), dtype=torch.float32)

    total_loss = lambda_kd * kd_loss + lambda_lm * lm_loss
    token_acc = (s_valid.argmax(dim=-1) == target_ids).float().mean().item()

    metrics = {
        "loss": float(total_loss.detach().item()),
        "kd_loss": float(kd_loss.detach().item()),
        "lm_loss": float(lm_loss.detach().item()),
        "token_acc": float(token_acc),
        "kd_keep_ratio": float(kd_keep_ratio),
    }
    return total_loss, metrics
