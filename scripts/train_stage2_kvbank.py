"""Phase 4 Stage 2: Fixed-size 5.25 MiB kv_bank (V32+Up8) for N=1..8 & online updates."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

from dcm.config import load_config, save_config
from dcm.data.multi_chunk import EpisodeQA
from dcm.data.natural_episodes import (
    EXTRACTIVE_SYSTEM_PROMPTS,
    SquadMultiChunkSource,
    compute_em,
    compute_token_f1,
    max_metric_over_golds,
)
from dcm.data.stage2_episodes import (
    Stage2Episode,
    Stage2EpisodeSampler,
    build_stage2_val_suites,
)
from dcm.data.synthetic import format_chat_prompt
from dcm.dynamic_lora import DynamicLayerState, DynamicMemoryState
from dcm.model import DCMModel, load_base_model_and_tokenizer
from dcm.stage2b_losses import (
    compute_fp_erase_loss,
    compute_match_loss_s2b,
    compute_orth_and_center_loss,
    compute_replace_and_noop_loss,
    compute_stale_margin_loss,
    compute_thin_memory_loss,
    compute_weighted_qa_loss_s2b,
)


def _st_bf16_roundtrip_mem(mem: DynamicMemoryState) -> DynamicMemoryState:
    """Straight-through BF16 rounding on persistent (K_bank, V_raw) for late-training alignment."""
    return DynamicMemoryState(
        layers={
            name: DynamicLayerState(
                B=st.B,
                A=st.A,
                K_bank=(
                    st.K_bank + (st.K_bank.to(torch.bfloat16).float() - st.K_bank).detach()
                    if st.K_bank is not None
                    else None
                ),
                V_raw=(
                    st.V_raw + (st.V_raw.to(torch.bfloat16).float() - st.V_raw).detach()
                    if st.V_raw is not None
                    else None
                ),
            )
            for name, st in mem.layers.items()
        }
    )


@torch.no_grad()
def _run_stage2b_calibration(
    dcm: DCMModel,
    tokenizer: Any,
    squad_train: SquadMultiChunkSource,
    max_chunk_tokens: int,
    num_chunks: int,
    seed: int,
    device: torch.device,
) -> None:
    """Calibrate EMA key means, PCA folded metric U, conflict EMA means, and erase thresholds."""
    if num_chunks <= 0:
        return
    was_training = dcm.training
    dcm.eval()
    rng = random.Random(seed + 7777)
    all_paras = [
        f"{art['title']}: {p['context']}"
        for art in squad_train.articles
        for p in art["paras"]
    ]
    rng.shuffle(all_paras)
    picked = all_paras[: min(num_chunks, len(all_paras))]

    writer = dcm.writer
    k_samples: dict[str, list[torch.Tensor]] = {hk: [] for hk, *_ in writer._group_specs}
    bsz = 2 if writer.hidden_size >= 2048 else 16
    for start in range(0, len(picked), bsz):
        sub = picked[start : start + bsz]
        c_ids, c_mask = _tokenize_chunks(sub, tokenizer, max_chunk_tokens, device)
        mem = dcm.write_memory(c_ids, c_mask, prev_memory=None)
        for head_key, _in_f, _out_f, indices in writer._group_specs:
            K_grp = torch.stack(
                [mem.layers[writer.target_specs[i].name].K_bank.detach().float() for i in indices],
                dim=1,
            )
            k_samples[head_key].append(K_grp)

    stats = writer.calibrate_stage2b_buffers(k_samples)
    print(f"[Stage 2B] Calibrated EMA/PCA/theta on {len(picked)} train chunks: {stats}", flush=True)
    if was_training:
        dcm.train()


def _build_scheduler(
    optimizer: torch.optim.Optimizer, warmup_steps: int, max_steps: int
):
    min_ratio = 0.1

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _pad_sequences(
    seqs: list[list[int]], pad_value: int, left_pad: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    ids = torch.full((bsz, max_len), pad_value, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        if not s:
            continue
        if left_pad:
            ids[i, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
            mask[i, max_len - len(s) :] = 1
        else:
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
    return ids, mask


def _tokenize_chunks(
    texts: Sequence[str], tokenizer: Any, max_tokens: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs = [
        tokenizer.encode(t, add_special_tokens=False)[:max_tokens]
        for t in texts
    ]
    ids, mask = _pad_sequences(seqs, pad_id, left_pad=False)
    return ids.to(device), mask.to(device)


def _select_memory_by_ep(
    mem: DynamicMemoryState, ep_indices: Sequence[int], device: torch.device
) -> DynamicMemoryState:
    idx_t = torch.tensor(list(ep_indices), device=device, dtype=torch.long)
    return DynamicMemoryState(
        layers={
            name: DynamicLayerState(
                B=st.B.index_select(0, idx_t) if st.B is not None else None,
                A=st.A.index_select(0, idx_t) if st.A is not None else None,
            )
            for name, st in mem.layers.items()
        }
    )


def _mask_memory_modules(
    mem: DynamicMemoryState, keep_substr: str
) -> DynamicMemoryState:
    """Zero out read-time B for layers not containing keep_substr (e.g. 'v_proj' or 'up_proj')."""
    return DynamicMemoryState(
        layers={
            name: DynamicLayerState(
                B=st.B if keep_substr in name else torch.zeros_like(st.B),
                A=st.A,
            )
            for name, st in mem.layers.items()
        }
    )


def _build_span_token_mask(
    tokenizer: Any,
    text: str,
    spans: Sequence[str],
    max_tokens: int,
    padded_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Return a float mask of shape (padded_len,) marking tokens belonging to target spans."""
    char_intervals: list[tuple[int, int]] = []
    for sp in spans:
        sp_s = sp.strip()
        if not sp_s:
            continue
        for m in re.finditer(re.escape(sp_s), text, flags=re.IGNORECASE):
            char_intervals.append((m.start(), m.end()))

    mask = torch.zeros(padded_len, device=device, dtype=torch.float32)
    if not char_intervals:
        return mask

    try:
        enc = tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_tokens,
            return_offsets_mapping=True,
        )
        offsets = enc.get("offset_mapping")
    except Exception:
        offsets = None

    if offsets:
        for t_idx, (cs, ce) in enumerate(offsets):
            if t_idx >= padded_len or ce <= cs:
                continue
            for ms, me in char_intervals:
                if cs < me and ce > ms:
                    mask[t_idx] = 1.0
                    break
        return mask

    # Fallback: subsequence token ID match
    full_ids = tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
    for sp in spans:
        for cand_str in (sp.strip(), f" {sp.strip()}"):
            sub_ids = tokenizer.encode(cand_str, add_special_tokens=False)
            if not sub_ids:
                continue
            for i in range(0, len(full_ids) - len(sub_ids) + 1):
                if full_ids[i : i + len(sub_ids)] == sub_ids:
                    for j in range(i, min(padded_len, i + len(sub_ids))):
                        mask[j] = 1.0
    return mask


def _pool_conflict_proto(
    cand_e: torch.Tensor,
    cand_alpha_key: torch.Tensor,
    tok_mask: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Pool slot conflict vectors weighted by router key attention over masked span tokens."""
    if tok_mask.sum().item() <= 0.0:
        return None
    t_len = min(cand_alpha_key.shape[-1], tok_mask.shape[0])
    alpha_det = cand_alpha_key[:, :t_len].detach()
    w = (alpha_det * tok_mask[:t_len].unsqueeze(0)).sum(dim=-1)
    if w.sum().item() <= 1e-8:
        return None
    w = w / w.sum().clamp_min(1e-8)
    proto = (w.unsqueeze(-1) * cand_e).sum(dim=0)
    return F.normalize(proto, p=2, dim=-1, eps=1e-6)


def _compute_match_loss(
    captured_cand_chunks: dict[tuple[int, int], tuple[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]],
    episodes: Sequence[Stage2Episode],
    tokenizer: Any,
    max_chunk_tokens: int,
    device: torch.device,
    tau_match: float = 0.15,
) -> torch.Tensor:
    """Contrastive InfoNCE loss L_match on updated vs unchanged spans in Update episodes."""
    losses: list[torch.Tensor] = []
    for b, s2_ep in enumerate(episodes):
        spec = s2_ep.update_spec
        if not spec:
            continue
        old_key = (b, int(spec["old_chunk_idx"]))
        new_key = (b, int(spec["new_chunk_idx"]))
        if old_key not in captured_cand_chunks or new_key not in captured_cand_chunks:
            continue
        old_text, old_layers = captured_cand_chunks[old_key]
        new_text, new_layers = captured_cand_chunks[new_key]

        layer_names = list(old_layers.keys())
        if not layer_names:
            continue
        pad_old = next(iter(old_layers.values()))[1].shape[-1]
        pad_new = next(iter(new_layers.values()))[1].shape[-1]

        m_old_upd = _build_span_token_mask(
            tokenizer,
            old_text,
            [spec["updated_entity"], spec["updated_old_span"]],
            max_chunk_tokens,
            pad_old,
            device,
        )
        m_new_upd = _build_span_token_mask(
            tokenizer,
            new_text,
            [spec["updated_entity"], spec["updated_new_span"]],
            max_chunk_tokens,
            pad_new,
            device,
        )
        nbr_masks_old = [
            _build_span_token_mask(tokenizer, old_text, [sp], max_chunk_tokens, pad_old, device)
            for sp in spec["unchanged_spans"]
        ]
        nbr_masks_new = [
            _build_span_token_mask(tokenizer, new_text, [sp], max_chunk_tokens, pad_new, device)
            for sp in spec["unchanged_spans"]
        ]

        ep_layer_losses: list[torch.Tensor] = []
        for lname in layer_names:
            e_old, ak_old = old_layers[lname]
            e_new, ak_new = new_layers[lname]
            p_old = _pool_conflict_proto(e_old, ak_old, m_old_upd)
            p_new = _pool_conflict_proto(e_new, ak_new, m_new_upd)
            if p_old is None or p_new is None:
                continue
            negs: list[torch.Tensor] = []
            for nm in nbr_masks_old:
                pn = _pool_conflict_proto(e_old, ak_old, nm)
                if pn is not None:
                    negs.append(pn)
            for nm in nbr_masks_new:
                pn = _pool_conflict_proto(e_new, ak_new, nm)
                if pn is not None:
                    negs.append(pn)
            if not negs:
                continue
            neg_mat = torch.stack(negs, dim=0)  # (K_neg, D_e)
            cands_for_old = torch.cat([p_new.unsqueeze(0), neg_mat], dim=0)
            logits_1 = torch.matmul(cands_for_old, p_old) / tau_match
            l1 = F.cross_entropy(logits_1.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=device))

            cands_for_new = torch.cat([p_old.unsqueeze(0), neg_mat], dim=0)
            logits_2 = torch.matmul(cands_for_new, p_new) / tau_match
            l2 = F.cross_entropy(logits_2.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=device))
            ep_layer_losses.append(0.5 * (l1 + l2))

        if ep_layer_losses:
            losses.append(torch.stack(ep_layer_losses).mean())

    if not losses:
        return torch.zeros((), device=device, dtype=torch.float32)
    return torch.stack(losses).mean()


def _encode_qa_block_flat(
    qa_items: Sequence[tuple[int, str, EpisodeQA]],
    tokenizer: Any,
    max_teacher_tokens: int,
    max_query_tokens: int,
    enable_thinking: bool,
    device: torch.device,
) -> dict[str, Any]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_default = EXTRACTIVE_SYSTEM_PROMPTS[0]

    t_seqs: list[list[int]] = []
    t_lbls: list[list[int]] = []
    s_seqs: list[list[int]] = []
    s_lbls: list[list[int]] = []
    ep_indices: list[int] = []
    qa_weights: list[float] = []
    task_types: list[str] = []

    for ep_idx, full_ctx, qa in qa_items:
        ans_ids = tokenizer.encode(qa.answer.strip(), add_special_tokens=False)
        if eos_id is not None:
            ans_ids = ans_ids + [eos_id]
        if not ans_ids:
            continue
        sys_p = qa.system_prompt or sys_default
        if qa.use_qa_header:
            t_user = f"Context:\n{full_ctx}\n\nQuestion:\n{qa.question}"
            s_user = f"Question:\n{qa.question}"
        else:
            t_user = f"Context:\n{full_ctx}\n\n{qa.question}"
            s_user = qa.question

        t_str = format_chat_prompt(tokenizer, t_user, enable_thinking=enable_thinking, system_prompt=sys_p)
        t_ids = tokenizer.encode(t_str, add_special_tokens=False)
        max_tp = max(1, max_teacher_tokens - len(ans_ids))
        if len(t_ids) > max_tp:
            t_ids = t_ids[-max_tp:]
        t_seqs.append(t_ids + ans_ids)
        t_lbls.append([-100] * len(t_ids) + ans_ids)

        s_str = format_chat_prompt(tokenizer, s_user, enable_thinking=enable_thinking, system_prompt=sys_p)
        s_ids = tokenizer.encode(s_str, add_special_tokens=False)
        max_sp = max(1, max_query_tokens - len(ans_ids))
        if len(s_ids) > max_sp:
            s_ids = s_ids[-max_sp:]
        s_seqs.append(s_ids + ans_ids)
        s_lbls.append([-100] * len(s_ids) + ans_ids)

        ep_indices.append(ep_idx)
        task_types.append(qa.task_type)
        qa_weights.append(1.0)

    t_in, t_mask = _pad_sequences(t_seqs, pad_id, left_pad=False)
    t_lab, _ = _pad_sequences(t_lbls, -100, left_pad=False)
    s_in, s_mask = _pad_sequences(s_seqs, pad_id, left_pad=False)
    s_lab, _ = _pad_sequences(s_lbls, -100, left_pad=False)
    return {
        "teacher_input_ids": t_in.to(device),
        "teacher_attention_mask": t_mask.to(device),
        "teacher_labels": t_lab.to(device),
        "student_input_ids": s_in.to(device),
        "student_attention_mask": s_mask.to(device),
        "student_labels": s_lab.to(device),
        "ep_indices": ep_indices,
        "task_types": task_types,
    }


def _compute_weighted_qa_loss(
    dcm: DCMModel,
    block: dict[str, Any],
    mem: DynamicMemoryState,
    lambda_kd: float,
    lambda_lm: float,
    lambda_neighbor: float,
    kd_top_k: int,
    kd_temperature: float,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    t_ids = block["teacher_input_ids"]
    t_mask = block["teacher_attention_mask"]
    t_labels = block["teacher_labels"]
    s_ids = block["student_input_ids"]
    s_mask = block["student_attention_mask"]
    s_labels = block["student_labels"]
    ep_indices = block["ep_indices"]
    task_types = block["task_types"]

    top_vals, top_idx, t_targets = dcm.forward_teacher_topk(
        t_ids, t_mask, t_labels, top_k=kd_top_k, chunk_batch_size=8
    )
    mem_qa = _select_memory_by_ep(mem, ep_indices, device)
    s_logits = dcm.forward_student(s_ids, s_mask, mem_qa, enable_static=False)

    s_shift = s_logits[:, :-1, :]
    l_shift = s_labels[:, 1:]
    vm = l_shift != -100
    s_valid = s_shift[vm].float()
    targets = l_shift[vm]

    if s_valid.shape[0] == 0:
        raise ValueError("QA block contains zero valid target tokens.")

    # Per-token weights: neighbor facts get (1.0 + lambda_neighbor) boost
    row_weights = torch.tensor(
        [
            1.0 + float(lambda_neighbor)
            if tt in {"update_same_entity_unchanged", "update_other_entity_unchanged"}
            else 1.0
            for tt in task_types
        ],
        device=device,
        dtype=torch.float32,
    ).unsqueeze(1).expand_as(vm)
    tok_w = row_weights[vm]
    tok_w = tok_w / tok_w.mean().clamp_min(1e-6)

    lm_per_tok = F.cross_entropy(s_valid, targets, reduction="none")
    lm_loss = (lm_per_tok * tok_w).mean()

    if top_vals is not None and top_idx is not None and lambda_kd > 0.0:
        temp = float(kd_temperature)
        t_top = top_vals.detach().float()
        s_top = torch.gather(s_valid, dim=-1, index=top_idx)
        kd_per_tok = F.kl_div(
            F.log_softmax(s_top / temp, dim=-1),
            F.softmax(t_top / temp, dim=-1),
            reduction="none",
        ).sum(dim=-1) * (temp * temp)
        kd_loss = (kd_per_tok * tok_w).mean()
    else:
        kd_loss = s_valid.new_zeros(())

    total = float(lambda_kd) * kd_loss + float(lambda_lm) * lm_loss
    acc = (s_valid.argmax(dim=-1) == targets).float().mean().item()
    return total, {
        "kd_loss": float(kd_loss.detach().item()),
        "lm_loss": float(lm_loss.detach().item()),
        "token_acc": float(acc),
    }


def _compute_neg_kl_loss(
    dcm: DCMModel,
    tokenizer: Any,
    neg_pairs: Sequence[tuple[EpisodeQA, int]],
    mem: DynamicMemoryState,
    max_query_tokens: int,
    enable_thinking: bool,
    full_vocab: bool,
    device: torch.device,
) -> torch.Tensor:
    if not neg_pairs:
        return torch.zeros((), device=device, dtype=torch.float32)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_default = EXTRACTIVE_SYSTEM_PROMPTS[0]

    seqs: list[list[int]] = []
    lbls: list[list[int]] = []
    mem_idxs: list[int] = []
    for qa_n, ep_idx in neg_pairs:
        ans_ids = tokenizer.encode(qa_n.answer.strip(), add_special_tokens=False)
        if eos_id is not None:
            ans_ids = ans_ids + [eos_id]
        if not ans_ids:
            continue
        p_str = format_chat_prompt(
            tokenizer,
            f"Question:\n{qa_n.question}",
            enable_thinking=enable_thinking,
            system_prompt=qa_n.system_prompt or sys_default,
        )
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        max_p = max(1, max_query_tokens - len(ans_ids))
        if len(p_ids) > max_p:
            p_ids = p_ids[-max_p:]
        seqs.append(p_ids + ans_ids)
        lbls.append([-100] * len(p_ids) + ans_ids)
        mem_idxs.append(ep_idx)

    if not seqs:
        return torch.zeros((), device=device, dtype=torch.float32)

    n_ids, n_mask = _pad_sequences(seqs, pad_id, left_pad=False)
    n_lbls, _ = _pad_sequences(lbls, -100, left_pad=False)
    n_ids_dev = n_ids.to(device)
    n_mask_dev = n_mask.to(device)
    n_lbls_dev = n_lbls.to(device)
    vm = n_lbls_dev[:, 1:] != -100
    if not vm.any():
        return torch.zeros((), device=device, dtype=torch.float32)

    neg_mem = _select_memory_by_ep(mem, mem_idxs, device)
    backbone = getattr(dcm.base_model, "model", None)
    lm_head = getattr(dcm.base_model, "lm_head", None)
    with torch.no_grad(), dcm.manager.base_only():
        if backbone is not None and lm_head is not None:
            b_hid = backbone(
                input_ids=n_ids_dev, attention_mask=n_mask_dev, use_cache=False
            ).last_hidden_state[:, :-1, :][vm]
            b_valid = lm_head(b_hid).float()
        else:
            b_logits = dcm.base_model(
                input_ids=n_ids_dev, attention_mask=n_mask_dev, use_cache=False
            ).logits
            b_valid = b_logits[:, :-1, :][vm].float()
    s_valid, _, _ = dcm.forward_student_masked(
        n_ids_dev, n_mask_dev, n_lbls_dev, neg_mem, enable_static=False
    )
    if full_vocab:
        return F.kl_div(
            F.log_softmax(s_valid, dim=-1),
            F.softmax(b_valid, dim=-1),
            reduction="batchmean",
        )
    b_top, b_idx = torch.topk(b_valid, k=min(64, b_valid.shape[-1]), dim=-1)
    s_top = torch.gather(s_valid, dim=-1, index=b_idx)
    return F.kl_div(
        F.log_softmax(s_top, dim=-1),
        F.softmax(b_top, dim=-1),
        reduction="batchmean",
    )


def _cat_memories_eval(mems: Sequence[DynamicMemoryState], device: torch.device) -> DynamicMemoryState:
    first = mems[0]
    return DynamicMemoryState(
        layers={
            name: DynamicLayerState(
                B=torch.cat([m.layers[name].B for m in mems], dim=0).to(device=device, dtype=torch.bfloat16),
                A=torch.cat([m.layers[name].A for m in mems], dim=0).to(device=device, dtype=torch.bfloat16)
                if first.layers[name].A is not None
                else None,
            )
            for name in first.layers
        }
    )


@torch.no_grad()
def _eval_qas_batch(
    dcm: DCMModel,
    tokenizer: Any,
    items: Sequence[tuple[EpisodeQA, Optional[DynamicMemoryState]]],
    device: torch.device,
    max_query_tokens: int = 224,
    max_new_tokens: int = 24,
    eval_batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate QAs with full batching even when each item has its own memory slice."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_default = EXTRACTIVE_SYSTEM_PROMPTS[0]

    results: list[dict[str, Any]] = []
    # Partition into mem is None vs mem is not None (preserving original order via idx map)
    null_items = [(i, qa) for i, (qa, m) in enumerate(items) if m is None]
    mem_items = [(i, qa, m) for i, (qa, m) in enumerate(items) if m is not None]
    per_idx_res: dict[int, dict[str, Any]] = {}

    def _run_chunk(sub_pairs: list[tuple[int, EpisodeQA]], mem_batch: Optional[DynamicMemoryState]) -> None:
        seqs: list[list[int]] = []
        lbls: list[list[int]] = []
        prompts: list[list[int]] = []
        for _, qa in sub_pairs:
            ans_ids = tokenizer.encode(qa.answer.strip(), add_special_tokens=False)
            if eos_id is not None:
                ans_ids = ans_ids + [eos_id]
            p_str = format_chat_prompt(
                tokenizer,
                f"Question:\n{qa.question}",
                enable_thinking=False,
                system_prompt=qa.system_prompt or sys_default,
            )
            p_ids = tokenizer.encode(p_str, add_special_tokens=False)
            max_p = max(1, max_query_tokens - len(ans_ids))
            if len(p_ids) > max_p:
                p_ids = p_ids[-max_p:]
            seqs.append(p_ids + ans_ids)
            lbls.append([-100] * len(p_ids) + ans_ids)
            prompts.append(p_ids)

        in_ids, in_mask = _pad_sequences(seqs, pad_id, left_pad=False)
        in_lbls, _ = _pad_sequences(lbls, -100, left_pad=False)
        gen_ids, gen_mask = _pad_sequences(prompts, pad_id, left_pad=True)

        ctx_mgr = (
            dcm.manager.base_only()
            if mem_batch is None
            else dcm.manager.with_memory(mem_batch, enable_static=False)
        )
        with ctx_mgr:
            shift_labels = in_lbls[:, 1:].to(device)
            backbone = getattr(dcm.base_model, "model", None)
            lm_head = getattr(dcm.base_model, "lm_head", None)
            if backbone is not None and lm_head is not None:
                body = backbone(
                    input_ids=in_ids.to(device), attention_mask=in_mask.to(device), use_cache=False
                )
                last_h = body.last_hidden_state[:, :-1, :]
                per_b_vl = [lm_head(last_h[b][shift_labels[b] != -100]).float() for b in range(len(sub_pairs))]
                del body, last_h
            else:
                out = dcm.base_model(
                    input_ids=in_ids.to(device), attention_mask=in_mask.to(device), use_cache=False
                )
                per_b_vl = [out.logits[b, :-1, :][shift_labels[b] != -100].float() for b in range(len(sub_pairs))]
                del out
            gen_out = dcm.base_model.generate(
                input_ids=gen_ids.to(device),
                attention_mask=gen_mask.to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )
        preds = gen_out[:, gen_ids.shape[1] :]
        for b, (orig_i, qa) in enumerate(sub_pairs):
            vm = shift_labels[b] != -100
            vl = per_b_vl[b]
            vt = shift_labels[b][vm]
            losses = F.cross_entropy(vl, vt, reduction="none")
            pred_txt = tokenizer.decode(preds[b], skip_special_tokens=True)
            alts = qa.alt_answers if qa.alt_answers else (qa.answer,)
            f1 = max_metric_over_golds(compute_token_f1, pred_txt, alts)
            em = max_metric_over_golds(compute_em, pred_txt, alts)
            stale_em = compute_em(pred_txt, qa.old_answer) if qa.old_answer else 0.0
            per_idx_res[orig_i] = {
                "nll_sum": float(losses.sum().item()),
                "tok_cnt": int(vt.numel()),
                "tok0_hit": float((vl[0].argmax(dim=-1) == vt[0]).item()),
                "f1": f1,
                "em": em,
                "stale_em": stale_em,
                "pred": pred_txt,
                "source_chunk": qa.source_chunk,
                "task_type": qa.task_type,
            }

    eff_bsz = min(eval_batch_size, 8) if dcm.writer.hidden_size >= 2048 else eval_batch_size
    for start in range(0, len(null_items), eff_bsz):
        _run_chunk(null_items[start : start + eff_bsz], None)

    for start in range(0, len(mem_items), eff_bsz):
        sub = mem_items[start : start + eff_bsz]
        mem_batch = _cat_memories_eval([m for _, _, m in sub], device)
        _run_chunk([(i, qa) for i, qa, _ in sub], mem_batch)

    ordered = [per_idx_res[i] for i in range(len(items))]
    n = max(1, len(ordered))
    tok_cnt = max(1, sum(r["tok_cnt"] for r in ordered))
    return {
        "f1": 100.0 * sum(r["f1"] for r in ordered) / n,
        "em": 100.0 * sum(r["em"] for r in ordered) / n,
        "nll_all": sum(r["nll_sum"] for r in ordered) / tok_cnt,
        "tok0_top1": 100.0 * sum(r["tok0_hit"] for r in ordered) / n,
        "rows": ordered,
    }


def _split_batched_memory(mem: DynamicMemoryState, bsz: int) -> list[DynamicMemoryState]:
    return [
        DynamicMemoryState(
            layers={
                name: DynamicLayerState(
                    B=st.B[b : b + 1],
                    A=st.A[b : b + 1] if st.A is not None else None,
                    K_bank=st.K_bank[b : b + 1] if st.K_bank is not None else None,
                    V_raw=st.V_raw[b : b + 1] if st.V_raw is not None else None,
                )
                for name, st in mem.layers.items()
            }
        )
        for b in range(bsz)
    ]


@torch.no_grad()
def _write_episodes_batch(
    dcm: DCMModel,
    tokenizer: Any,
    chunks_list: Sequence[Sequence[str]],
    max_chunk_tokens: int,
    device: torch.device,
    batch_size: int = 8,
    strict_bf16: bool = False,
) -> list[DynamicMemoryState]:
    """Write uniform-length chunk lists in parallel batches of episodes."""
    if not chunks_list:
        return []
    eff_bsz = min(batch_size, 2) if dcm.writer.hidden_size >= 2048 else batch_size
    out: list[DynamicMemoryState] = []
    for start in range(0, len(chunks_list), eff_bsz):
        sub = chunks_list[start : start + eff_bsz]
        n_c = len(sub[0])
        mem: Optional[DynamicMemoryState] = None
        for ci in range(n_c):
            c_ids, c_mask = _tokenize_chunks([ep[ci] for ep in sub], tokenizer, max_chunk_tokens, device)
            mem = dcm.write_memory(c_ids, c_mask, prev_memory=mem)
            if strict_bf16:
                mem = mem.strip_ephemeral().to(dtype=torch.bfloat16)
        assert mem is not None
        if strict_bf16:
            mem = dcm.writer.derive_memory_read_views(mem)
        out.extend(_split_batched_memory(mem, len(sub)))
    return out


@torch.no_grad()
def _write_episode_memory(
    dcm: DCMModel,
    tokenizer: Any,
    chunks: Sequence[str],
    max_chunk_tokens: int,
    device: torch.device,
) -> DynamicMemoryState:
    mem: Optional[DynamicMemoryState] = None
    for c_text in chunks:
        c_ids, c_mask = _tokenize_chunks([c_text], tokenizer, max_chunk_tokens, device)
        mem = dcm.write_memory(c_ids, c_mask, prev_memory=mem)
    assert mem is not None
    return mem


@torch.no_grad()
def evaluate_stage2(
    dcm: DCMModel,
    tokenizer: Any,
    suites: dict[str, Any],
    max_chunk_tokens: int,
    max_new_tokens: int,
    device: torch.device,
    cached_baselines: Optional[dict[str, Any]] = None,
    run_module_ablation: bool = False,
    strict_bf16: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    was_training = dcm.training
    prev_noise = dcm.writer.selection_noise_active
    dcm.eval()
    dcm.writer.selection_noise_active = False

    if cached_baselines is None:
        cached_baselines = {}

    # 1. N=1 SQuAD (123 QAs) + Swapped (empty harm check)
    n1_eps = suites["val_n1"]
    n1_mems = _write_episodes_batch(
        dcm, tokenizer, [ep.chunks for ep in n1_eps], max_chunk_tokens, device, batch_size=8, strict_bf16=strict_bf16
    )
    if "n1_empty" not in cached_baselines:
        cached_baselines["n1_empty"] = _eval_qas_batch(
            dcm,
            tokenizer,
            [(qa, None) for ep in n1_eps for qa in ep.final_qas],
            device,
            max_new_tokens=max_new_tokens,
        )
    empty_n1 = cached_baselines["n1_empty"]
    dcm_n1 = _eval_qas_batch(
        dcm,
        tokenizer,
        [(qa, n1_mems[i]) for i, ep in enumerate(n1_eps) for qa in ep.final_qas],
        device,
        max_new_tokens=max_new_tokens,
    )
    swp_n1 = _eval_qas_batch(
        dcm,
        tokenizer,
        [(qa, n1_mems[(i + 1) % len(n1_mems)]) for i, ep in enumerate(n1_eps) for qa in ep.final_qas],
        device,
        max_new_tokens=max_new_tokens,
    )
    persist_mib = n1_mems[0].to(dtype=torch.bfloat16).persistent_memory_mib()
    read_mib = n1_mems[0].to(dtype=torch.bfloat16).memory_mib()

    # 2. All-chunks-queried N=2, N=4, N=8 + Retention_N
    multi_reports: dict[str, dict[str, float]] = {}
    v32_up8_ablation: dict[str, float] = {}
    n4_eps = None
    n4_mems = None

    for k_name, n_chunks in (("n2", 2), ("n4", 4), ("n8", 8)):
        eps_k: list[Stage2Episode] = suites[f"val_{k_name}"]
        mems_k = _write_episodes_batch(
            dcm, tokenizer, [s2.episode.chunks for s2 in eps_k], max_chunk_tokens, device, batch_size=8, strict_bf16=strict_bf16
        )
        if k_name == "n4":
            n4_eps, n4_mems = eps_k, mems_k

        items_full = [
            (qa, mems_k[i]) for i, s2 in enumerate(eps_k) for qa in s2.episode.final_qas
        ]
        res_full = _eval_qas_batch(dcm, tokenizer, items_full, device, max_new_tokens=max_new_tokens)

        emp_key = f"{k_name}_empty"
        if emp_key not in cached_baselines:
            cached_baselines[emp_key] = _eval_qas_batch(
                dcm,
                tokenizer,
                [(qa, None) for s2 in eps_k for qa in s2.episode.final_qas],
                device,
                max_new_tokens=max_new_tokens,
            )
        f1_emp = cached_baselines[emp_key]["f1"]

        # Solo baseline: write ONLY qa.source_chunk in isolation for exact Retention_N
        solo_pairs: list[tuple[int, int, str]] = []
        seen_solo: set[tuple[int, int]] = set()
        for i, s2 in enumerate(eps_k):
            for qa in s2.episode.final_qas:
                ck = (i, qa.source_chunk)
                if ck not in seen_solo:
                    seen_solo.add(ck)
                    solo_pairs.append((i, qa.source_chunk, s2.episode.chunks[qa.source_chunk]))
        solo_mems_list = _write_episodes_batch(
            dcm, tokenizer, [[txt] for _, _, txt in solo_pairs], max_chunk_tokens, device, batch_size=16, strict_bf16=strict_bf16
        )
        solo_cache = {
            (i, sc): mem_s for (i, sc, _), mem_s in zip(solo_pairs, solo_mems_list)
        }
        solo_items = [
            (qa, solo_cache[(i, qa.source_chunk)])
            for i, s2 in enumerate(eps_k)
            for qa in s2.episode.final_qas
        ]
        res_solo = _eval_qas_batch(dcm, tokenizer, solo_items, device, max_new_tokens=max_new_tokens)
        f1_solo = res_solo["f1"]
        retention = 100.0 * (res_full["f1"] - f1_emp) / max(1e-3, f1_solo - f1_emp)

        rows = res_full["rows"]
        half_c = n_chunks // 2
        early_rows = [r for r in rows if r["source_chunk"] < half_c]
        recent_rows = [r for r in rows if r["source_chunk"] >= half_c]
        early_f1 = 100.0 * sum(r["f1"] for r in early_rows) / max(1, len(early_rows))
        recent_f1 = 100.0 * sum(r["f1"] for r in recent_rows) / max(1, len(recent_rows))
        multi_reports[k_name] = {
            "f1": res_full["f1"],
            "em": res_full["em"],
            "nll_all": res_full["nll_all"],
            "empty_f1": f1_emp,
            "solo_f1": f1_solo,
            "retention_pct": retention,
            "early_f1": early_f1,
            "recent_f1": recent_f1,
            "early_minus_recent_pp": early_f1 - recent_f1,
        }

    if run_module_ablation and n4_eps is not None and n4_mems is not None:
        mems_v32 = [_mask_memory_modules(m, "v_proj") for m in n4_mems]
        mems_up8 = [_mask_memory_modules(m, "up_proj") for m in n4_mems]
        r_v32 = _eval_qas_batch(
            dcm, tokenizer, [(qa, mems_v32[i]) for i, s2 in enumerate(n4_eps) for qa in s2.episode.final_qas], device, max_new_tokens=max_new_tokens
        )
        r_up8 = _eval_qas_batch(
            dcm, tokenizer, [(qa, mems_up8[i]) for i, s2 in enumerate(n4_eps) for qa in s2.episode.final_qas], device, max_new_tokens=max_new_tokens
        )
        v32_up8_ablation = {
            "n4_v32_up8_f1": multi_reports["n4"]["f1"],
            "n4_v32_only_f1": r_v32["f1"],
            "n4_up8_only_f1": r_up8["f1"],
        }

    # 3. Sequential Update Benchmark (N=2 and N=4 combined, plus exact Collateral)
    upd_eps: list[Stage2Episode] = suites["val_update_n2"] + suites["val_update_n4"]
    pre_items: list[tuple[EpisodeQA, Optional[DynamicMemoryState]]] = []
    final_upd_new: list[tuple[EpisodeQA, Optional[DynamicMemoryState]]] = []
    final_upd_unch: list[tuple[EpisodeQA, Optional[DynamicMemoryState]]] = []
    for s2 in upd_eps:
        spec = s2.update_spec
        assert spec is not None
        mem_pre: Optional[DynamicMemoryState] = None
        mem_end: Optional[DynamicMemoryState] = None
        for ci, c_text in enumerate(s2.episode.chunks):
            c_ids, c_mask = _tokenize_chunks([c_text], tokenizer, max_chunk_tokens, device)
            mem_end = dcm.write_memory(c_ids, c_mask, prev_memory=mem_end)
            if strict_bf16:
                mem_end = mem_end.strip_ephemeral().to(dtype=torch.bfloat16)
            if ci == int(spec["old_chunk_idx"]):
                mem_pre = dcm.writer.derive_memory_read_views(mem_end) if strict_bf16 else mem_end
        assert mem_pre is not None and mem_end is not None
        if strict_bf16:
            mem_end = dcm.writer.derive_memory_read_views(mem_end)
        for pqa in spec["pre_update_unchanged_qas"]:
            pre_items.append((pqa, mem_pre))
        final_upd_new.append((spec["updated_qa"], mem_end))
        final_upd_unch.append((spec["same_entity_unchanged_qa"], mem_end))
        final_upd_unch.append((spec["other_entity_unchanged_qa"], mem_end))

    pre_res = _eval_qas_batch(dcm, tokenizer, pre_items, device, max_new_tokens=max_new_tokens)
    new_res = _eval_qas_batch(dcm, tokenizer, final_upd_new, device, max_new_tokens=max_new_tokens)
    unch_res = _eval_qas_batch(dcm, tokenizer, final_upd_unch, device, max_new_tokens=max_new_tokens)

    stale_em = 100.0 * sum(r["stale_em"] for r in new_res["rows"]) / max(1, len(new_res["rows"]))
    pre_rows = pre_res["rows"]
    post_rows = unch_res["rows"]
    correct_before = [i for i, r in enumerate(pre_rows) if r["em"] >= 1.0]
    wrong_after = sum(1 for i in correct_before if post_rows[i]["em"] < 1.0)
    collateral_pct = 100.0 * wrong_after / max(1, len(correct_before))

    # 4. Invented zero-prior check
    inv_eps = suites["val_invented"]
    inv_mems = _write_episodes_batch(
        dcm, tokenizer, [ep.chunks for ep in inv_eps], max_chunk_tokens, device, batch_size=4, strict_bf16=strict_bf16
    )
    inv_res = _eval_qas_batch(
        dcm,
        tokenizer,
        [(qa, inv_mems[i]) for i, ep in enumerate(inv_eps) for qa in ep.final_qas],
        device,
        max_new_tokens=max_new_tokens,
    )

    if was_training:
        dcm.train()
    dcm.writer.selection_noise_active = prev_noise

    swp_harm_pp = max(0.0, empty_n1["f1"] - swp_n1["f1"])
    report = {
        "persistent_mib": persist_mib,
        "read_mib": read_mib,
        "n1": {
            "empty_f1": empty_n1["f1"],
            "swp_f1": swp_n1["f1"],
            "swp_harm_pp": swp_harm_pp,
            "dcm_f1": dcm_n1["f1"],
            "dcm_em": dcm_n1["em"],
            "nll_all": dcm_n1["nll_all"],
            "tok0_top1": dcm_n1["tok0_top1"],
        },
        "multi": multi_reports,
        "update": {
            "new_f1": new_res["f1"],
            "new_em": new_res["em"],
            "stale_em": stale_em,
            "unchanged_f1": unch_res["f1"],
            "unchanged_em": unch_res["em"],
            "collateral_pct": collateral_pct,
            "correct_before_n": len(correct_before),
            "unchanged_total_n": len(pre_rows),
        },
        "invented": {"f1": inv_res["f1"], "em": inv_res["em"]},
        "ablation": v32_up8_ablation,
    }
    return report, cached_baselines


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 fixed-size 5.25 MiB kv_bank")
    parser.add_argument("--config", type=str, default="configs/phase4_s2_v32_up8_kvbank.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--freeze-steps", type=int, default=None)
    parser.add_argument("--skip-step0-eval", action="store_true")
    parser.add_argument("--curriculum-step-offset", type=int, default=0)
    parser.add_argument("--post-calibrate-chunks", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output_dir is not None:
        cfg.train.output_dir = str(args.output_dir)
    if args.init_from is not None:
        cfg.train.init_from = str(args.init_from)
    if args.max_steps is not None:
        cfg.train.max_steps = int(args.max_steps)
    if args.eval_every is not None:
        cfg.train.eval_every = int(args.eval_every)
    if args.batch_size is not None:
        cfg.train.batch_size = int(args.batch_size)
    if args.grad_accum_steps is not None:
        cfg.train.grad_accum_steps = int(args.grad_accum_steps)
    if args.freeze_steps is not None:
        cfg.train.freeze_pretrained_steps = int(args.freeze_steps)

    random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.train.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")
    metrics_path = out_dir / "metrics.jsonl"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    if cfg.train.student_grad_checkpointing:
        dcm.enable_student_gradient_checkpointing()
        print("[Stage 2] Enabled student gradient checkpointing on frozen base LLM", flush=True)
    if cfg.train.init_from:
        extra_init = dcm.load_checkpoint(cfg.train.init_from, strict=False)
        print(
            f"[Stage 2] Warm-started from {cfg.train.init_from} (saved step={extra_init.get('step', '?')}) | "
            f"Writer params={sum(p.numel() for p in dcm.writer_parameters()) / 1e6:.2f}M",
            flush=True,
        )
    else:
        print(
            f"[Stage 2] Cold-start training (init_from=None) | "
            f"Writer params={sum(p.numel() for p in dcm.writer_parameters()) / 1e6:.2f}M",
            flush=True,
        )

    squad_train = SquadMultiChunkSource(split="train", seed=cfg.data.seed, max_chunk_words=cfg.data.max_chunk_words)
    squad_val = SquadMultiChunkSource(split="val", seed=cfg.data.seed, max_chunk_words=cfg.data.max_chunk_words)
    val_suites = build_stage2_val_suites(squad_val, seed=cfg.data.seed)
    sampler = Stage2EpisodeSampler(
        squad_train,
        split="train",
        seed=cfg.data.seed + 1000,
        max_chunk_words=cfg.data.max_chunk_words,
        probes_per_para=cfg.data.probes_per_para,
        stage2b_curriculum=bool(cfg.train.stage2b_mode),
    )

    if cfg.train.stage2b_mode and cfg.train.calibrate_ema_chunks > 0:
        _run_stage2b_calibration(
            dcm=dcm,
            tokenizer=tokenizer,
            squad_train=squad_train,
            max_chunk_tokens=cfg.data.max_chunk_tokens,
            num_chunks=int(cfg.train.calibrate_ema_chunks),
            seed=cfg.data.seed,
            device=device,
        )

    if cfg.train.stage2b_mode:
        pg_map = dcm.writer.stage2b_parameter_groups()
        lr_s2b = float(cfg.train.lr_new_s2b_heads or 2e-4)
        lr_conf = float(cfg.train.lr_conflict_head or 1e-4)
        lr_imp = float(cfg.train.lr_importance_head or 5e-5)
        lr_pre = float(cfg.train.lr_pretrained_writer or 2e-5)
        opt_groups = []
        for g_name, g_lr in (
            ("new_s2b", lr_s2b),
            ("conflict", lr_conf),
            ("importance", lr_imp),
            ("pretrained", lr_pre),
        ):
            if pg_map[g_name]:
                opt_groups.append({"params": pg_map[g_name], "lr": g_lr, "name": g_name})
        pre_params = pg_map["pretrained"]
        print(
            f"[Stage 2B] Param groups: "
            + " | ".join(
                f"{g['name']}={sum(p.numel() for p in g['params'])/1e6:.2f}M (lr={g['lr']})"
                for g in opt_groups
            )
            + f" | freeze_pretrained={cfg.train.freeze_pretrained_steps}",
            flush=True,
        )
        optimizer = torch.optim.AdamW(opt_groups, weight_decay=cfg.train.weight_decay)
    else:
        new_names = dcm.writer.new_stage2_parameter_names()
        new_params = [p for n, p in dcm.writer.named_parameters() if p.requires_grad and n in new_names]
        pre_params = [p for n, p in dcm.writer.named_parameters() if p.requires_grad and n not in new_names]
        print(
            f"[Stage 2] Param groups: new_stage2={sum(p.numel() for p in new_params)/1e6:.2f}M (lr={cfg.train.lr_new_heads or cfg.train.lr}) | "
            f"pretrained={sum(p.numel() for p in pre_params)/1e6:.2f}M (lr={cfg.train.lr_pretrained_writer or cfg.train.lr}, freeze_steps={cfg.train.freeze_pretrained_steps})",
            flush=True,
        )
        lr_new = float(cfg.train.lr_new_heads or cfg.train.lr)
        lr_pre = float(cfg.train.lr_pretrained_writer or cfg.train.lr)
        optimizer = torch.optim.AdamW(
            [
                {"params": new_params, "lr": lr_new, "name": "new_stage2"},
                {"params": pre_params, "lr": lr_pre, "name": "pretrained"},
            ],
            weight_decay=cfg.train.weight_decay,
        )
    scheduler = _build_scheduler(optimizer, cfg.train.warmup_steps, cfg.train.max_steps)
    print(
        f"[Data] SQuAD train paras={len(squad_train.articles)} | "
        f"Val N1={sum(len(e.final_qas) for e in val_suites['val_n1'])}, "
        f"N2={sum(len(e.episode.final_qas) for e in val_suites['val_n2'])}, "
        f"N4={sum(len(e.episode.final_qas) for e in val_suites['val_n4'])}, "
        f"N8={sum(len(e.episode.final_qas) for e in val_suites['val_n8'])}, "
        f"Upd={len(val_suites['val_update_n2']) + len(val_suites['val_update_n4'])} eps",
        flush=True,
    )

    cached_baselines: Optional[dict[str, Any]] = None
    best_score = -1e9

    def log_eval(step_idx: int) -> None:
        nonlocal cached_baselines, best_score
        if step_idx > 0:
            dcm.save_checkpoint(out_dir / "last.pt", extra={"step": step_idx})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t_ev = time.time()
        do_abl = (step_idx == 0) or (step_idx % 600 == 0) or (step_idx == cfg.train.max_steps)
        rep, cached_baselines = evaluate_stage2(
            dcm=dcm,
            tokenizer=tokenizer,
            suites=val_suites,
            max_chunk_tokens=cfg.data.max_chunk_tokens,
            max_new_tokens=cfg.train.max_new_tokens,
            device=device,
            cached_baselines=cached_baselines,
            run_module_ablation=do_abl,
            strict_bf16=bool(cfg.train.strict_bf16_eval),
        )
        n1 = rep["n1"]
        n2 = rep["multi"]["n2"]
        n4 = rep["multi"]["n4"]
        n8 = rep["multi"]["n8"]
        upd = rep["update"]
        inv = rep["invented"]

        score = (
            n4["f1"]
            + 0.5 * n2["f1"]
            + 0.5 * n8["f1"]
            + 0.5 * upd["new_f1"]
            + 0.5 * upd["unchanged_em"]
            - 2.0 * upd["stale_em"]
            - n1["swp_harm_pp"]
            - max(0.0, 35.0 - n1["dcm_f1"])
        )
        print(
            f"[EVAL step={step_idx}] ({time.time() - t_ev:.1f}s) | Persist={rep['persistent_mib']:.3f}MiB | "
            f"N1={n1['dcm_f1']:.1f}% (Swp={n1['swp_f1']:.1f}%, Emp={n1['empty_f1']:.1f}%, NLL={n1['nll_all']:.3f}) | "
            f"N2={n2['f1']:.1f}% (Ret={n2['retention_pct']:.0f}%) | "
            f"N4={n4['f1']:.1f}% (Ret={n4['retention_pct']:.0f}%, E-R={n4['early_minus_recent_pp']:+.1f}pp) | "
            f"N8={n8['f1']:.1f}% (Ret={n8['retention_pct']:.0f}%) | "
            f"Upd New={upd['new_f1']:.1f}% StaleEM={upd['stale_em']:.1f}% UnchEM={upd['unchanged_em']:.1f}% Collat={upd['collateral_pct']:.1f}% | "
            f"Inv={inv['f1']:.1f}% | Score={score:.1f}",
            flush=True,
        )
        if rep["ablation"]:
            ab = rep["ablation"]
            print(
                f"  [Ablation N=4] V32+Up8={ab['n4_v32_up8_f1']:.1f}% | "
                f"V32-only={ab['n4_v32_only_f1']:.1f}% | Up8-only={ab['n4_up8_only_f1']:.1f}%",
                flush=True,
            )
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "eval", "step": step_idx, "score": score, **rep}) + "\n")

        dcm.save_checkpoint(out_dir / "last.pt", extra={"step": step_idx, "eval": rep, "score": score})
        if step_idx > 0 and score > best_score:
            best_score = score
            dcm.save_checkpoint(out_dir / "best.pt", extra={"step": step_idx, "eval": rep, "score": score})
            print(f"[Checkpoint] New best.pt saved at step={step_idx} (Score={best_score:.1f})", flush=True)

    if not args.skip_step0_eval:
        log_eval(0)
    dcm.train()

    freeze_steps = int(cfg.train.freeze_pretrained_steps)
    if freeze_steps > 0:
        for p in pre_params:
            p.requires_grad_(False)
        print(f"[Stage 2] Frozen pretrained params for steps 1..{freeze_steps}", flush=True)

    t_log = time.time()
    acc_loss = acc_kd = acc_lm = acc_neg = acc_match = acc_tok = acc_b = 0.0
    acc_stale = acc_fp = acc_rep = acc_noop = acc_orth_v = acc_orth_up = acc_ctr = acc_thin = acc_fp_rate = 0.0
    all_writer_params = dcm.writer_parameters()
    thin_rng = random.Random(cfg.train.seed + 9999)
    qa_weight_map = {
        "update_new": float(cfg.train.weight_update_new),
        "update_same_entity_unchanged": float(cfg.train.weight_same_entity_unchanged),
        "update_other_entity_unchanged": float(cfg.train.weight_other_entity_unchanged),
        "update_noop": float(cfg.train.weight_noop),
        "squad_cf": float(cfg.train.weight_cf),
    }

    for step in range(1, cfg.train.max_steps + 1):
        if freeze_steps > 0 and step == freeze_steps + 1:
            for p in pre_params:
                p.requires_grad_(True)
            all_writer_params = dcm.writer_parameters()
            print(f"[Stage 2] Unfroze pretrained params at step={step}", flush=True)

        prog = float(step) / float(max(1, cfg.train.max_steps))
        dcm.writer.selection_temp = (
            cfg.writer.selection_temp_start
            + prog * (cfg.writer.selection_temp_end - cfg.writer.selection_temp_start)
        )
        dcm.writer.selection_noise_active = step <= int(cfg.writer.selection_noise_steps)
        if cfg.writer.kv_use_ema_centering:
            ramp_steps = int(cfg.writer.kv_center_gamma_ramp_steps)
            dcm.writer.set_center_ramp_factor(1.0 if ramp_steps <= 0 else min(1.0, float(step) / float(ramp_steps)))
        if cfg.writer.kv_atomic_replace:
            dcm.writer.kv_atomic_temp = (
                cfg.writer.kv_atomic_temp_start
                + prog * (cfg.writer.kv_atomic_temp_end - cfg.writer.kv_atomic_temp_start)
            )
        use_bf16_rt = (
            cfg.train.bf16_roundtrip_train_after_step > 0
            and step >= int(cfg.train.bf16_roundtrip_train_after_step)
        )

        optimizer.zero_grad(set_to_none=True)
        st_loss = st_kd = st_lm = st_neg = st_match = st_tok = st_b = 0.0
        st_stale = st_fp = st_rep = st_noop = st_orth_v = st_orth_up = st_ctr = st_thin = st_fp_rate = 0.0
        n_chunks_used = 1

        for _ in range(cfg.train.grad_accum_steps):
            n_chunks_used = sampler.sample_curriculum_num_chunks(step + int(args.curriculum_step_offset))
            if freeze_steps > 0 and step <= freeze_steps:
                n_chunks_used = max(2, n_chunks_used)
            s2_batch = [sampler.sample_episode(n_chunks_used) for _ in range(cfg.train.batch_size)]

            captured_cand_chunks: dict[tuple[int, int], tuple[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]] = {}
            needed_chunks: set[tuple[int, int]] = set()
            for b_i, s2 in enumerate(s2_batch):
                if s2.update_spec is not None:
                    needed_chunks.add((b_i, int(s2.update_spec["old_chunk_idx"])))
                    needed_chunks.add((b_i, int(s2.update_spec["new_chunk_idx"])))

            mem: Optional[DynamicMemoryState] = None
            mid_loss_total = torch.zeros((), device=device, dtype=torch.float32)
            chunk_k_tildes: list[dict[str, torch.Tensor]] = []
            step_sim_e_records: list[tuple[int, dict[str, torch.Tensor]]] = []
            step_r_mat_records: list[tuple[int, dict[str, torch.Tensor]]] = []
            unrelated_e_protos: dict[str, list[torch.Tensor]] = {}
            unrel_rep_rates: list[float] = []

            need_orth = cfg.train.lambda_orth_v > 0.0 or cfg.train.lambda_orth_up > 0.0 or cfg.train.lambda_center > 0.0
            need_fp = cfg.train.lambda_fp_erase > 0.0
            need_rep = cfg.train.lambda_replace > 0.0 or cfg.train.lambda_noop > 0.0

            for c_idx in range(n_chunks_used):
                c_texts = [s2.episode.chunks[c_idx] for s2 in s2_batch]
                c_ids, c_mask = _tokenize_chunks(c_texts, tokenizer, cfg.data.max_chunk_tokens, device)
                mem = dcm.write_memory(c_ids, c_mask, prev_memory=mem)

                if need_orth:
                    chunk_k_tildes.append(
                        {
                            lname: st.cand_k_tilde
                            for lname, st in mem.layers.items()
                            if st.cand_k_tilde is not None
                        }
                    )
                if c_idx > 0:
                    if need_fp:
                        step_sim_e_records.append(
                            (
                                c_idx,
                                {
                                    lname: st.replace_sim_e
                                    for lname, st in mem.layers.items()
                                    if st.replace_sim_e is not None
                                },
                            )
                        )
                    if need_rep:
                        step_r_mat_records.append(
                            (
                                c_idx,
                                {
                                    lname: st.replace_r_mat
                                    for lname, st in mem.layers.items()
                                    if st.replace_r_mat is not None
                                },
                            )
                        )
                    if all(s2.update_spec is None for s2 in s2_batch):
                        rates = [st.replace_rate for st in mem.layers.values() if st.replace_rate is not None]
                        if rates:
                            unrel_rep_rates.append(sum(rates) / len(rates))

                for b_i in range(len(s2_batch)):
                    if (b_i, c_idx) in needed_chunks:
                        captured_cand_chunks[(b_i, c_idx)] = (
                            c_texts[b_i],
                            {
                                lname: (st.cand_e[b_i], st.cand_alpha_key[b_i])
                                for lname, st in mem.layers.items()
                                if st.cand_e is not None and st.cand_alpha_key is not None
                            },
                        )
                    elif cfg.train.stage2b_mode and s2_batch[b_i].update_spec is None:
                        for lname, st in mem.layers.items():
                            if st.cand_e is not None and len(unrelated_e_protos.get(lname, [])) < 2:
                                proto_u = F.normalize(st.cand_e[b_i].mean(dim=0), p=2, dim=-1, eps=1e-6)
                                unrelated_e_protos.setdefault(lname, []).append(proto_u)

                if use_bf16_rt:
                    mem = _st_bf16_roundtrip_mem(mem)

                if (
                    cfg.train.bptt_k > 0
                    and n_chunks_used >= 8
                    and c_idx == n_chunks_used - int(cfg.train.bptt_k) - 1
                ):
                    mid_items = [
                        (b_i, "\n".join(s2.episode.chunks[: c_idx + 1]), qa)
                        for b_i, s2 in enumerate(s2_batch)
                        for qa in s2.mid_qas
                    ]
                    if mid_items:
                        mid_blk = _encode_qa_block_flat(
                            mid_items,
                            tokenizer,
                            cfg.data.max_teacher_tokens,
                            cfg.data.max_query_tokens,
                            cfg.model.enable_thinking,
                            device,
                        )
                        mid_l, _ = _compute_weighted_qa_loss(
                            dcm,
                            mid_blk,
                            mem,
                            cfg.train.lambda_kd,
                            cfg.train.lambda_lm,
                            cfg.train.lambda_neighbor,
                            cfg.train.kd_top_k or 64,
                            cfg.train.kd_temperature,
                            device,
                        )
                        mid_loss_total = mid_loss_total + 0.5 * mid_l
                    mem = mem.detach()

            assert mem is not None
            if use_bf16_rt:
                mem = dcm.writer.derive_memory_read_views(mem)
            qa_items = [
                (b_i, "\n".join(s2.episode.chunks), qa)
                for b_i, s2 in enumerate(s2_batch)
                for qa in s2.episode.final_qas
            ]
            if len(qa_items) > 16:
                qa_items = qa_items[:16]
            qa_blk = _encode_qa_block_flat(
                qa_items,
                tokenizer,
                cfg.data.max_teacher_tokens,
                cfg.data.max_query_tokens,
                cfg.model.enable_thinking,
                device,
            )
            if cfg.train.stage2b_mode:
                qa_loss, stats = compute_weighted_qa_loss_s2b(
                    dcm=dcm,
                    block=qa_blk,
                    mem=mem,
                    lambda_kd=cfg.train.lambda_kd,
                    lambda_lm=cfg.train.lambda_lm,
                    kd_top_k=cfg.train.kd_top_k or 64,
                    kd_temperature=cfg.train.kd_temperature,
                    qa_weight_map=qa_weight_map,
                    device=device,
                )
            else:
                qa_loss, stats = _compute_weighted_qa_loss(
                    dcm,
                    qa_blk,
                    mem,
                    cfg.train.lambda_kd,
                    cfg.train.lambda_lm,
                    cfg.train.lambda_neighbor,
                    cfg.train.kd_top_k or 64,
                    cfg.train.kd_temperature,
                    device,
                )

            neg_pairs: list[tuple[EpisodeQA, int]] = []
            max_neg = int(cfg.train.neg_query_count) * len(s2_batch)
            for b_i, s2 in enumerate(s2_batch):
                for nqa in s2.neg_qas[: cfg.train.neg_query_count]:
                    neg_pairs.append((nqa, b_i))
                    if len(neg_pairs) >= max_neg:
                        break
            neg_kl = (
                _compute_neg_kl_loss(
                    dcm,
                    tokenizer,
                    neg_pairs,
                    mem,
                    cfg.data.max_query_tokens,
                    cfg.model.enable_thinking,
                    cfg.train.neg_kl_full_vocab,
                    device,
                )
                if cfg.train.lambda_neg_kl > 0.0
                else qa_loss.new_zeros(())
            )

            if cfg.train.lambda_match > 0.0:
                if cfg.train.stage2b_mode:
                    match_loss = compute_match_loss_s2b(
                        captured_cand_chunks=captured_cand_chunks,
                        unrelated_e_protos=unrelated_e_protos,
                        episodes=s2_batch,
                        tokenizer=tokenizer,
                        build_span_mask_fn=_build_span_token_mask,
                        pool_proto_fn=_pool_conflict_proto,
                        max_chunk_tokens=cfg.data.max_chunk_tokens,
                        device=device,
                        tau_match=0.10,
                    )
                else:
                    match_loss = _compute_match_loss(
                        captured_cand_chunks,
                        s2_batch,
                        tokenizer,
                        cfg.data.max_chunk_tokens,
                        device,
                    )
            else:
                match_loss = qa_loss.new_zeros(())

            stale_loss = (
                compute_stale_margin_loss(
                    dcm=dcm,
                    tokenizer=tokenizer,
                    episodes=s2_batch,
                    mem=mem,
                    max_query_tokens=cfg.data.max_query_tokens,
                    enable_thinking=cfg.model.enable_thinking,
                    margin=cfg.train.stale_margin,
                    device=device,
                )
                if cfg.train.lambda_stale_margin > 0.0
                else qa_loss.new_zeros(())
            )

            if need_orth:
                orth_v_loss, orth_up_loss, center_loss = compute_orth_and_center_loss(
                    chunk_k_tildes=chunk_k_tildes,
                    episodes=s2_batch,
                    margin_v=cfg.train.orth_margin_v,
                    margin_up=cfg.train.orth_margin_up,
                    device=device,
                )
            else:
                orth_v_loss = orth_up_loss = center_loss = qa_loss.new_zeros(())

            if need_fp:
                fp_loss, _ = compute_fp_erase_loss(
                    step_sim_e_records=step_sim_e_records,
                    episodes=s2_batch,
                    fp_neg_margin=cfg.train.fp_neg_margin,
                    device=device,
                )
            else:
                fp_loss = qa_loss.new_zeros(())

            if need_rep:
                rep_loss, noop_loss = compute_replace_and_noop_loss(
                    step_r_mat_records=step_r_mat_records,
                    captured_cand_chunks=captured_cand_chunks,
                    episodes=s2_batch,
                    tokenizer=tokenizer,
                    build_span_mask_fn=_build_span_token_mask,
                    max_chunk_tokens=cfg.data.max_chunk_tokens,
                    k_rep_v=cfg.writer.kv_atomic_k_rep_v,
                    k_rep_up=cfg.writer.kv_atomic_k_rep_up,
                    device=device,
                )
            else:
                rep_loss = noop_loss = qa_loss.new_zeros(())

            g_div = float(cfg.train.grad_accum_steps)
            total_loss_main = (
                qa_loss
                + mid_loss_total
                + float(cfg.train.lambda_neg_kl) * neg_kl
                + float(cfg.train.lambda_match) * match_loss
                + float(cfg.train.lambda_stale_margin) * stale_loss
                + float(cfg.train.lambda_fp_erase) * fp_loss
                + float(cfg.train.lambda_replace) * rep_loss
                + float(cfg.train.lambda_noop) * noop_loss
                + float(cfg.train.lambda_orth_v) * orth_v_loss
                + float(cfg.train.lambda_orth_up) * orth_up_loss
                + float(cfg.train.lambda_center) * center_loss
            )
            if total_loss_main.requires_grad:
                (total_loss_main / g_div).backward()

            main_loss_val = float(total_loss_main.detach().item())
            neg_val = float(neg_kl.detach().item())
            match_val = float(match_loss.detach().item())
            stale_val = float(stale_loss.detach().item())
            fp_val = float(fp_loss.detach().item())
            rep_val = float(rep_loss.detach().item())
            noop_val = float(noop_loss.detach().item())
            orth_v_val = float(orth_v_loss.detach().item())
            orth_up_val = float(orth_up_loss.detach().item())
            ctr_val = float(center_loss.detach().item())
            b_norm_val = mem.mean_b_norm()

            # Free the main N-chunk BPTT graph before building the separate L_thin graph
            del total_loss_main, qa_loss, mid_loss_total, neg_kl, match_loss, stale_loss
            del fp_loss, rep_loss, noop_loss, orth_v_loss, orth_up_loss, center_loss, mem
            del chunk_k_tildes, step_sim_e_records, step_r_mat_records, captured_cand_chunks, unrelated_e_protos

            thin_active = cfg.train.lambda_thin > 0.0 and (step > freeze_steps)
            thin_val = 0.0
            if thin_active:
                thin_loss = compute_thin_memory_loss(
                    dcm=dcm,
                    tokenizer=tokenizer,
                    episodes=s2_batch,
                    max_chunk_tokens=cfg.data.max_chunk_tokens,
                    max_query_tokens=cfg.data.max_query_tokens,
                    enable_thinking=cfg.model.enable_thinking,
                    rng=thin_rng,
                    device=device,
                )
                thin_val = float(thin_loss.detach().item())
                if thin_loss.requires_grad:
                    ((float(cfg.train.lambda_thin) * thin_loss) / g_div).backward()
                del thin_loss

            st_loss += (main_loss_val + float(cfg.train.lambda_thin) * thin_val) / g_div
            st_kd += float(stats["kd_loss"]) / g_div
            st_lm += float(stats["lm_loss"]) / g_div
            st_neg += neg_val / g_div
            st_match += match_val / g_div
            st_stale += stale_val / g_div
            st_fp += fp_val / g_div
            st_rep += rep_val / g_div
            st_noop += noop_val / g_div
            st_orth_v += orth_v_val / g_div
            st_orth_up += orth_up_val / g_div
            st_ctr += ctr_val / g_div
            st_thin += thin_val / g_div
            st_fp_rate += (sum(unrel_rep_rates) / max(1, len(unrel_rep_rates))) / g_div
            st_tok += float(stats["token_acc"]) / g_div
            st_b += b_norm_val / g_div

        grad_params = [p for p in all_writer_params if p.grad is not None]
        grad_norm_val = 0.0
        if grad_params:
            grad_norm_val = float(torch.nn.utils.clip_grad_norm_(grad_params, cfg.train.grad_clip).item())
            optimizer.step()
        scheduler.step()

        acc_loss += st_loss
        acc_kd += st_kd
        acc_lm += st_lm
        acc_neg += st_neg
        acc_match += st_match
        acc_stale += st_stale
        acc_fp += st_fp
        acc_rep += st_rep
        acc_noop += st_noop
        acc_orth_v += st_orth_v
        acc_orth_up += st_orth_up
        acc_ctr += st_ctr
        acc_thin += st_thin
        acc_fp_rate += st_fp_rate
        acc_tok += st_tok
        acc_b += st_b

        if step % cfg.train.log_every == 0:
            n_log = float(cfg.train.log_every)
            sec_per_step = (time.time() - t_log) / n_log
            row = {
                "event": "train",
                "step": step,
                "loss": acc_loss / n_log,
                "kd": acc_kd / n_log,
                "lm": acc_lm / n_log,
                "neg": acc_neg / n_log,
                "match": acc_match / n_log,
                "stale": acc_stale / n_log,
                "fp": acc_fp / n_log,
                "rep": acc_rep / n_log,
                "noop": acc_noop / n_log,
                "orth_v": acc_orth_v / n_log,
                "orth_up": acc_orth_up / n_log,
                "ctr": acc_ctr / n_log,
                "thin": acc_thin / n_log,
                "unrel_fp_rate": acc_fp_rate / n_log,
                "grad_norm": grad_norm_val,
                "tok_acc": acc_tok / n_log,
                "b_norm": acc_b / n_log,
                "temp": dcm.writer.selection_temp,
                "atomic_temp": dcm.writer.kv_atomic_temp,
                "center_ramp": float(dcm.writer.kv_center_ramp_factor.item()),
                "lr_new": optimizer.param_groups[0]["lr"],
                "lr_pre": optimizer.param_groups[-1]["lr"] if step > freeze_steps else 0.0,
                "sec_per_step": sec_per_step,
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            s2b_extra = (
                f" st={row['stale']:.3f} fp={row['fp']:.3f} rep={row['rep']:.3f} "
                f"ov={row['orth_v']:.3f} ou={row['orth_up']:.3f} th={row['thin']:.3f} fpr={row['unrel_fp_rate']*100:.2f}%"
                if cfg.train.stage2b_mode
                else ""
            )
            print(
                f"[step {step:4d}/{cfg.train.max_steps}] loss={row['loss']:.4f} "
                f"(kd={row['kd']:.4f} lm={row['lm']:.4f} neg={row['neg']:.4f} match={row['match']:.4f}{s2b_extra}) | "
                f"tok_acc={row['tok_acc']*100:.1f}% | g={grad_norm_val:.2f} | T={row['temp']:.3f} | b_norm={row['b_norm']:.2f} | "
                f"{sec_per_step:.2f}s/step",
                flush=True,
            )
            acc_loss = acc_kd = acc_lm = acc_neg = acc_match = acc_tok = acc_b = 0.0
            acc_stale = acc_fp = acc_rep = acc_noop = acc_orth_v = acc_orth_up = acc_ctr = acc_thin = acc_fp_rate = 0.0
            t_log = time.time()

        if step % cfg.train.eval_every == 0:
            log_eval(step)

    if args.post_calibrate_chunks > 0 and cfg.train.stage2b_mode:
        _run_stage2b_calibration(
            dcm=dcm,
            tokenizer=tokenizer,
            squad_train=squad_train,
            max_chunk_tokens=cfg.data.max_chunk_tokens,
            num_chunks=int(args.post_calibrate_chunks),
            seed=cfg.data.seed + 555,
            device=device,
        )
        dcm.save_checkpoint(out_dir / "calibrated_last.pt", extra={"step": cfg.train.max_steps, "post_calibrated": True})
        print(f"[Stage 2B] Saved post-calibrated checkpoint to {out_dir / 'calibrated_last.pt'}", flush=True)


if __name__ == "__main__":
    main()
