"""Phase 4 Stage 1: Train fixed-rank CompactHyperMemoryWriter on SQuAD train -> unseen val + CF."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

from dcm.config import load_config, save_config
from dcm.data.dense_probes import (
    OnlineSquadDenseSampler,
    build_invented_eval_episodes,
    build_unique_squad_episodes,
    build_val_cf_probes,
    sample_open_vocab_copy_episode,
    sample_synthetic_n1_episode,
)
from dcm.data.multi_chunk import DCMMultiChunkCollator, EpisodeQA, MultiChunkEpisode
from dcm.data.natural_episodes import (
    EXTRACTIVE_SYSTEM_PROMPTS,
    SquadMultiChunkSource,
    compute_em,
    compute_token_f1,
    max_metric_over_golds,
)
from dcm.data.synthetic import format_chat_prompt
from dcm.dynamic_lora import DynamicLayerState, DynamicMemoryState
from dcm.losses import compute_distillation_loss_from_topk
from dcm.model import DCMModel, load_base_model_and_tokenizer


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


def _mean_a_norm(mem: DynamicMemoryState) -> float:
    norms = [
        st.A.detach().float().norm(dim=(-2, -1)).mean().item()
        for st in mem.layers.values()
        if st.A is not None
    ]
    return sum(norms) / max(1, len(norms))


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


def _cat_memories(mems: Sequence[DynamicMemoryState]) -> DynamicMemoryState:
    first = mems[0]
    return DynamicMemoryState(
        layers={
            name: DynamicLayerState(
                B=torch.cat([m.layers[name].B for m in mems], dim=0),
                A=torch.cat([m.layers[name].A for m in mems], dim=0)
                if first.layers[name].A is not None
                else None,
            )
            for name in first.layers
        }
    )


@torch.no_grad()
def _score_qa_batch_nll(
    dcm: DCMModel,
    tokenizer: Any,
    qas: Sequence[EpisodeQA],
    target_answers: Sequence[str],
    memory: Optional[DynamicMemoryState],
    device: torch.device,
) -> tuple[list[float], list[float]]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_qa = EXTRACTIVE_SYSTEM_PROMPTS[0]

    seqs: list[list[int]] = []
    lbls: list[list[int]] = []
    for qa, ans in zip(qas, target_answers):
        ans_ids = tokenizer.encode(ans.strip(), add_special_tokens=False)
        if eos_id is not None:
            ans_ids = ans_ids + [eos_id]
        p_str = format_chat_prompt(
            tokenizer,
            f"Question:\n{qa.question}",
            enable_thinking=False,
            system_prompt=qa.system_prompt or sys_qa,
        )
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        seqs.append(p_ids + ans_ids)
        lbls.append([-100] * len(p_ids) + ans_ids)

    in_ids, in_mask = _pad_sequences(seqs, pad_id, left_pad=False)
    in_lbls, _ = _pad_sequences(lbls, -100, left_pad=False)
    mem_dev = memory.to(device=device, dtype=torch.bfloat16) if memory is not None else None
    ctx_mgr = (
        dcm.manager.base_only()
        if mem_dev is None
        else dcm.manager.with_memory(mem_dev, enable_static=False)
    )
    with ctx_mgr:
        out = dcm.base_model(input_ids=in_ids.to(device), attention_mask=in_mask.to(device), use_cache=False)

    shift_logits = out.logits[:, :-1, :]
    shift_labels = in_lbls[:, 1:].to(device)
    nll_all_list: list[float] = []
    nll_tok0_list: list[float] = []
    for b in range(len(qas)):
        vm = shift_labels[b] != -100
        vl = shift_logits[b][vm].float()
        vt = shift_labels[b][vm]
        losses = F.cross_entropy(vl, vt, reduction="none")
        nll_all_list.append(float(losses.mean().item()))
        nll_tok0_list.append(float(losses[0].item()))
    return nll_all_list, nll_tok0_list


def _slice_single_memory(mem: DynamicMemoryState, idx: int) -> DynamicMemoryState:
    return DynamicMemoryState(
        layers={
            name: DynamicLayerState(
                B=st.B[idx : idx + 1].detach().cpu(),
                A=st.A[idx : idx + 1].detach().cpu() if st.A is not None else None,
            )
            for name, st in mem.layers.items()
        }
    )


@torch.no_grad()
def _eval_qa_with_memory(
    dcm: DCMModel,
    tokenizer: Any,
    items: Sequence[tuple[Optional[str], EpisodeQA]],
    memory: Optional[DynamicMemoryState],
    device: torch.device,
    max_ctx_tokens: int = 768,
    max_query_tokens: int = 224,
    max_new_tokens: int = 24,
    eval_batch_size: int = 8,
) -> dict[str, Any]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_qa = EXTRACTIVE_SYSTEM_PROMPTS[0]

    mem_dev = memory.to(device=device, dtype=torch.bfloat16) if memory is not None else None
    ctx_mgr = (
        dcm.manager.base_only()
        if mem_dev is None
        else dcm.manager.with_memory(mem_dev, enable_static=False)
    )

    all_nll_sum = 0.0
    all_tok_count = 0
    tok0_nll_sum = 0.0
    tok0_hit_sum = 0.0
    f1_sum = 0.0
    em_sum = 0.0
    qa_count = 0
    preds_out: list[str] = []

    with ctx_mgr:
        for start in range(0, len(items), eval_batch_size):
            batch = items[start : start + eval_batch_size]
            seqs: list[list[int]] = []
            lbls: list[list[int]] = []
            prompts: list[list[int]] = []
            for ctx_str, qa in batch:
                ans_ids = tokenizer.encode(qa.answer.strip(), add_special_tokens=False)
                if eos_id is not None:
                    ans_ids = ans_ids + [eos_id]
                if ctx_str is not None:
                    user = f"Context:\n{ctx_str}\n\nQuestion:\n{qa.question}"
                    max_p = max(1, max_ctx_tokens - len(ans_ids))
                else:
                    user = f"Question:\n{qa.question}"
                    max_p = max(1, max_query_tokens - len(ans_ids))
                p_str = format_chat_prompt(
                    tokenizer,
                    user,
                    enable_thinking=False,
                    system_prompt=qa.system_prompt or sys_qa,
                )
                p_ids = tokenizer.encode(p_str, add_special_tokens=False)
                if len(p_ids) > max_p:
                    p_ids = p_ids[-max_p:]
                seqs.append(p_ids + ans_ids)
                lbls.append([-100] * len(p_ids) + ans_ids)
                prompts.append(p_ids)

            in_ids, in_mask = _pad_sequences(seqs, pad_id, left_pad=False)
            in_lbls, _ = _pad_sequences(lbls, -100, left_pad=False)
            gen_ids, gen_mask = _pad_sequences(prompts, pad_id, left_pad=True)

            out = dcm.base_model(
                input_ids=in_ids.to(device),
                attention_mask=in_mask.to(device),
                use_cache=False,
            )
            shift_logits = out.logits[:, :-1, :]
            shift_labels = in_lbls[:, 1:].to(device)
            for b in range(len(batch)):
                vm = shift_labels[b] != -100
                vl = shift_logits[b][vm].float()
                vt = shift_labels[b][vm]
                losses = F.cross_entropy(vl, vt, reduction="none")
                all_nll_sum += float(losses.sum().item())
                all_tok_count += int(vt.numel())
                tok0_nll_sum += float(losses[0].item())
                tok0_hit_sum += float((vl[0].argmax(dim=-1) == vt[0]).item())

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
            for b, (_ctx, qa) in enumerate(batch):
                pred_txt = tokenizer.decode(preds[b], skip_special_tokens=True)
                preds_out.append(pred_txt)
                alts = qa.alt_answers if qa.alt_answers else (qa.answer,)
                f1_sum += max_metric_over_golds(compute_token_f1, pred_txt, alts)
                em_sum += max_metric_over_golds(compute_em, pred_txt, alts)
                qa_count += 1

    return {
        "all_nll_sum": all_nll_sum,
        "all_tok_count": all_tok_count,
        "tok0_nll_sum": tok0_nll_sum,
        "tok0_hit_sum": tok0_hit_sum,
        "f1_sum": f1_sum,
        "em_sum": em_sum,
        "qa_count": qa_count,
        "preds": preds_out,
    }


def _aggregate(stats_list: list[dict[str, Any]]) -> dict[str, float]:
    all_nll_sum = sum(s["all_nll_sum"] for s in stats_list)
    all_tok_count = sum(s["all_tok_count"] for s in stats_list)
    tok0_nll_sum = sum(s["tok0_nll_sum"] for s in stats_list)
    tok0_hit_sum = sum(s["tok0_hit_sum"] for s in stats_list)
    f1_sum = sum(s["f1_sum"] for s in stats_list)
    em_sum = sum(s["em_sum"] for s in stats_list)
    qa_count = sum(s["qa_count"] for s in stats_list)
    return {
        "nll_all": all_nll_sum / max(1, all_tok_count),
        "nll_tok0": tok0_nll_sum / max(1, qa_count),
        "tok0_top1": 100.0 * tok0_hit_sum / max(1, qa_count),
        "f1": 100.0 * f1_sum / max(1, qa_count),
        "em": 100.0 * em_sum / max(1, qa_count),
        "qa_count": float(qa_count),
    }


@torch.no_grad()
def _score_single_qa_nll(
    dcm: DCMModel,
    tokenizer: Any,
    qa: EpisodeQA,
    target_answer: str,
    memory: Optional[DynamicMemoryState],
    device: torch.device,
) -> tuple[float, float]:
    eos_id = tokenizer.eos_token_id
    sys_qa = EXTRACTIVE_SYSTEM_PROMPTS[0]
    ans_ids = tokenizer.encode(target_answer.strip(), add_special_tokens=False)
    if eos_id is not None:
        ans_ids = ans_ids + [eos_id]
    p_str = format_chat_prompt(
        tokenizer,
        f"Question:\n{qa.question}",
        enable_thinking=False,
        system_prompt=qa.system_prompt or sys_qa,
    )
    p_ids = tokenizer.encode(p_str, add_special_tokens=False)
    seq = torch.tensor([p_ids + ans_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(seq)
    lbls = torch.tensor([[-100] * len(p_ids) + ans_ids], dtype=torch.long, device=device)

    mem_dev = memory.to(device=device, dtype=torch.bfloat16) if memory is not None else None
    ctx_mgr = (
        dcm.manager.base_only()
        if mem_dev is None
        else dcm.manager.with_memory(mem_dev, enable_static=False)
    )
    with ctx_mgr:
        out = dcm.base_model(input_ids=seq, attention_mask=mask, use_cache=False)
    vm = lbls[0, 1:] != -100
    vl = out.logits[0, :-1, :][vm].float()
    vt = lbls[0, 1:][vm]
    losses = F.cross_entropy(vl, vt, reduction="none")
    return float(losses.mean().item()), float(losses[0].item())


@torch.no_grad()
def evaluate_unseen_val(
    dcm: DCMModel,
    tokenizer: Any,
    val_episodes: list[MultiChunkEpisode],
    cf_probes: list[dict[str, Any]],
    synth_episodes: list[MultiChunkEpisode],
    ov_episodes: list[MultiChunkEpisode],
    invented_episodes: list[MultiChunkEpisode],
    max_chunk_tokens: int,
    max_new_tokens: int,
    device: torch.device,
    cached_baselines: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate single-pass CompactHyperMemoryWriter on unseen SQuAD val + CF + Synthetic."""
    was_training = dcm.training
    dcm.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    if cached_baselines is None:
        teacher_items = [(ep.chunks[0], qa) for ep in val_episodes for qa in ep.final_qas]
        empty_items = [(None, qa) for ep in val_episodes for qa in ep.final_qas]
        t_stats = _eval_qa_with_memory(
            dcm, tokenizer, teacher_items, None, device, max_new_tokens=max_new_tokens
        )
        e_stats = _eval_qa_with_memory(
            dcm, tokenizer, empty_items, None, device, max_new_tokens=max_new_tokens
        )
        cf_empty_orig = []
        cf_empty_new = []
        for probe in cf_probes:
            eo, _ = _score_single_qa_nll(dcm, tokenizer, probe["qa"], probe["gold_orig"], None, device)
            ec, _ = _score_single_qa_nll(dcm, tokenizer, probe["qa"], probe["gold_cf"], None, device)
            cf_empty_orig.append(eo)
            cf_empty_new.append(ec)
        cached_baselines = {
            "teacher": _aggregate([t_stats]),
            "empty": _aggregate([e_stats]),
            "cf_empty_orig_nll": sum(cf_empty_orig) / len(cf_empty_orig),
            "cf_empty_cf_nll": sum(cf_empty_new) / len(cf_empty_new),
        }

    # Write memories once for all 64 unseen val paragraphs
    val_mems: list[DynamicMemoryState] = []
    b_norms: list[float] = []
    a_norms: list[float] = []
    for start in range(0, len(val_episodes), 8):
        sub_chunks = [ep.chunks[0] for ep in val_episodes[start : start + 8]]
        seqs = [tokenizer.encode(c, add_special_tokens=False)[:max_chunk_tokens] for c in sub_chunks]
        c_ids, c_mask = _pad_sequences(seqs, pad_id, left_pad=False)
        mem_batch = dcm.write_memory(c_ids.to(device), c_mask.to(device), prev_memory=None)
        b_norms.append(mem_batch.mean_b_norm())
        a_norms.append(_mean_a_norm(mem_batch))
        for b in range(len(sub_chunks)):
            val_mems.append(_slice_single_memory(mem_batch, b))

    dcm_stats: list[dict[str, Any]] = []
    swp_stats: list[dict[str, Any]] = []
    n_val = len(val_episodes)
    for i, ep in enumerate(val_episodes):
        items = [(None, qa) for qa in ep.final_qas]
        dcm_stats.append(
            _eval_qa_with_memory(dcm, tokenizer, items, val_mems[i], device, max_new_tokens=max_new_tokens)
        )
        swp_stats.append(
            _eval_qa_with_memory(
                dcm, tokenizer, items, val_mems[(i + 1) % n_val], device, max_new_tokens=max_new_tokens
            )
        )

    dcm_agg = _aggregate(dcm_stats)
    swp_agg = _aggregate(swp_stats)
    empty_agg = cached_baselines["empty"]

    # Suite 2: 32 unseen CF probes
    cf_mems: list[DynamicMemoryState] = []
    for start in range(0, len(cf_probes), 8):
        sub = cf_probes[start : start + 8]
        seqs = [tokenizer.encode(p["cf_chunk"], add_special_tokens=False)[:max_chunk_tokens] for p in sub]
        c_ids, c_mask = _pad_sequences(seqs, pad_id, left_pad=False)
        mem_batch = dcm.write_memory(c_ids.to(device), c_mask.to(device), prev_memory=None)
        for b in range(len(sub)):
            cf_mems.append(_slice_single_memory(mem_batch, b))

    cf_orig_all: list[float] = []
    cf_new_all: list[float] = []
    cf_orig_tok0: list[float] = []
    cf_new_tok0: list[float] = []
    cf_f1_new = 0.0
    cf_f1_old = 0.0
    for start in range(0, len(cf_probes), 8):
        sub = cf_probes[start : start + 8]
        cat_mem = _cat_memories(cf_mems[start : start + 8])
        sub_qas = [p["qa"] for p in sub]
        o_all, o_t0 = _score_qa_batch_nll(
            dcm, tokenizer, sub_qas, [p["gold_orig"] for p in sub], cat_mem, device
        )
        c_all, c_t0 = _score_qa_batch_nll(
            dcm, tokenizer, sub_qas, [p["gold_cf"] for p in sub], cat_mem, device
        )
        cf_orig_all.extend(o_all)
        cf_new_all.extend(c_all)
        cf_orig_tok0.extend(o_t0)
        cf_new_tok0.extend(c_t0)
        res_gen = _eval_qa_with_memory(
            dcm,
            tokenizer,
            [(None, p["qa"]) for p in sub],
            cat_mem,
            device,
            max_new_tokens=max_new_tokens,
            eval_batch_size=len(sub),
        )
        for p, pred_txt in zip(sub, res_gen["preds"]):
            cf_f1_new += compute_token_f1(pred_txt, p["gold_cf"])
            cf_f1_old += compute_token_f1(pred_txt, p["gold_orig"])

    n_cf = len(cf_probes)

    # Suite 3: 16 unseen val synthetic N=1 copy catalyst episodes
    synth_mems: list[DynamicMemoryState] = []
    for start in range(0, len(synth_episodes), 8):
        sub_chunks = [ep.chunks[0] for ep in synth_episodes[start : start + 8]]
        seqs = [tokenizer.encode(c, add_special_tokens=False)[:max_chunk_tokens] for c in sub_chunks]
        c_ids, c_mask = _pad_sequences(seqs, pad_id, left_pad=False)
        mem_batch = dcm.write_memory(c_ids.to(device), c_mask.to(device), prev_memory=None)
        for b in range(len(sub_chunks)):
            synth_mems.append(_slice_single_memory(mem_batch, b))

    synth_dcm_stats: list[dict[str, Any]] = []
    synth_swp_stats: list[dict[str, Any]] = []
    n_synth = len(synth_episodes)
    for i, ep in enumerate(synth_episodes):
        items = [(None, qa) for qa in ep.final_qas]
        synth_dcm_stats.append(
            _eval_qa_with_memory(dcm, tokenizer, items, synth_mems[i], device, max_new_tokens=max_new_tokens)
        )
        synth_swp_stats.append(
            _eval_qa_with_memory(
                dcm, tokenizer, items, synth_mems[(i + 1) % n_synth], device, max_new_tokens=max_new_tokens
            )
        )
    synth_dcm_agg = _aggregate(synth_dcm_stats)
    synth_swp_agg = _aggregate(synth_swp_stats)

    # Suite 3b: 12 unseen val Open-Vocab 2-fact episodes (48 QAs)
    ov_mems: list[DynamicMemoryState] = []
    for start in range(0, len(ov_episodes), 8):
        sub_chunks = [ep.chunks[0] for ep in ov_episodes[start : start + 8]]
        seqs = [tokenizer.encode(c, add_special_tokens=False)[:max_chunk_tokens] for c in sub_chunks]
        c_ids, c_mask = _pad_sequences(seqs, pad_id, left_pad=False)
        mem_batch = dcm.write_memory(c_ids.to(device), c_mask.to(device), prev_memory=None)
        for b in range(len(sub_chunks)):
            ov_mems.append(_slice_single_memory(mem_batch, b))

    ov_dcm_stats: list[dict[str, Any]] = []
    ov_swp_stats: list[dict[str, Any]] = []
    n_ov = len(ov_episodes)
    for i, ep in enumerate(ov_episodes):
        items = [(None, qa) for qa in ep.final_qas]
        ov_dcm_stats.append(
            _eval_qa_with_memory(dcm, tokenizer, items, ov_mems[i], device, max_new_tokens=max_new_tokens)
        )
        ov_swp_stats.append(
            _eval_qa_with_memory(
                dcm, tokenizer, items, ov_mems[(i + 1) % n_ov], device, max_new_tokens=max_new_tokens
            )
        )
    ov_dcm_agg = _aggregate(ov_dcm_stats)
    ov_swp_agg = _aggregate(ov_swp_stats)

    # Suite 4: Zero-pretraining-prior invented passages (4 passages, 12 QAs)
    inv_mems: list[DynamicMemoryState] = []
    for start in range(0, len(invented_episodes), 8):
        sub_chunks = [ep.chunks[0] for ep in invented_episodes[start : start + 8]]
        seqs = [tokenizer.encode(c, add_special_tokens=False)[:max_chunk_tokens] for c in sub_chunks]
        c_ids, c_mask = _pad_sequences(seqs, pad_id, left_pad=False)
        mem_batch = dcm.write_memory(c_ids.to(device), c_mask.to(device), prev_memory=None)
        for b in range(len(sub_chunks)):
            inv_mems.append(_slice_single_memory(mem_batch, b))

    inv_dcm_stats: list[dict[str, Any]] = []
    inv_swp_stats: list[dict[str, Any]] = []
    n_inv = len(invented_episodes)
    for i, ep in enumerate(invented_episodes):
        items = [(None, qa) for qa in ep.final_qas]
        inv_dcm_stats.append(
            _eval_qa_with_memory(dcm, tokenizer, items, inv_mems[i], device, max_new_tokens=max_new_tokens)
        )
        inv_swp_stats.append(
            _eval_qa_with_memory(
                dcm, tokenizer, items, inv_mems[(i + 1) % n_inv], device, max_new_tokens=max_new_tokens
            )
        )
    inv_dcm_agg = _aggregate(inv_dcm_stats)
    inv_swp_agg = _aggregate(inv_swp_stats)

    report = {
        "teacher": cached_baselines["teacher"],
        "empty": empty_agg,
        "dcm": dcm_agg,
        "swapped": swp_agg,
        "delta_f1_pp": dcm_agg["f1"] - swp_agg["f1"],
        "swapped_minus_empty_f1_pp": swp_agg["f1"] - empty_agg["f1"],
        "tok0_top1_ratio": dcm_agg["tok0_top1"] / max(0.01, swp_agg["tok0_top1"]),
        "eval_b_norm": sum(b_norms) / max(1, len(b_norms)),
        "eval_a_norm": sum(a_norms) / max(1, len(a_norms)),
        "synthetic": {
            "dcm": synth_dcm_agg,
            "swapped": synth_swp_agg,
            "delta_em_pp": synth_dcm_agg["em"] - synth_swp_agg["em"],
        },
        "open_vocab": {
            "dcm": ov_dcm_agg,
            "swapped": ov_swp_agg,
            "delta_f1_pp": ov_dcm_agg["f1"] - ov_swp_agg["f1"],
        },
        "invented": {
            "dcm": inv_dcm_agg,
            "swapped": inv_swp_agg,
        },
        "cf": {
            "empty_orig_nll": cached_baselines["cf_empty_orig_nll"],
            "empty_cf_nll": cached_baselines["cf_empty_cf_nll"],
            "dcm_orig_nll": sum(cf_orig_all) / n_cf,
            "dcm_cf_nll": sum(cf_new_all) / n_cf,
            "p_new_gt_old_all": 100.0 * sum(1 for c, o in zip(cf_new_all, cf_orig_all) if c < o) / n_cf,
            "p_new_gt_old_tok0": 100.0 * sum(1 for c, o in zip(cf_new_tok0, cf_orig_tok0) if c < o) / n_cf,
            "f1_cf": 100.0 * cf_f1_new / n_cf,
            "f1_orig": 100.0 * cf_f1_old / n_cf,
        },
    }

    if was_training:
        dcm.train()
    return report, cached_baselines


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CompactHyperMemoryWriter Stage 1")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "resolved_config.yaml")

    random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    if cfg.train.init_from:
        extra = dcm.load_checkpoint(cfg.train.init_from)
        print(
            f"[Stage 1] Warm-started from {cfg.train.init_from} (step={extra.get('step', '?')})",
            flush=True,
        )
    if cfg.train.student_grad_checkpointing:
        dcm.enable_student_gradient_checkpointing()

    writer_params = dcm.writer_parameters()
    writer_param_count = sum(p.numel() for p in writer_params)

    # Check exact BF16 read-time DeltaW memory size + Step-0 sanity bounds
    with torch.no_grad():
        dummy_ids = torch.ones((1, 32), dtype=torch.long, device=device)
        dummy_mask = torch.ones((1, 32), dtype=torch.long, device=device)
        dummy_mem = dcm.write_memory(dummy_ids, dummy_mask, prev_memory=None)
        delta_w_mib = dummy_mem.to(dtype=torch.bfloat16).memory_mib()
        b0 = dummy_mem.mean_b_norm()
        div0 = float(dummy_mem.attn_diversity_loss.item()) if dummy_mem.attn_diversity_loss is not None else 0.0
    if set(cfg.lora.target_modules) == {"self_attn.v_proj", "mlp.up_proj"} and (
        cfg.lora.dynamic_rank == 16
        or cfg.lora.dynamic_rank_by_module == {"self_attn.v_proj": 32, "mlp.up_proj": 8}
    ):
        assert abs(delta_w_mib - 5.25) < 1e-3, f"Expected 5.25 MiB, got {delta_w_mib:.4f}"
    if not cfg.train.init_from:
        assert b0 < 25.0, f"Exploding Step-0 b_norm={b0:.4f} (expected < 25.0)"
    assert div0 < 0.5, f"Step-0 slot collapse div={div0:.4f} (expected < 0.5)"

    print(
        f"[Stage 1] Device={device} | Writer params={writer_param_count/1e6:.2f}M | "
        f"Read-time DeltaW (BF16)={delta_w_mib:.3f} MiB ({delta_w_mib*1024/112:.1f} KV tok) | "
        f"Step-0 sanity: b_norm={b0:.4f} div={div0:.4f}",
        flush=True,
    )

    squad_train = SquadMultiChunkSource(
        split="train", seed=cfg.data.seed, max_chunk_words=cfg.data.max_chunk_words
    )
    squad_val = SquadMultiChunkSource(
        split="val", seed=cfg.data.seed, max_chunk_words=cfg.data.max_chunk_words
    )
    train_titles = {a["title"] for a in squad_train.articles}
    val_titles = {a["title"] for a in squad_val.articles}
    overlap = train_titles & val_titles
    assert not overlap, f"Train/Val SQuAD article title overlap detected: {list(overlap)[:5]}"

    sampler = OnlineSquadDenseSampler(
        squad_train=squad_train,
        max_chunk_words=cfg.data.max_chunk_words,
        cf_swap_prob=cfg.data.cf_swap_prob,
        probes_per_para=cfg.data.probes_per_para,
        seed=cfg.data.seed,
    )
    val_episodes = build_unique_squad_episodes(
        squad_val,
        num_paragraphs=cfg.data.val_squad_n1_samples or 64,
        max_qas_per_para=4,
        seed=cfg.data.seed,
        offset=19_000,
    )
    cf_pool = build_unique_squad_episodes(
        squad_val, num_paragraphs=96, max_qas_per_para=4, seed=cfg.data.seed, offset=31_000
    )
    val_cf_probes = build_val_cf_probes(
        cf_pool, seed=cfg.data.seed, max_probes=cfg.data.val_cf_samples or 32
    )
    synth_val_rng = random.Random(cfg.data.seed + 53_000)
    synth_val_episodes = [
        sample_synthetic_n1_episode("val", synth_val_rng, probes_per_para=4)
        for _ in range(16)
    ]
    val_ov_sampler = OnlineSquadDenseSampler(
        squad_train=squad_val,
        max_chunk_words=cfg.data.max_chunk_words,
        cf_swap_prob=0.0,
        probes_per_para=4,
        seed=cfg.data.seed + 61_000,
    )
    ov_val_rng = random.Random(cfg.data.seed + 63_000)
    ov_val_episodes = [
        sample_open_vocab_copy_episode(
            ov_val_rng,
            val_ov_sampler.text_cands,
            val_ov_sampler.digit_cands,
            probes_per_para=4,
            facts_per_chunk=2,
            distractor_count=1,
            split="val",
        )
        for _ in range(12)
    ]
    invented_val_episodes = build_invented_eval_episodes()
    total_val_qas = sum(len(ep.final_qas) for ep in val_episodes)
    print(
        f"[Data] Train unique paras={len(sampler.paras)} (zero title overlap with val={len(val_titles)}) | "
        f"Val N=1={len(val_episodes)} paras ({total_val_qas} QAs), Val CF={len(val_cf_probes)}, "
        f"Val Synth={len(synth_val_episodes)} eps ({sum(len(e.final_qas) for e in synth_val_episodes)} QAs), "
        f"Val OV={len(ov_val_episodes)} eps ({sum(len(e.final_qas) for e in ov_val_episodes)} QAs), "
        f"Val Inv={len(invented_val_episodes)} eps ({sum(len(e.final_qas) for e in invented_val_episodes)} QAs)",
        flush=True,
    )

    collator = DCMMultiChunkCollator(
        tokenizer=tokenizer,
        max_chunk_tokens=cfg.data.max_chunk_tokens,
        max_query_tokens=cfg.data.max_query_tokens,
        max_teacher_tokens=cfg.data.max_teacher_tokens,
        enable_thinking=cfg.model.enable_thinking,
    )

    if cfg.writer.writer_type == "compact_hyper":
        scale_keywords = (
            "b_log_scales",
            "a_log_scales",
            "layer_a_scale_deltas",
            "a_hyper_scales",
            "key_ridge_logits",
            "pos_logit_mu",
            "pos_log_sigma",
        )
        main_params = []
        scale_params = []
        for name, p in dcm.writer.named_parameters():
            if not p.requires_grad:
                continue
            if any(kw in name for kw in scale_keywords):
                scale_params.append(p)
            else:
                main_params.append(p)

        optimizer = torch.optim.AdamW(
            [
                {"params": main_params, "lr": cfg.train.lr, "weight_decay": cfg.train.weight_decay},
                {"params": scale_params, "lr": cfg.train.lr * 10.0, "weight_decay": 0.0},
            ]
        )
    else:
        optimizer = torch.optim.AdamW(
            writer_params,
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
        )
    scheduler = _build_scheduler(optimizer, cfg.train.warmup_steps, cfg.train.max_steps)

    metrics_path = out_dir / "metrics.jsonl"
    best_delta_f1 = -1e9
    best_synth_em = -1.0
    cached_baselines: Optional[dict[str, Any]] = None

    def run_and_log_eval(step_idx: int) -> dict[str, Any]:
        nonlocal cached_baselines, best_delta_f1, best_synth_em
        t_eval = time.time()
        rep, cached_baselines = evaluate_unseen_val(
            dcm=dcm,
            tokenizer=tokenizer,
            val_episodes=val_episodes,
            cf_probes=val_cf_probes,
            synth_episodes=synth_val_episodes,
            ov_episodes=ov_val_episodes,
            invented_episodes=invented_val_episodes,
            max_chunk_tokens=cfg.data.max_chunk_tokens,
            max_new_tokens=cfg.train.max_new_tokens,
            device=device,
            cached_baselines=cached_baselines,
        )
        t_rec = rep["teacher"]
        e_rec = rep["empty"]
        d_rec = rep["dcm"]
        s_rec = rep["swapped"]
        cf_rec = rep["cf"]
        syn_rec = rep["synthetic"]
        ov_rec = rep["open_vocab"]
        inv_rec = rep["invented"]
        sel_score = d_rec["f1"] - max(0.0, e_rec["f1"] - s_rec["f1"])
        print(
            f"[EVAL step={step_idx}] ({time.time() - t_eval:.1f}s) | "
            f"Teacher F1={t_rec['f1']:.1f}% | Empty F1={e_rec['f1']:.1f}% | "
            f"DCM F1={d_rec['f1']:.1f}% EM={d_rec['em']:.1f}% all={d_rec['nll_all']:.3f} top1={d_rec['tok0_top1']:.1f}% | "
            f"Swp F1={s_rec['f1']:.1f}% all={s_rec['nll_all']:.3f} | "
            f"DCM-Swp={rep['delta_f1_pp']:+.1f}pp Sel={sel_score:.1f} (top1_x={rep['tok0_top1_ratio']:.2f}x) | "
            f"Synth EM={syn_rec['dcm']['em']:.1f}% (Swp={syn_rec['swapped']['em']:.1f}%) | "
            f"OV F1={ov_rec['dcm']['f1']:.1f}% (Swp={ov_rec['swapped']['f1']:.1f}%) | "
            f"Inv F1={inv_rec['dcm']['f1']:.1f}% (Swp={inv_rec['swapped']['f1']:.1f}%) | "
            f"CF P(new>old)={cf_rec['p_new_gt_old_all']:.1f}% F1_cf={cf_rec['f1_cf']:.1f}% F1_orig={cf_rec['f1_orig']:.1f}%",
            flush=True,
        )
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "eval", "step": step_idx, "sel_score": sel_score, **rep}) + "\n")

        dcm.save_checkpoint(out_dir / "last.pt", extra={"step": step_idx, "eval": rep})
        if step_idx > 0 and sel_score > best_delta_f1:
            best_delta_f1 = sel_score
            dcm.save_checkpoint(out_dir / "best.pt", extra={"step": step_idx, "eval": rep})
            print(f"[Checkpoint] New best.pt saved at step={step_idx} (Sel={best_delta_f1:.1f}, DCM-Swp={rep['delta_f1_pp']:+.1f}pp)", flush=True)
        copy_score = (
            0.5 * syn_rec["dcm"]["em"] + 0.5 * ov_rec["dcm"]["f1"]
            if cfg.data.synthetic_ratio >= 0.99
            else syn_rec["dcm"]["em"]
        )
        if step_idx > 0 and copy_score > best_synth_em:
            best_synth_em = copy_score
            dcm.save_checkpoint(out_dir / "best_synth.pt", extra={"step": step_idx, "eval": rep})
            print(
                f"[Checkpoint] New best_synth.pt saved at step={step_idx} "
                f"(Synth EM={syn_rec['dcm']['em']:.1f}%, OV F1={ov_rec['dcm']['f1']:.1f}%)",
                flush=True,
            )
        return rep

    run_and_log_eval(0)

    dcm.train()
    acc_loss = 0.0
    acc_kd = 0.0
    acc_lm = 0.0
    acc_div = 0.0
    acc_neg = 0.0
    acc_tok = 0.0
    acc_b = 0.0
    acc_a = 0.0
    acc_cf_frac = 0.0
    t_log = time.time()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_qa_default = EXTRACTIVE_SYSTEM_PROMPTS[0]

    train_mix_rng = random.Random(cfg.train.seed + 71_000)

    for step in range(1, cfg.train.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_kd = 0.0
        step_lm = 0.0
        step_div = 0.0
        step_neg = 0.0
        step_tok = 0.0
        step_b = 0.0
        step_a = 0.0
        step_cf = 0.0

        synth_prob = float(cfg.data.synthetic_ratio)

        for _ in range(cfg.train.grad_accum_steps):
            eps: list[MultiChunkEpisode] = []
            sib_negs: list[Optional[EpisodeQA]] = []
            cf_hits = 0
            for _b in range(cfg.train.batch_size):
                if train_mix_rng.random() < synth_prob:
                    if synth_prob >= 0.99:
                        if step <= 300:
                            facts_cnt, dist_cnt = 2, 1
                        elif train_mix_rng.random() < 0.5:
                            facts_cnt, dist_cnt = 2, 1
                        else:
                            facts_cnt, dist_cnt = 4, 2
                    else:
                        facts_cnt, dist_cnt = 4, 2
                    if train_mix_rng.random() < 0.5:
                        ep = sample_synthetic_n1_episode(
                            "train",
                            train_mix_rng,
                            probes_per_para=cfg.data.probes_per_para,
                            facts_per_chunk=facts_cnt,
                            distractor_count=dist_cnt,
                        )
                    else:
                        ep = sample_open_vocab_copy_episode(
                            train_mix_rng,
                            sampler.text_cands,
                            sampler.digit_cands,
                            probes_per_para=cfg.data.probes_per_para,
                            facts_per_chunk=facts_cnt,
                            distractor_count=dist_cnt,
                        )
                    did_cf = False
                    sib_neg_qa = None
                else:
                    ep, did_cf, sib_neg_qa = sampler.sample_episode_with_neg()
                eps.append(ep)
                sib_negs.append(sib_neg_qa)
                cf_hits += int(did_cf)
            batch = collator(eps)
            q_per_ep = batch["final_q_per_ep"]
            final = batch["final"]

            c_ids = batch["chunk_input_ids"][0].to(device)
            c_mask = batch["chunk_attention_mask"][0].to(device)
            t_ids = final["teacher_input_ids"].to(device)
            t_mask = final["teacher_attention_mask"].to(device)
            t_labels = final["teacher_labels"].to(device)
            s_ids = final["student_input_ids"].to(device)
            s_mask = final["student_attention_mask"].to(device)
            s_labels = final["student_labels"].to(device)

            top_vals, top_idx, t_targets = dcm.forward_teacher_topk(
                t_ids,
                t_mask,
                t_labels,
                top_k=cfg.train.kd_top_k or 64,
                chunk_batch_size=8,
            )
            mem = dcm.write_memory(c_ids, c_mask, prev_memory=None)
            mem_qa = mem.repeat_interleave(q_per_ep)
            s_logits = dcm.forward_student(s_ids, s_mask, mem_qa, enable_static=False)

            distill_loss, stats = compute_distillation_loss_from_topk(
                s_logits,
                s_labels,
                top_vals,
                top_idx,
                t_targets,
                lambda_kd=cfg.train.lambda_kd,
                lambda_lm=cfg.train.lambda_lm,
                temperature=cfg.train.kd_temperature,
            )
            div_loss = (
                mem.attn_diversity_loss
                if mem.attn_diversity_loss is not None
                else distill_loss.new_zeros(())
            )
            neg_kl = distill_loss.new_zeros(())
            if cfg.train.lambda_neg_kl > 0.0 and cfg.train.neg_query_count > 0 and len(eps) > 1:
                neg_pairs: list[tuple[EpisodeQA, int]] = []
                neg_cnt = min(int(cfg.train.neg_query_count), len(eps))
                half_sib = max(1, neg_cnt // 2)
                for k in range(neg_cnt):
                    cand_qa = sib_negs[k] if (k < half_sib and sib_negs[k] is not None) else None
                    if cand_qa is None:
                        other_ep = eps[(k + 1) % len(eps)]
                        if other_ep.final_qas:
                            cand_qa = other_ep.final_qas[k % len(other_ep.final_qas)]
                    if cand_qa is not None:
                        neg_pairs.append((cand_qa, k))
                if neg_pairs:
                    neg_seqs: list[list[int]] = []
                    neg_lbls: list[list[int]] = []
                    mem_idx_list: list[int] = []
                    for qa_n, m_idx in neg_pairs:
                        ans_ids = tokenizer.encode(qa_n.answer.strip(), add_special_tokens=False)
                        if eos_id is not None:
                            ans_ids = ans_ids + [eos_id]
                        if not ans_ids:
                            continue
                        p_str = format_chat_prompt(
                            tokenizer,
                            f"Question:\n{qa_n.question}",
                            enable_thinking=cfg.model.enable_thinking,
                            system_prompt=qa_n.system_prompt or sys_qa_default,
                        )
                        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
                        max_p = max(1, cfg.data.max_query_tokens - len(ans_ids))
                        if len(p_ids) > max_p:
                            p_ids = p_ids[-max_p:]
                        neg_seqs.append(p_ids + ans_ids)
                        neg_lbls.append([-100] * len(p_ids) + ans_ids)
                        mem_idx_list.append(m_idx)
                    if neg_seqs:
                        n_ids, n_mask = _pad_sequences(neg_seqs, pad_id, left_pad=False)
                        n_lbls, _ = _pad_sequences(neg_lbls, -100, left_pad=False)
                        n_ids_dev = n_ids.to(device)
                        n_mask_dev = n_mask.to(device)
                        vm = n_lbls[:, 1:].to(device) != -100
                        if vm.any():
                            idx_t = torch.tensor(mem_idx_list, device=device, dtype=torch.long)
                            neg_mem = DynamicMemoryState(
                                layers={
                                    name: DynamicLayerState(
                                        B=st.B.index_select(0, idx_t),
                                        A=st.A.index_select(0, idx_t)
                                        if st.A is not None
                                        else None,
                                    )
                                    for name, st in mem.layers.items()
                                }
                            )
                            with torch.no_grad(), dcm.manager.base_only():
                                b_neg_logits = dcm.base_model(
                                    input_ids=n_ids_dev,
                                    attention_mask=n_mask_dev,
                                    use_cache=False,
                                ).logits
                            s_neg_logits = dcm.forward_student(
                                n_ids_dev, n_mask_dev, neg_mem, enable_static=False
                            )
                            b_valid = b_neg_logits[:, :-1, :][vm].float()
                            s_valid = s_neg_logits[:, :-1, :][vm].float()
                            b_top, b_top_idx = torch.topk(
                                b_valid, k=min(64, b_valid.shape[-1]), dim=-1
                            )
                            s_top = torch.gather(s_valid, dim=-1, index=b_top_idx)
                            neg_kl = F.kl_div(
                                F.log_softmax(s_top, dim=-1),
                                F.softmax(b_top, dim=-1),
                                reduction="batchmean",
                            )

            total_loss = (
                distill_loss
                + float(cfg.writer.attn_diversity_weight) * div_loss
                + float(cfg.train.lambda_neg_kl) * neg_kl
            )
            (total_loss / float(cfg.train.grad_accum_steps)).backward()

            step_loss += float(total_loss.detach().item()) / cfg.train.grad_accum_steps
            step_kd += float(stats["kd_loss"]) / cfg.train.grad_accum_steps
            step_lm += float(stats["lm_loss"]) / cfg.train.grad_accum_steps
            step_div += float(div_loss.detach().item()) / cfg.train.grad_accum_steps
            step_neg += float(neg_kl.detach().item()) / cfg.train.grad_accum_steps
            step_tok += float(stats["token_acc"]) / cfg.train.grad_accum_steps
            step_b += mem.mean_b_norm() / cfg.train.grad_accum_steps
            step_a += _mean_a_norm(mem) / cfg.train.grad_accum_steps
            step_cf += (cf_hits / float(cfg.train.batch_size)) / cfg.train.grad_accum_steps

        torch.nn.utils.clip_grad_norm_(writer_params, cfg.train.grad_clip)
        optimizer.step()
        scheduler.step()

        acc_loss += step_loss
        acc_kd += step_kd
        acc_lm += step_lm
        acc_div += step_div
        acc_neg += step_neg
        acc_tok += step_tok
        acc_b += step_b
        acc_a += step_a
        acc_cf_frac += step_cf

        if step % cfg.train.log_every == 0:
            n_log = float(cfg.train.log_every)
            sec_per_step = (time.time() - t_log) / n_log
            lr_now = optimizer.param_groups[0]["lr"]
            row = {
                "event": "train",
                "step": step,
                "loss": acc_loss / n_log,
                "kd": acc_kd / n_log,
                "lm": acc_lm / n_log,
                "div": acc_div / n_log,
                "neg": acc_neg / n_log,
                "tok_acc": acc_tok / n_log,
                "b_norm": acc_b / n_log,
                "a_norm": acc_a / n_log,
                "cf_frac": acc_cf_frac / n_log,
                "lr": lr_now,
                "sec_per_step": sec_per_step,
            }
            print(
                f"[step {step:4d}/{cfg.train.max_steps}] loss={row['loss']:.4f} "
                f"(kd={row['kd']:.4f} lm={row['lm']:.4f} neg={row['neg']:.4f}) | "
                f"tok_acc={row['tok_acc']*100:.1f}% | b_norm={row['b_norm']:.4f} a_norm={row['a_norm']:.3f} | "
                f"lr={lr_now:.2e} | {sec_per_step:.2f}s/step",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            acc_loss = acc_kd = acc_lm = acc_div = acc_neg = acc_tok = acc_b = acc_a = acc_cf_frac = 0.0
            t_log = time.time()

        if step % cfg.train.eval_every == 0:
            rep = run_and_log_eval(step)
            if (
                cfg.data.synthetic_ratio >= 0.99
                and rep["synthetic"]["swapped"]["em"] < 5.0
                and (
                    rep["synthetic"]["dcm"]["em"] >= 75.0
                    or (
                        step >= 400
                        and rep["synthetic"]["dcm"]["em"] >= 70.0
                        and rep["invented"]["dcm"]["f1"] >= 35.0
                    )
                )
            ):
                print(
                    "[EarlyStop] Copy circuit ignited (Synth EM >= 75% or Synth >= 70% + Inv F1 >= 35%, Swp < 5%). Stopping Stage 1A cleanly.",
                    flush=True,
                )
                break


if __name__ == "__main__":
    main()
