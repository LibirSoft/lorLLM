"""5-minute 64-paragraph N=1 SQuAD overfit diagnostic for linear DirectKV DCM."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Optional

import torch
from tqdm.auto import tqdm

from dcm.config import load_config, save_config
from dcm.data.multi_chunk import DCMMultiChunkCollator, EpisodeQA, MultiChunkEpisode
from dcm.data.natural_episodes import (
    SquadMultiChunkSource,
    compute_em,
    compute_token_f1,
    max_metric_over_golds,
    normalize_squad_answer,
)
from dcm.losses import compute_distillation_loss_from_topk
from dcm.model import DCMModel, load_base_model_and_tokenizer


def _build_scheduler(
    optimizer: torch.optim.Optimizer, warmup_steps: int, max_steps: int
):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _build_unique_squad_n1_episodes(
    squad_src: SquadMultiChunkSource,
    num_paragraphs: int,
    max_qas_per_para: int,
    seed: int,
) -> list[MultiChunkEpisode]:
    """Sample strictly unique N=1 SQuAD paragraphs from the training split."""
    fix_rng = random.Random(seed + 77_000)
    episodes: list[MultiChunkEpisode] = []
    seen_chunks: set[str] = set()
    attempts = 0
    max_attempts = num_paragraphs * 20
    while len(episodes) < num_paragraphs and attempts < max_attempts:
        attempts += 1
        ep = squad_src.sample_episode(
            num_chunks=1,
            rng=fix_rng,
            deterministic_prompt=True,
            max_qas_per_target=max_qas_per_para,
        )
        key = ep.chunks[0]
        if key in seen_chunks:
            continue
        seen_chunks.add(key)
        episodes.append(ep)
    if len(episodes) < num_paragraphs:
        raise RuntimeError(
            f"Only gathered {len(episodes)} unique SQuAD N=1 paragraphs (requested {num_paragraphs})."
        )
    return episodes


@torch.no_grad()
def evaluate_overfit(
    dcm: DCMModel,
    tokenizer: Any,
    episodes: list[MultiChunkEpisode],
    collator: DCMMultiChunkCollator,
    max_new_tokens: int,
    device: torch.device,
    eval_batch_size: int = 4,
    cached_baselines: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, Any]]:
    """Evaluate all fixed N=1 paragraphs across Teacher, Empty, Swapped, and DCM."""
    was_training = dcm.training
    dcm.eval()

    compute_baselines = cached_baselines is None
    if compute_baselines:
        cached_baselines = {
            "teacher_nll_sum": 0.0,
            "teacher_f1_sum": 0.0,
            "teacher_em_sum": 0.0,
            "empty_nll_sum": 0.0,
            "empty_f1_sum": 0.0,
            "empty_em_sum": 0.0,
            "teacher_preds": [],
            "empty_preds": [],
        }

    total_batches = 0
    total_q = 0
    swapped_q = 0
    mean_slots_sum = 0.0

    dcm_nll_sum = 0.0
    dcm_f1_sum = 0.0
    dcm_em_sum = 0.0
    swapped_nll_sum = 0.0
    swapped_f1_sum = 0.0
    swapped_em_sum = 0.0

    samples: list[dict[str, str]] = []
    q_offset = 0

    for start in range(0, len(episodes), eval_batch_size):
        batch_eps = episodes[start : start + eval_batch_size]
        batch = collator(batch_eps)
        q_per_ep = batch["final_q_per_ep"]
        final = batch["final"]

        c_ids = batch["chunk_input_ids"][0].to(device)
        c_mask = batch["chunk_attention_mask"][0].to(device)
        mem = dcm.write_memory(c_ids, c_mask, prev_memory=None)
        mean_slots_sum += mem.mean_usage()
        total_batches += 1

        s_ids = final["student_input_ids"].to(device)
        s_mask = final["student_attention_mask"].to(device)
        s_labels = final["student_labels"].to(device)
        s_gen_ids = final["student_gen_input_ids"].to(device)
        s_gen_mask = final["student_gen_attention_mask"].to(device)

        mem_qa = mem.repeat_interleave(q_per_ep)
        dcm_logits = dcm.forward_student(s_ids, s_mask, mem_qa, enable_static=True)
        _, dcm_lm_stats = compute_distillation_loss_from_topk(
            dcm_logits, s_labels, None, None, None, lambda_kd=0.0, lambda_lm=1.0
        )
        dcm_nll_sum += dcm_lm_stats["lm_loss"]
        dcm_gen = dcm.generate_with_memory(
            s_gen_ids,
            s_gen_mask,
            mem_qa,
            max_new_tokens=max_new_tokens,
            enable_static=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

        swap_gen = None
        if len(batch_eps) > 1:
            swapped_mem = mem.roll_batch(shift=1).repeat_interleave(q_per_ep)
            sw_logits = dcm.forward_student(s_ids, s_mask, swapped_mem, enable_static=True)
            _, sw_lm_stats = compute_distillation_loss_from_topk(
                sw_logits, s_labels, None, None, None, lambda_kd=0.0, lambda_lm=1.0
            )
            swapped_nll_sum += sw_lm_stats["lm_loss"]
            swap_gen = dcm.generate_with_memory(
                s_gen_ids,
                s_gen_mask,
                swapped_mem,
                max_new_tokens=max_new_tokens,
                enable_static=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        if compute_baselines:
            t_ids = final["teacher_input_ids"].to(device)
            t_mask = final["teacher_attention_mask"].to(device)
            t_labels = final["teacher_labels"].to(device)
            with dcm.manager.base_only():
                t_logits = dcm.base_model(
                    input_ids=t_ids,
                    attention_mask=t_mask,
                    use_cache=False,
                ).logits
            _, t_lm_stats = compute_distillation_loss_from_topk(
                t_logits, t_labels, None, None, None, lambda_kd=0.0, lambda_lm=1.0
            )
            cached_baselines["teacher_nll_sum"] += t_lm_stats["lm_loss"]

            empty_logits = dcm.forward_student(s_ids, s_mask, None, enable_static=False)
            _, empty_lm_stats = compute_distillation_loss_from_topk(
                empty_logits, s_labels, None, None, None, lambda_kd=0.0, lambda_lm=1.0
            )
            cached_baselines["empty_nll_sum"] += empty_lm_stats["lm_loss"]

            t_gen_ids = final["teacher_gen_input_ids"].to(device)
            t_gen_mask = final["teacher_gen_attention_mask"].to(device)
            teacher_gen = dcm.generate_with_memory(
                t_gen_ids,
                t_gen_mask,
                None,
                max_new_tokens=max_new_tokens,
                enable_static=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            empty_gen = dcm.generate_with_memory(
                s_gen_ids,
                s_gen_mask,
                None,
                max_new_tokens=max_new_tokens,
                enable_static=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        flat_qas = [qa for ep in batch_eps for qa in ep.final_qas[:q_per_ep]]
        for i in range(len(final["answer_texts"])):
            alts = final["alt_answers"][i]
            gold = final["answer_texts"][i]
            d_txt = tokenizer.decode(dcm_gen[i], skip_special_tokens=True)

            if compute_baselines:
                t_txt = tokenizer.decode(teacher_gen[i], skip_special_tokens=True)
                e_txt = tokenizer.decode(empty_gen[i], skip_special_tokens=True)
                cached_baselines["teacher_preds"].append(t_txt)
                cached_baselines["empty_preds"].append(e_txt)
                cached_baselines["teacher_f1_sum"] += max_metric_over_golds(
                    compute_token_f1, t_txt, alts
                )
                cached_baselines["teacher_em_sum"] += max_metric_over_golds(
                    compute_em, t_txt, alts
                )
                cached_baselines["empty_f1_sum"] += max_metric_over_golds(
                    compute_token_f1, e_txt, alts
                )
                cached_baselines["empty_em_sum"] += max_metric_over_golds(
                    compute_em, e_txt, alts
                )
            else:
                t_txt = cached_baselines["teacher_preds"][q_offset]
                e_txt = cached_baselines["empty_preds"][q_offset]

            total_q += 1
            dcm_f1_sum += max_metric_over_golds(compute_token_f1, d_txt, alts)
            dcm_em_sum += max_metric_over_golds(compute_em, d_txt, alts)

            sw_txt = ""
            if swap_gen is not None:
                sw_txt = tokenizer.decode(swap_gen[i], skip_special_tokens=True)
                swapped_q += 1
                swapped_f1_sum += max_metric_over_golds(compute_token_f1, sw_txt, alts)
                swapped_em_sum += max_metric_over_golds(compute_em, sw_txt, alts)

            if len(samples) < 6:
                samples.append(
                    {
                        "question": flat_qas[i].question,
                        "gold": gold,
                        "teacher": t_txt,
                        "empty": e_txt,
                        "swapped": sw_txt,
                        "dcm": d_txt,
                    }
                )
            q_offset += 1

    if was_training:
        dcm.train()

    n_b = max(1, total_batches)
    n_q = max(1, total_q)
    n_sw = max(1, swapped_q)

    dcm_f1 = dcm_f1_sum / n_q
    dcm_em = dcm_em_sum / n_q
    dcm_nll = dcm_nll_sum / n_b

    swapped_f1 = swapped_f1_sum / n_sw
    swapped_em = swapped_em_sum / n_sw
    swapped_nll = swapped_nll_sum / n_b

    empty_f1 = cached_baselines["empty_f1_sum"] / n_q
    empty_em = cached_baselines["empty_em_sum"] / n_q
    empty_nll = cached_baselines["empty_nll_sum"] / n_b

    teacher_f1 = cached_baselines["teacher_f1_sum"] / n_q
    teacher_em = cached_baselines["teacher_em_sum"] / n_q
    teacher_nll = cached_baselines["teacher_nll_sum"] / n_b

    metrics = {
        "dcm_f1": dcm_f1,
        "dcm_em": dcm_em,
        "dcm_nll": dcm_nll,
        "swapped_f1": swapped_f1,
        "swapped_em": swapped_em,
        "swapped_nll": swapped_nll,
        "empty_f1": empty_f1,
        "empty_em": empty_em,
        "empty_nll": empty_nll,
        "teacher_f1": teacher_f1,
        "teacher_em": teacher_em,
        "teacher_nll": teacher_nll,
        "delta_f1_ep": dcm_f1 - swapped_f1,
        "delta_nll_ep": swapped_nll - dcm_nll,
        "slots": mean_slots_sum / n_b,
        "total_q": total_q,
    }
    return metrics, samples, cached_baselines


def _answer_bucket(ans: str) -> str:
    if any(ch.isdigit() for ch in ans):
        return "has_digit"
    if ans[:1].isupper():
        return "is_cap"
    return "other"


def _build_counterfactual_probes(
    fixed_episodes: list[MultiChunkEpisode],
    seed: int,
    max_probes: int = 128,
) -> list[dict[str, Any]]:
    """Collect unique QAs whose answer appears in chunk body and build counterfactual swaps."""
    cf_rng = random.Random(seed + 99_000)
    unique_items: list[tuple[int, EpisodeQA]] = []
    buckets: dict[str, list[tuple[int, str]]] = {
        "has_digit": [],
        "is_cap": [],
        "other": [],
    }
    all_candidates: list[tuple[int, str]] = []

    for ep_idx, ep in enumerate(fixed_episodes):
        seen_q: set[str] = set()
        chunk = ep.chunks[0]
        body = chunk.split(": ", 1)[1] if ": " in chunk else chunk
        for qa in ep.final_qas:
            q_key = qa.question.strip()
            if q_key in seen_q:
                continue
            seen_q.add(q_key)
            ans = qa.answer.strip()
            norm_ans = normalize_squad_answer(ans)
            if len(ans) < 2 or not norm_ans:
                continue
            pat_str = (
                (r"(?<!\w)" if ans[0].isalnum() else "")
                + re.escape(ans)
                + (r"(?!\w)" if ans[-1].isalnum() else "")
            )
            if not re.search(pat_str, body, flags=re.IGNORECASE):
                continue
            unique_items.append((ep_idx, qa))
            bucket = _answer_bucket(ans)
            buckets[bucket].append((ep_idx, ans))
            all_candidates.append((ep_idx, ans))

    cf_rng.shuffle(unique_items)
    probes: list[dict[str, Any]] = []
    for ep_idx, qa in unique_items:
        if len(probes) >= max_probes:
            break
        gold_orig = qa.answer.strip()
        norm_orig = normalize_squad_answer(gold_orig)
        orig_chunk = fixed_episodes[ep_idx].chunks[0]
        norm_orig_chunk = normalize_squad_answer(orig_chunk)
        bucket = _answer_bucket(gold_orig)

        pool = [c for c in buckets[bucket] if c[0] != ep_idx]
        fallback = [c for c in all_candidates if c[0] != ep_idx]
        cf_rng.shuffle(pool)
        cf_rng.shuffle(fallback)

        chosen_cf: Optional[str] = None
        for _, cand in pool + fallback:
            norm_cand = normalize_squad_answer(cand)
            if norm_cand == norm_orig or norm_cand in norm_orig_chunk:
                continue
            chosen_cf = cand
            break
        if chosen_cf is None:
            continue

        pat_str = (
            (r"(?<!\w)" if gold_orig[0].isalnum() else "")
            + re.escape(gold_orig)
            + (r"(?!\w)" if gold_orig[-1].isalnum() else "")
        )
        pattern = re.compile(pat_str, flags=re.IGNORECASE)
        cf_chunk = pattern.sub(lambda _: chosen_cf, orig_chunk)
        if cf_chunk == orig_chunk or norm_orig in normalize_squad_answer(cf_chunk):
            continue

        probes.append(
            {
                "ep_idx": ep_idx,
                "qa": qa,
                "orig_chunk": orig_chunk,
                "cf_chunk": cf_chunk,
                "gold_orig": gold_orig,
                "gold_cf": chosen_cf,
            }
        )
    return probes


@torch.no_grad()
def run_counterfactual_probe(
    dcm: DCMModel,
    tokenizer: Any,
    fixed_episodes: list[MultiChunkEpisode],
    collator: DCMMultiChunkCollator,
    max_new_tokens: int,
    device: torch.device,
    seed: int,
    max_probes: int = 128,
    batch_size: int = 8,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Test whether DCM reads counterfactual spans or regurgitates memorized answers."""
    probes = _build_counterfactual_probes(
        fixed_episodes=fixed_episodes, seed=seed, max_probes=max_probes
    )
    if not probes:
        raise RuntimeError("Counterfactual probe found 0 valid span-swap pairs.")

    was_training = dcm.training
    dcm.eval()

    cf_episodes: list[MultiChunkEpisode] = []
    orig_episodes: list[MultiChunkEpisode] = []
    cf_orig_lbl_episodes: list[MultiChunkEpisode] = []
    for p in probes:
        qa: EpisodeQA = p["qa"]
        gold_orig: str = p["gold_orig"]
        gold_cf: str = p["gold_cf"]
        cf_episodes.append(
            MultiChunkEpisode(
                chunks=[p["cf_chunk"]],
                intermediate_qas=[],
                final_qas=[
                    EpisodeQA(
                        question=qa.question,
                        answer=gold_cf,
                        task_type=qa.task_type,
                        source_chunk=0,
                        eval_chunk=1,
                        system_prompt=qa.system_prompt,
                        use_qa_header=qa.use_qa_header,
                        alt_answers=(gold_cf,),
                        gold_span=gold_cf,
                    )
                ],
                source="squad",
            )
        )
        orig_episodes.append(
            MultiChunkEpisode(
                chunks=[p["orig_chunk"]],
                intermediate_qas=[],
                final_qas=[
                    EpisodeQA(
                        question=qa.question,
                        answer=gold_orig,
                        task_type=qa.task_type,
                        source_chunk=0,
                        eval_chunk=1,
                        system_prompt=qa.system_prompt,
                        use_qa_header=qa.use_qa_header,
                        alt_answers=(gold_orig,),
                        gold_span=gold_orig,
                    )
                ],
                source="squad",
            )
        )
        cf_orig_lbl_episodes.append(
            MultiChunkEpisode(
                chunks=[p["cf_chunk"]],
                intermediate_qas=[],
                final_qas=[
                    EpisodeQA(
                        question=qa.question,
                        answer=gold_orig,
                        task_type=qa.task_type,
                        source_chunk=0,
                        eval_chunk=1,
                        system_prompt=qa.system_prompt,
                        use_qa_header=qa.use_qa_header,
                        alt_answers=(gold_orig,),
                        gold_span=gold_orig,
                    )
                ],
                source="squad",
            )
        )

    total_n = 0
    total_b = 0
    t_cf_f1_cf_sum = 0.0
    t_cf_f1_orig_sum = 0.0
    d_orig_f1_orig_sum = 0.0
    d_cf_f1_cf_sum = 0.0
    d_cf_f1_orig_sum = 0.0
    d_cf_nll_cf_sum = 0.0
    d_cf_nll_orig_sum = 0.0
    samples: list[dict[str, str]] = []

    for start in range(0, len(probes), batch_size):
        end = min(len(probes), start + batch_size)
        cf_batch = collator(cf_episodes[start:end])
        orig_batch = collator(orig_episodes[start:end])
        cf_orig_lbl_batch = collator(cf_orig_lbl_episodes[start:end])

        mem_orig = dcm.write_memory(
            orig_batch["chunk_input_ids"][0].to(device),
            orig_batch["chunk_attention_mask"][0].to(device),
            prev_memory=None,
        )
        mem_cf = dcm.write_memory(
            cf_batch["chunk_input_ids"][0].to(device),
            cf_batch["chunk_attention_mask"][0].to(device),
            prev_memory=None,
        )

        cf_final = cf_batch["final"]
        orig_final = orig_batch["final"]
        cf_orig_lbl_final = cf_orig_lbl_batch["final"]

        # NLL on cf_chunk memory against gold_cf vs deleted gold_orig.
        cf_s_ids = cf_final["student_input_ids"].to(device)
        cf_s_mask = cf_final["student_attention_mask"].to(device)
        cf_s_labels = cf_final["student_labels"].to(device)
        logits_cf = dcm.forward_student(cf_s_ids, cf_s_mask, mem_cf, enable_static=True)
        _, stats_cf = compute_distillation_loss_from_topk(
            logits_cf, cf_s_labels, None, None, None, lambda_kd=0.0, lambda_lm=1.0
        )
        d_cf_nll_cf_sum += stats_cf["lm_loss"]

        co_s_ids = cf_orig_lbl_final["student_input_ids"].to(device)
        co_s_mask = cf_orig_lbl_final["student_attention_mask"].to(device)
        co_s_labels = cf_orig_lbl_final["student_labels"].to(device)
        logits_co = dcm.forward_student(co_s_ids, co_s_mask, mem_cf, enable_static=True)
        _, stats_co = compute_distillation_loss_from_topk(
            logits_co, co_s_labels, None, None, None, lambda_kd=0.0, lambda_lm=1.0
        )
        d_cf_nll_orig_sum += stats_co["lm_loss"]
        total_b += 1

        t_cf_gen = dcm.generate_with_memory(
            cf_final["teacher_gen_input_ids"].to(device),
            cf_final["teacher_gen_attention_mask"].to(device),
            None,
            max_new_tokens=max_new_tokens,
            enable_static=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        d_orig_gen = dcm.generate_with_memory(
            orig_final["student_gen_input_ids"].to(device),
            orig_final["student_gen_attention_mask"].to(device),
            mem_orig,
            max_new_tokens=max_new_tokens,
            enable_static=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        d_cf_gen = dcm.generate_with_memory(
            cf_final["student_gen_input_ids"].to(device),
            cf_final["student_gen_attention_mask"].to(device),
            mem_cf,
            max_new_tokens=max_new_tokens,
            enable_static=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

        for i in range(end - start):
            p = probes[start + i]
            gold_orig = p["gold_orig"]
            gold_cf = p["gold_cf"]
            t_txt = tokenizer.decode(t_cf_gen[i], skip_special_tokens=True)
            do_txt = tokenizer.decode(d_orig_gen[i], skip_special_tokens=True)
            dc_txt = tokenizer.decode(d_cf_gen[i], skip_special_tokens=True)

            total_n += 1
            t_cf_f1_cf_sum += compute_token_f1(t_txt, gold_cf)
            t_cf_f1_orig_sum += compute_token_f1(t_txt, gold_orig)
            d_orig_f1_orig_sum += compute_token_f1(do_txt, gold_orig)
            d_cf_f1_cf_sum += compute_token_f1(dc_txt, gold_cf)
            d_cf_f1_orig_sum += compute_token_f1(dc_txt, gold_orig)

            if len(samples) < 8:
                samples.append(
                    {
                        "question": p["qa"].question,
                        "gold_orig": gold_orig,
                        "gold_cf": gold_cf,
                        "teacher_cf": t_txt,
                        "dcm_orig": do_txt,
                        "dcm_cf": dc_txt,
                    }
                )

    if was_training:
        dcm.train()

    n = max(1, total_n)
    nb = max(1, total_b)
    dcm_cf_f1_cf = d_cf_f1_cf_sum / n
    dcm_cf_f1_orig = d_cf_f1_orig_sum / n
    if dcm_cf_f1_cf < 0.20 or dcm_cf_f1_orig > dcm_cf_f1_cf:
        cf_verdict = "MEMORIZATION_HASH (Pivot to Path B)"
    elif dcm_cf_f1_cf >= 0.35 and dcm_cf_f1_cf > dcm_cf_f1_orig + 0.15:
        cf_verdict = "REAL_EXTRACTION (Eligible for Gate 2)"
    else:
        cf_verdict = "MIXED"

    res = {
        "num_probes": total_n,
        "teacher_cf_f1_cf": t_cf_f1_cf_sum / n,
        "teacher_cf_f1_orig": t_cf_f1_orig_sum / n,
        "dcm_orig_f1_orig": d_orig_f1_orig_sum / n,
        "dcm_cf_f1_cf": dcm_cf_f1_cf,
        "dcm_cf_f1_orig": dcm_cf_f1_orig,
        "dcm_cf_nll_cf": d_cf_nll_cf_sum / nb,
        "dcm_cf_nll_orig": d_cf_nll_orig_sum / nb,
        "verdict": cf_verdict,
    }
    return res, samples


def _compute_verdict(metrics: dict[str, Any]) -> str:
    dcm_f1 = float(metrics["dcm_f1"])
    delta_f1 = float(metrics["delta_f1_ep"])
    swapped_f1 = float(metrics["swapped_f1"])
    delta_nll = float(metrics["delta_nll_ep"])
    if dcm_f1 >= 0.42 and delta_f1 >= 0.28 and swapped_f1 <= 0.15 and delta_nll >= 1.0:
        return "PASS (Exposure Bottleneck)"
    if dcm_f1 < 0.30 or delta_f1 < 0.15 or delta_nll < 0.40:
        return "HARD FAIL (Linear-LoRA Read Ceiling -> Pivot to Path B)"
    return "BORDERLINE"


def _log_eval(
    step: int, metrics: dict[str, Any], metrics_file: Path
) -> dict[str, Any]:
    rec = {"step": step, "type": "eval", **metrics}
    with metrics_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(
        f"[Step {step:4d}] "
        f"DCM {metrics['dcm_f1']*100:5.1f}% / {metrics['dcm_nll']:.3f} | "
        f"Swp {metrics['swapped_f1']*100:5.1f}% / {metrics['swapped_nll']:.3f} | "
        f"Empty {metrics['empty_f1']*100:5.1f}% / {metrics['empty_nll']:.3f} | "
        f"Teacher {metrics['teacher_f1']*100:5.1f}% / {metrics['teacher_nll']:.3f} | "
        f"dF1_ep {metrics['delta_f1_ep']*100:+5.1f}pp | "
        f"dNLL_ep {metrics['delta_nll_ep']:+5.3f} | "
        f"slots {metrics['slots']:4.1f}",
        flush=True,
    )
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(
        description="64-Paragraph N=1 SQuAD Overfit Diagnostic for Linear DirectKV DCM"
    )
    parser.add_argument("--config", type=str, default="configs/phase3_natural_v2.yaml")
    parser.add_argument("--init-from", type=str, default="runs/phase2_recurrent_v7/last.pt")
    parser.add_argument("--output-dir", type=str, default="runs/overfit_squad_n1")
    parser.add_argument("--num-paragraphs", type=int, default=64)
    parser.add_argument("--val-paragraphs", type=int, default=64)
    parser.add_argument("--max-qas-per-para", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=442)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.train.output_dir = args.output_dir
    cfg.train.init_from = args.init_from if args.init_from else None
    cfg.train.max_steps = args.max_steps
    cfg.train.eval_every = args.eval_every
    cfg.train.batch_size = args.batch_size
    cfg.train.grad_accum_steps = 1
    cfg.train.lr = args.lr
    cfg.train.writer_lr = args.lr
    cfg.train.warmup_steps = 50
    cfg.train.lambda_lm = 1.0
    cfg.train.lambda_kd = 1.0
    cfg.train.grad_clip = 1.0
    cfg.train.student_grad_checkpointing = not args.no_grad_ckpt

    # Disable gate regularization so gate suppression cannot be blamed.
    cfg.writer.distractor_gate_weight = 0.0
    cfg.writer.sparsity_weight = 0.0
    cfg.writer.write_budget_weight = 0.0
    cfg.writer.erase_collateral_weight = 0.0
    cfg.writer.salience_threshold = 0.0
    cfg.writer.min_write_target = 12.0
    cfg.writer.min_write_weight = 0.05
    cfg.writer.chunk_write_topk = 16
    cfg.writer.capacity_dropout_choices = [cfg.lora.dynamic_rank]

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = out_dir / "metrics.jsonl"
    if metrics_file.exists():
        metrics_file.unlink()
    save_config(cfg, out_dir / "resolved_config.yaml")

    print(f"[Overfit N=1] Loading {cfg.model.model_name} on {device}...", flush=True)
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    if cfg.train.student_grad_checkpointing:
        dcm.enable_student_gradient_checkpointing()
        print("[Overfit N=1] Student gradient checkpointing enabled.", flush=True)

    if cfg.train.init_from:
        extra = dcm.load_checkpoint(cfg.train.init_from, strict=False)
        print(
            f"[Overfit N=1] Warm-started from {cfg.train.init_from} "
            f"(step={extra.get('step', '?')})",
            flush=True,
        )
        if cfg.train.gate_bias_shift_on_warmstart != 0.0 and hasattr(dcm.writer, "b_gates"):
            for gate in dcm.writer.b_gates.values():
                gate.bias.data.add_(float(cfg.train.gate_bias_shift_on_warmstart))

    print("[Overfit N=1] Loading SQuAD v1.1 train split...", flush=True)
    squad_train = SquadMultiChunkSource(
        split="train", seed=args.seed, max_chunk_words=cfg.data.max_chunk_words
    )
    fixed_episodes = _build_unique_squad_n1_episodes(
        squad_train,
        num_paragraphs=args.num_paragraphs,
        max_qas_per_para=args.max_qas_per_para,
        seed=args.seed,
    )
    unique_qas = sum(len({qa.question for qa in ep.final_qas}) for ep in fixed_episodes)
    total_qas = sum(len(ep.final_qas) for ep in fixed_episodes)
    print(
        f"[Overfit N=1] Built {len(fixed_episodes)} strictly unique N=1 SQuAD paragraphs "
        f"| {total_qas} QA slots ({unique_qas} unique questions).",
        flush=True,
    )

    collator = DCMMultiChunkCollator(
        tokenizer=tokenizer,
        max_chunk_tokens=cfg.data.max_chunk_tokens,
        max_query_tokens=cfg.data.max_query_tokens,
        max_teacher_tokens=cfg.data.max_episode_teacher_tokens,
        enable_thinking=cfg.model.enable_thinking,
    )

    # Step 0 baseline evaluation before any optimization steps.
    m0, last_samples, cached_baselines = evaluate_overfit(
        dcm=dcm,
        tokenizer=tokenizer,
        episodes=fixed_episodes,
        collator=collator,
        max_new_tokens=cfg.train.max_new_tokens,
        device=device,
        eval_batch_size=args.batch_size,
        cached_baselines=None,
    )
    _log_eval(0, m0, metrics_file)

    trainable = dcm.trainable_parameters()
    decay_p, no_decay_p = [], []
    for name, param in dcm.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
            no_decay_p.append(param)
        else:
            decay_p.append(param)
    param_groups = []
    if decay_p:
        param_groups.append(
            {"params": decay_p, "lr": args.lr, "weight_decay": cfg.train.weight_decay}
        )
    if no_decay_p:
        param_groups.append({"params": no_decay_p, "lr": args.lr, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(
        param_groups, lr=args.lr, weight_decay=cfg.train.weight_decay
    )
    scheduler = _build_scheduler(optimizer, warmup_steps=50, max_steps=args.max_steps)

    top_k = cfg.train.kd_top_k or 256
    cap_limit = cfg.lora.dynamic_rank
    order = list(range(len(fixed_episodes)))
    cursor = len(order)

    dcm.train()
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(range(1, args.max_steps + 1), desc="Overfit N=1")
    last_metrics = m0

    for step in pbar:
        if cursor + args.batch_size > len(order):
            rng.shuffle(order)
            cursor = 0
        batch_eps = [fixed_episodes[i] for i in order[cursor : cursor + args.batch_size]]
        cursor += args.batch_size
        batch = collator(batch_eps)

        c_ids = batch["chunk_input_ids"][0].to(device)
        c_mask = batch["chunk_attention_mask"][0].to(device)
        c_dist = batch["is_pure_distractor"][0].to(device)
        mem = dcm.write_memory(
            c_ids,
            c_mask,
            prev_memory=None,
            capacity_limit=cap_limit,
            is_pure_distractor=c_dist,
        )

        final = batch["final"]
        ft_vals, ft_idx, ft_tgt = dcm.forward_teacher_topk(
            final["teacher_input_ids"].to(device),
            final["teacher_attention_mask"].to(device),
            final["teacher_labels"].to(device),
            top_k=top_k,
            chunk_batch_size=4,
        )
        fs_logits = dcm.forward_student(
            final["student_input_ids"].to(device),
            final["student_attention_mask"].to(device),
            mem.repeat_interleave(batch["final_q_per_ep"]),
            enable_static=True,
        )
        total_loss, stats = compute_distillation_loss_from_topk(
            fs_logits,
            final["student_labels"].to(device),
            ft_vals,
            ft_idx,
            ft_tgt,
            lambda_kd=1.0,
            lambda_lm=1.0,
            temperature=cfg.train.kd_temperature,
            confidence_gated_kd=cfg.train.confidence_gated_kd,
            tail_token_weight=cfg.train.tail_token_weight,
            eos_token_weight=cfg.train.eos_token_weight,
            eos_token_id=tokenizer.eos_token_id,
            kd_gold_prob_threshold=cfg.train.kd_gold_prob_threshold,
            early_span_weighting=cfg.train.early_span_weighting,
        )
        if cfg.writer.attn_repel_weight > 0.0 and mem.attn_repel_loss is not None:
            total_loss = total_loss + float(cfg.writer.attn_repel_weight) * mem.attn_repel_loss
        if cfg.writer.key_orth_weight > 0.0 and mem.key_orth_loss is not None:
            total_loss = total_loss + float(cfg.writer.key_orth_weight) * mem.key_orth_loss
        if cfg.writer.min_write_weight > 0.0 and mem.min_write_loss is not None:
            total_loss = total_loss + float(cfg.writer.min_write_weight) * mem.min_write_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        if step == 1 or step % 50 == 0:
            pbar.set_postfix(
                loss=f"{stats['loss']:.3f}",
                lm=f"{stats['lm_loss']:.3f}",
                slots=f"{mem.mean_usage():.1f}",
            )

        if (args.eval_every > 0 and step % args.eval_every == 0) or step == args.max_steps:
            last_metrics, last_samples, cached_baselines = evaluate_overfit(
                dcm=dcm,
                tokenizer=tokenizer,
                episodes=fixed_episodes,
                collator=collator,
                max_new_tokens=cfg.train.max_new_tokens,
                device=device,
                eval_batch_size=args.batch_size,
                cached_baselines=cached_baselines,
            )
            _log_eval(step, last_metrics, metrics_file)

    pbar.close()
    dcm.save_checkpoint(out_dir / "last.pt", extra={"step": args.max_steps})

    print("\n=== Sample Predictions (Final Eval) ===", flush=True)
    for idx, sp in enumerate(last_samples, start=1):
        print(
            f"[{idx}] Q: {sp['question']}\n"
            f"    Gold   : {sp['gold']}\n"
            f"    Teacher: {sp['teacher']}\n"
            f"    Swapped: {sp['swapped']}\n"
            f"    DCM    : {sp['dcm']}",
            flush=True,
        )

    verdict = _compute_verdict(last_metrics)
    print(
        f"\n=== OVERFIT VERDICT @ Step {args.max_steps}: {verdict} ===\n"
        f"DCM F1={last_metrics['dcm_f1']*100:.1f}% (NLL={last_metrics['dcm_nll']:.3f}) | "
        f"Swp F1={last_metrics['swapped_f1']*100:.1f}% (NLL={last_metrics['swapped_nll']:.3f}) | "
        f"Teacher F1={last_metrics['teacher_f1']*100:.1f}% | "
        f"dF1_ep={last_metrics['delta_f1_ep']*100:+.1f}pp | "
        f"dNLL_ep={last_metrics['delta_nll_ep']:+.3f}",
        flush=True,
    )

    print("\n=== Counterfactual Span-Swap Probe ===", flush=True)
    cf_metrics, cf_samples = run_counterfactual_probe(
        dcm=dcm,
        tokenizer=tokenizer,
        fixed_episodes=fixed_episodes,
        collator=collator,
        max_new_tokens=cfg.train.max_new_tokens,
        device=device,
        seed=args.seed,
        max_probes=128,
    )
    with metrics_file.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {"step": args.max_steps, "type": "counterfactual_probe", **cf_metrics}
            )
            + "\n"
        )
    for idx, sp in enumerate(cf_samples, start=1):
        print(
            f"[CF {idx}] Q: {sp['question']}\n"
            f"    Orig -> CF : {sp['gold_orig']} -> {sp['gold_cf']}\n"
            f"    Teacher(CF): {sp['teacher_cf']}\n"
            f"    DCM(Orig)  : {sp['dcm_orig']}\n"
            f"    DCM(CF)    : {sp['dcm_cf']}",
            flush=True,
        )
    print(
        f"\n=== COUNTERFACTUAL PROBE VERDICT ({cf_metrics['num_probes']} probes): {cf_metrics['verdict']} ===\n"
        f"Teacher(CF) F1_cf={cf_metrics['teacher_cf_f1_cf']*100:.1f}% (F1_orig={cf_metrics['teacher_cf_f1_orig']*100:.1f}%) | "
        f"DCM(Orig) F1_orig={cf_metrics['dcm_orig_f1_orig']*100:.1f}%\n"
        f"DCM(CF) F1_cf={cf_metrics['dcm_cf_f1_cf']*100:.1f}% (NLL_cf={cf_metrics['dcm_cf_nll_cf']:.3f}) | "
        f"DCM(CF) F1_orig={cf_metrics['dcm_cf_f1_orig']*100:.1f}% (NLL_orig={cf_metrics['dcm_cf_nll_orig']:.3f})",
        flush=True,
    )

    if args.val_paragraphs > 0:
        print(
            f"\n=== Unseen Val SQuAD N=1 Probe ({args.val_paragraphs} paragraphs) ===",
            flush=True,
        )
        squad_val = SquadMultiChunkSource(
            split="val", seed=args.seed, max_chunk_words=cfg.data.max_chunk_words
        )
        val_episodes = _build_unique_squad_n1_episodes(
            squad_val,
            num_paragraphs=args.val_paragraphs,
            max_qas_per_para=args.max_qas_per_para,
            seed=args.seed + 500,
        )
        val_metrics, _, _ = evaluate_overfit(
            dcm=dcm,
            tokenizer=tokenizer,
            episodes=val_episodes,
            collator=collator,
            max_new_tokens=cfg.train.max_new_tokens,
            device=device,
            eval_batch_size=args.batch_size,
            cached_baselines=None,
        )
        with metrics_file.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {"step": args.max_steps, "type": "unseen_val", **val_metrics}
                )
                + "\n"
            )
        print(
            f"[Unseen Val N=1] "
            f"DCM {val_metrics['dcm_f1']*100:5.1f}% / {val_metrics['dcm_nll']:.3f} | "
            f"Swp {val_metrics['swapped_f1']*100:5.1f}% / {val_metrics['swapped_nll']:.3f} | "
            f"Empty {val_metrics['empty_f1']*100:5.1f}% / {val_metrics['empty_nll']:.3f} | "
            f"Teacher {val_metrics['teacher_f1']*100:5.1f}% / {val_metrics['teacher_nll']:.3f} | "
            f"dF1_ep {val_metrics['delta_f1_ep']*100:+5.1f}pp | "
            f"dNLL_ep {val_metrics['delta_nll_ep']:+5.3f} | "
            f"slots {val_metrics['slots']:4.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
