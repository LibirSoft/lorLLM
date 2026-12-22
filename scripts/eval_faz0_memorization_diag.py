#!/usr/bin/env python3
"""Faz 0 Step 2 — Opus Memorization Diagnosis on `locked_12..15` (`N=24`).

Directly diagnoses WHY converged per-world residual LoRA scored ~70% on unseen pairs in
`v9_step0_conv` by evaluating THREE strictly separated buckets on the EXACT SAME trained expert:
  1. `seen_exact`:             8 exact training PRs from `events[:24]`
  2. `familiar_pair_new_task`: 16 strictly unused PRs from `history[24:]` sharing ONLY `(service, layer)`
                               pairs seen in `events[:24]` (brand-new tasks & function names!)
  3. `unseen_pair`:            16 held-out `test_tasks` on strictly UNSEEN `(service, layer)` pairs!

For EVERY generated Python module across all 3 buckets, saves:
  - `generated_code`, `func_name`, `service`, `layer`, `rule_pass`, `n_passed`, `all_passed`
  - `extracted_bits` (16-rule AST fingerprint of the generated code)
  - `nearest_train_match_pct` (max 16-rule bit-vector match against every training PR in `events[:24]`)
    along with the matched training PR's `(func_name, service, layer)` so Opus can directly inspect
    copycat fingerprints!

Also computes and prints the exact Copycat Baseline (`same_service_copycat_pct`,
`same_layer_copycat_pct`, `max_copycat_pct`) alongside all 3 buckets.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.dcm.backbone_residual_v9 import (
    BackboneResidualLoRALinear,
    batched_greedy_generate,
    clip_all_residual_norms_,
    compute_information_ceiling,
    compute_weight_norms,
    inject_backbone_residual_lora,
    load_backbone_state,
    reset_all_residuals,
    save_backbone_state,
    set_eval_mode,
    set_train_stage,
)
from src.dcm.dual_lora import compute_masked_ce_kl_loss
from src.dcm.faz0_utils import (
    compute_copycat_baseline,
    effective_rules_from_world,
    extract_code_rule_bits,
    load_jsonl_gz,
    match_rule_bits_pct,
    save_json_atomic,
    score_diverse_tasks,
)
from src.dcm.v2_conventions import ALL_RULES, LAYER_RULES, SERVICE_RULES

SYSTEM_PROMPT = (
    "You are an expert Python engineer. Output ONLY a single valid, complete Python module "
    "implementing the requested function and matching all repository coding conventions. "
    "Do not include explanations or markdown prose outside the code."
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_chat_prompt(tok: Any, user_prompt: str) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def tokenize_sft(tok: Any, user_prompt: str, answer_code: str, max_len: int = 1024) -> dict[str, list[int]]:
    p_str = format_chat_prompt(tok, user_prompt)
    ans_str = f"```python\n{answer_code.strip()}\n```"
    p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
    a_ids = tok(ans_str, add_special_tokens=False)["input_ids"] + [int(tok.eos_token_id)]
    if len(p_ids) + len(a_ids) > max_len:
        keep_p = max(64, max_len - len(a_ids))
        p_ids = p_ids[-keep_p:]
        if len(p_ids) + len(a_ids) > max_len:
            a_ids = a_ids[: max(64, max_len - len(p_ids))]
    ids = p_ids + a_ids
    labels = ([-100] * len(p_ids)) + a_ids
    return {"input_ids": ids, "labels": labels}


def collate_sft(
    items: Sequence[dict[str, list[int]]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_l = max(len(x["input_ids"]) for x in items)
    ids_b: list[list[int]] = []
    mask_b: list[list[int]] = []
    lbl_b: list[list[int]] = []
    for x in items:
        pad_n = max_l - len(x["input_ids"])
        ids_b.append(x["input_ids"] + [pad_id] * pad_n)
        mask_b.append([1] * len(x["input_ids"]) + [0] * pad_n)
        lbl_b.append(x["labels"] + [-100] * pad_n)
    return (
        torch.tensor(ids_b, dtype=torch.long, device=device),
        torch.tensor(mask_b, dtype=torch.long, device=device),
        torch.tensor(lbl_b, dtype=torch.long, device=device),
    )


def _enable_train_mode_gc(model: Any) -> None:
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.train()


def _disable_train_mode_gc(model: Any) -> None:
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config"):
        model.config.use_cache = True
    model.eval()


def _cosine_lr(base_lr: float, step: int, total_steps: int, warmup_frac: float = 0.05, min_ratio: float = 0.1) -> float:
    warmup = max(1, int(round(total_steps * warmup_frac)))
    if step <= warmup:
        return base_lr * (step / float(warmup))
    prog = min(1.0, (step - warmup) / float(max(1, total_steps - warmup)))
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


# =============================================================================
# Bucket Construction (Exact Match to v9_step0_conv Shuffle!)
# =============================================================================
def _prepare_history_task(pr: dict[str, Any], world: dict[str, Any]) -> dict[str, Any]:
    svc = str(pr["service"])
    lay = str(pr["layer"])
    return {
        "service": svc,
        "layer": lay,
        "pair": pr.get("pair", f"{svc}__{lay}"),
        "func_name": pr["func_name"],
        "task_prompt": pr["task_prompt"],
        "target_rules": effective_rules_from_world(world, svc, lay),
        "reference_code": pr["accepted_code"],
    }


def select_three_buckets(
    world: dict[str, Any],
    world_idx: int,
    seed: int = 42,
    n_train: int = 24,
    n_seen_eval: int = 8,
    n_familiar_eval: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Construct the exact training slice (`events_train`) and 3 disjoint eval buckets.

    Uses the EXACT same deterministic shuffle (`random.Random(seed * 1009 + world_idx)`) as
    `eval_v9_composition_curve.py` so `events_train = hist[:24]` matches `v9_step0_conv` bit-for-bit!
    """
    hist = list(world["history"])
    random.Random(seed * 1009 + world_idx).shuffle(hist)

    events_train = hist[:n_train]
    remaining_hist = hist[n_train:]

    train_pairs = {(e["service"], e["layer"]) for e in events_train}
    train_fns = {e["func_name"] for e in events_train}

    # Bucket 1: seen_exact (first n_seen_eval exact training PRs)
    seen_exact = [_prepare_history_task(pr, world) for pr in events_train[:n_seen_eval]]

    # Bucket 2: familiar_pair_new_task (strictly unused PRs from history[n_train:] whose pair IS in train_pairs)
    fam_candidates = [
        pr
        for pr in remaining_hist
        if (pr["service"], pr["layer"]) in train_pairs and pr["func_name"] not in train_fns
    ]
    # Balance across seen pairs cleanly while preserving deterministic order
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for pr in fam_candidates:
        by_pair.setdefault((pr["service"], pr["layer"]), []).append(pr)
    picked_fam: list[dict[str, Any]] = []
    pair_keys = sorted(by_pair.keys())
    idx = 0
    while len(picked_fam) < n_familiar_eval and pair_keys:
        progressed = False
        for pk in pair_keys:
            if idx < len(by_pair[pk]) and len(picked_fam) < n_familiar_eval:
                picked_fam.append(by_pair[pk][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    familiar_pair_new_task = [_prepare_history_task(pr, world) for pr in picked_fam]

    # Bucket 3: unseen_pair (the 16 held-out test_tasks)
    unseen_pair: list[dict[str, Any]] = []
    for t in world["test_tasks"]:
        item = dict(t)
        if "target_rules" not in item:
            item["target_rules"] = effective_rules_from_world(world, str(t["service"]), str(t["layer"]))
        unseen_pair.append(item)

    # Strict sanity assertions
    assert {t["func_name"] for t in familiar_pair_new_task}.isdisjoint(train_fns)
    assert {(t["service"], t["layer"]) for t in familiar_pair_new_task}.issubset(train_pairs)
    assert {(t["service"], t["layer"]) for t in unseen_pair}.isdisjoint(train_pairs)

    return events_train, {
        "seen_exact": seen_exact,
        "familiar_pair_new_task": familiar_pair_new_task,
        "unseen_pair": unseen_pair,
    }


# =============================================================================
# Training Helpers (fp16+GradScaler on T4, native bf16 on sm_80+)
# =============================================================================
def train_backbone_if_needed(
    model: Any,
    tok: Any,
    wrapped: list[tuple[str, BackboneResidualLoRALinear]],
    backbone_worlds: Sequence[dict[str, Any]],
    device: torch.device,
    prs_per_world: int = 24,
    steps: int = 300,
    batch_size: int = 4,
    lr: float = 2e-4,
    max_seq_len: int = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    set_all_seeds(seed)
    for _, m in wrapped:
        m.reset_backbone()
        m.reset_residual()
    params = set_train_stage(wrapped, "backbone")
    _enable_train_mode_gc(model)

    examples = [
        tokenize_sft(tok, pr["task_prompt"], pr["accepted_code"], max_len=max_seq_len)
        for w in backbone_worlds
        for pr in w["history"][:prs_per_world]
    ]
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model_dtype = next(model.parameters()).dtype
    use_scaler = device.type == "cuda" and model_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    pad_id = int(tok.pad_token_id)

    losses: list[float] = []
    order: list[int] = []
    cursor = 0
    for step in range(1, steps + 1):
        if cursor + batch_size > len(order):
            order = list(range(len(examples)))
            rng.shuffle(order)
            cursor = 0
        batch_idxs = order[cursor : cursor + batch_size]
        cursor += batch_size
        ids, mask, lbl = collate_sft([examples[i] for i in batch_idxs], pad_id, device)
        cur_lr = _cosine_lr(lr, step, steps)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        loss, ce_val, _ = compute_masked_ce_kl_loss(logits, None, lbl, kl_weight=0.0)
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        losses.append(ce_val)
        if step == 1 or step % 50 == 0 or step == steps:
            avg_r = sum(losses[-min(20, len(losses)) :]) / min(20, len(losses))
            print(f"  [backbone] step {step:3d}/{steps} | lr={cur_lr:.2e} | recent_ce={avg_r:.4f}", flush=True)

    _disable_train_mode_gc(model)
    del optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    norms = compute_weight_norms(wrapped)
    return {
        "n_worlds": len(backbone_worlds),
        "steps": steps,
        "first_10_loss": round(sum(losses[:10]) / max(1, len(losses[:10])), 4),
        "last_10_loss": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 4),
        "backbone_delta_fro_norm": norms["backbone_delta_fro_norm"],
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def train_world_residual_converged(
    model: Any,
    tok: Any,
    wrapped: list[tuple[str, BackboneResidualLoRALinear]],
    events_train: Sequence[dict[str, Any]],
    device: torch.device,
    lr: float = 5e-4,
    steps: int = 240,
    batch_size: int = 2,
    early_stop_loss: float = 0.0005,
    max_norm: float = 0.0,
    max_seq_len: int = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    """Train per-world r=8 residual LoRA with exact full-convergence v9_step0_conv setup."""
    t0 = time.perf_counter()
    set_all_seeds(seed)
    reset_all_residuals(wrapped)
    params = set_train_stage(wrapped, "residual")
    _enable_train_mode_gc(model)

    n_events = len(events_train)
    examples = [tokenize_sft(tok, pr["task_prompt"], pr["accepted_code"], max_len=max_seq_len) for pr in events_train]
    bs = min(max(1, int(batch_size)), n_events)

    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model_dtype = next(model.parameters()).dtype
    use_scaler = device.type == "cuda" and model_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    pad_id = int(tok.pad_token_id)

    window_size = max(1, math.ceil(n_events / float(bs)))
    min_stop_step = min(16, max(1, steps // 2))
    losses: list[float] = []
    order: list[int] = []
    cursor = 0
    early_stopped = False

    for step in range(1, steps + 1):
        if cursor >= len(order):
            order = list(range(n_events))
            rng.shuffle(order)
            cursor = 0
        batch_idxs = order[cursor : cursor + bs]
        cursor += bs
        if len(batch_idxs) < bs:
            order = list(range(n_events))
            rng.shuffle(order)
            need = bs - len(batch_idxs)
            batch_idxs.extend(order[:need])
            cursor = need

        ids, mask, lbl = collate_sft([examples[i] for i in batch_idxs], pad_id, device)
        cur_lr = _cosine_lr(lr, step, steps)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        loss, ce_val, _ = compute_masked_ce_kl_loss(logits, None, lbl, kl_weight=0.0)
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

        if max_norm > 0.0:
            clip_all_residual_norms_(wrapped, max_norm=max_norm)

        losses.append(ce_val)
        if early_stop_loss > 0.0 and step >= min_stop_step and len(losses) >= window_size:
            win_mean = sum(losses[-window_size:]) / float(window_size)
            if win_mean < early_stop_loss:
                early_stopped = True
                break

    _disable_train_mode_gc(model)
    del optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    norms = compute_weight_norms(wrapped)
    win_tail = losses[-min(window_size, len(losses)) :]
    return {
        "first_train_loss": round(losses[0], 5),
        "final_train_loss": round(sum(win_tail) / max(1, len(win_tail)), 5),
        "steps_run": len(losses),
        "max_steps": steps,
        "early_stopped": early_stopped,
        "residual_delta_fro_norm": norms["residual_delta_fro_norm"],
        "max_layer_residual_fro_norm": norms["max_layer_residual_fro_norm"],
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Bucket Evaluation with Direct Copycat Fingerprint Inspection
# =============================================================================
def evaluate_bucket_with_fingerprints(
    model: Any,
    tok: Any,
    world: dict[str, Any],
    events_train: Sequence[dict[str, Any]],
    tasks: Sequence[dict[str, Any]],
    bucket_name: str,
    device: torch.device,
    eval_batch_size: int = 8,
    max_new_tokens: int = 512,
    max_input_tokens: int = 2048,
) -> dict[str, Any]:
    """Generate and score all tasks in a bucket, attaching full generated code & copycat fingerprints."""
    t0 = time.perf_counter()
    chat_prompts = [format_chat_prompt(tok, t["task_prompt"]) for t in tasks]
    raw_outputs, prompt_tokens = batched_greedy_generate(
        model=model,
        tok=tok,
        chat_prompts=chat_prompts,
        device=device,
        batch_size=eval_batch_size,
        max_new_tokens=max_new_tokens,
        max_input_tokens=max_input_tokens,
    )

    scores = score_diverse_tasks(
        test_tasks=tasks,
        raw_outputs=raw_outputs,
        prompt_tokens=prompt_tokens,
        world_or_binding=world,
        include_per_task=True,
    )

    # Precompute 16-rule bit vectors for every training PR in events_train
    train_profiles = [
        (
            pr["func_name"],
            str(pr["service"]),
            str(pr["layer"]),
            effective_rules_from_world(world, str(pr["service"]), str(pr["layer"])),
        )
        for pr in events_train
    ]

    nearest_matches: list[float] = []
    exact_100_copy_count = 0
    same_svc_nearest_count = 0
    same_lay_nearest_count = 0

    for rec in scores["per_task"]:
        gen_bits = extract_code_rule_bits(rec["generated_code"], rec["func_name"])
        rec["bucket"] = bucket_name
        rec["world_id"] = world["world_id"]
        rec["extracted_bits"] = gen_bits

        best_pct = -1.0
        best_info: tuple[str, str, str] | None = None
        best_same_svc = -1.0
        best_same_lay = -1.0

        for tr_fn, tr_svc, tr_lay, tr_rules in train_profiles:
            pct = match_rule_bits_pct(gen_bits, tr_rules)
            if pct > best_pct:
                best_pct = pct
                best_info = (tr_fn, tr_svc, tr_lay)
            if tr_svc == rec["service"] and pct > best_same_svc:
                best_same_svc = pct
            if tr_lay == rec["layer"] and pct > best_same_lay:
                best_same_lay = pct

        rec["nearest_train_match_pct"] = round(max(0.0, best_pct), 2)
        rec["nearest_train_func_name"] = best_info[0] if best_info else None
        rec["nearest_train_service"] = best_info[1] if best_info else None
        rec["nearest_train_layer"] = best_info[2] if best_info else None
        rec["nearest_train_same_service"] = bool(best_info and best_info[1] == rec["service"])
        rec["nearest_train_same_layer"] = bool(best_info and best_info[2] == rec["layer"])
        rec["best_same_service_train_match_pct"] = round(best_same_svc, 2) if best_same_svc >= 0 else None
        rec["best_same_layer_train_match_pct"] = round(best_same_lay, 2) if best_same_lay >= 0 else None

        nearest_matches.append(rec["nearest_train_match_pct"])
        if rec["nearest_train_match_pct"] >= 99.99:
            exact_100_copy_count += 1
        if rec["nearest_train_same_service"]:
            same_svc_nearest_count += 1
        if rec["nearest_train_same_layer"]:
            same_lay_nearest_count += 1

    n_t = max(1, len(scores["per_task"]))
    scores["copycat_baseline"] = compute_copycat_baseline(events_train, tasks, world)
    scores["info_ceiling"] = compute_information_ceiling(events_train, tasks, world.get("rules"))
    scores["fingerprint_summary"] = {
        "mean_nearest_train_match_pct": round(sum(nearest_matches) / n_t, 2),
        "exact_16of16_train_clone_pct": round(100.0 * exact_100_copy_count / n_t, 2),
        "nearest_train_same_service_pct": round(100.0 * same_svc_nearest_count / n_t, 2),
        "nearest_train_same_layer_pct": round(100.0 * same_lay_nearest_count / n_t, 2),
    }
    scores["eval_wall_sec"] = round(time.perf_counter() - t0, 2)
    return scores


def summarize_diag_worlds(per_world: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Macro-average all 3 buckets + copycat baselines across completed worlds."""
    wids = sorted(per_world.keys())
    nw = max(1, len(wids))
    buckets = ("seen_exact", "familiar_pair_new_task", "unseen_pair")
    summary: dict[str, Any] = {"n_worlds": len(wids), "world_ids": wids, "buckets": {}}

    for b in buckets:
        entries = [per_world[wid]["buckets"][b] for wid in wids if b in per_world[wid].get("buckets", {})]
        if not entries:
            continue
        ne = float(len(entries))
        func_vals = [float(e["mean_func_pct"]) for e in entries if e.get("mean_func_pct") is not None]
        summary["buckets"][b] = {
            "n_tasks_per_world": entries[0]["n_tasks"],
            "mean_rule_pct": round(sum(float(e["mean_rule_pct"]) for e in entries) / ne, 2),
            "mean_service_rule_pct": round(sum(float(e["mean_service_rule_pct"]) for e in entries) / ne, 2),
            "mean_layer_rule_pct": round(sum(float(e["mean_layer_rule_pct"]) for e in entries) / ne, 2),
            "mean_all16_pct": round(sum(float(e["mean_all16_pct"]) for e in entries) / ne, 2),
            "mean_parse_pct": round(sum(float(e["mean_parse_pct"]) for e in entries) / ne, 2),
            "mean_func_pct": round(sum(func_vals) / len(func_vals), 2) if func_vals else None,
            "copycat_baseline": {
                "same_service_copycat_pct": round(
                    sum(float(e["copycat_baseline"]["same_service_copycat_pct"]) for e in entries) / ne, 2
                ),
                "same_layer_copycat_pct": round(
                    sum(float(e["copycat_baseline"]["same_layer_copycat_pct"]) for e in entries) / ne, 2
                ),
                "max_copycat_pct": round(
                    sum(float(e["copycat_baseline"]["max_copycat_pct"]) for e in entries) / ne, 2
                ),
            },
            "fingerprint_summary": {
                "mean_nearest_train_match_pct": round(
                    sum(float(e["fingerprint_summary"]["mean_nearest_train_match_pct"]) for e in entries) / ne, 2
                ),
                "exact_16of16_train_clone_pct": round(
                    sum(float(e["fingerprint_summary"]["exact_16of16_train_clone_pct"]) for e in entries) / ne, 2
                ),
                "nearest_train_same_service_pct": round(
                    sum(float(e["fingerprint_summary"]["nearest_train_same_service_pct"]) for e in entries) / ne, 2
                ),
                "nearest_train_same_layer_pct": round(
                    sum(float(e["fingerprint_summary"]["nearest_train_same_layer_pct"]) for e in entries) / ne, 2
                ),
            },
        }

    # Diagnostic gaps
    sb = summary["buckets"]
    if all(k in sb for k in buckets):
        seen_r = sb["seen_exact"]["mean_rule_pct"]
        fam_r = sb["familiar_pair_new_task"]["mean_rule_pct"]
        uns_r = sb["unseen_pair"]["mean_rule_pct"]
        uns_cc = sb["unseen_pair"]["copycat_baseline"]["max_copycat_pct"]
        summary["diagnosis"] = {
            "seen_minus_familiar_pp": round(seen_r - fam_r, 2),
            "familiar_minus_unseen_pp": round(fam_r - uns_r, 2),
            "unseen_minus_max_copycat_pp": round(uns_r - uns_cc, 2),
            "interpretation": (
                "PAIR_MEMORIZATION_OR_COPYCAT"
                if (fam_r >= 85.0 and uns_r <= uns_cc + 5.0)
                else (
                    "TASK_MEMORIZATION_ONLY"
                    if (seen_r >= 85.0 and fam_r < 80.0)
                    else (
                        "GENUINE_COMPOSITION"
                        if (uns_r >= uns_cc + 10.0)
                        else "INTERMEDIATE_MIXED"
                    )
                )
            ),
        }
    return summary


def print_diag_table(summary: dict[str, Any]) -> None:
    print("\n" + "=" * 116)
    print("FAZ 0 STEP 2 — OPUS MEMORIZATION DIAGNOSIS (3 BUCKETS vs COPYCAT BASELINE, locked_12..15, N=24)")
    print("=" * 116)
    hdr = (
        f"{'Bucket':<24} | {'Rule%':>6} | {'Svc%':>6} | {'Lay%':>6} | {'ALL16%':>6} | "
        f"{'CopySvc':>7} | {'CopyLay':>7} | {'CopyMax':>7} | {'NearTr%':>7} | {'Clone16%':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for b in ("seen_exact", "familiar_pair_new_task", "unseen_pair"):
        rec = summary.get("buckets", {}).get(b)
        if not rec:
            continue
        cc = rec["copycat_baseline"]
        fp = rec["fingerprint_summary"]
        print(
            f"{b:<24} | {rec['mean_rule_pct']:6.2f} | {rec['mean_service_rule_pct']:6.2f} | "
            f"{rec['mean_layer_rule_pct']:6.2f} | {rec['mean_all16_pct']:6.2f} | "
            f"{cc['same_service_copycat_pct']:7.2f} | {cc['same_layer_copycat_pct']:7.2f} | "
            f"{cc['max_copycat_pct']:7.2f} | {fp['mean_nearest_train_match_pct']:7.2f} | "
            f"{fp['exact_16of16_train_clone_pct']:8.2f}"
        )
    print("=" * 116)
    diag = summary.get("diagnosis")
    if diag:
        print(
            f"DIAGNOSIS: {diag['interpretation']} | "
            f"seen-familiar={diag['seen_minus_familiar_pp']:+.2f}pp | "
            f"familiar-unseen={diag['familiar_minus_unseen_pp']:+.2f}pp | "
            f"unseen-copycat={diag['unseen_minus_max_copycat_pp']:+.2f}pp"
        )
    print("=" * 116 + "\n", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Faz 0 Step 2: Opus Memorization Diagnosis on locked_12..15 (seen_exact vs familiar_pair_new_task vs unseen_pair)."
    )
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--worlds-path", type=Path, default=ROOT / "data/dcm_v2_conventions/worlds_2axis_22.jsonl")
    ap.add_argument("--world-ids", type=str, nargs="+", default=["locked_12", "locked_13", "locked_14", "locked_15"])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/faz0_memorization_diag")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=24)
    ap.add_argument("--n-seen-eval", type=int, default=8)
    ap.add_argument("--n-familiar-eval", type=int, default=16)

    # Architecture (matches v9_step0_conv exactly)
    ap.add_argument("--last-n-layers", type=int, default=16)
    ap.add_argument("--r-backbone", type=int, default=16)
    ap.add_argument("--alpha-backbone", type=float, default=32.0)
    ap.add_argument("--r-residual", type=int, default=8)
    ap.add_argument("--alpha-residual", type=float, default=16.0)
    ap.add_argument("--target-names", type=str, nargs="+", default=["v_proj", "up_proj"])
    ap.add_argument("--load-backbone", type=Path, default=None, help="Path to shared_backbone_locked00_11.pt.")
    ap.add_argument("--save-backbone", type=Path, default=None, help="Where to save backbone if trained fresh.")
    ap.add_argument("--backbone-steps", type=int, default=300)

    # Full-convergence residual LoRA hyperparameters (matches v9_step0_conv)
    ap.add_argument("--residual-lr", type=float, default=5e-4)
    ap.add_argument("--residual-steps", type=int, default=240)
    ap.add_argument("--residual-batch-size", type=int, default=2)
    ap.add_argument("--residual-early-stop-loss", type=float, default=0.0005)
    ap.add_argument("--residual-max-norm", type=float, default=0.0)
    ap.add_argument("--max-seq-len", type=int, default=1024)

    # Eval
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "results_faz0_memorization_diag.json"
    default_bb_path = args.out_dir / "shared_backbone_locked00_11.pt"

    all_worlds = load_jsonl_gz(args.worlds_path)
    by_id = {w["world_id"]: w for w in all_worlds}
    backbone_worlds = [by_id[f"locked_{i:02d}"] for i in range(12) if f"locked_{i:02d}" in by_id]
    test_worlds = [by_id[wid] for wid in args.world_ids]

    results: dict[str, Any] = {}
    if args.resume and results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf-8"))
        print(f"[faz0-diag] Resumed checkpoint from {results_path}", flush=True)

    results["config"] = {
        "model": args.model,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "worlds_path": str(args.worlds_path),
        "world_ids": list(args.world_ids),
        "seed": args.seed,
        "n_train": args.n_train,
        "n_seen_eval": args.n_seen_eval,
        "n_familiar_eval": args.n_familiar_eval,
        "r_backbone": args.r_backbone,
        "r_residual": args.r_residual,
        "residual_lr": args.residual_lr,
        "residual_steps": args.residual_steps,
        "residual_batch_size": args.residual_batch_size,
        "residual_early_stop_loss": args.residual_early_stop_loss,
        "residual_max_norm": args.residual_max_norm,
    }
    results.setdefault("per_world", {})

    print(f"[faz0-diag] Loading {args.model} on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    has_native_bf16 = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_capability(0)[0] >= 8
    )
    dtype = (
        (torch.bfloat16 if has_native_bf16 else torch.float16)
        if device.type == "cuda"
        else torch.float32
    )
    print(f"[faz0-diag] Model dtype={dtype} (native_bf16={has_native_bf16})", flush=True)

    model = None
    for extra in (
        {"dtype": dtype, "use_kernels": False, "local_files_only": args.local_files_only},
        {"dtype": dtype, "local_files_only": args.local_files_only},
        {"torch_dtype": dtype, "local_files_only": args.local_files_only},
    ):
        try:
            model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation="sdpa", **extra)
            break
        except TypeError:
            continue
    assert model is not None
    model.to(device=device, dtype=dtype)
    model.eval()

    wrapped = inject_backbone_residual_lora(
        model,
        r_backbone=args.r_backbone,
        alpha_backbone=args.alpha_backbone,
        r_residual=args.r_residual,
        alpha_residual=args.alpha_residual,
        last_n_layers=args.last_n_layers,
        target_names=args.target_names,
    )

    bb_load = args.load_backbone if args.load_backbone is not None else (default_bb_path if default_bb_path.exists() else None)
    if bb_load is not None and bb_load.exists():
        meta = load_backbone_state(wrapped, bb_load)
        print(f"[faz0-diag] Loaded frozen shared backbone from {bb_load}", flush=True)
        results["backbone"] = {"loaded_from": str(bb_load), "meta": meta}
    else:
        print(f"[faz0-diag] Training shared backbone on locked_00..11 ({args.backbone_steps} steps)...", flush=True)
        bb_stats = train_backbone_if_needed(
            model=model,
            tok=tok,
            wrapped=wrapped,
            backbone_worlds=backbone_worlds,
            device=device,
            steps=args.backbone_steps,
            max_seq_len=args.max_seq_len,
            seed=args.seed,
        )
        bb_save = args.save_backbone if args.save_backbone is not None else default_bb_path
        save_backbone_state(wrapped, bb_save, metadata=bb_stats)
        results["backbone"] = {**bb_stats, "saved_to": str(bb_save)}
        save_json_atomic(results_path, results)

    # Evaluate each target world with 3 buckets on the EXACT same converged expert
    for wi, w in enumerate(test_worlds):
        wid = w["world_id"]
        if wid in results["per_world"]:
            print(f"[faz0-diag] Skipping {wid} (already in checkpoint)", flush=True)
            continue

        events_train, buckets = select_three_buckets(
            world=w,
            world_idx=wi,
            seed=args.seed,
            n_train=args.n_train,
            n_seen_eval=args.n_seen_eval,
            n_familiar_eval=args.n_familiar_eval,
        )

        print(
            f"\n[faz0-diag] Training converged r={args.r_residual} residual on {wid} "
            f"(N={len(events_train)}, lr={args.residual_lr}, steps={args.residual_steps}, bs={args.residual_batch_size})...",
            flush=True,
        )
        tele = train_world_residual_converged(
            model=model,
            tok=tok,
            wrapped=wrapped,
            events_train=events_train,
            device=device,
            lr=args.residual_lr,
            steps=args.residual_steps,
            batch_size=args.residual_batch_size,
            early_stop_loss=args.residual_early_stop_loss,
            max_norm=args.residual_max_norm,
            max_seq_len=args.max_seq_len,
            seed=args.seed * 10007 + wi * 97 + args.n_train,
        )
        set_eval_mode(wrapped, "backbone_residual")

        bucket_results: dict[str, Any] = {}
        for bname in ("seen_exact", "familiar_pair_new_task", "unseen_pair"):
            bres = evaluate_bucket_with_fingerprints(
                model=model,
                tok=tok,
                world=w,
                events_train=events_train,
                tasks=buckets[bname],
                bucket_name=bname,
                device=device,
                eval_batch_size=args.eval_batch_size,
                max_new_tokens=args.max_new_tokens,
            )
            bucket_results[bname] = bres
            cc = bres["copycat_baseline"]
            fp = bres["fingerprint_summary"]
            print(
                f"  [{wid} | {bname:<22}] rule={bres['mean_rule_pct']:5.2f}% "
                f"(svc={bres['mean_service_rule_pct']:5.2f}%, lay={bres['mean_layer_rule_pct']:5.2f}%) | "
                f"ALL16={bres['mean_all16_pct']:5.2f}% | copycat={cc['max_copycat_pct']:5.2f}% "
                f"(svc={cc['same_service_copycat_pct']:5.2f}%, lay={cc['same_layer_copycat_pct']:5.2f}%) | "
                f"near_tr={fp['mean_nearest_train_match_pct']:5.2f}% (clone16={fp['exact_16of16_train_clone_pct']:5.2f}%)",
                flush=True,
            )

        results["per_world"][wid] = {
            "world_id": wid,
            "train_telemetry": tele,
            "train_events_meta": [
                {"func_name": e["func_name"], "service": e["service"], "layer": e["layer"]}
                for e in events_train
            ],
            "buckets": bucket_results,
        }
        results["summary"] = summarize_diag_worlds(results["per_world"])
        save_json_atomic(results_path, results)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    results["summary"] = summarize_diag_worlds(results["per_world"])
    save_json_atomic(results_path, results)
    print_diag_table(results["summary"])
    print(f"[faz0-diag DONE] Saved full diagnostic + all generated modules -> {results_path}", flush=True)


if __name__ == "__main__":
    main()
