#!/usr/bin/env python3
"""lorLLM v9 Step-0 Diagnostic Experiment: Oracle-Routed Composition Learning Curve.

Answers ONE surgical scientific question before building v9's variable-length writer & router:
  When the world is known (oracle routing, no router) and a Frozen Shared Template Backbone
  (trained ONLY on `locked_00..11`) carries the shared Python coding template, can a small
  per-world zero-init Residual LoRA (`r=8`) trained via converged SGD on `N ∈ {4, 8, 16, 24}`
  events disentangle `SERVICE_RULES (8)` ⊕ `LAYER_RULES (8)` and break past the 50% chance
  wall on strictly held-out `(service, layer)` pairs in `locked_12..15`?

Arms evaluated on the EXACT same `(seed, N)` world event subsets:
  1. `backbone_only`            Frozen Shared Template Backbone (`locked_00..11`, 0 test adaptation)
  2. `backbone_plus_residual`   Frozen Shared Backbone + per-world zero-init Residual LoRA (`r=8`)
  3. `balanced_rag`             Base model + Balanced 2-Axis RAG (1 same-service + 1 same-layer PR from `events[:N]`)
  4. `backbone_balanced_rag`    (Optional `--run-backbone-balanced-rag`) Backbone + Balanced 2-Axis RAG
  5. `bm25_rag`                 (Optional `--run-bm25-rag`) Base + Shared BM25 over all 4 test worlds' `N` events

Colab-friendly & resumable: saves `results_v9_composition.json` atomically after every `(seed, N)`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import statistics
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
    BalancedTwoAxisRetriever,
    SharedBM25Retriever,
    batched_greedy_generate,
    clip_all_residual_norms_,
    compute_information_ceiling,
    compute_weight_norms,
    inject_backbone_residual_lora,
    load_backbone_state,
    reset_all_residuals,
    save_backbone_state,
    score_generated_tasks,
    set_eval_mode,
    set_train_stage,
)
from src.dcm.dual_lora import compute_masked_ce_kl_loss
from src.dcm.v2_conventions import (
    ALL_RULES,
    LAYER_RULES,
    SERVICE_RULES,
    check_conventions_ast,
    effective_rules_2axis,
    extract_python_code,
)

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


def load_worlds(path: Path) -> list[dict[str, Any]]:
    worlds: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                worlds.append(json.loads(line))
    return worlds


def validate_strict_disjoint_splits(
    backbone_worlds: Sequence[dict[str, Any]],
    test_worlds: Sequence[dict[str, Any]],
) -> None:
    """Enforce zero world overlap and zero (service, layer) pair overlap between history and test."""
    b_ids = {w["world_id"] for w in backbone_worlds}
    t_ids = {w["world_id"] for w in test_worlds}
    if not b_ids.isdisjoint(t_ids):
        raise AssertionError(f"Backbone and test worlds overlap: {sorted(b_ids & t_ids)}")
    if len(backbone_worlds) != 12:
        raise AssertionError(f"Expected 12 backbone worlds (locked_00..11), got {len(backbone_worlds)}")
    if len(test_worlds) != 4:
        raise AssertionError(f"Expected 4 test worlds (locked_12..15), got {len(test_worlds)}")

    for w in list(backbone_worlds) + list(test_worlds):
        wid = w["world_id"]
        hist_pairs = {(e["service"], e["layer"]) for e in w["history"]}
        test_pairs = {(t["service"], t["layer"]) for t in w["test_tasks"]}
        overlap = hist_pairs & test_pairs
        if overlap:
            raise AssertionError(f"World {wid} has (service, layer) overlap between history and test_tasks: {sorted(overlap)}")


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
    """Tokenize (prompt -> fenced Python answer) with assistant-only loss mask (-100 on prompt)."""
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
# Stage 1: Shared Template Backbone Training (ONLY on locked_00..11)
# =============================================================================
def train_shared_backbone(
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
    """Train Shared Template Backbone LoRA strictly on `locked_00..11` (residual OFF)."""
    t0 = time.perf_counter()
    set_all_seeds(seed)
    for _, m in wrapped:
        m.reset_backbone()
        m.reset_residual()

    params = set_train_stage(wrapped, "backbone")
    _enable_train_mode_gc(model)

    examples: list[dict[str, list[int]]] = []
    for w in backbone_worlds:
        for pr in w["history"][:prs_per_world]:
            examples.append(tokenize_sft(tok, pr["task_prompt"], pr["accepted_code"], max_len=max_seq_len))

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

        batch_items = [examples[i] for i in batch_idxs]
        ids, mask, lbl = collate_sft(batch_items, pad_id, device)

        cur_lr = _cosine_lr(lr, step, steps, warmup_frac=0.05, min_ratio=0.1)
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
            avg_recent = sum(losses[-min(20, len(losses)) :]) / min(20, len(losses))
            print(f"  [backbone] step {step:3d}/{steps} | lr={cur_lr:.2e} | recent_ce={avg_recent:.4f}", flush=True)

    _disable_train_mode_gc(model)
    del optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    norms = compute_weight_norms(wrapped)
    return {
        "n_worlds": len(backbone_worlds),
        "world_ids": [w["world_id"] for w in backbone_worlds],
        "prs_per_world": prs_per_world,
        "n_train_prs": len(examples),
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "first_10_loss": round(sum(losses[:10]) / max(1, len(losses[:10])), 4),
        "last_10_loss": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 4),
        "backbone_delta_fro_norm": norms["backbone_delta_fro_norm"],
        "max_layer_backbone_fro_norm": norms["max_layer_backbone_fro_norm"],
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Stage 2: Per-World Zero-Init Residual LoRA Training
# =============================================================================
def train_world_residual(
    model: Any,
    tok: Any,
    wrapped: list[tuple[str, BackboneResidualLoRALinear]],
    events_n: Sequence[dict[str, Any]],
    device: torch.device,
    lr: float = 3e-4,
    batch_size: int = 4,
    max_norm: float = 4.0,
    fixed_steps: int = 0,
    min_steps: int = 48,
    max_steps_cap: int = 160,
    steps_per_event: int = 8,
    early_stop_loss: float = 0.02,
    max_seq_len: int = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    """Reset residual to exact zero and train ONLY residual_A/B on `events_n` until convergence."""
    t0 = time.perf_counter()
    set_all_seeds(seed)
    reset_all_residuals(wrapped)
    params = set_train_stage(wrapped, "residual")
    _enable_train_mode_gc(model)

    n_events = len(events_n)
    if n_events == 0:
        _disable_train_mode_gc(model)
        return {
            "first_train_loss": 0.0,
            "final_train_loss": 0.0,
            "steps_run": 0,
            "max_steps": 0,
            "early_stopped": False,
            "residual_delta_fro_norm": 0.0,
            "max_layer_residual_fro_norm": 0.0,
            "wall_sec": 0.0,
        }

    examples = [tokenize_sft(tok, pr["task_prompt"], pr["accepted_code"], max_len=max_seq_len) for pr in events_n]
    bs = min(max(1, int(batch_size)), n_events)
    if fixed_steps > 0:
        total_steps = int(fixed_steps)
    else:
        total_steps = max(int(min_steps), min(int(max_steps_cap), n_events * int(steps_per_event)))

    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model_dtype = next(model.parameters()).dtype
    use_scaler = device.type == "cuda" and model_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    pad_id = int(tok.pad_token_id)

    window_size = max(1, math.ceil(n_events / float(bs)))
    min_stop_step = min(16, max(1, total_steps // 2))
    losses: list[float] = []
    order: list[int] = []
    cursor = 0
    early_stopped = False

    for step in range(1, total_steps + 1):
        if cursor >= len(order):
            order = list(range(n_events))
            rng.shuffle(order)
            cursor = 0
        batch_idxs = order[cursor : cursor + bs]
        cursor += bs
        if len(batch_idxs) < bs:
            # Wrap cleanly from freshly shuffled epoch to keep consistent batch size
            order = list(range(n_events))
            rng.shuffle(order)
            need = bs - len(batch_idxs)
            batch_idxs.extend(order[:need])
            cursor = need

        batch_items = [examples[i] for i in batch_idxs]
        ids, mask, lbl = collate_sft(batch_items, pad_id, device)

        cur_lr = _cosine_lr(lr, step, total_steps, warmup_frac=0.05, min_ratio=0.1)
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
        "first_train_loss": round(losses[0], 4),
        "final_train_loss": round(sum(win_tail) / max(1, len(win_tail)), 4),
        "steps_run": len(losses),
        "max_steps": total_steps,
        "early_stopped": early_stopped,
        "residual_delta_fro_norm": norms["residual_delta_fro_norm"],
        "max_layer_residual_fro_norm": norms["max_layer_residual_fro_norm"],
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Evaluation & Aggregation Helpers
# =============================================================================
def evaluate_seen_train_prs(
    model: Any,
    tok: Any,
    world: dict[str, Any],
    events_n: Sequence[dict[str, Any]],
    device: torch.device,
    max_seen: int = 8,
    eval_batch_size: int = 8,
    max_new_tokens: int = 512,
    max_input_tokens: int = 4096,
) -> dict[str, Any]:
    """Sanity-check how well the adapted expert learned the SEEN training PRs themselves."""
    subset = list(events_n[: max(0, int(max_seen))])
    if not subset or "rules" not in world:
        return {}
    chat_prompts = [format_chat_prompt(tok, pr["task_prompt"]) for pr in subset]
    raw_outputs, _ = batched_greedy_generate(
        model=model,
        tok=tok,
        chat_prompts=chat_prompts,
        device=device,
        batch_size=eval_batch_size,
        max_new_tokens=max_new_tokens,
        max_input_tokens=max_input_tokens,
    )
    tot_p, tot_n, svc_p, svc_n, lay_p, lay_n, all16_ok, parse_ok = 0, 0, 0, 0, 0, 0, 0, 0
    for pr, raw in zip(subset, raw_outputs):
        eff = effective_rules_2axis(world["rules"], pr["service"], pr["layer"])
        code = extract_python_code(raw)
        ast_res = check_conventions_ast(code, pr["func_name"], eff)
        rpass = ast_res["rule_pass"]
        tot_p += int(ast_res["n_passed"])
        tot_n += int(ast_res["n_total"])
        svc_p += sum(1 for r in SERVICE_RULES if rpass.get(r, False))
        svc_n += len(SERVICE_RULES)
        lay_p += sum(1 for r in LAYER_RULES if rpass.get(r, False))
        lay_n += len(LAYER_RULES)
        if ast_res["all_passed"]:
            all16_ok += 1
        if ast_res["parse_ok"]:
            parse_ok += 1
    n = len(subset)
    return {
        "n_seen": n,
        "seen_rule_pct": round(100.0 * tot_p / max(1, tot_n), 2),
        "seen_service_rule_pct": round(100.0 * svc_p / max(1, svc_n), 2),
        "seen_layer_rule_pct": round(100.0 * lay_p / max(1, lay_n), 2),
        "seen_all16_pct": round(100.0 * all16_ok / max(1, n), 2),
        "seen_parse_pct": round(100.0 * parse_ok / max(1, n), 2),
    }


def evaluate_single_world(
    model: Any,
    tok: Any,
    world: dict[str, Any],
    events_n: Sequence[dict[str, Any]],
    device: torch.device,
    eval_batch_size: int = 8,
    max_new_tokens: int = 512,
    max_input_tokens: int = 4096,
    balanced_retriever: BalancedTwoAxisRetriever | None = None,
    bm25_retriever: SharedBM25Retriever | None = None,
    rag_top_k: int = 2,
    train_telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all 16 held-out test tasks for one world with left-padded batched greedy decoding."""
    t0 = time.perf_counter()
    tasks = world["test_tasks"]
    chat_prompts: list[str] = []
    for task in tasks:
        if balanced_retriever is not None:
            ctx = balanced_retriever.format_context(task["service"], task["layer"], k=rag_top_k)
            user_prompt = f"{ctx}\n\n### New Task to Implement\n{task['task_prompt']}" if ctx else task["task_prompt"]
        elif bm25_retriever is not None:
            ctx = bm25_retriever.format_context(task["task_prompt"], top_k=rag_top_k)
            user_prompt = f"{ctx}\n\n### New Task to Implement\n{task['task_prompt']}" if ctx else task["task_prompt"]
        else:
            user_prompt = task["task_prompt"]
        chat_prompts.append(format_chat_prompt(tok, user_prompt))

    raw_outputs, prompt_tokens = batched_greedy_generate(
        model=model,
        tok=tok,
        chat_prompts=chat_prompts,
        device=device,
        batch_size=eval_batch_size,
        max_new_tokens=max_new_tokens,
        max_input_tokens=max_input_tokens,
    )
    scores = score_generated_tasks(tasks, raw_outputs, prompt_tokens)
    ceiling = compute_information_ceiling(events_n, tasks, world.get("rules"))

    result: dict[str, Any] = {
        "world_id": world["world_id"],
        **scores,
        "info_ceiling": ceiling,
        "eval_wall_sec": round(time.perf_counter() - t0, 2),
    }
    if train_telemetry is not None:
        result["train_telemetry"] = train_telemetry
    return result


def aggregate_worlds(per_world: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-world eval dicts into macro averages across worlds."""
    nw = max(1, len(per_world))
    scalar_keys = (
        "mean_rule_pct",
        "mean_service_rule_pct",
        "mean_layer_rule_pct",
        "mean_all16_pct",
        "mean_func_pct",
        "mean_parse_pct",
        "mean_joint_pct",
        "mean_prompt_tokens",
    )
    out: dict[str, Any] = {}
    for k in scalar_keys:
        out[k] = round(sum(float(w[k]) for w in per_world) / nw, 2)
    out["per_rule_pct"] = {
        r: round(sum(float(w["per_rule_pct"][r]) for w in per_world) / nw, 2) for r in ALL_RULES
    }
    if per_world and "info_ceiling" in per_world[0]:
        out["info_ceiling"] = {
            "ceiling_rule_pct": round(sum(float(w["info_ceiling"]["ceiling_rule_pct"]) for w in per_world) / nw, 2),
            "ceiling_service_pct": round(sum(float(w["info_ceiling"]["ceiling_service_pct"]) for w in per_world) / nw, 2),
            "ceiling_layer_pct": round(sum(float(w["info_ceiling"]["ceiling_layer_pct"]) for w in per_world) / nw, 2),
            "ceiling_all16_pct": round(sum(float(w["info_ceiling"]["ceiling_all16_pct"]) for w in per_world) / nw, 2),
            "mean_seen_services": round(sum(float(w["info_ceiling"]["n_seen_services"]) for w in per_world) / nw, 2),
            "mean_seen_layers": round(sum(float(w["info_ceiling"]["n_seen_layers"]) for w in per_world) / nw, 2),
            "n_events": per_world[0]["info_ceiling"]["n_events"],
        }
    if per_world and "train_telemetry" in per_world[0]:
        tt = [w["train_telemetry"] for w in per_world]
        out["train_telemetry_mean"] = {
            "final_train_loss": round(sum(float(x["final_train_loss"]) for x in tt) / nw, 4),
            "steps_run": round(sum(float(x["steps_run"]) for x in tt) / nw, 1),
            "residual_delta_fro_norm": round(sum(float(x["residual_delta_fro_norm"]) for x in tt) / nw, 4),
            "max_layer_residual_fro_norm": round(sum(float(x["max_layer_residual_fro_norm"]) for x in tt) / nw, 4),
            "wall_sec": round(sum(float(x["wall_sec"]) for x in tt) / nw, 2),
        }
    out["per_world"] = list(per_world)
    return out


def _mean_std(vals: Sequence[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    m = sum(vals) / float(len(vals))
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 2), "std": round(s, 2)}


def compute_cross_seed_summary(
    runs: dict[str, Any],
    seeds: Sequence[int],
    n_events_list: Sequence[int],
) -> dict[str, Any]:
    """Compute cross-seed mean ± std for every (arm, N) and info ceiling."""
    metric_keys = (
        "mean_rule_pct",
        "mean_service_rule_pct",
        "mean_layer_rule_pct",
        "mean_all16_pct",
        "mean_func_pct",
        "mean_parse_pct",
        "mean_joint_pct",
        "mean_prompt_tokens",
    )
    summary: dict[str, Any] = {"backbone_only": {}, "by_n": {}}

    # backbone_only across seeds
    bo_entries = [runs[f"seed_{s}"]["backbone_only"] for s in seeds if f"seed_{s}" in runs and "backbone_only" in runs[f"seed_{s}"]]
    if bo_entries:
        summary["backbone_only"] = {
            "n_seeds": len(bo_entries),
            **{k: _mean_std([float(e[k]) for e in bo_entries]) for k in metric_keys},
            "per_rule_pct_mean": {
                r: round(sum(float(e["per_rule_pct"][r]) for e in bo_entries) / len(bo_entries), 2) for r in ALL_RULES
            },
        }

    # Per-N summaries
    for n_ev in n_events_list:
        n_key = f"N_{n_ev}"
        arm_names: list[str] = []
        ceilings: list[dict[str, Any]] = []
        for s in seeds:
            s_rec = runs.get(f"seed_{s}", {}).get(n_key)
            if not s_rec:
                continue
            if "info_ceiling_mean" in s_rec:
                ceilings.append(s_rec["info_ceiling_mean"])
            for aname in s_rec.get("arms", {}):
                if aname not in arm_names:
                    arm_names.append(aname)

        n_out: dict[str, Any] = {"n_events": n_ev, "arms": {}}
        if ceilings:
            n_out["info_ceiling"] = {
                "ceiling_rule_pct": _mean_std([float(c["ceiling_rule_pct"]) for c in ceilings]),
                "ceiling_service_pct": _mean_std([float(c["ceiling_service_pct"]) for c in ceilings]),
                "ceiling_layer_pct": _mean_std([float(c["ceiling_layer_pct"]) for c in ceilings]),
                "ceiling_all16_pct": _mean_std([float(c["ceiling_all16_pct"]) for c in ceilings]),
            }

        for aname in arm_names:
            entries = [
                runs[f"seed_{s}"][n_key]["arms"][aname]
                for s in seeds
                if aname in runs.get(f"seed_{s}", {}).get(n_key, {}).get("arms", {})
            ]
            if not entries:
                continue
            arm_sum: dict[str, Any] = {
                "n_seeds": len(entries),
                **{k: _mean_std([float(e[k]) for e in entries]) for k in metric_keys},
                "per_rule_pct_mean": {
                    r: round(sum(float(e["per_rule_pct"][r]) for e in entries) / len(entries), 2) for r in ALL_RULES
                },
            }
            if "train_telemetry_mean" in entries[0]:
                arm_sum["train_telemetry"] = {
                    "final_train_loss": _mean_std([float(e["train_telemetry_mean"]["final_train_loss"]) for e in entries]),
                    "steps_run": _mean_std([float(e["train_telemetry_mean"]["steps_run"]) for e in entries]),
                    "residual_delta_fro_norm": _mean_std(
                        [float(e["train_telemetry_mean"]["residual_delta_fro_norm"]) for e in entries]
                    ),
                    "wall_sec": _mean_std([float(e["train_telemetry_mean"]["wall_sec"]) for e in entries]),
                }
            n_out["arms"][aname] = arm_sum

        summary["by_n"][n_key] = n_out

    return summary


def evaluate_decision_gate(summary: dict[str, Any], target_n: int = 16) -> dict[str, Any]:
    """Apply Fable's Step-0 decision gate at N=16 on `backbone_plus_residual`."""
    n_key = f"N_{target_n}"
    bpr = summary.get("by_n", {}).get(n_key, {}).get("arms", {}).get("backbone_plus_residual")
    if bpr is None:
        return {
            "target_n": target_n,
            "verdict": "PENDING",
            "reason": f"No backbone_plus_residual results found for {n_key}",
        }

    rule_m = float(bpr["mean_rule_pct"]["mean"])
    svc_m = float(bpr["mean_service_rule_pct"]["mean"])
    lay_m = float(bpr["mean_layer_rule_pct"]["mean"])
    all16_m = float(bpr["mean_all16_pct"]["mean"])
    func_m = float(bpr["mean_func_pct"]["mean"])

    if rule_m >= 75.0 and svc_m >= 65.0 and lay_m >= 65.0:
        verdict = "PASS (weights compose!)"
        reason = f"N={target_n}: rule={rule_m:.2f}% >= 75%, service={svc_m:.2f}% >= 65%, layer={lay_m:.2f}% >= 65%."
    elif rule_m <= 60.0:
        verdict = "FAIL (composition bottleneck)"
        reason = f"N={target_n}: rule={rule_m:.2f}% <= 60% (service={svc_m:.2f}%, layer={lay_m:.2f}%)."
    else:
        verdict = "INTERMEDIATE"
        reason = f"N={target_n}: rule={rule_m:.2f}%, service={svc_m:.2f}%, layer={lay_m:.2f}% (between FAIL<=60% and PASS>=75%/65%/65%)."

    return {
        "target_n": target_n,
        "verdict": verdict,
        "reason": reason,
        "metrics": {
            "rule_pct": rule_m,
            "service_rule_pct": svc_m,
            "layer_rule_pct": lay_m,
            "all16_pct": all16_m,
            "func_pct": func_m,
        },
    }


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def print_summary_table(summary: dict[str, Any], decision_gate: dict[str, Any], n_events_list: Sequence[int]) -> None:
    print("\n" + "=" * 108)
    print("lorLLM v9 STEP-0 DIAGNOSTIC SUMMARY (mean ± std across seeds, locked_12..15 strictly held-out pairs)")
    print("=" * 108)
    hdr = f"{'Arm':<24} | {'N':>3} | {'Rule%':>13} | {'Svc%':>13} | {'Lay%':>13} | {'ALL16%':>13} | {'Func%':>11} | {'Toks':>6}"
    print(hdr)
    print("-" * len(hdr))

    bo = summary.get("backbone_only")
    if bo:
        print(
            f"{'backbone_only':<24} | {'0':>3} | "
            f"{bo['mean_rule_pct']['mean']:5.2f}±{bo['mean_rule_pct']['std']:4.2f} | "
            f"{bo['mean_service_rule_pct']['mean']:5.2f}±{bo['mean_service_rule_pct']['std']:4.2f} | "
            f"{bo['mean_layer_rule_pct']['mean']:5.2f}±{bo['mean_layer_rule_pct']['std']:4.2f} | "
            f"{bo['mean_all16_pct']['mean']:5.2f}±{bo['mean_all16_pct']['std']:4.2f} | "
            f"{bo['mean_func_pct']['mean']:5.2f}±{bo['mean_func_pct']['std']:4.2f} | "
            f"{bo['mean_prompt_tokens']['mean']:6.0f}"
        )

    for n_ev in n_events_list:
        n_rec = summary.get("by_n", {}).get(f"N_{n_ev}", {})
        ceil = n_rec.get("info_ceiling")
        if ceil:
            print("-" * len(hdr))
            print(
                f"{'[analytical ceiling]':<24} | {n_ev:>3} | "
                f"{ceil['ceiling_rule_pct']['mean']:5.2f}±{ceil['ceiling_rule_pct']['std']:4.2f} | "
                f"{ceil['ceiling_service_pct']['mean']:5.2f}±{ceil['ceiling_service_pct']['std']:4.2f} | "
                f"{ceil['ceiling_layer_pct']['mean']:5.2f}±{ceil['ceiling_layer_pct']['std']:4.2f} | "
                f"{ceil['ceiling_all16_pct']['mean']:5.2f}±{ceil['ceiling_all16_pct']['std']:4.2f} | "
                f"{'100.00':>11} | {'--':>6}"
            )
        for aname, arm in n_rec.get("arms", {}).items():
            print(
                f"{aname:<24} | {n_ev:>3} | "
                f"{arm['mean_rule_pct']['mean']:5.2f}±{arm['mean_rule_pct']['std']:4.2f} | "
                f"{arm['mean_service_rule_pct']['mean']:5.2f}±{arm['mean_service_rule_pct']['std']:4.2f} | "
                f"{arm['mean_layer_rule_pct']['mean']:5.2f}±{arm['mean_layer_rule_pct']['std']:4.2f} | "
                f"{arm['mean_all16_pct']['mean']:5.2f}±{arm['mean_all16_pct']['std']:4.2f} | "
                f"{arm['mean_func_pct']['mean']:5.2f}±{arm['mean_func_pct']['std']:4.2f} | "
                f"{arm['mean_prompt_tokens']['mean']:6.0f}"
            )

    print("=" * 108)
    print(f"FABLE DECISION GATE (N={decision_gate.get('target_n')}): {decision_gate.get('verdict')}")
    print(f"  -> {decision_gate.get('reason')}")
    print("=" * 108 + "\n", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="lorLLM v9 Step-0 Diagnostic: Oracle-Routed Composition Learning Curve on worlds_2axis_22.jsonl."
    )
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--worlds-path", type=Path, default=ROOT / "data/dcm_v2_conventions/worlds_2axis_22.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/v9_step0_composition_curve")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--n-events", type=int, nargs="+", default=[4, 8, 16, 24])

    # LoRA architecture
    ap.add_argument("--last-n-layers", type=int, default=16)
    ap.add_argument("--r-backbone", type=int, default=16)
    ap.add_argument("--alpha-backbone", type=float, default=32.0)
    ap.add_argument("--r-residual", type=int, default=8)
    ap.add_argument("--alpha-residual", type=float, default=16.0)
    ap.add_argument("--target-names", type=str, nargs="+", default=["v_proj", "up_proj"])

    # Stage 1: Shared Backbone (locked_00..11 ONLY)
    ap.add_argument("--backbone-prs-per-world", type=int, default=24)
    ap.add_argument("--backbone-steps", type=int, default=300)
    ap.add_argument("--backbone-batch-size", type=int, default=4)
    ap.add_argument("--backbone-lr", type=float, default=2e-4)
    ap.add_argument("--backbone-seed", type=int, default=42)
    ap.add_argument("--save-backbone", type=Path, default=None, help="Path to save trained backbone state (.pt).")
    ap.add_argument("--load-backbone", type=Path, default=None, help="Path to load pre-trained backbone state (.pt).")

    # Stage 2: Per-World Residual LoRA
    ap.add_argument("--residual-lr", type=float, default=3e-4)
    ap.add_argument("--residual-batch-size", type=int, default=4)
    ap.add_argument("--residual-max-norm", type=float, default=4.0)
    ap.add_argument("--residual-steps", type=int, default=0, help="If >0, override adaptive step budget.")
    ap.add_argument("--residual-min-steps", type=int, default=48)
    ap.add_argument("--residual-max-steps", type=int, default=160)
    ap.add_argument("--residual-steps-per-event", type=int, default=8)
    ap.add_argument("--residual-early-stop-loss", type=float, default=0.02)

    # Evaluation & arms
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--eval-seen-train", type=int, default=0, help="If >0, also score this many SEEN training PRs per world.")
    ap.add_argument("--skip-backbone-only", action="store_true", help="Skip evaluating backbone_only arm.")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--max-input-tokens", type=int, default=4096)
    ap.add_argument("--skip-balanced-rag", action="store_true", help="Disable Base + Balanced 2-Axis RAG arm.")
    ap.add_argument("--run-backbone-balanced-rag", action="store_true", help="Also run Backbone + Balanced 2-Axis RAG.")
    ap.add_argument("--run-bm25-rag", action="store_true", help="Also run Base + Shared BM25 RAG over all 4 test worlds' N events.")
    ap.add_argument("--resume", action="store_true", help="Resume from existing results_v9_composition.json and backbone checkpoint.")
    ap.add_argument("--local-files-only", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "results_v9_composition.json"
    default_backbone_path = args.out_dir / "shared_backbone_locked00_11.pt"
    save_backbone_path = args.save_backbone if args.save_backbone is not None else default_backbone_path

    # 1. Load & verify strict disjoint splits
    all_worlds = load_worlds(args.worlds_path)
    by_id = {w["world_id"]: w for w in all_worlds}
    backbone_worlds = [by_id[f"locked_{i:02d}"] for i in range(12)]
    test_worlds = [by_id[f"locked_{i:02d}"] for i in range(12, 16)]
    validate_strict_disjoint_splits(backbone_worlds, test_worlds)
    print(
        f"[v9-step0] Verified strict disjoint splits: "
        f"backbone={[w['world_id'] for w in backbone_worlds]} (12), "
        f"test={[w['world_id'] for w in test_worlds]} (4), 0 (service, layer) pair overlap.",
        flush=True,
    )

    # Load existing results if --resume
    results: dict[str, Any] = {}
    if args.resume and results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf-8"))
        print(f"[v9-step0] Resumed existing checkpoint from {results_path}", flush=True)

    results["config"] = {
        "model": args.model,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "worlds_path": str(args.worlds_path),
        "backbone_worlds": [w["world_id"] for w in backbone_worlds],
        "test_worlds": [w["world_id"] for w in test_worlds],
        "seeds": list(args.seeds),
        "n_events": list(args.n_events),
        "last_n_layers": args.last_n_layers,
        "r_backbone": args.r_backbone,
        "alpha_backbone": args.alpha_backbone,
        "r_residual": args.r_residual,
        "alpha_residual": args.alpha_residual,
        "target_names": list(args.target_names),
        "backbone_prs_per_world": args.backbone_prs_per_world,
        "backbone_steps": args.backbone_steps,
        "backbone_batch_size": args.backbone_batch_size,
        "backbone_lr": args.backbone_lr,
        "residual_lr": args.residual_lr,
        "residual_batch_size": args.residual_batch_size,
        "residual_max_norm": args.residual_max_norm,
        "residual_steps": args.residual_steps,
        "residual_min_steps": args.residual_min_steps,
        "residual_max_steps": args.residual_max_steps,
        "residual_steps_per_event": args.residual_steps_per_event,
        "residual_early_stop_loss": args.residual_early_stop_loss,
        "eval_batch_size": args.eval_batch_size,
        "max_new_tokens": args.max_new_tokens,
        "max_seq_len": args.max_seq_len,
        "service_rules": list(SERVICE_RULES),
        "layer_rules": list(LAYER_RULES),
    }
    results.setdefault("runs", {})

    # 2. Load tokenizer & base model
    print(f"[v9-step0] Loading {args.model} on {device}...", flush=True)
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
    print(f"[v9-step0] Using model dtype={dtype} (native_bf16={has_native_bf16})", flush=True)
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
    n_bb_params = sum(m.backbone_A.numel() + m.backbone_B.numel() for _, m in wrapped)
    n_res_params = sum(m.residual_A.numel() + m.residual_B.numel() for _, m in wrapped)
    print(
        f"[v9-step0] Injected {len(wrapped)} BackboneResidualLoRALinear layers "
        f"(backbone={n_bb_params:,} params, residual={n_res_params:,} params).",
        flush=True,
    )

    # 3. Stage 1: Load or Train Frozen Shared Template Backbone (locked_00..11 ONLY)
    load_path: Path | None = None
    if args.load_backbone is not None:
        load_path = args.load_backbone
    elif args.resume and save_backbone_path.exists():
        load_path = save_backbone_path

    if load_path is not None and load_path.exists():
        meta = load_backbone_state(wrapped, load_path)
        print(f"[v9-step0] Loaded frozen shared backbone from {load_path} (meta={meta})", flush=True)
        results.setdefault("backbone_training", {"loaded_from": str(load_path), "meta": meta})
    else:
        print(
            f"[v9-step0] Training Shared Template Backbone on locked_00..11 "
            f"({args.backbone_prs_per_world} PRs/world, {args.backbone_steps} steps)...",
            flush=True,
        )
        bb_stats = train_shared_backbone(
            model=model,
            tok=tok,
            wrapped=wrapped,
            backbone_worlds=backbone_worlds,
            device=device,
            prs_per_world=args.backbone_prs_per_world,
            steps=args.backbone_steps,
            batch_size=args.backbone_batch_size,
            lr=args.backbone_lr,
            max_seq_len=args.max_seq_len,
            seed=args.backbone_seed,
        )
        save_backbone_state(wrapped, save_backbone_path, metadata=bb_stats)
        results["backbone_training"] = {**bb_stats, "saved_to": str(save_backbone_path)}
        print(
            f"[v9-step0] Saved frozen shared backbone -> {save_backbone_path} "
            f"(loss {bb_stats['first_10_loss']} -> {bb_stats['last_10_loss']}, "
            f"fro={bb_stats['backbone_delta_fro_norm']}, wall={bb_stats['wall_sec']}s)",
            flush=True,
        )
        save_json_atomic(results_path, results)

    # 4. Stage 2 & Evaluation Grid: seeds x N
    for seed in args.seeds:
        seed_key = f"seed_{seed}"
        seed_rec = results["runs"].setdefault(seed_key, {})

        # Precompute deterministic per-world history shuffles for this seed
        shuffled_histories: dict[str, list[dict[str, Any]]] = {}
        for wi, w in enumerate(test_worlds):
            hist = list(w["history"])
            random.Random(seed * 1009 + wi).shuffle(hist)
            shuffled_histories[w["world_id"]] = hist

        # Arm 1: backbone_only (evaluated once per seed; independent of N)
        if (not args.skip_backbone_only) and ("backbone_only" not in seed_rec):
            print(f"\n[seed={seed}] Evaluating arm=backbone_only (0 test-world adaptation)...", flush=True)
            set_eval_mode(wrapped, "backbone")
            per_w = [
                evaluate_single_world(
                    model=model,
                    tok=tok,
                    world=w,
                    events_n=[],
                    device=device,
                    eval_batch_size=args.eval_batch_size,
                    max_new_tokens=args.max_new_tokens,
                    max_input_tokens=args.max_input_tokens,
                )
                for w in test_worlds
            ]
            seed_rec["backbone_only"] = aggregate_worlds(per_w)
            bo = seed_rec["backbone_only"]
            print(
                f"  [backbone_only]          rule={bo['mean_rule_pct']:5.2f}% "
                f"(svc={bo['mean_service_rule_pct']:5.2f}%, lay={bo['mean_layer_rule_pct']:5.2f}%) | "
                f"ALL16={bo['mean_all16_pct']:5.2f}% | func={bo['mean_func_pct']:5.2f}% | "
                f"parse={bo['mean_parse_pct']:5.2f}%",
                flush=True,
            )
            save_json_atomic(results_path, results)

        for n_ev in args.n_events:
            n_key = f"N_{n_ev}"
            n_rec = seed_rec.setdefault(n_key, {"n_events": n_ev, "arms": {}})
            arms_rec = n_rec["arms"]

            # Exact N-event subsets for each test world (shared identically across ALL arms!)
            world_events_n = {w["world_id"]: shuffled_histories[w["world_id"]][:n_ev] for w in test_worlds}
            ceilings_per_w = [
                compute_information_ceiling(world_events_n[w["world_id"]], w["test_tasks"], w.get("rules"))
                for w in test_worlds
            ]
            nw = float(len(test_worlds))
            n_rec["info_ceiling_mean"] = {
                "ceiling_rule_pct": round(sum(c["ceiling_rule_pct"] for c in ceilings_per_w) / nw, 2),
                "ceiling_service_pct": round(sum(c["ceiling_service_pct"] for c in ceilings_per_w) / nw, 2),
                "ceiling_layer_pct": round(sum(c["ceiling_layer_pct"] for c in ceilings_per_w) / nw, 2),
                "ceiling_all16_pct": round(sum(c["ceiling_all16_pct"] for c in ceilings_per_w) / nw, 2),
                "n_events": n_ev,
            }
            cm = n_rec["info_ceiling_mean"]
            print(
                f"\n[seed={seed} | N={n_ev:2d}] Analytical ceiling: "
                f"rule={cm['ceiling_rule_pct']:5.2f}% (svc={cm['ceiling_service_pct']:5.2f}%, "
                f"lay={cm['ceiling_layer_pct']:5.2f}%) | ALL16={cm['ceiling_all16_pct']:5.2f}%",
                flush=True,
            )

            # Arm 2: backbone_plus_residual (Frozen Backbone + per-world zero-init Residual LoRA)
            if "backbone_plus_residual" not in arms_rec:
                per_w_bpr: list[dict[str, Any]] = []
                for wi, w in enumerate(test_worlds):
                    wid = w["world_id"]
                    evs = world_events_n[wid]
                    tele = train_world_residual(
                        model=model,
                        tok=tok,
                        wrapped=wrapped,
                        events_n=evs,
                        device=device,
                        lr=args.residual_lr,
                        batch_size=args.residual_batch_size,
                        max_norm=args.residual_max_norm,
                        fixed_steps=args.residual_steps,
                        min_steps=args.residual_min_steps,
                        max_steps_cap=args.residual_max_steps,
                        steps_per_event=args.residual_steps_per_event,
                        early_stop_loss=args.residual_early_stop_loss,
                        max_seq_len=args.max_seq_len,
                        seed=seed * 10007 + wi * 97 + n_ev,
                    )
                    set_eval_mode(wrapped, "backbone_residual")
                    w_res = evaluate_single_world(
                        model=model,
                        tok=tok,
                        world=w,
                        events_n=evs,
                        device=device,
                        eval_batch_size=args.eval_batch_size,
                        max_new_tokens=args.max_new_tokens,
                        max_input_tokens=args.max_input_tokens,
                        train_telemetry=tele,
                    )
                    seen_str = ""
                    if args.eval_seen_train > 0:
                        seen_res = evaluate_seen_train_prs(
                            model=model,
                            tok=tok,
                            world=w,
                            events_n=evs,
                            device=device,
                            max_seen=args.eval_seen_train,
                            eval_batch_size=args.eval_batch_size,
                            max_new_tokens=args.max_new_tokens,
                            max_input_tokens=args.max_input_tokens,
                        )
                        w_res["seen_train_eval"] = seen_res
                        if seen_res:
                            seen_str = f" | SEEN={seen_res['seen_rule_pct']:5.2f}% (ALL16={seen_res['seen_all16_pct']:5.2f}%)"
                    per_w_bpr.append(w_res)
                    print(
                        f"    [{wid}] b+res: rule={w_res['mean_rule_pct']:5.2f}% "
                        f"(svc={w_res['mean_service_rule_pct']:5.2f}%, lay={w_res['mean_layer_rule_pct']:5.2f}%) | "
                        f"ALL16={w_res['mean_all16_pct']:5.2f}% | func={w_res['mean_func_pct']:5.2f}%{seen_str} | "
                        f"loss={tele['first_train_loss']:.4f}->{tele['final_train_loss']:.4f} steps={tele['steps_run']} fro={tele['residual_delta_fro_norm']:.3f} ({tele['wall_sec']}s)",
                        flush=True,
                    )
                arms_rec["backbone_plus_residual"] = aggregate_worlds(per_w_bpr)
                bpr = arms_rec["backbone_plus_residual"]
                print(
                    f"  [backbone_plus_residual] rule={bpr['mean_rule_pct']:5.2f}% "
                    f"(svc={bpr['mean_service_rule_pct']:5.2f}%, lay={bpr['mean_layer_rule_pct']:5.2f}%) | "
                    f"ALL16={bpr['mean_all16_pct']:5.2f}% | func={bpr['mean_func_pct']:5.2f}%",
                    flush=True,
                )

            # Arm 3: balanced_rag (Base + Balanced 2-Axis RAG on exact same N events)
            if (not args.skip_balanced_rag) and ("balanced_rag" not in arms_rec):
                set_eval_mode(wrapped, "base")
                per_w_rag: list[dict[str, Any]] = []
                for w in test_worlds:
                    evs = world_events_n[w["world_id"]]
                    ret = BalancedTwoAxisRetriever(evs, fill_fallback=True)
                    per_w_rag.append(
                        evaluate_single_world(
                            model=model,
                            tok=tok,
                            world=w,
                            events_n=evs,
                            device=device,
                            eval_batch_size=args.eval_batch_size,
                            max_new_tokens=args.max_new_tokens,
                            max_input_tokens=args.max_input_tokens,
                            balanced_retriever=ret,
                            rag_top_k=2,
                        )
                    )
                arms_rec["balanced_rag"] = aggregate_worlds(per_w_rag)
                br = arms_rec["balanced_rag"]
                print(
                    f"  [balanced_rag]           rule={br['mean_rule_pct']:5.2f}% "
                    f"(svc={br['mean_service_rule_pct']:5.2f}%, lay={br['mean_layer_rule_pct']:5.2f}%) | "
                    f"ALL16={br['mean_all16_pct']:5.2f}% | func={br['mean_func_pct']:5.2f}% | toks={br['mean_prompt_tokens']:.0f}",
                    flush=True,
                )

            # Optional Arm 4: backbone_balanced_rag (Frozen Backbone + Balanced 2-Axis RAG)
            if args.run_backbone_balanced_rag and ("backbone_balanced_rag" not in arms_rec):
                set_eval_mode(wrapped, "backbone")
                per_w_bbr: list[dict[str, Any]] = []
                for w in test_worlds:
                    evs = world_events_n[w["world_id"]]
                    ret = BalancedTwoAxisRetriever(evs, fill_fallback=True)
                    per_w_bbr.append(
                        evaluate_single_world(
                            model=model,
                            tok=tok,
                            world=w,
                            events_n=evs,
                            device=device,
                            eval_batch_size=args.eval_batch_size,
                            max_new_tokens=args.max_new_tokens,
                            max_input_tokens=args.max_input_tokens,
                            balanced_retriever=ret,
                            rag_top_k=2,
                        )
                    )
                arms_rec["backbone_balanced_rag"] = aggregate_worlds(per_w_bbr)
                bbr = arms_rec["backbone_balanced_rag"]
                print(
                    f"  [backbone_balanced_rag]  rule={bbr['mean_rule_pct']:5.2f}% "
                    f"(svc={bbr['mean_service_rule_pct']:5.2f}%, lay={bbr['mean_layer_rule_pct']:5.2f}%) | "
                    f"ALL16={bbr['mean_all16_pct']:5.2f}% | func={bbr['mean_func_pct']:5.2f}% | toks={bbr['mean_prompt_tokens']:.0f}",
                    flush=True,
                )

            # Optional Arm 5: bm25_rag (Base + Shared BM25 over all 4 test worlds' N events)
            if args.run_bm25_rag and ("bm25_rag" not in arms_rec):
                set_eval_mode(wrapped, "base")
                shared_docs: list[tuple[str, dict[str, Any]]] = []
                for w in test_worlds:
                    for pr in world_events_n[w["world_id"]]:
                        shared_docs.append((f"{pr['task_prompt']}\n\n{pr['accepted_code']}", pr))
                bm25 = SharedBM25Retriever(shared_docs)
                per_w_bm25 = [
                    evaluate_single_world(
                        model=model,
                        tok=tok,
                        world=w,
                        events_n=world_events_n[w["world_id"]],
                        device=device,
                        eval_batch_size=args.eval_batch_size,
                        max_new_tokens=args.max_new_tokens,
                        max_input_tokens=args.max_input_tokens,
                        bm25_retriever=bm25,
                        rag_top_k=2,
                    )
                    for w in test_worlds
                ]
                arms_rec["bm25_rag"] = aggregate_worlds(per_w_bm25)
                bm = arms_rec["bm25_rag"]
                print(
                    f"  [bm25_rag]               rule={bm['mean_rule_pct']:5.2f}% "
                    f"(svc={bm['mean_service_rule_pct']:5.2f}%, lay={bm['mean_layer_rule_pct']:5.2f}%) | "
                    f"ALL16={bm['mean_all16_pct']:5.2f}% | func={bm['mean_func_pct']:5.2f}% | toks={bm['mean_prompt_tokens']:.0f}",
                    flush=True,
                )

            # Incremental checkpoint after EVERY (seed, N)
            results["summary"] = compute_cross_seed_summary(results["runs"], args.seeds, args.n_events)
            gate_n = 16 if 16 in args.n_events else max(args.n_events)
            results["decision_gate"] = evaluate_decision_gate(results["summary"], target_n=gate_n)
            save_json_atomic(results_path, results)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Final cross-seed summary & decision gate
    results["summary"] = compute_cross_seed_summary(results["runs"], args.seeds, args.n_events)
    gate_n = 16 if 16 in args.n_events else max(args.n_events)
    results["decision_gate"] = evaluate_decision_gate(results["summary"], target_n=gate_n)
    save_json_atomic(results_path, results)
    print_summary_table(results["summary"], results["decision_gate"], args.n_events)
    print(f"[v9-step0 DONE] Saved full results to {results_path}", flush=True)


if __name__ == "__main__":
    main()
