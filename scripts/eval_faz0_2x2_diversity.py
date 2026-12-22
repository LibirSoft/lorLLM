#!/usr/bin/env python3
"""Faz 0 Step 3 — Direct 2x2 Scientific Test of User's Hypothesis (Diversity x Duration).

Tests whether training on 2,000 diverse variable-grid worlds unlocks genuine in-context
2-axis rule composition (far beyond memorization of 12 worlds):

  Run A (`12_worlds_1000_ex`):    12 training worlds (`train_2000[:12]`),   1,000 examples (500 steps @ bs=2)
  Run B (`12_worlds_4000_ex`):    12 training worlds (`train_2000[:12]`),   4,000 examples (2,000 steps @ bs=2)
  Run C (`2000_worlds_1000_ex`):  2,000 training worlds (`train_2000`),     1,000 examples (500 steps @ bs=2)
  Run D (`2000_worlds_4000_ex`):  2,000 training worlds (`train_2000`),     4,000 examples (2,000 steps @ bs=2)
  Base  (`0 steps`):              Untrained base model on exact same eval set for reference.

Training Mode (In-Context Rule-Composition):
  - Samples a world `w` and a strictly unseen-pair target task `t ∈ w["test_unseen_pair"]`.
  - Retrieves 2..4 reference PRs from `w["history"]` (always including >=1 same-service PR and
    >=1 same-layer PR whenever present, shuffled in order, ZERO `world_id` anywhere!).
  - Trains fresh SingleLoRA (`r=16, alpha=32`, last 16 layers `v_proj+up_proj`) to generate `t`'s
    exact code obeying BOTH the service rules and layer rules (and global rules).
  - Enforces `--max-seq-len 1536` with smart ref-trimming so the core 2-PR context + target code
    NEVER truncates!

Fair Identical Evaluation across ALL runs (`Base, A, B, C, D`):
  - Evaluated on `data/dcm_v2_diverse/val_100.jsonl.gz` (default `--eval-worlds 25`: 200 unseen-pair
    tasks + 100 familiar-pair tasks, configurable up to 100 val worlds).
  - Reports unseen & familiar rule% (split into service/layer/global), ALL16%, Func%, exact Copycat
    Baseline, exact Analytical Ceiling, sample generated codes, and Opus Faz 0 -> Faz 1 Gate:
      PASS if `max(C - A, D - B) >= +10.0 pp` on `unseen_rule_pct`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.dcm.backbone_residual_v9 import batched_greedy_generate
from src.dcm.dual_lora import SingleLoRALinear, compute_masked_ce_kl_loss
from src.dcm.faz0_utils import (
    DiverseTwoAxisRetriever,
    compute_copycat_baseline,
    compute_diverse_ceiling,
    load_jsonl_gz,
    save_json_atomic,
    score_diverse_tasks,
)

SYSTEM_PROMPT = (
    "You are an expert Python engineer. Study the reference accepted PRs from this repository, "
    "infer its service-level, layer-level, and global coding conventions, and output ONLY a single "
    "valid, complete Python module implementing the requested function following ALL matching conventions. "
    "Do not include explanations or markdown prose outside the code."
)

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

RUN_SPECS: dict[str, dict[str, Any]] = {
    "Base": {"label": "base_0_steps", "n_worlds": 0, "n_examples": 0},
    "A": {"label": "12_worlds_1000_ex", "n_worlds": 12, "n_examples": 1000},
    "B": {"label": "12_worlds_4000_ex", "n_worlds": 12, "n_examples": 4000},
    "C": {"label": "2000_worlds_1000_ex", "n_worlds": 2000, "n_examples": 1000},
    "D": {"label": "2000_worlds_4000_ex", "n_worlds": 2000, "n_examples": 4000},
}


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def inject_single_lora_last_n(
    model: nn.Module,
    r: int = 16,
    alpha: float = 32.0,
    last_n_layers: int = 16,
    target_names: Iterable[str] = ("v_proj", "up_proj"),
    dropout: float = 0.0,
) -> list[tuple[str, SingleLoRALinear]]:
    """Freeze base model and inject SingleLoRALinear into matching projections in the last N layers."""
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
    wrapped: list[tuple[str, SingleLoRALinear]] = []
    for layer_idx, key, module, child_name, child in candidates:
        if layer_idx >= min_layer:
            wrapper = SingleLoRALinear(child, r=r, alpha=alpha, dropout=dropout)
            setattr(module, child_name, wrapper)
            wrapped.append((key, wrapper))

    if not wrapped:
        raise RuntimeError(f"No layers selected with last_n_layers={last_n_layers}")
    return wrapped


def reset_single_lora(wrapped: Sequence[tuple[str, SingleLoRALinear]], enabled: bool = True) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for _, m in wrapped:
        m.reset_parameters()
        m.enabled = enabled
        m.lora_A.requires_grad_(enabled)
        m.lora_B.requires_grad_(enabled)
        if enabled:
            params.extend([m.lora_A, m.lora_B])
    return params


def set_single_lora_enabled(wrapped: Sequence[tuple[str, SingleLoRALinear]], enabled: bool) -> None:
    for _, m in wrapped:
        m.enabled = enabled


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


def build_incontext_user_prompt(ref_docs: Sequence[dict[str, Any]], task_prompt: str) -> str:
    ctx = DiverseTwoAxisRetriever.format_reference_block(ref_docs)
    if not ctx:
        return task_prompt
    return f"{ctx}\n\n### New Task to Implement\n{task_prompt}"


def tokenize_incontext_example(
    tok: Any,
    ref_docs: Sequence[dict[str, Any]],
    task_prompt: str,
    answer_code: str,
    max_len: int = 1536,
) -> tuple[dict[str, list[int]], bool]:
    """Tokenize in-context composition example, dropping extra filler refs before ever truncating.

    Guarantees that core 2-PR context + target code fits cleanly inside `max_len` without clipping.
    Returns `(tokenized_item, was_truncated)`.
    """
    ans_str = f"```python\n{answer_code.strip()}\n```"
    a_ids = tok(ans_str, add_special_tokens=False)["input_ids"] + [int(tok.eos_token_id)]

    docs = list(ref_docs)
    p_ids: list[int] = []
    while True:
        user_prompt = build_incontext_user_prompt(docs, task_prompt)
        p_str = format_chat_prompt(tok, user_prompt)
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(a_ids) <= max_len or len(docs) <= 2:
            break
        # Drop an extra filler reference PR (beyond the 2 core axis PRs)
        docs.pop()

    truncated = False
    if len(p_ids) + len(a_ids) > max_len:
        truncated = True
        keep_p = max(128, max_len - len(a_ids))
        p_ids = p_ids[-keep_p:]
        if len(p_ids) + len(a_ids) > max_len:
            a_ids = a_ids[: max(128, max_len - len(p_ids))]

    ids = p_ids + a_ids
    labels = ([-100] * len(p_ids)) + a_ids
    return {"input_ids": ids, "labels": labels}, truncated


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


def _compute_single_lora_fro_norm(wrapped: Sequence[tuple[str, SingleLoRALinear]]) -> float:
    return round(math.sqrt(sum(m.delta_frobenius_norm_sq() for _, m in wrapped)), 4)


# =============================================================================
# Sample In-Context Composition Training Examples
# =============================================================================
def sample_composition_batch(
    world_pool: Sequence[dict[str, Any]],
    retrievers: Sequence[DiverseTwoAxisRetriever],
    world_order: list[int],
    cursor: int,
    batch_size: int,
    rng: random.Random,
    min_refs: int,
    max_refs: int,
    tok: Any,
    max_seq_len: int,
) -> tuple[list[dict[str, list[int]]], list[int], int, int]:
    """Sample a batch of in-context unseen-pair composition examples with ZERO world_id leakage."""
    items: list[dict[str, list[int]]] = []
    n_trunc = 0
    n_worlds = len(world_pool)

    for _ in range(batch_size):
        if cursor >= len(world_order):
            world_order = list(range(n_worlds))
            rng.shuffle(world_order)
            cursor = 0
        w_idx = world_order[cursor]
        cursor += 1

        w = world_pool[w_idx]
        ret = retrievers[w_idx]
        # Target strictly from w["test_unseen_pair"] so NO reference PR in w["history"] shares the exact pair!
        task = rng.choice(w["test_unseen_pair"])
        k_refs = rng.randint(min_refs, max_refs)
        # Retrieve core (svc, lay) PRs first so token-budget trimming drops only extra filler PRs,
        # while randomly swapping the two core PRs so axis order is never memorized.
        ref_docs_ordered = ret.retrieve(
            service=task["service"],
            layer=task["layer"],
            k=k_refs,
            rng=rng,
            avoid_exact_pair=True,
            shuffle_order=False,
        )
        # Randomly swap the first two core PRs (same-service vs same-layer) so position is never memorized!
        if len(ref_docs_ordered) >= 2 and rng.random() < 0.5:
            ref_docs_ordered[0], ref_docs_ordered[1] = ref_docs_ordered[1], ref_docs_ordered[0]
        if len(ref_docs_ordered) > 2:
            tail = ref_docs_ordered[2:]
            rng.shuffle(tail)
            ref_docs_ordered = ref_docs_ordered[:2] + tail

        item, trunc = tokenize_incontext_example(
            tok=tok,
            ref_docs=ref_docs_ordered,
            task_prompt=task["task_prompt"],
            answer_code=task["reference_code"],
            max_len=max_seq_len,
        )
        items.append(item)
        if trunc:
            n_trunc += 1

    return items, world_order, cursor, n_trunc


# =============================================================================
# Training Loop for One Run (A, B, C, or D)
# =============================================================================
def train_single_run(
    model: Any,
    tok: Any,
    wrapped: list[tuple[str, SingleLoRALinear]],
    world_pool: Sequence[dict[str, Any]],
    n_examples: int,
    batch_size: int,
    lr: float,
    max_seq_len: int,
    min_refs: int,
    max_refs: int,
    device: torch.device,
    seed: int,
    run_name: str,
) -> dict[str, Any]:
    """Train a fresh LoRA adapter for `n_examples` (steps = ceil(n_examples / batch_size))."""
    t0 = time.perf_counter()
    set_all_seeds(seed)
    params = reset_single_lora(wrapped, enabled=True)
    _enable_train_mode_gc(model)

    total_steps = max(1, math.ceil(n_examples / float(max(1, batch_size))))
    retrievers = [DiverseTwoAxisRetriever(w["history"]) for w in world_pool]
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model_dtype = next(model.parameters()).dtype
    use_scaler = device.type == "cuda" and model_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    pad_id = int(tok.pad_token_id)

    world_order: list[int] = []
    cursor = 0
    losses: list[float] = []
    total_truncated = 0
    total_seen_examples = 0

    log_every = max(1, min(100, total_steps // 5))
    for step in range(1, total_steps + 1):
        batch_items, world_order, cursor, n_trunc = sample_composition_batch(
            world_pool=world_pool,
            retrievers=retrievers,
            world_order=world_order,
            cursor=cursor,
            batch_size=batch_size,
            rng=rng,
            min_refs=min_refs,
            max_refs=max_refs,
            tok=tok,
            max_seq_len=max_seq_len,
        )
        total_truncated += n_trunc
        total_seen_examples += len(batch_items)

        ids, mask, lbl = collate_sft(batch_items, pad_id, device)
        cur_lr = _cosine_lr(lr, step, total_steps)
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
        if step == 1 or step % log_every == 0 or step == total_steps:
            avg_r = sum(losses[-min(25, len(losses)) :]) / min(25, len(losses))
            print(
                f"  [Run {run_name}] step {step:4d}/{total_steps} ({total_seen_examples:4d} ex) | "
                f"lr={cur_lr:.2e} | recent_ce={avg_r:.4f} | trunc={total_truncated}",
                flush=True,
            )

    _disable_train_mode_gc(model)
    del optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "n_train_worlds": len(world_pool),
        "n_examples": total_seen_examples,
        "steps": total_steps,
        "batch_size": batch_size,
        "lr": lr,
        "first_20_loss": round(sum(losses[:20]) / max(1, len(losses[:20])), 4),
        "last_20_loss": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 4),
        "truncated_examples": total_truncated,
        "lora_delta_fro_norm": _compute_single_lora_fro_norm(wrapped),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# Fair Identical Evaluation Across ALL Runs (Base, A, B, C, D)
# =============================================================================
def build_fixed_eval_bundle(
    val_worlds: Sequence[dict[str, Any]],
    unseen_per_world: int = 8,
    familiar_per_world: int = 4,
    eval_refs: int = 2,
    seed: int = 2026,
) -> dict[str, Any]:
    """Pre-build deterministic eval prompts, copycat baselines, and ceilings shared by ALL runs."""
    bundle_worlds: list[dict[str, Any]] = []
    unseen_cc_list: list[dict[str, Any]] = []
    fam_cc_list: list[dict[str, Any]] = []
    unseen_ceil_list: list[dict[str, Any]] = []
    fam_ceil_list: list[dict[str, Any]] = []

    for wi, w in enumerate(val_worlds):
        ret = DiverseTwoAxisRetriever(w["history"])
        rng = random.Random(seed * 997 + wi)

        uns_tasks = list(w["test_unseen_pair"][:unseen_per_world])
        fam_tasks = list(w["test_familiar_pair"][:familiar_per_world])

        uns_prompts: list[str] = []
        for t in uns_tasks:
            docs = ret.retrieve(
                service=t["service"],
                layer=t["layer"],
                k=eval_refs,
                rng=rng,
                avoid_exact_pair=True,
                shuffle_order=True,
            )
            uns_prompts.append(build_incontext_user_prompt(docs, t["task_prompt"]))

        fam_prompts: list[str] = []
        for t in fam_tasks:
            docs = ret.retrieve(
                service=t["service"],
                layer=t["layer"],
                k=eval_refs,
                rng=rng,
                avoid_exact_pair=False,
                shuffle_order=True,
            )
            fam_prompts.append(build_incontext_user_prompt(docs, t["task_prompt"]))

        unseen_cc_list.append(compute_copycat_baseline(w["history"], uns_tasks, w))
        fam_cc_list.append(compute_copycat_baseline(w["history"], fam_tasks, w))
        unseen_ceil_list.append(compute_diverse_ceiling(w["history"], uns_tasks, w))
        fam_ceil_list.append(compute_diverse_ceiling(w["history"], fam_tasks, w))

        bundle_worlds.append({
            "world": w,
            "unseen_tasks": uns_tasks,
            "unseen_user_prompts": uns_prompts,
            "familiar_tasks": fam_tasks,
            "familiar_user_prompts": fam_prompts,
        })

    nw = max(1, len(val_worlds))
    return {
        "n_eval_worlds": len(val_worlds),
        "n_unseen_tasks": sum(len(x["unseen_tasks"]) for x in bundle_worlds),
        "n_familiar_tasks": sum(len(x["familiar_tasks"]) for x in bundle_worlds),
        "eval_refs": eval_refs,
        "worlds": bundle_worlds,
        "unseen_copycat_baseline": {
            "same_service_copycat_pct": round(sum(c["same_service_copycat_pct"] for c in unseen_cc_list) / nw, 2),
            "same_layer_copycat_pct": round(sum(c["same_layer_copycat_pct"] for c in unseen_cc_list) / nw, 2),
            "max_copycat_pct": round(sum(c["max_copycat_pct"] for c in unseen_cc_list) / nw, 2),
        },
        "familiar_copycat_baseline": {
            "same_service_copycat_pct": round(sum(c["same_service_copycat_pct"] for c in fam_cc_list) / nw, 2),
            "same_layer_copycat_pct": round(sum(c["same_layer_copycat_pct"] for c in fam_cc_list) / nw, 2),
            "max_copycat_pct": round(sum(c["max_copycat_pct"] for c in fam_cc_list) / nw, 2),
        },
        "unseen_analytical_ceiling": {
            "ceiling_rule_pct": round(sum(c["ceiling_rule_pct"] for c in unseen_ceil_list) / nw, 2),
            "ceiling_all16_pct": round(sum(c["ceiling_all16_pct"] for c in unseen_ceil_list) / nw, 2),
        },
        "familiar_analytical_ceiling": {
            "ceiling_rule_pct": round(sum(c["ceiling_rule_pct"] for c in fam_ceil_list) / nw, 2),
            "ceiling_all16_pct": round(sum(c["ceiling_all16_pct"] for c in fam_ceil_list) / nw, 2),
        },
    }


def evaluate_on_bundle(
    model: Any,
    tok: Any,
    eval_bundle: dict[str, Any],
    device: torch.device,
    eval_batch_size: int = 8,
    max_new_tokens: int = 512,
    max_input_tokens: int = 2048,
    n_sample_codes: int = 8,
) -> dict[str, Any]:
    """Evaluate current model state on the fixed val bundle (both unseen_pair and familiar_pair)."""
    t0 = time.perf_counter()

    def _eval_split(task_key: str, prompt_key: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        all_chat: list[str] = []
        slices: list[tuple[int, int, dict[str, Any], list[dict[str, Any]]]] = []
        for entry in eval_bundle["worlds"]:
            start = len(all_chat)
            prompts = entry[prompt_key]
            all_chat.extend(format_chat_prompt(tok, p) for p in prompts)
            slices.append((start, len(all_chat), entry["world"], entry[task_key]))

        raw_outputs, prompt_tokens = batched_greedy_generate(
            model=model,
            tok=tok,
            chat_prompts=all_chat,
            device=device,
            batch_size=eval_batch_size,
            max_new_tokens=max_new_tokens,
            max_input_tokens=max_input_tokens,
        )

        per_world_scores: list[dict[str, Any]] = []
        samples: list[dict[str, Any]] = []
        for start, end, w, tasks in slices:
            need_samples = len(samples) < n_sample_codes
            sc = score_diverse_tasks(
                test_tasks=tasks,
                raw_outputs=raw_outputs[start:end],
                prompt_tokens=prompt_tokens[start:end],
                world_or_binding=w,
                include_per_task=need_samples,
            )
            per_world_scores.append(sc)
            if need_samples and "per_task" in sc:
                for rec in sc["per_task"]:
                    if len(samples) >= n_sample_codes:
                        break
                    samples.append({
                        "world_id": w["world_id"],
                        "func_name": rec["func_name"],
                        "service": rec["service"],
                        "layer": rec["layer"],
                        "n_passed": rec["n_passed"],
                        "all_passed": rec["all_passed"],
                        "func_passed": rec["func_passed"],
                        "parse_ok": rec["parse_ok"],
                        "generated_code": rec["generated_code"],
                    })

        nw = max(1, len(per_world_scores))
        glob_vals = [float(s["mean_global_rule_pct"]) for s in per_world_scores if s["mean_global_rule_pct"] is not None]
        func_vals = [float(s["mean_func_pct"]) for s in per_world_scores if s["mean_func_pct"] is not None]
        joint_vals = [float(s["mean_joint_pct"]) for s in per_world_scores if s["mean_joint_pct"] is not None]
        agg = {
            "n_tasks": sum(int(s["n_tasks"]) for s in per_world_scores),
            "rule_pct": round(sum(float(s["mean_rule_pct"]) for s in per_world_scores) / nw, 2),
            "service_pct": round(sum(float(s["mean_service_rule_pct"]) for s in per_world_scores) / nw, 2),
            "layer_pct": round(sum(float(s["mean_layer_rule_pct"]) for s in per_world_scores) / nw, 2),
            "global_pct": round(sum(glob_vals) / len(glob_vals), 2) if glob_vals else None,
            "all16_pct": round(sum(float(s["mean_all16_pct"]) for s in per_world_scores) / nw, 2),
            "func_pct": round(sum(func_vals) / len(func_vals), 2) if func_vals else None,
            "parse_pct": round(sum(float(s["mean_parse_pct"]) for s in per_world_scores) / nw, 2),
            "joint_pct": round(sum(joint_vals) / len(joint_vals), 2) if joint_vals else None,
            "mean_prompt_tokens": round(sum(float(s["mean_prompt_tokens"]) for s in per_world_scores) / nw, 1),
        }
        return agg, samples

    unseen_agg, unseen_samples = _eval_split("unseen_tasks", "unseen_user_prompts")
    familiar_agg, familiar_samples = _eval_split("familiar_tasks", "familiar_user_prompts")

    return {
        "unseen_rule_pct": unseen_agg["rule_pct"],
        "unseen_service_pct": unseen_agg["service_pct"],
        "unseen_layer_pct": unseen_agg["layer_pct"],
        "unseen_global_pct": unseen_agg["global_pct"],
        "unseen_all16_pct": unseen_agg["all16_pct"],
        "unseen_func_pct": unseen_agg["func_pct"],
        "unseen_parse_pct": unseen_agg["parse_pct"],
        "unseen_joint_pct": unseen_agg["joint_pct"],
        "unseen_mean_prompt_tokens": unseen_agg["mean_prompt_tokens"],
        "familiar_rule_pct": familiar_agg["rule_pct"],
        "familiar_service_pct": familiar_agg["service_pct"],
        "familiar_layer_pct": familiar_agg["layer_pct"],
        "familiar_global_pct": familiar_agg["global_pct"],
        "familiar_all16_pct": familiar_agg["all16_pct"],
        "familiar_func_pct": familiar_agg["func_pct"],
        "familiar_parse_pct": familiar_agg["parse_pct"],
        "familiar_joint_pct": familiar_agg["joint_pct"],
        "sample_unseen_codes": unseen_samples,
        "sample_familiar_codes": familiar_samples[: max(1, n_sample_codes // 2)],
        "eval_wall_sec": round(time.perf_counter() - t0, 2),
    }


def compute_faz0_gate(runs: dict[str, Any]) -> dict[str, Any]:
    """Compute Opus Faz 0 -> Faz 1 Gate readout (PASS if max(C - A, D - B) >= +10.0 pp)."""
    def _u(k: str) -> float | None:
        if k in runs and "eval" in runs[k]:
            return float(runs[k]["eval"]["unseen_rule_pct"])
        return None

    a, b, c, d = _u("A"), _u("B"), _u("C"), _u("D")
    c_minus_a = round(c - a, 2) if (c is not None and a is not None) else None
    d_minus_b = round(d - b, 2) if (d is not None and b is not None) else None
    d_minus_c = round(d - c, 2) if (d is not None and c is not None) else None
    b_minus_a = round(b - a, 2) if (b is not None and a is not None) else None

    div_gains = [x for x in (c_minus_a, d_minus_b) if x is not None]
    max_div_gain = max(div_gains) if div_gains else None
    if max_div_gain is None:
        verdict = "PENDING"
    elif max_div_gain >= 10.0:
        verdict = "PASS"
    else:
        verdict = "FAIL"

    return {
        "metric": "unseen_rule_pct",
        "threshold_pp": 10.0,
        "C_minus_A_diversity_1000ex_pp": c_minus_a,
        "D_minus_B_diversity_4000ex_pp": d_minus_b,
        "D_minus_C_duration_2000w_pp": d_minus_c,
        "B_minus_A_duration_12w_pp": b_minus_a,
        "max_diversity_gain_pp": max_div_gain,
        "verdict": verdict,
    }


def print_2x2_table(results: dict[str, Any]) -> None:
    ref = results.get("eval_reference", {})
    runs = results.get("runs", {})
    gate = results.get("faz0_to_faz1_gate", {})

    print("\n" + "=" * 124)
    print("FAZ 0 STEP 3 — 2x2 DIVERSITY x DURATION EXPERIMENT (val_100 unseen_pair & familiar_pair)")
    print("=" * 124)
    if ref:
        ucc = ref["unseen_copycat_baseline"]
        ucl = ref["unseen_analytical_ceiling"]
        print(
            f"Eval Reference ({ref['n_eval_worlds']} val worlds | {ref['n_unseen_tasks']} unseen + {ref['n_familiar_tasks']} familiar tasks): "
            f"Copycat(svc={ucc['same_service_copycat_pct']:.2f}%, lay={ucc['same_layer_copycat_pct']:.2f}%, max={ucc['max_copycat_pct']:.2f}%) | "
            f"Ceiling={ucl['ceiling_rule_pct']:.2f}% (ALL16={ucl['ceiling_all16_pct']:.2f}%)"
        )
    hdr = (
        f"{'Run':<6} | {'Config':<21} | {'UnsRule':>7} | {'Svc%':>6} | {'Lay%':>6} | {'Glb%':>6} | "
        f"{'Uns16%':>6} | {'Func%':>6} | {'FamRule':>7} | {'Fam16%':>6} | {'LossEnd':>7}"
    )
    print("-" * len(hdr))
    print(hdr)
    print("-" * len(hdr))

    for rk in ("Base", "A", "B", "C", "D"):
        if rk not in runs or "eval" not in runs[rk]:
            continue
        ev = runs[rk]["eval"]
        tr = runs[rk].get("train", {})
        glb = f"{ev['unseen_global_pct']:6.2f}" if ev.get("unseen_global_pct") is not None else "   -- "
        fn = f"{ev['unseen_func_pct']:6.2f}" if ev.get("unseen_func_pct") is not None else "   -- "
        l_end = f"{tr['last_20_loss']:7.4f}" if "last_20_loss" in tr else "    -- "
        print(
            f"{rk:<6} | {RUN_SPECS[rk]['label']:<21} | {ev['unseen_rule_pct']:7.2f} | "
            f"{ev['unseen_service_pct']:6.2f} | {ev['unseen_layer_pct']:6.2f} | {glb} | "
            f"{ev['unseen_all16_pct']:6.2f} | {fn} | {ev['familiar_rule_pct']:7.2f} | "
            f"{ev['familiar_all16_pct']:6.2f} | {l_end}"
        )

    print("=" * 124)
    print(
        f"OPUS FAZ 0 -> FAZ 1 GATE: {gate.get('verdict', 'PENDING')} (require max(C-A, D-B) >= +10.0 pp)\n"
        f"  C - A (Diversity @ 1,000 ex): {gate.get('C_minus_A_diversity_1000ex_pp')} pp\n"
        f"  D - B (Diversity @ 4,000 ex): {gate.get('D_minus_B_diversity_4000ex_pp')} pp\n"
        f"  D - C (Duration  @ 2,000 w):  {gate.get('D_minus_C_duration_2000w_pp')} pp\n"
        f"  B - A (Duration  @ 12 w):     {gate.get('B_minus_A_duration_12w_pp')} pp"
    )
    print("=" * 124 + "\n", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Faz 0 Step 3: 2x2 Diversity x Duration Scientific Test (A/B/C/D + Base)."
    )
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--train-path", type=Path, default=ROOT / "data/dcm_v2_diverse/train_2000.jsonl.gz")
    ap.add_argument("--val-path", type=Path, default=ROOT / "data/dcm_v2_diverse/val_100.jsonl.gz")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/faz0_2x2_diversity")
    ap.add_argument("--runs", type=str, nargs="+", default=["Base", "A", "B", "C", "D"], choices=["Base", "A", "B", "C", "D"])
    ap.add_argument("--seed", type=int, default=42)

    # LoRA architecture
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--last-n-layers", type=int, default=16)
    ap.add_argument("--target-names", type=str, nargs="+", default=["v_proj", "up_proj"])
    ap.add_argument("--dropout", type=float, default=0.0)

    # Training
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--min-refs", type=int, default=2)
    ap.add_argument("--max-refs", type=int, default=4)

    # Evaluation
    ap.add_argument("--eval-worlds", type=int, default=25, help="Val worlds to evaluate (default 25; up to 100).")
    ap.add_argument("--eval-unseen-per-world", type=int, default=8)
    ap.add_argument("--eval-familiar-per-world", type=int, default=4)
    ap.add_argument("--eval-refs", type=int, default=2)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-input-tokens", type=int, default=2048)
    ap.add_argument("--n-sample-codes", type=int, default=8)

    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "results_faz0_2x2_diversity.json"

    print(f"[faz0-2x2] Loading diverse train/val datasets...", flush=True)
    train_worlds = load_jsonl_gz(args.train_path)
    val_worlds = load_jsonl_gz(args.val_path)[: args.eval_worlds]
    print(
        f"[faz0-2x2] Loaded {len(train_worlds)} train worlds, using {len(val_worlds)} val worlds for eval.",
        flush=True,
    )

    eval_bundle = build_fixed_eval_bundle(
        val_worlds=val_worlds,
        unseen_per_world=args.eval_unseen_per_world,
        familiar_per_world=args.eval_familiar_per_world,
        eval_refs=args.eval_refs,
        seed=args.seed,
    )

    results: dict[str, Any] = {}
    if args.resume and results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf-8"))
        print(f"[faz0-2x2] Resumed existing checkpoint from {results_path}", flush=True)

    results["config"] = {
        "model": args.model,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_path": str(args.train_path),
        "val_path": str(args.val_path),
        "runs_requested": list(args.runs),
        "seed": args.seed,
        "r": args.r,
        "alpha": args.alpha,
        "last_n_layers": args.last_n_layers,
        "target_names": list(args.target_names),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_seq_len": args.max_seq_len,
        "min_refs": args.min_refs,
        "max_refs": args.max_refs,
        "eval_worlds": len(val_worlds),
        "eval_unseen_per_world": args.eval_unseen_per_world,
        "eval_familiar_per_world": args.eval_familiar_per_world,
        "eval_refs": args.eval_refs,
    }
    results["eval_reference"] = {
        "n_eval_worlds": eval_bundle["n_eval_worlds"],
        "n_unseen_tasks": eval_bundle["n_unseen_tasks"],
        "n_familiar_tasks": eval_bundle["n_familiar_tasks"],
        "eval_refs": eval_bundle["eval_refs"],
        "unseen_copycat_baseline": eval_bundle["unseen_copycat_baseline"],
        "familiar_copycat_baseline": eval_bundle["familiar_copycat_baseline"],
        "unseen_analytical_ceiling": eval_bundle["unseen_analytical_ceiling"],
        "familiar_analytical_ceiling": eval_bundle["familiar_analytical_ceiling"],
    }
    results.setdefault("runs", {})

    print(f"[faz0-2x2] Loading {args.model} on {device}...", flush=True)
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
    print(f"[faz0-2x2] Model dtype={dtype} (native_bf16={has_native_bf16})", flush=True)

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

    wrapped = inject_single_lora_last_n(
        model,
        r=args.r,
        alpha=args.alpha,
        last_n_layers=args.last_n_layers,
        target_names=args.target_names,
        dropout=args.dropout,
    )
    n_lora_params = sum(m.lora_A.numel() + m.lora_B.numel() for _, m in wrapped)
    print(f"[faz0-2x2] Injected {len(wrapped)} SingleLoRALinear layers ({n_lora_params:,} trainable params).", flush=True)

    for r_idx, rk in enumerate(args.runs):
        if rk in results["runs"]:
            print(f"[faz0-2x2] Skipping Run {rk} ({RUN_SPECS[rk]['label']}) — already in checkpoint.", flush=True)
            continue

        spec = RUN_SPECS[rk]
        print(f"\n[faz0-2x2] === Running {rk}: {spec['label']} ===", flush=True)
        run_rec: dict[str, Any] = {"spec": dict(spec)}

        if rk == "Base":
            set_single_lora_enabled(wrapped, False)
            run_rec["train"] = {"n_train_worlds": 0, "n_examples": 0, "steps": 0}
        else:
            pool = train_worlds[: min(spec["n_worlds"], len(train_worlds))]
            tr_stats = train_single_run(
                model=model,
                tok=tok,
                wrapped=wrapped,
                world_pool=pool,
                n_examples=spec["n_examples"],
                batch_size=args.batch_size,
                lr=args.lr,
                max_seq_len=args.max_seq_len,
                min_refs=args.min_refs,
                max_refs=args.max_refs,
                device=device,
                seed=args.seed + r_idx * 101,
                run_name=rk,
            )
            run_rec["train"] = tr_stats
            set_single_lora_enabled(wrapped, True)

        ev = evaluate_on_bundle(
            model=model,
            tok=tok,
            eval_bundle=eval_bundle,
            device=device,
            eval_batch_size=args.eval_batch_size,
            max_new_tokens=args.max_new_tokens,
            max_input_tokens=args.max_input_tokens,
            n_sample_codes=args.n_sample_codes,
        )
        run_rec["eval"] = ev
        results["runs"][rk] = run_rec
        results["faz0_to_faz1_gate"] = compute_faz0_gate(results["runs"])
        save_json_atomic(results_path, results)

        print(
            f"  [Run {rk} EVAL] unseen_rule={ev['unseen_rule_pct']:5.2f}% "
            f"(svc={ev['unseen_service_pct']:5.2f}%, lay={ev['unseen_layer_pct']:5.2f}%, glb={ev['unseen_global_pct']}) | "
            f"ALL16={ev['unseen_all16_pct']:5.2f}% | func={ev['unseen_func_pct']}% | "
            f"familiar_rule={ev['familiar_rule_pct']:5.2f}% (ALL16={ev['familiar_all16_pct']:5.2f}%) | "
            f"eval={ev['eval_wall_sec']}s",
            flush=True,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    results["faz0_to_faz1_gate"] = compute_faz0_gate(results["runs"])
    save_json_atomic(results_path, results)
    print_2x2_table(results)
    print(f"[faz0-2x2 DONE] Saved full results -> {results_path}", flush=True)


if __name__ == "__main__":
    main()
