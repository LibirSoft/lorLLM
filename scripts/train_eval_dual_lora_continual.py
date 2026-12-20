#!/usr/bin/env python3
"""Train and fairly evaluate Dual-LoRA (Slow + Fast + KL Sleep) vs rank-matched controls.

Implements the A -> B -> A continual learning protocol (Narel <-> Veyra):
  Arms:
    1. base                : untrained base model (zero-leakage sanity check)
    2. single_lora_seq     : rank-24 Single-LoRA, T1 (A) -> T3 (B), no replay
    3. single_lora_replay  : rank-24 Single-LoRA, T1+T2 (A) -> T3 (B) -> T5 (75% B + 25% A replay)
    4. dual_lora           : Slow(r=16) + Fast(r=8) = rank-24
                             T1: Fast on A (Slow frozen)
                             T2: Sleep KL (Base+Slow_0+Fast_A -> Slow) + rollback gate + Safe Fast reset
                             T3: Fast on B (Slow frozen; zero A_val usage!)
                             T4: Direct return to A (NO retraining, NO topic label/switch!)
                                 - Primary: Base + Slow + Fast
                                 - Diagnostic: Base + Slow only + ||DeltaW_fast||
                             T5: 2nd Sleep KL with SEPARATED FROZEN TEACHERS:
                                 - 75% B examples: frozen teacher = Base + Slow_A + Fast_B
                                 - 25% A replay : frozen teacher = Base + Slow_A (Fast_B OFF!)
                                 - Rollback gate + Safe Fast reset -> Eval A, B, Mixed(A+B)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dcm.continual_libs import (
    execute_solution_tests,
    extract_python_code,
    instantiate_runtime_module,
)
from src.dcm.dual_lora import (
    TARGET_PROJECTIONS,
    DualLoRALinear,
    FastPromptGate,
    SingleLoRALinear,
    compute_masked_ce_kl_loss,
    compute_slow_orthogonal_bases,
    count_trainable_params,
    dual_weight_norms,
    export_dual_state,
    extract_base_prompt_embeddings,
    import_dual_state,
    inject_dual_lora,
    inject_single_lora,
    merge_dual_fast_into_slow_svd,
    project_fast_orthogonal_and_clamp,
    reset_dual_fast,
    set_dual_fast_gate,
    set_dual_mode,
    set_single_mode,
    single_weight_norm,
    unwrap_lora,
)

SYSTEM_PROMPT = (
    "You are an expert Python engineer. Output only valid, executable Python code "
    "implementing the requested `solve(...)` function, with no extra commentary."
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def format_prompt_str(tok: Any, prompt: str) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def tokenize_sft_example(tok: Any, ex: dict[str, Any], max_len: int) -> dict[str, Any]:
    prefix_str = format_prompt_str(tok, ex["prompt"])
    msgs_full = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ex["prompt"]},
        {"role": "assistant", "content": ex["reference_code"]},
    ]
    try:
        full_str = tok.apply_chat_template(
            msgs_full, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
    except TypeError:
        full_str = tok.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)

    prefix_ids = tok(prefix_str, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_str, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]
    mask_len = min(len(prefix_ids), len(full_ids))
    labels = [-100] * mask_len + full_ids[mask_len:]
    if all(v == -100 for v in labels):
        raise ValueError(f"Example {ex.get('id')} has zero unmasked assistant tokens at max_len={max_len}")
    return {
        "input_ids": full_ids,
        "labels": labels,
        "id": ex.get("id", ""),
        "topic": ex.get("topic", ""),
    }


def collate_sft_batch(
    batch: list[dict[str, Any]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    max_t = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_t), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_t), dtype=torch.long)
    labels = torch.full((bsz, max_t), -100, dtype=torch.long)
    non_pad = 0
    for i, item in enumerate(batch):
        ids = item["input_ids"]
        lbl = item["labels"]
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lbl, dtype=torch.long)
        non_pad += n
    return (
        input_ids.to(device, non_blocking=True),
        attention_mask.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
        non_pad,
    )


def cosine_lr_multiplier(step: int, total_steps: int, warmup_frac: float = 0.08, min_frac: float = 0.1) -> float:
    if total_steps <= 1:
        return 1.0
    warmup_steps = max(1, int(total_steps * warmup_frac))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_frac + 0.5 * (1.0 - min_frac) * (1.0 + math.cos(math.pi * progress))


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_vram_gb() -> float:
    if torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3), 3)
    return 0.0


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney U AUROC (0.0..1.0) with tie handling, zero external deps."""
    if not pos_scores or not neg_scores:
        return 0.0
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / float(len(pos_scores) * len(neg_scores)), 6)


@torch.no_grad()
def fit_fast_prompt_gate(
    model: Any,
    tok: Any,
    wrapped_dual: list[tuple[str, DualLoRALinear]],
    examples: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 16,
    k_std: float = 2.5,
    max_samples: int = 256,
) -> tuple[FastPromptGate, dict[str, float]]:
    """Fit FastPromptGate strictly on active Fast training prompts (ZERO other-topic data)."""
    items = examples[:max_samples] if max_samples > 0 else examples
    prev_padding_side = tok.padding_side
    tok.padding_side = "left"
    embs_list: list[torch.Tensor] = []
    try:
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            prompts = [format_prompt_str(tok, ex["prompt"]) for ex in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            embs = extract_base_prompt_embeddings(model, wrapped_dual, input_ids, attention_mask)
            embs_list.append(embs.cpu())
    finally:
        tok.padding_side = prev_padding_side

    all_embs = torch.cat(embs_list, dim=0)
    gate = FastPromptGate(k_std=k_std, n_components=16, layer_idx=0)
    stats = gate.fit(all_embs)
    return gate, stats


@torch.no_grad()
def evaluate_split(
    model: Any,
    tok: Any,
    examples: list[dict[str, Any]],
    narel_mod: Any,
    veyra_mod: Any,
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 320,
    eval_limit: int = 0,
    wrapped_dual: list[tuple[str, DualLoRALinear]] | None = None,
    fast_gate: FastPromptGate | None = None,
) -> dict[str, Any]:
    """Deterministic greedy pass@1 evaluation against real runtime libraries."""
    items = examples[:eval_limit] if eval_limit > 0 else examples
    model.eval()
    prev_padding_side = tok.padding_side
    tok.padding_side = "left"

    t0 = time.perf_counter()
    passed = 0
    by_type: dict[str, dict[str, int]] = {}
    samples: list[dict[str, Any]] = []
    all_gates: list[float] = []
    all_sims: list[float] = []

    try:
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            prompts = [format_prompt_str(tok, ex["prompt"]) for ex in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            in_len = input_ids.shape[1]

            if fast_gate is not None and wrapped_dual is not None:
                embs = extract_base_prompt_embeddings(
                    model, wrapped_dual, input_ids, attention_mask, layer_idx=fast_gate.layer_idx
                )
                gates, sims = fast_gate.score(embs)
                all_gates.extend(float(v) for v in gates.detach().cpu().tolist())
                all_sims.extend(float(v) for v in sims.detach().cpu().tolist())
                set_dual_fast_gate(wrapped_dual, gates)

            try:
                gen = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                    use_cache=True,
                )
            finally:
                if fast_gate is not None and wrapped_dual is not None:
                    set_dual_fast_gate(wrapped_dual, 1.0)

            gen_only = gen[:, in_len:]
            decoded = tok.batch_decode(gen_only, skip_special_tokens=True)

            for ex, raw_text in zip(chunk, decoded):
                code = extract_python_code(raw_text)
                res = execute_solution_tests(code, narel_mod, veyra_mod, ex["test_cases"])
                ok = bool(res["passed"])
                err_msg = str(res.get("error") or "")
                tt = ex.get("task_type", "unknown")
                by_type.setdefault(tt, {"passed": 0, "total": 0})
                by_type[tt]["total"] += 1
                if ok:
                    passed += 1
                    by_type[tt]["passed"] += 1
                if len(samples) < 5:
                    samples.append({
                        "id": ex.get("id", ""),
                        "task_type": tt,
                        "passed": ok,
                        "error": err_msg[:200],
                        "code_preview": code[:240],
                    })
    finally:
        tok.padding_side = prev_padding_side

    elapsed = time.perf_counter() - t0
    total = len(items)
    by_type_pct = {
        k: {
            "passed": v["passed"],
            "total": v["total"],
            "pass_at_1": round(100.0 * v["passed"] / max(1, v["total"]), 2),
        }
        for k, v in sorted(by_type.items())
    }
    out: dict[str, Any] = {
        "pass_at_1": round(100.0 * passed / max(1, total), 2),
        "passed": passed,
        "total": total,
        "by_task_type": by_type_pct,
        "eval_seconds": round(elapsed, 2),
        "samples": samples,
    }
    if all_gates:
        out["gate_stats"] = {
            "mean_gate": round(sum(all_gates) / len(all_gates), 5),
            "min_gate": round(min(all_gates), 5),
            "max_gate": round(max(all_gates), 5),
            "mean_sim": round(sum(all_sims) / len(all_sims), 5),
        }
        out["_raw_sims"] = all_sims
    return out


def make_batch_sampler(
    dataset: list[dict[str, Any]],
    rng: random.Random,
) -> Any:
    idx_pool: list[int] = []

    def next_n(n: int) -> list[dict[str, Any]]:
        nonlocal idx_pool
        out: list[dict[str, Any]] = []
        while len(out) < n:
            if not idx_pool:
                idx_pool = list(range(len(dataset)))
                rng.shuffle(idx_pool)
            take = min(n - len(out), len(idx_pool))
            for _ in range(take):
                out.append(dataset[idx_pool.pop()])
        return out

    return next_n


def train_ce_phase(
    model: Any,
    params: list[torch.nn.Parameter],
    primary_data: list[dict[str, Any]],
    replay_data: list[dict[str, Any]] | None,
    replay_ratio: float,
    steps: int,
    lr: float,
    eff_batch: int,
    micro_batch: int,
    pad_token_id: int,
    device: torch.device,
    seed: int,
    phase_name: str,
    grad_clip: float = 1.0,
    post_step_fn: Any = None,
) -> dict[str, Any]:
    """Standard CE training phase (used for Single-LoRA controls and Dual-LoRA Fast phases)."""
    assert eff_batch % micro_batch == 0, f"eff_batch ({eff_batch}) must be divisible by micro_batch ({micro_batch})"
    grad_accum = eff_batch // micro_batch
    rng = random.Random(seed)
    sample_primary = make_batch_sampler(primary_data, rng)
    sample_replay = make_batch_sampler(replay_data, rng) if replay_data else None

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model.train()
    reset_peak_vram()
    t0 = time.perf_counter()

    total_tokens = 0
    first20_tokens = 0
    first20_time: float | None = None
    first20_vram: float | None = None
    step_losses: list[float] = []

    for step in range(steps):
        mult = cosine_lr_multiplier(step, steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr * mult

        optimizer.zero_grad(set_to_none=True)
        step_loss_acc = 0.0

        # Determine exact micro-batch allocation for replay (e.g. 25% replay)
        n_replay_mb = 0
        if sample_replay is not None and replay_ratio > 0.0:
            n_replay_mb = max(1, int(round(grad_accum * replay_ratio))) if grad_accum >= 2 else 0

        for mb in range(grad_accum):
            if sample_replay is not None and replay_ratio > 0.0:
                if grad_accum >= 2:
                    use_replay = mb >= (grad_accum - n_replay_mb)
                    batch = sample_replay(micro_batch) if use_replay else sample_primary(micro_batch)
                else:
                    n_r = max(1, int(round(micro_batch * replay_ratio)))
                    batch = sample_primary(micro_batch - n_r) + sample_replay(n_r)
            else:
                batch = sample_primary(micro_batch)

            input_ids, attention_mask, labels, non_pad = collate_sft_batch(batch, pad_token_id, device)
            total_tokens += non_pad
            if step < 20:
                first20_tokens += non_pad

            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            loss, ce_val, _ = compute_masked_ce_kl_loss(out.logits, None, labels, kl_weight=0.0)
            (loss / float(grad_accum)).backward()
            step_loss_acc += ce_val / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer.step()
        if post_step_fn is not None:
            post_step_fn()
        step_losses.append(step_loss_acc)

        if step == min(19, steps - 1) and first20_time is None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            first20_time = max(1e-6, time.perf_counter() - t0)
            first20_vram = peak_vram_gb()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall = max(1e-6, time.perf_counter() - t0)
    del optimizer
    return {
        "phase": phase_name,
        "steps": steps,
        "lr": lr,
        "wall_seconds": round(wall, 2),
        "total_tokens": total_tokens,
        "tokens_per_sec": round(total_tokens / wall, 1),
        "peak_vram_gb": peak_vram_gb(),
        "first_20_steps_tok_per_sec": round(first20_tokens / (first20_time or wall), 1),
        "first_20_steps_peak_vram_gb": first20_vram if first20_vram is not None else peak_vram_gb(),
        "loss_start": round(step_losses[0], 4) if step_losses else 0.0,
        "loss_end": round(step_losses[-1], 4) if step_losses else 0.0,
    }


def train_sleep_kl_phase(
    model: Any,
    wrapped: list[tuple[str, DualLoRALinear]],
    primary_data: list[dict[str, Any]],
    replay_data: list[dict[str, Any]] | None,
    replay_ratio: float,
    teacher_slow_cpu: dict[str, dict[str, torch.Tensor]],
    teacher_fast_cpu: dict[str, dict[str, torch.Tensor]],
    steps: int,
    lr: float,
    kl_weight: float,
    temperature: float,
    eff_batch: int,
    micro_batch: int,
    pad_token_id: int,
    device: torch.device,
    seed: int,
    phase_name: str,
    grad_clip: float = 1.0,
    kl_weight_replay: float | None = None,
) -> dict[str, Any]:
    """KL Sleep Consolidation into Slow with separated frozen teachers & zero extra base-model VRAM.

    For primary examples (A in T2, B in T5):
        Frozen teacher = Base + teacher_slow + teacher_fast
    For replay examples (A replay in T5):
        Frozen teacher = Base + teacher_slow (Fast OFF! Prevents Fast_B contamination of A!)
    Student in ALL examples:
        Base + Slow_current (Fast OFF!)
    """
    assert eff_batch % micro_batch == 0
    grad_accum = eff_batch // micro_batch
    rng = random.Random(seed)
    sample_primary = make_batch_sampler(primary_data, rng)
    sample_replay = make_batch_sampler(replay_data, rng) if replay_data else None

    # Load frozen teacher fast weights once (Fast is never updated during sleep!)
    import_dual_state(wrapped, teacher_fast_cpu, which="fast")
    slow_params = set_dual_mode(wrapped, train_slow=True, train_fast=False, slow_enabled=True, fast_enabled=False)

    optimizer = torch.optim.AdamW(slow_params, lr=lr, weight_decay=0.01)
    reset_peak_vram()
    t0 = time.perf_counter()

    total_tokens = 0
    first20_tokens = 0
    first20_time: float | None = None
    first20_vram: float | None = None

    ce_hist: list[float] = []
    kl_primary_hist: list[float] = []
    kl_replay_hist: list[float] = []

    for step in range(steps):
        mult = cosine_lr_multiplier(step, steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr * mult

        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_kl_p: list[float] = []
        step_kl_r: list[float] = []

        # Allocate exact micro-batch teacher types (pure primary vs pure replay whenever grad_accum >= 2)
        if sample_replay is not None and replay_ratio > 0.0:
            if grad_accum >= 2:
                n_replay_mb = max(1, int(round(grad_accum * replay_ratio)))
                mb_is_replay = [mb >= (grad_accum - n_replay_mb) for mb in range(grad_accum)]
            else:
                # Single micro-batch fallback: alternate probabilistically with exact cycle
                mb_is_replay = [(step % max(2, int(round(1.0 / replay_ratio)))) == (max(2, int(round(1.0 / replay_ratio))) - 1)]
        else:
            mb_is_replay = [False] * grad_accum

        for is_replay in mb_is_replay:
            batch = sample_replay(micro_batch) if (is_replay and sample_replay is not None) else sample_primary(micro_batch)
            input_ids, attention_mask, labels, non_pad = collate_sft_batch(batch, pad_token_id, device)
            total_tokens += non_pad
            if step < 20:
                first20_tokens += non_pad

            # 1) Frozen Teacher forward pass (in-place tiny Slow swap, zero extra base VRAM!)
            student_slow_tmp = export_dual_state(wrapped, which="slow")
            import_dual_state(wrapped, teacher_slow_cpu, which="slow")
            # Primary uses Base + Slow_frozen + Fast_frozen; Replay uses Base + Slow_frozen ONLY!
            teacher_fast_on = not is_replay
            for _, m in wrapped:
                m.slow_enabled = True
                m.fast_enabled = teacher_fast_on
            model.eval()
            with torch.no_grad():
                teacher_logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).logits.detach()

            # 2) Restore Student Slow weights & run Student forward pass (Fast OFF!)
            import_dual_state(wrapped, student_slow_tmp, which="slow")
            for _, m in wrapped:
                m.slow_enabled = True
                m.fast_enabled = False
            model.train()

            student_logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits

            effective_kl_w = (
                float(kl_weight_replay)
                if (is_replay and kl_weight_replay is not None)
                else float(kl_weight)
            )
            loss, ce_val, kl_val = compute_masked_ce_kl_loss(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                labels=labels,
                kl_weight=effective_kl_w,
                temperature=temperature,
            )
            del teacher_logits, student_logits
            (loss / float(grad_accum)).backward()

            step_ce += ce_val / float(grad_accum)
            if is_replay:
                step_kl_r.append(kl_val)
            else:
                step_kl_p.append(kl_val)

        torch.nn.utils.clip_grad_norm_(slow_params, grad_clip)
        optimizer.step()

        ce_hist.append(step_ce)
        if step_kl_p:
            kl_primary_hist.append(sum(step_kl_p) / len(step_kl_p))
        if step_kl_r:
            kl_replay_hist.append(sum(step_kl_r) / len(step_kl_r))

        if step == min(19, steps - 1) and first20_time is None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            first20_time = max(1e-6, time.perf_counter() - t0)
            first20_vram = peak_vram_gb()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall = max(1e-6, time.perf_counter() - t0)
    del optimizer
    return {
        "phase": phase_name,
        "steps": steps,
        "lr": lr,
        "kl_weight": kl_weight,
        "kl_weight_replay": kl_weight_replay if kl_weight_replay is not None else kl_weight,
        "temperature": temperature,
        "wall_seconds": round(wall, 2),
        "total_tokens": total_tokens,
        "tokens_per_sec": round(total_tokens / wall, 1),
        "peak_vram_gb": peak_vram_gb(),
        "first_20_steps_tok_per_sec": round(first20_tokens / (first20_time or wall), 1),
        "first_20_steps_peak_vram_gb": first20_vram if first20_vram is not None else peak_vram_gb(),
        "ce_start": round(ce_hist[0], 4) if ce_hist else 0.0,
        "ce_end": round(ce_hist[-1], 4) if ce_hist else 0.0,
        "kl_primary_start": round(kl_primary_hist[0], 4) if kl_primary_hist else 0.0,
        "kl_primary_end": round(kl_primary_hist[-1], 4) if kl_primary_hist else 0.0,
        "kl_replay_start": round(kl_replay_hist[0], 4) if kl_replay_hist else None,
        "kl_replay_end": round(kl_replay_hist[-1], 4) if kl_replay_hist else None,
    }


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & fairly evaluate Dual-LoRA continual learning.")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--order", type=str, choices=["AB", "BA"], default="AB")
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["base", "single_lora_seq", "single_lora_replay", "dual_lora"],
        choices=["base", "single_lora_seq", "single_lora_replay", "dual_lora"],
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--t1-steps", type=int, default=100)
    ap.add_argument("--t2-steps", type=int, default=50)
    ap.add_argument("--t3-steps", type=int, default=100)
    ap.add_argument("--t5-steps", type=int, default=50)
    ap.add_argument("--eff-batch", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--eval-max-new-tokens", type=int, default=320)
    ap.add_argument("--eval-limit", type=int, default=0, help="0 = full split; >0 for fast smoke-tests")
    ap.add_argument("--r-slow", type=int, default=16)
    ap.add_argument("--alpha-slow", type=float, default=32.0)
    ap.add_argument("--r-fast", type=int, default=8)
    ap.add_argument("--alpha-fast", type=float, default=16.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr-fast", type=float, default=2e-4)
    ap.add_argument("--lr-slow", type=float, default=5e-5)
    ap.add_argument("--kl-weight", type=float, default=0.5)
    ap.add_argument("--kl-weight-replay", type=float, default=None, help="Optional stronger KL anchor on replay batches in 2nd Sleep (defaults to --kl-weight)")
    ap.add_argument("--kl-temp", type=float, default=1.0)
    ap.add_argument("--replay-ratio", type=float, default=0.25)
    ap.add_argument("--rollback-tol-a", type=float, default=30.0)
    ap.add_argument("--t2-svd-gamma", type=float, default=1.0, help="Exact SVD warm-transfer weight at 1st Sleep (1.0 = lossless Fast_A -> Slow)")
    ap.add_argument("--t5-svd-gamma", type=float, default=0.5, help="Warm SVD merge weight for Fast_B into Slow at 2nd Sleep (0.0 disables)")
    ap.add_argument("--orth-fast-b", action=argparse.BooleanOptionalAction, default=True, help="Enforce double-orthogonality (fast _|_ slow) during T3")
    ap.add_argument("--max-fast-to-slow-ratio", type=float, default=0.85, help="Per-layer ||DeltaW_fast|| <= ratio * ||DeltaW_slow|| cap in T3 (0 disables)")
    ap.add_argument("--fast-gate-k-std", type=float, default=4.0, help="One-class subspace FastPromptGate threshold = mean_res + k_std * std_res (<=0 disables)")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--save-adapters", action="store_true")
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "results.json"

    # Load blueprints and instantiate real runtime Python libraries
    blueprints = json.loads((args.data_dir / "blueprints.json").read_text(encoding="utf-8"))
    narel_mod = instantiate_runtime_module(blueprints["narel"])
    veyra_mod = instantiate_runtime_module(blueprints["veyra"])

    topic_a_name, topic_b_name = ("narel", "veyra") if args.order == "AB" else ("veyra", "narel")
    raw_a_train = load_jsonl(args.data_dir / f"{topic_a_name}_train.jsonl")
    raw_a_val = load_jsonl(args.data_dir / f"{topic_a_name}_val.jsonl")
    raw_a_test = load_jsonl(args.data_dir / f"{topic_a_name}_test.jsonl")
    raw_b_train = load_jsonl(args.data_dir / f"{topic_b_name}_train.jsonl")
    raw_b_val = load_jsonl(args.data_dir / f"{topic_b_name}_val.jsonl")
    raw_b_test = load_jsonl(args.data_dir / f"{topic_b_name}_test.jsonl")
    raw_mixed_test = load_jsonl(args.data_dir / "mixed_test.jsonl")

    print(f"[INFO] Loading tokenizer & model: {args.model} (device={device}, order={args.order}: {topic_a_name}->{topic_b_name})")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    common_kwargs: dict[str, Any] = {
        "local_files_only": args.local_files_only,
        "attn_implementation": "sdpa",
    }
    model = None
    for extra in (
        {"dtype": dtype, "use_kernels": False},
        {"dtype": dtype},
        {"torch_dtype": dtype},
    ):
        try:
            model = AutoModelForCausalLM.from_pretrained(args.model, **common_kwargs, **extra)
            break
        except TypeError:
            continue
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(args.model, **common_kwargs)
    model.to(device=device, dtype=dtype)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    print("[INFO] Tokenizing SFT train datasets (assistant-only label masking)...")
    tok_a_train = [tokenize_sft_example(tok, ex, args.max_len) for ex in raw_a_train]
    tok_b_train = [tokenize_sft_example(tok, ex, args.max_len) for ex in raw_b_train]

    single_rank = args.r_slow + args.r_fast
    single_alpha = args.alpha_slow + args.alpha_fast

    report: dict[str, Any] = {
        "config": {
            "model": args.model,
            "data_dir": str(args.data_dir),
            "order": args.order,
            "topic_a": topic_a_name,
            "topic_b": topic_b_name,
            "seed": args.seed,
            "arms": args.arms,
            "steps": {"t1": args.t1_steps, "t2": args.t2_steps, "t3": args.t3_steps, "t5": args.t5_steps},
            "eff_batch": args.eff_batch,
            "micro_batch": args.micro_batch,
            "max_len": args.max_len,
            "eval_limit": args.eval_limit,
            "dual_lora": {
                "r_slow": args.r_slow,
                "alpha_slow": args.alpha_slow,
                "r_fast": args.r_fast,
                "alpha_fast": args.alpha_fast,
                "total_rank": single_rank,
                "lr_slow": args.lr_slow,
                "lr_fast": args.lr_fast,
                "kl_weight": args.kl_weight,
                "kl_weight_replay": args.kl_weight_replay if args.kl_weight_replay is not None else args.kl_weight,
                "kl_temp": args.kl_temp,
                "replay_ratio": args.replay_ratio,
                "t2_svd_gamma": args.t2_svd_gamma,
                "t5_svd_gamma": args.t5_svd_gamma,
                "orth_fast_b": args.orth_fast_b,
                "max_fast_to_slow_ratio": args.max_fast_to_slow_ratio,
                "fast_gate_k_std": args.fast_gate_k_std,
            },
            "single_lora": {"r": single_rank, "alpha": single_alpha},
            "target_projections": list(TARGET_PROJECTIONS),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "arms": {},
        "summary": {},
    }
    save_json(report_path, report)

    def run_eval(
        split_data: list[dict[str, Any]],
        wrapped_dual: list[tuple[str, DualLoRALinear]] | None = None,
        fast_gate: FastPromptGate | None = None,
    ) -> dict[str, Any]:
        return evaluate_split(
            model=model,
            tok=tok,
            examples=split_data,
            narel_mod=narel_mod,
            veyra_mod=veyra_mod,
            device=device,
            batch_size=args.eval_batch_size,
            max_new_tokens=args.eval_max_new_tokens,
            eval_limit=args.eval_limit,
            wrapped_dual=wrapped_dual,
            fast_gate=fast_gate,
        )

    # =========================================================================
    # ARM 1: BASE (Untrained Baseline — Zero-Leakage Verification)
    # =========================================================================
    if "base" in args.arms:
        print("\n=== ARM 1/4: base (T0 untrained baseline) ===")
        unwrap_lora(model)
        t0_a = run_eval(raw_a_test)
        t0_b = run_eval(raw_b_test)
        t0_m = run_eval(raw_mixed_test)
        report["arms"]["base"] = {
            "T0": {"A_test": t0_a, "B_test": t0_b, "mixed_test": t0_m},
            "total_train_wall_seconds": 0.0,
        }
        print(f"  [base T0] A={t0_a['pass_at_1']}%  B={t0_b['pass_at_1']}%  Mixed={t0_m['pass_at_1']}%")
        save_json(report_path, report)

    # =========================================================================
    # ARM 2: SINGLE-LORA SEQUENTIAL (Rank-24, T1 A -> T3 B, No Replay)
    # =========================================================================
    if "single_lora_seq" in args.arms:
        print("\n=== ARM 2/4: single_lora_seq (r=24 sequential, no replay) ===")
        set_all_seeds(args.seed + 100)
        unwrap_lora(model)
        wrapped_s = inject_single_lora(model, r=single_rank, alpha=single_alpha, dropout=args.dropout)
        params_s = set_single_mode(wrapped_s, train=True, enabled=True)
        param_counts = count_trainable_params(model)

        # T1: Train on A
        t1_log = train_ce_phase(
            model, params_s, tok_a_train, None, 0.0,
            steps=args.t1_steps, lr=args.lr_fast, eff_batch=args.eff_batch,
            micro_batch=args.micro_batch, pad_token_id=tok.pad_token_id,
            device=device, seed=args.seed + 101, phase_name="single_seq_T1_A",
        )
        t1_a = run_eval(raw_a_test)
        print(f"  [single_seq T1] A_test={t1_a['pass_at_1']}% (loss {t1_log['loss_start']}->{t1_log['loss_end']}, {t1_log['wall_seconds']}s)")

        # T3: Train sequentially on B (zero A_val usage!)
        t3_log = train_ce_phase(
            model, params_s, tok_b_train, None, 0.0,
            steps=args.t3_steps, lr=args.lr_fast, eff_batch=args.eff_batch,
            micro_batch=args.micro_batch, pad_token_id=tok.pad_token_id,
            device=device, seed=args.seed + 103, phase_name="single_seq_T3_B",
        )
        t4_a = run_eval(raw_a_test)
        t4_b = run_eval(raw_b_test)
        t4_m = run_eval(raw_mixed_test)
        print(f"  [single_seq T4] A_test={t4_a['pass_at_1']}%  B_test={t4_b['pass_at_1']}%  Mixed={t4_m['pass_at_1']}%")

        report["arms"]["single_lora_seq"] = {
            "params": param_counts,
            "T1": {"train": t1_log, "A_test": t1_a},
            "T4": {
                "train": t3_log,
                "A_test": t4_a,
                "B_test": t4_b,
                "mixed_test": t4_m,
                "weight_l2": single_weight_norm(wrapped_s),
            },
            "total_train_wall_seconds": round(t1_log["wall_seconds"] + t3_log["wall_seconds"], 2),
        }
        unwrap_lora(model)
        cleanup_cuda()
        save_json(report_path, report)

    # =========================================================================
    # ARM 3: SINGLE-LORA REPLAY (Rank-24, Equal Step Budget: 150 A -> 100 B -> 50 Replay)
    # =========================================================================
    if "single_lora_replay" in args.arms:
        print("\n=== ARM 3/4: single_lora_replay (r=24 equal-budget + T5 25% A replay) ===")
        set_all_seeds(args.seed + 200)
        unwrap_lora(model)
        wrapped_r = inject_single_lora(model, r=single_rank, alpha=single_alpha, dropout=args.dropout)
        params_r = set_single_mode(wrapped_r, train=True, enabled=True)
        param_counts = count_trainable_params(model)

        # T1 + T2 equal budget on A
        t1_log = train_ce_phase(
            model, params_r, tok_a_train, None, 0.0,
            steps=args.t1_steps, lr=args.lr_fast, eff_batch=args.eff_batch,
            micro_batch=args.micro_batch, pad_token_id=tok.pad_token_id,
            device=device, seed=args.seed + 201, phase_name="single_replay_T1_A",
        )
        t2_log = train_ce_phase(
            model, params_r, tok_a_train, None, 0.0,
            steps=args.t2_steps, lr=args.lr_slow, eff_batch=args.eff_batch,
            micro_batch=args.micro_batch, pad_token_id=tok.pad_token_id,
            device=device, seed=args.seed + 202, phase_name="single_replay_T2_A_tail",
        )
        t2_a = run_eval(raw_a_test)
        print(f"  [single_replay T2] A_test={t2_a['pass_at_1']}%")

        # T3: Train on B (NO replay yet — tests T4 direct return fairly!)
        t3_log = train_ce_phase(
            model, params_r, tok_b_train, None, 0.0,
            steps=args.t3_steps, lr=args.lr_fast, eff_batch=args.eff_batch,
            micro_batch=args.micro_batch, pad_token_id=tok.pad_token_id,
            device=device, seed=args.seed + 203, phase_name="single_replay_T3_B",
        )
        t4_a = run_eval(raw_a_test)
        t4_b = run_eval(raw_b_test)
        print(f"  [single_replay T4 direct-return] A_test={t4_a['pass_at_1']}%  B_test={t4_b['pass_at_1']}%")

        # T5: Replay consolidation (75% B + 25% A replay, exact same budget as Dual-LoRA T5!)
        t5_log = train_ce_phase(
            model, params_r, tok_b_train, tok_a_train, args.replay_ratio,
            steps=args.t5_steps, lr=args.lr_slow, eff_batch=args.eff_batch,
            micro_batch=args.micro_batch, pad_token_id=tok.pad_token_id,
            device=device, seed=args.seed + 205, phase_name="single_replay_T5_replay",
        )
        t5_a = run_eval(raw_a_test)
        t5_b = run_eval(raw_b_test)
        t5_m = run_eval(raw_mixed_test)
        print(f"  [single_replay T5] A_test={t5_a['pass_at_1']}%  B_test={t5_b['pass_at_1']}%  Mixed={t5_m['pass_at_1']}%")

        report["arms"]["single_lora_replay"] = {
            "params": param_counts,
            "T1": {"train": t1_log},
            "T2": {"train": t2_log, "A_test": t2_a},
            "T4": {"train": t3_log, "A_test": t4_a, "B_test": t4_b},
            "T5": {
                "train": t5_log,
                "A_test": t5_a,
                "B_test": t5_b,
                "mixed_test": t5_m,
                "weight_l2": single_weight_norm(wrapped_r),
            },
            "total_train_wall_seconds": round(
                t1_log["wall_seconds"] + t2_log["wall_seconds"] + t3_log["wall_seconds"] + t5_log["wall_seconds"],
                2,
            ),
        }
        unwrap_lora(model)
        cleanup_cuda()
        save_json(report_path, report)

    # =========================================================================
    # ARM 4: DUAL-LORA (Slow r=16 + Fast r=8 + Separated-Teacher KL Sleep)
    # =========================================================================
    if "dual_lora" in args.arms:
        print(f"\n=== ARM 4/4: dual_lora (Slow r={args.r_slow} + Fast r={args.r_fast} + KL Sleep Consolidation) ===")
        set_all_seeds(args.seed + 300)
        unwrap_lora(model)
        wrapped_d = inject_dual_lora(
            model,
            r_slow=args.r_slow,
            alpha_slow=args.alpha_slow,
            r_fast=args.r_fast,
            alpha_fast=args.alpha_fast,
            dropout=args.dropout,
        )
        # Count total adapter params (Slow + Fast)
        set_dual_mode(wrapped_d, train_slow=True, train_fast=True, slow_enabled=True, fast_enabled=True)
        param_counts = count_trainable_params(model)

        # ---- T1: Fast learns A (Slow frozen) ----
        params_fast = set_dual_mode(wrapped_d, train_slow=False, train_fast=True, slow_enabled=True, fast_enabled=True)
        t1_log = train_ce_phase(
            model, params_fast, tok_a_train, None, 0.0,
            steps=args.t1_steps, lr=args.lr_fast, eff_batch=args.eff_batch,
            micro_batch=args.micro_batch, pad_token_id=tok.pad_token_id,
            device=device, seed=args.seed + 301, phase_name="dual_T1_Fast_A",
        )
        set_dual_mode(wrapped_d, train_slow=False, train_fast=False, slow_enabled=True, fast_enabled=True)
        t1_a_test = run_eval(raw_a_test)
        t1_norms = dual_weight_norms(wrapped_d)
        print(f"  [dual T1 Fast_A] A_test={t1_a_test['pass_at_1']}%  norms={t1_norms}")

        # Pre-T2 Slow-only baseline on A_val (for rollback gate)
        set_dual_mode(wrapped_d, train_slow=False, train_fast=False, slow_enabled=True, fast_enabled=False)
        pre_t2_slow_a_val = run_eval(raw_a_val)

        # ---- T2: 1st Sleep Consolidation (Base + Slow_0 + Fast_A -> Slow) ----
        t2_slow_backup = export_dual_state(wrapped_d, which="slow")
        t2_teacher_fast = export_dual_state(wrapped_d, which="fast")
        t2_svd_info = merge_dual_fast_into_slow_svd(wrapped_d, gamma=args.t2_svd_gamma)
        print(f"  [dual T2 SVD warm-transfer] {t2_svd_info}")
        t2_log = train_sleep_kl_phase(
            model=model,
            wrapped=wrapped_d,
            primary_data=tok_a_train,
            replay_data=None,
            replay_ratio=0.0,
            teacher_slow_cpu=t2_slow_backup,
            teacher_fast_cpu=t2_teacher_fast,
            steps=args.t2_steps,
            lr=args.lr_slow,
            kl_weight=args.kl_weight,
            temperature=args.kl_temp,
            eff_batch=args.eff_batch,
            micro_batch=args.micro_batch,
            pad_token_id=tok.pad_token_id,
            device=device,
            seed=args.seed + 302,
            phase_name="dual_T2_Sleep1_A",
        )
        # T2 Rollback Gate on A_val (Slow-only)
        set_dual_mode(wrapped_d, train_slow=False, train_fast=False, slow_enabled=True, fast_enabled=False)
        post_t2_slow_a_val = run_eval(raw_a_val)
        t2_rolled_back = post_t2_slow_a_val["pass_at_1"] < (pre_t2_slow_a_val["pass_at_1"] - 2.0)
        if t2_rolled_back:
            print(f"  [dual T2 ROLLBACK] Slow A_val degraded ({pre_t2_slow_a_val['pass_at_1']}% -> {post_t2_slow_a_val['pass_at_1']}%)! Reverting Slow.")
            import_dual_state(wrapped_d, t2_slow_backup, which="slow")
        else:
            # Safe Fast Reset: Kaiming A_fast, zero B_fast!
            reset_dual_fast(wrapped_d)

        set_dual_mode(wrapped_d, train_slow=False, train_fast=False, slow_enabled=True, fast_enabled=True)
        t2_a_test = run_eval(raw_a_test)
        t2_norms = dual_weight_norms(wrapped_d)
        print(
            f"  [dual T2 Sleep1] A_val(Slow)={post_t2_slow_a_val['pass_at_1']}%  A_test={t2_a_test['pass_at_1']}%  "
            f"rollback={t2_rolled_back}  norms={t2_norms}"
        )

        # ---- T3: Fast learns B (Slow 100% FROZEN; ZERO A_val usage!) ----
        params_fast_b = set_dual_mode(wrapped_d, train_slow=False, train_fast=True, slow_enabled=True, fast_enabled=True)
        orth_bases = compute_slow_orthogonal_bases(wrapped_d) if args.orth_fast_b else None
        if orth_bases is not None or args.max_fast_to_slow_ratio > 0.0:
            # Project initial Kaiming fast_A into Slow's orthogonal complement before step 0
            project_fast_orthogonal_and_clamp(wrapped_d, orth_bases, max_fast_to_slow_ratio=0.0)
            t3_post_step = lambda: project_fast_orthogonal_and_clamp(
                wrapped_d, orth_bases, max_fast_to_slow_ratio=args.max_fast_to_slow_ratio
            )
        else:
            t3_post_step = None
        t3_log = train_ce_phase(
            model, params_fast_b, tok_b_train, None, 0.0,
            steps=args.t3_steps, lr=args.lr_fast, eff_batch=args.eff_batch,
            micro_batch=args.micro_batch, pad_token_id=tok.pad_token_id,
            device=device, seed=args.seed + 303, phase_name="dual_T3_Fast_B",
            post_step_fn=t3_post_step,
        )
        del orth_bases

        # ---- T4: Direct Return to A (NO retraining, NO topic switch!) ----
        # Autonomous Self-Gated Fast Memory: fitted STRICTLY on B_train prompts (ZERO A data, ZERO test labels!)
        fast_gate_b = None
        gate_fit_stats: dict[str, float] | None = None
        t4_a_self_gated: dict[str, Any] | None = None
        t4_b_self_gated: dict[str, Any] | None = None
        t4_gate_auroc: float | None = None

        set_dual_mode(wrapped_d, train_slow=False, train_fast=False, slow_enabled=True, fast_enabled=True)
        if args.fast_gate_k_std > 0.0:
            fast_gate_b, gate_fit_stats = fit_fast_prompt_gate(
                model=model,
                tok=tok,
                wrapped_dual=wrapped_d,
                examples=raw_b_train,
                device=device,
                batch_size=args.eval_batch_size,
                k_std=args.fast_gate_k_std,
                max_samples=256,
            )
            print(f"  [dual T4 FastPromptGate fit (B_train ONLY)] {gate_fit_stats}")
            t4_a_self_gated = run_eval(raw_a_test, wrapped_dual=wrapped_d, fast_gate=fast_gate_b)
            t4_b_self_gated = run_eval(raw_b_test, wrapped_dual=wrapped_d, fast_gate=fast_gate_b)
            sims_a = t4_a_self_gated.pop("_raw_sims", [])
            sims_b = t4_b_self_gated.pop("_raw_sims", [])
            t4_gate_auroc = compute_auroc(sims_b, sims_a)

        # Ungated (g=1.0) score for full transparency
        t4_a_primary = run_eval(raw_a_test)
        t4_b_primary = run_eval(raw_b_test)
        t4_norms = dual_weight_norms(wrapped_d)

        # Diagnostic score (Astra safeguard): Same checkpoint, Slow-only (Fast OFF)
        set_dual_mode(wrapped_d, train_slow=False, train_fast=False, slow_enabled=True, fast_enabled=False)
        t4_a_slow_only = run_eval(raw_a_test)
        masking_gap = round(t4_a_slow_only["pass_at_1"] - t4_a_primary["pass_at_1"], 2)
        if t4_a_self_gated is not None and t4_b_self_gated is not None:
            print(
                f"  [dual T4 direct-return] A_self_gated={t4_a_self_gated['pass_at_1']}%  "
                f"B_self_gated={t4_b_self_gated['pass_at_1']}%  "
                f"gate_AUROC={t4_gate_auroc:.4f} (g_A={t4_a_self_gated['gate_stats']['mean_gate']:.3f}, "
                f"g_B={t4_b_self_gated['gate_stats']['mean_gate']:.3f})  "
                f"| ungated A={t4_a_primary['pass_at_1']}% B={t4_b_primary['pass_at_1']}%  "
                f"Slow-only A={t4_a_slow_only['pass_at_1']}%  norms={t4_norms}"
            )
        else:
            print(
                f"  [dual T4 direct-return] A_primary(Slow+Fast)={t4_a_primary['pass_at_1']}%  "
                f"A_diag(Slow-only)={t4_a_slow_only['pass_at_1']}% (masking_gap={masking_gap:+.2f}pp)  "
                f"B_primary={t4_b_primary['pass_at_1']}%  norms={t4_norms}"
            )

        # Pre-T5 validation baselines (Slow-only on A_val & B_val) for rollback gate
        pre_t5_slow_a_val = run_eval(raw_a_val)
        pre_t5_slow_b_val = run_eval(raw_b_val)

        # ---- T5: 2nd Sleep Consolidation with SEPARATED FROZEN TEACHERS ----
        t5_slow_backup = export_dual_state(wrapped_d, which="slow")  # Slow_A
        t5_teacher_fast_b = export_dual_state(wrapped_d, which="fast")  # Fast_B
        t5_svd_info = merge_dual_fast_into_slow_svd(wrapped_d, gamma=args.t5_svd_gamma)
        print(f"  [dual T5 SVD warm-merge] {t5_svd_info}")
        t5_log = train_sleep_kl_phase(
            model=model,
            wrapped=wrapped_d,
            primary_data=tok_b_train,
            replay_data=tok_a_train,
            replay_ratio=args.replay_ratio,
            teacher_slow_cpu=t5_slow_backup,
            teacher_fast_cpu=t5_teacher_fast_b,
            steps=args.t5_steps,
            lr=args.lr_slow,
            kl_weight=args.kl_weight,
            kl_weight_replay=args.kl_weight_replay,
            temperature=args.kl_temp,
            eff_batch=args.eff_batch,
            micro_batch=args.micro_batch,
            pad_token_id=tok.pad_token_id,
            device=device,
            seed=args.seed + 305,
            phase_name="dual_T5_Sleep2_SeparatedTeachers",
        )
        # T5 Rollback Gate (Slow-only on A_val & B_val)
        set_dual_mode(wrapped_d, train_slow=False, train_fast=False, slow_enabled=True, fast_enabled=False)
        post_t5_slow_a_val = run_eval(raw_a_val)
        post_t5_slow_b_val = run_eval(raw_b_val)

        pre_t5_mean = 0.5 * (pre_t5_slow_a_val["pass_at_1"] + pre_t5_slow_b_val["pass_at_1"])
        post_t5_mean = 0.5 * (post_t5_slow_a_val["pass_at_1"] + post_t5_slow_b_val["pass_at_1"])
        t5_rolled_back = (
            post_t5_mean < (pre_t5_mean - 2.0)
            or post_t5_slow_a_val["pass_at_1"] < (pre_t5_slow_a_val["pass_at_1"] - args.rollback_tol_a)
        )
        if t5_rolled_back:
            print(
                f"  [dual T5 ROLLBACK] Mean val {pre_t5_mean:.2f}%->{post_t5_mean:.2f}%, "
                f"A_val {pre_t5_slow_a_val['pass_at_1']}%->{post_t5_slow_a_val['pass_at_1']}%! Reverting Slow & keeping Fast_B."
            )
            import_dual_state(wrapped_d, t5_slow_backup, which="slow")
            import_dual_state(wrapped_d, t5_teacher_fast_b, which="fast")
        else:
            reset_dual_fast(wrapped_d)

        # Final T5 Eval (Slow+Fast — note Fast=0 if T5 sleep accepted)
        set_dual_mode(wrapped_d, train_slow=False, train_fast=False, slow_enabled=True, fast_enabled=True)
        t5_a_test = run_eval(raw_a_test)
        t5_b_test = run_eval(raw_b_test)
        t5_m_test = run_eval(raw_mixed_test)
        t5_norms = dual_weight_norms(wrapped_d)
        print(
            f"  [dual T5 final] A_test={t5_a_test['pass_at_1']}%  B_test={t5_b_test['pass_at_1']}%  "
            f"Mixed={t5_m_test['pass_at_1']}%  rollback={t5_rolled_back}  "
            f"KL_B={t5_log['kl_primary_start']}->{t5_log['kl_primary_end']}  "
            f"KL_A={t5_log['kl_replay_start']}->{t5_log['kl_replay_end']}"
        )

        if args.save_adapters:
            torch.save(export_dual_state(wrapped_d, which="both"), args.out_dir / "dual_lora_final.pt")

        report["arms"]["dual_lora"] = {
            "params": param_counts,
            "T1": {"train": t1_log, "A_test": t1_a_test, "norms": t1_norms},
            "T2": {
                "svd_merge": t2_svd_info,
                "train": t2_log,
                "pre_sleep_slow_A_val": pre_t2_slow_a_val["pass_at_1"],
                "post_sleep_slow_A_val": post_t2_slow_a_val["pass_at_1"],
                "rolled_back": t2_rolled_back,
                "A_test": t2_a_test,
                "norms": t2_norms,
            },
            "T4": {
                "train_T3_B": t3_log,
                "gate_fit_stats": gate_fit_stats,
                "gate_auroc_B_vs_A": t4_gate_auroc,
                "A_test_self_gated": t4_a_self_gated,
                "B_test_self_gated": t4_b_self_gated,
                "A_test_primary_slow_plus_fast": t4_a_primary,
                "A_test_diagnostic_slow_only": t4_a_slow_only,
                "masking_gap_pp": masking_gap,
                "B_test_primary_slow_plus_fast": t4_b_primary,
                "norms": t4_norms,
            },
            "T5": {
                "svd_merge": t5_svd_info,
                "train": t5_log,
                "pre_sleep_slow_A_val": pre_t5_slow_a_val["pass_at_1"],
                "pre_sleep_slow_B_val": pre_t5_slow_b_val["pass_at_1"],
                "post_sleep_slow_A_val": post_t5_slow_a_val["pass_at_1"],
                "post_sleep_slow_B_val": post_t5_slow_b_val["pass_at_1"],
                "rolled_back": t5_rolled_back,
                "A_test": t5_a_test,
                "B_test": t5_b_test,
                "mixed_test": t5_m_test,
                "norms": t5_norms,
            },
            "total_train_wall_seconds": round(
                t1_log["wall_seconds"] + t2_log["wall_seconds"] + t3_log["wall_seconds"] + t5_log["wall_seconds"],
                2,
            ),
        }
        unwrap_lora(model)
        cleanup_cuda()

    # =========================================================================
    # BUILD COMPACT HEAD-TO-HEAD SUMMARY TABLE
    # =========================================================================
    summary: dict[str, Any] = {}
    if "base" in report["arms"]:
        b0 = report["arms"]["base"]["T0"]
        summary["base"] = {
            "T0_A": b0["A_test"]["pass_at_1"],
            "T0_B": b0["B_test"]["pass_at_1"],
            "T0_Mixed": b0["mixed_test"]["pass_at_1"],
            "train_wall_s": 0.0,
        }
    if "single_lora_seq" in report["arms"]:
        s = report["arms"]["single_lora_seq"]
        a_init = s["T1"]["A_test"]["pass_at_1"]
        a_t4 = s["T4"]["A_test"]["pass_at_1"]
        b_t4 = s["T4"]["B_test"]["pass_at_1"]
        m_t4 = s["T4"]["mixed_test"]["pass_at_1"]
        summary["single_lora_seq"] = {
            "T1_A": a_init,
            "T4_A": a_t4,
            "T4_B": b_t4,
            "T4_Mixed": m_t4,
            "forgetting_A_T4": round(a_init - a_t4, 2),
            "mean_AB_final": round(0.5 * (a_t4 + b_t4), 2),
            "train_wall_s": s["total_train_wall_seconds"],
        }
    if "single_lora_replay" in report["arms"]:
        r = report["arms"]["single_lora_replay"]
        a_t2 = r["T2"]["A_test"]["pass_at_1"]
        a_t4 = r["T4"]["A_test"]["pass_at_1"]
        b_t4 = r["T4"]["B_test"]["pass_at_1"]
        a_t5 = r["T5"]["A_test"]["pass_at_1"]
        b_t5 = r["T5"]["B_test"]["pass_at_1"]
        m_t5 = r["T5"]["mixed_test"]["pass_at_1"]
        summary["single_lora_replay"] = {
            "T2_A": a_t2,
            "T4_A": a_t4,
            "T4_B": b_t4,
            "forgetting_A_T4": round(a_t2 - a_t4, 2),
            "T5_A": a_t5,
            "T5_B": b_t5,
            "T5_Mixed": m_t5,
            "forgetting_A_T5": round(a_t2 - a_t5, 2),
            "mean_AB_final": round(0.5 * (a_t5 + b_t5), 2),
            "train_wall_s": r["total_train_wall_seconds"],
        }
    if "dual_lora" in report["arms"]:
        d = report["arms"]["dual_lora"]
        a_t2 = d["T2"]["A_test"]["pass_at_1"]
        a_t4 = d["T4"]["A_test_primary_slow_plus_fast"]["pass_at_1"]
        a_t4_diag = d["T4"]["A_test_diagnostic_slow_only"]["pass_at_1"]
        b_t4 = d["T4"]["B_test_primary_slow_plus_fast"]["pass_at_1"]
        a_t4_sg = d["T4"]["A_test_self_gated"]["pass_at_1"] if d["T4"].get("A_test_self_gated") else None
        b_t4_sg = d["T4"]["B_test_self_gated"]["pass_at_1"] if d["T4"].get("B_test_self_gated") else None
        a_t5 = d["T5"]["A_test"]["pass_at_1"]
        b_t5 = d["T5"]["B_test"]["pass_at_1"]
        m_t5 = d["T5"]["mixed_test"]["pass_at_1"]
        summary["dual_lora"] = {
            "T1_A": d["T1"]["A_test"]["pass_at_1"],
            "T2_A": a_t2,
            "T4_A_self_gated": a_t4_sg,
            "T4_B_self_gated": b_t4_sg,
            "T4_gate_auroc": d["T4"].get("gate_auroc_B_vs_A"),
            "T4_A_ungated": a_t4,
            "T4_A_diag_slow_only": a_t4_diag,
            "T4_masking_gap": d["T4"]["masking_gap_pp"],
            "T4_B_ungated": b_t4,
            "forgetting_A_T4_self_gated": round(a_t2 - a_t4_sg, 2) if a_t4_sg is not None else None,
            "forgetting_A_T4_ungated": round(a_t2 - a_t4, 2),
            "T5_A": a_t5,
            "T5_B": b_t5,
            "T5_Mixed": m_t5,
            "forgetting_A_T5": round(a_t2 - a_t5, 2),
            "mean_AB_final": round(0.5 * (a_t5 + b_t5), 2),
            "t2_rolled_back": d["T2"]["rolled_back"],
            "t5_rolled_back": d["T5"]["rolled_back"],
            "train_wall_s": d["total_train_wall_seconds"],
        }

    report["summary"] = summary
    save_json(report_path, report)
    print("\n================ FINAL SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved full report to: {report_path}")


if __name__ == "__main__":
    main()
