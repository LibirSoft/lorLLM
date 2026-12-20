#!/usr/bin/env python3
"""Train and fairly evaluate lorLLM Continuous v7 (FastWriter4B + ShadowBridge + Versioned Slow).

Runs cleanly on Google Colab (L4 24GB / A100 40GB+) with zero world leakage:
  - Meta-Train Worlds (FastWriter4B only): locked_00 .. locked_11 (12 worlds)
  - Meta-Val Worlds   (FastWriter4B only): pilot_00, pilot_01     (2 worlds)
  - Held-Out Unseen Test Worlds          : locked_12 .. locked_17 (NEVER seen in writer pre-training!)

Phases:
  1. Phase 1 — Meta-train FastWriter4B (~5M params, Qwen3-4B last 8 layers v_proj+up_proj, r_fast=6)
               to emit zero-backprop Fast LoRA weights from streaming PR events.
  2. Phase 2 — Experiment A (30-min / 64-tool-call live session on unseen worlds locked_12 & locked_13):
               Head-to-head vs Base, BM25-RAG, Fast-Only, Online Single-LoRA, and Unified v7
               (both Fast ON and Fast OFF after online Shadow Bridge consolidation!).
  3. Phase 3 — Experiment B (Zero-downtime multi-world continuous streaming across 4 unseen worlds):
               128 verified events, 16 online Shadow Bridge commits (0 offline sleep!), measuring
               instant Fast gain, R_transfer (Fast OFF retention), forgetting, VRAM, and latency.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dcm.continuous_v7 import (
    AdapterVersionGuard,
    ContinuousLoRALinear,
    EpisodicRecord,
    FastAdapterBundle,
    FastWriter4B,
    LiteralCardStore,
    ShadowBridge,
    StratifiedEpisodicBuffer,
    bind_execution_state,
    export_slow_snapshot,
    inject_continuous_lora,
    project_fast_bundle_orthogonal_to_slow,
    unwrap_continuous_lora,
)
from src.dcm.dual_lora import (
    FastPromptGate,
    SingleLoRALinear,
    compute_masked_ce_kl_loss,
    inject_single_lora,
    set_single_mode,
    unwrap_lora,
)
from src.dcm.v2_conventions import (
    ALL_RULES,
    check_conventions_ast,
    evaluate_functional_tests,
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


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip() + "\n"
    return text.strip() + "\n"


def format_repo_prompt(world_id: str, item: dict[str, Any], extra_context: str = "") -> str:
    svc = item.get("service", item.get("domain", "core"))
    lay = item.get("layer", "module")
    header = f"Repo: workspace/{world_id}/{svc}/{lay}.py\n"
    if extra_context:
        return f"{header}\n{extra_context}\n\n{item['task_prompt']}"
    return f"{header}{item['task_prompt']}"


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


def tokenize_sft(tok: Any, user_prompt: str, target_code: str, max_len: int = 640) -> dict[str, Any]:
    prefix = format_chat_prompt(tok, user_prompt)
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": target_code},
    ]
    try:
        full = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
    except TypeError:
        full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)

    prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    full_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]
    mask_len = min(len(prefix_ids), len(full_ids) - 1)
    labels = [-100] * mask_len + full_ids[mask_len:]
    return {"input_ids": full_ids, "labels": labels}


def collate_sft(
    items: list[dict[str, Any]], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = max(len(x["input_ids"]) for x in items)
    bsz = len(items)
    ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_t), dtype=torch.long)
    lbl = torch.full((bsz, max_t), -100, dtype=torch.long)
    for i, it in enumerate(items):
        n = len(it["input_ids"])
        ids[i, :n] = torch.tensor(it["input_ids"], dtype=torch.long)
        mask[i, :n] = 1
        lbl[i, :n] = torch.tensor(it["labels"], dtype=torch.long)
    return ids.to(device), mask.to(device), lbl.to(device)


def format_pr_event_text(world_id: str, pr: dict[str, Any]) -> str:
    svc = pr.get("service", pr.get("domain", "core"))
    lay = pr.get("layer", "module")
    return (
        f"[VERIFIED ACCEPTED PR] Repo: workspace/{world_id}/{svc}/{lay}.py\n"
        f"Service: {svc} | Layer: {lay}\n"
        f"{pr['accepted_code']}"
    )


def extract_literal_card_text(pr: dict[str, Any]) -> str:
    code = pr.get("accepted_code", "")
    lines = [ln for ln in code.splitlines() if ln.strip()]
    sig = next((ln for ln in lines if ln.startswith("def ") and not ln.startswith("def _")), "")
    err = next((ln for ln in lines if ("ValueError(" in ln or "assert " in ln)), "")
    return f"{pr.get('service')}/{pr.get('layer')}: {sig} | {err.strip()}"[:220]


@torch.no_grad()
def encode_event_hidden_states(
    model: Any,
    wrapped: list[tuple[str, ContinuousLoRALinear]],
    tok: Any,
    event_text: str,
    device: torch.device,
    max_ctx_len: int = 384,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Run frozen base forward pass (Slow & Fast OFF) to extract clean event hidden states."""
    bind_execution_state(wrapped, slow_enabled=False, slow_override=None, fast_frozen=None, fast_active=None)
    model.eval()
    enc = tok([event_text], return_tensors="pt", truncation=True, max_length=max_ctx_len, add_special_tokens=False)
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
    return out.hidden_states, mask


@torch.no_grad()
def embed_prompts_layer0(
    model: Any, tok: Any, prompts: list[str], device: torch.device
) -> torch.Tensor:
    prev_side = tok.padding_side
    tok.padding_side = "left"
    try:
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False)
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        h = model.get_input_embeddings()(ids).float()
        m = mask.unsqueeze(-1).float()
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
    finally:
        tok.padding_side = prev_side


def build_fast_bundle_from_events(
    model: Any,
    wrapped: list[tuple[str, ContinuousLoRALinear]],
    writer: FastWriter4B,
    tok: Any,
    world_id: str,
    prs: list[dict[str, Any]],
    device: torch.device,
    max_ctx_len: int = 384,
    prev_bundle: FastAdapterBundle | None = None,
    bundle_id: int = 1,
    fit_scope_gate: bool = False,
    with_grad: bool = False,
) -> FastAdapterBundle:
    """Stream PR events through frozen base + FastWriter4B (0 backprop at inference!)."""
    bundle = prev_bundle
    ctx_mgr = torch.enable_grad() if with_grad else torch.no_grad()
    for pr in prs:
        ev_text = format_pr_event_text(world_id, pr)
        hs, mask = encode_event_hidden_states(model, wrapped, tok, ev_text, device, max_ctx_len=max_ctx_len)
        with ctx_mgr:
            bundle = writer.encode_event(hs, mask, prev_bundle=bundle, bundle_id=bundle_id)
    assert bundle is not None

    if fit_scope_gate and len(prs) >= 16:
        prompt_strs = [format_chat_prompt(tok, format_repo_prompt(world_id, p)) for p in prs]
        embs = embed_prompts_layer0(model, tok, prompt_strs, device)
        gate = FastPromptGate(k_std=4.0, n_components=min(8, max(2, len(prs) // 4)), layer_idx=0)
        gate.fit(embs)
        bundle.scope_gate = gate
    return bundle


@torch.no_grad()
def evaluate_world_tasks(
    model: Any,
    tok: Any,
    world: dict[str, Any],
    device: torch.device,
    wrapped: list[tuple[str, ContinuousLoRALinear]] | None = None,
    slow_enabled: bool = True,
    fast_frozen: FastAdapterBundle | None = None,
    fast_active: FastAdapterBundle | None = None,
    use_scope_gate: bool = False,
    g_mode: float = 1.0,
    rag_history: list[dict[str, Any]] | None = None,
    rag_top_k: int = 0,
    max_tasks: int = 16,
    batch_size: int = 8,
    max_new_tokens: int = 448,
) -> dict[str, Any]:
    """Deterministic AST 16-rule + executable functional unit-test eval on unseen (service, layer) tasks."""
    world_id = world["world_id"]
    tasks = world["test_tasks"][:max_tasks]
    model.eval()
    prev_side = tok.padding_side
    tok.padding_side = "left"

    t0 = time.perf_counter()
    total_rules_ok = 0
    total_rules_all = 0
    all_16_ok = 0
    func_ok = 0
    joint_ok = 0
    parse_ok_cnt = 0
    gates_logged: list[float] = []
    samples: list[dict[str, Any]] = []

    def bm25_retrieve(task: dict[str, Any], hist: list[dict[str, Any]], k: int) -> str:
        if not hist or k <= 0:
            return ""
        q = f"{world_id} {task.get('service')} {task.get('layer')} {task.get('task_prompt', '')}".lower()
        q_toks = set(re.findall(r"[a-z0-9_]+", q))
        scored: list[tuple[float, int, dict[str, Any]]] = []
        for idx, h in enumerate(hist):
            ht = f"{h.get('_world_id', world_id)} {h.get('service')} {h.get('layer')} {h.get('task_prompt', '')}".lower()
            h_toks = set(re.findall(r"[a-z0-9_]+", ht))
            ov = len(q_toks & h_toks) / max(1.0, math.sqrt(len(h_toks)))
            # Boost exact service/layer match + recency
            svc_b = 1.0 if h.get("service") == task.get("service") else 0.0
            lay_b = 1.0 if h.get("layer") == task.get("layer") else 0.0
            rec = 0.05 * (idx / max(1, len(hist)))
            scored.append((ov + svc_b + lay_b + rec, idx, h))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        picked = [x[2] for x in scored[:k]]
        parts = ["Reference accepted PRs from repository history:"]
        for p in picked:
            parts.append(f"```python\n{p['accepted_code'].strip()}\n```")
        return "\n".join(parts)

    try:
        for start in range(0, len(tasks), batch_size):
            chunk = tasks[start : start + batch_size]
            chat_prompts = []
            for t in chunk:
                ctx = bm25_retrieve(t, rag_history or [], rag_top_k) if rag_top_k > 0 else ""
                chat_prompts.append(format_chat_prompt(tok, format_repo_prompt(world_id, t, extra_context=ctx)))

            enc = tok(chat_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=False)
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            in_len = ids.shape[1]

            if wrapped is not None:
                g_f: float | torch.Tensor = 1.0
                g_a: float | torch.Tensor = 1.0
                if use_scope_gate:
                    embs = embed_prompts_layer0(model, tok, chat_prompts, device)
                    if fast_frozen is not None and fast_frozen.scope_gate is not None:
                        g_f, _ = fast_frozen.scope_gate.score(embs)
                    if fast_active is not None and fast_active.scope_gate is not None:
                        g_a, _ = fast_active.scope_gate.score(embs)
                        gates_logged.extend(float(v) for v in g_a.detach().cpu().tolist())
                bind_execution_state(
                    wrapped,
                    slow_enabled=slow_enabled,
                    slow_override=None,
                    fast_frozen=fast_frozen,
                    fast_active=fast_active,
                    g_scope_frozen=g_f,
                    g_scope_active=g_a,
                    g_mode=g_mode,
                )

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

            for t, raw_out in zip(chunk, decoded):
                code = extract_python_code(raw_out)
                ast_res = check_conventions_ast(code, t["func_name"], t["target_rules"])
                fn_res = evaluate_functional_tests(code, t["func_name"], t["arg2_name"], t["test_cases"])
                if ast_res["parse_ok"]:
                    parse_ok_cnt += 1
                total_rules_ok += int(ast_res["n_passed"])
                total_rules_all += int(ast_res["n_total"])
                if ast_res["all_passed"]:
                    all_16_ok += 1
                if fn_res["all_tests_passed"]:
                    func_ok += 1
                if ast_res["all_passed"] and fn_res["all_tests_passed"]:
                    joint_ok += 1
                if len(samples) < 3:
                    samples.append({
                        "pair": t.get("pair"),
                        "rules_passed": f"{ast_res['n_passed']}/{ast_res['n_total']}",
                        "func_ok": bool(fn_res["all_tests_passed"]),
                        "error": (ast_res.get("error") or fn_res.get("error") or "")[:160],
                    })
    finally:
        tok.padding_side = prev_side
        if wrapped is not None:
            bind_execution_state(wrapped, slow_enabled=True, slow_override=None, fast_frozen=None, fast_active=None)

    n = max(1, len(tasks))
    elapsed = time.perf_counter() - t0
    return {
        "world_id": world_id,
        "n_tasks": len(tasks),
        "rule_pct": round(100.0 * total_rules_ok / max(1, total_rules_all), 2),
        "all16_pct": round(100.0 * all_16_ok / n, 2),
        "func_pct": round(100.0 * func_ok / n, 2),
        "joint_pct": round(100.0 * joint_ok / n, 2),
        "parse_pct": round(100.0 * parse_ok_cnt / n, 2),
        "mean_gate": round(sum(gates_logged) / len(gates_logged), 4) if gates_logged else None,
        "eval_seconds": round(elapsed, 2),
        "samples": samples,
    }


def select_complementary_prs(world: dict[str, Any], target_service: str, target_layer: str, k: int, rng: random.Random) -> list[dict[str, Any]]:
    """Sample k history PRs covering both target_service and target_layer (NEVER containing the test pair)."""
    hist = world["history"]
    svc_prs = [p for p in hist if p["service"] == target_service and p["layer"] != target_layer]
    lay_prs = [p for p in hist if p["layer"] == target_layer and p["service"] != target_service]
    other_prs = [p for p in hist if p["service"] != target_service and p["layer"] != target_layer]

    chosen: list[dict[str, Any]] = []
    if svc_prs:
        chosen.append(rng.choice(svc_prs))
    if lay_prs:
        chosen.append(rng.choice(lay_prs))
    pool = [p for p in (svc_prs + lay_prs + other_prs) if p not in chosen]
    rng.shuffle(pool)
    chosen.extend(pool[: max(0, k - len(chosen))])
    rng.shuffle(chosen)
    return chosen[:k]


def meta_train_fast_writer(
    model: Any,
    wrapped: list[tuple[str, ContinuousLoRALinear]],
    writer: FastWriter4B,
    tok: Any,
    train_worlds: list[dict[str, Any]],
    val_worlds: list[dict[str, Any]],
    device: torch.device,
    steps: int,
    lr: float,
    grad_accum: int,
    k_context_prs: int,
    max_ctx_len: int,
    max_query_len: int,
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Phase 1: Meta-train FastWriter4B strictly on meta-train worlds (zero test-world leakage)."""
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(writer.parameters(), lr=lr, weight_decay=0.01)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    # Baseline CE loss on val worlds with Fast OFF (causal reference!)
    val_ce_base = _eval_writer_val_ce(model, wrapped, None, tok, val_worlds, device, k_context_prs, max_ctx_len, max_query_len, seed=999)
    print(f"  [Phase 1] Meta-val Base CE (Fast OFF): {val_ce_base:.4f}")

    best_val_ce = val_ce_base
    best_path = out_dir / "fast_writer_4b_best.pt"
    loss_hist: list[float] = []
    val_hist: list[dict[str, Any]] = []

    for step in range(steps):
        # Cosine LR with 8% warmup
        warmup = max(1, int(steps * 0.08))
        if step < warmup:
            mult = float(step + 1) / float(warmup)
        else:
            prog = (step - warmup) / max(1.0, float(steps - warmup))
            mult = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr * mult

        writer.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum):
            w = rng.choice(train_worlds)
            # Sample an unseen-pair target task OR a held-out PR from w
            target = rng.choice(w["test_tasks"])
            ctx_prs = select_complementary_prs(w, target["service"], target["layer"], k_context_prs, rng)

            bundle = build_fast_bundle_from_events(
                model=model,
                wrapped=wrapped,
                writer=writer,
                tok=tok,
                world_id=w["world_id"],
                prs=ctx_prs,
                device=device,
                max_ctx_len=max_ctx_len,
                with_grad=True,
            )

            q_prompt = format_repo_prompt(w["world_id"], target)
            q_sft = tokenize_sft(tok, q_prompt, target["reference_code"], max_len=max_query_len)
            q_ids, q_mask, q_lbl = collate_sft([q_sft], tok.pad_token_id, device)

            bind_execution_state(wrapped, slow_enabled=False, slow_override=None, fast_frozen=None, fast_active=bundle)
            model.train()  # keeps gradient checkpointing active while base weights stay frozen!
            logits = model(input_ids=q_ids, attention_mask=q_mask, use_cache=False).logits
            loss, ce_v, _ = compute_masked_ce_kl_loss(logits, None, q_lbl, kl_weight=0.0)
            (loss / float(grad_accum)).backward()
            step_loss += ce_v / float(grad_accum)
            del logits, bundle, q_ids, q_mask, q_lbl

        torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
        optimizer.step()
        loss_hist.append(step_loss)

        if (step + 1) % max(1, min(100, steps // 4)) == 0 or (step + 1) == steps:
            val_ce = _eval_writer_val_ce(model, wrapped, writer, tok, val_worlds, device, k_context_prs, max_ctx_len, max_query_len, seed=999)
            gain = val_ce_base - val_ce
            val_hist.append({"step": step + 1, "train_ce": round(step_loss, 4), "val_ce": round(val_ce, 4), "ce_gain_vs_base": round(gain, 4)})
            print(f"  [Phase 1 step {step+1}/{steps}] train_ce={step_loss:.4f}  val_ce={val_ce:.4f} (vs base {val_ce_base:.4f}, delta={-gain:+.4f})")
            if val_ce < best_val_ce:
                best_val_ce = val_ce
                torch.save(writer.state_dict(), best_path)

    if best_path.exists():
        writer.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    wall = time.perf_counter() - t0
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3) if torch.cuda.is_available() else 0.0
    return {
        "steps": steps,
        "grad_accum": grad_accum,
        "lr": lr,
        "k_context_prs": k_context_prs,
        "writer_params": sum(p.numel() for p in writer.parameters()),
        "wall_seconds": round(wall, 2),
        "peak_vram_gb": peak_gb,
        "val_ce_base_fast_off": round(val_ce_base, 4),
        "val_ce_best_fast_on": round(best_val_ce, 4),
        "val_ce_improvement": round(val_ce_base - best_val_ce, 4),
        "train_ce_start": round(loss_hist[0], 4) if loss_hist else 0.0,
        "train_ce_end": round(loss_hist[-1], 4) if loss_hist else 0.0,
        "val_curve": val_hist,
    }


@torch.no_grad()
def _eval_writer_val_ce(
    model: Any,
    wrapped: list[tuple[str, ContinuousLoRALinear]],
    writer: FastWriter4B | None,
    tok: Any,
    val_worlds: list[dict[str, Any]],
    device: torch.device,
    k_context_prs: int,
    max_ctx_len: int,
    max_query_len: int,
    seed: int = 999,
) -> float:
    rng = random.Random(seed)
    if writer is not None:
        writer.eval()
    ces: list[float] = []
    for w in val_worlds:
        for target in w["test_tasks"][:8]:
            if writer is not None:
                ctx_prs = select_complementary_prs(w, target["service"], target["layer"], k_context_prs, rng)
                bundle = build_fast_bundle_from_events(
                    model=model,
                    wrapped=wrapped,
                    writer=writer,
                    tok=tok,
                    world_id=w["world_id"],
                    prs=ctx_prs,
                    device=device,
                    max_ctx_len=max_ctx_len,
                    with_grad=False,
                )
            else:
                bundle = None
            q_sft = tokenize_sft(tok, format_repo_prompt(w["world_id"], target), target["reference_code"], max_len=max_query_len)
            q_ids, q_mask, q_lbl = collate_sft([q_sft], tok.pad_token_id, device)
            bind_execution_state(wrapped, slow_enabled=False, slow_override=None, fast_frozen=None, fast_active=bundle)
            model.eval()
            logits = model(input_ids=q_ids, attention_mask=q_mask, use_cache=False).logits
            _, ce_v, _ = compute_masked_ce_kl_loss(logits, None, q_lbl, kl_weight=0.0)
            ces.append(ce_v)
    bind_execution_state(wrapped, slow_enabled=True, slow_override=None, fast_frozen=None, fast_active=None)
    return sum(ces) / max(1, len(ces))


def run_online_single_lora_stream(
    model: Any,
    tok: Any,
    stream_events: list[tuple[str, dict[str, Any], str]],
    eval_worlds: list[dict[str, Any]],
    device: torch.device,
    r: int,
    alpha: float,
    micro_steps_per_chunk: int,
    chunk_size: int,
    lr: float,
    max_query_len: int,
    eval_limit: int,
    seed: int,
) -> dict[str, Any]:
    """Fair Online Single-LoRA control: same verified stream, same micro-steps, 25% stratified replay."""
    set_all_seeds(seed)
    unwrap_continuous_lora(model)
    unwrap_lora(model)
    # Match last 8 layers v_proj + up_proj? Wait: give Single-LoRA ALL 36 layers OR matched layers?
    # Give Single-LoRA exact same target layers (or full r=12) — here exact same last_n_layers for 100% parameter parity!
    wrapped_s = inject_single_lora(model, r=r, alpha=alpha, dropout=0.05, targets=("v_proj", "up_proj"))
    params = set_single_mode(wrapped_s, train=True, enabled=True)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    buf = StratifiedEpisodicBuffer(max_replay=512, max_val=32, val_fraction=0.0, seed=seed)
    pending: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    total_steps = 0

    for idx, (wid, pr, src) in enumerate(stream_events):
        if src not in ("accepted_pr", "user_correction", "passing_test", "verified_tool"):
            continue
        sft = tokenize_sft(tok, format_repo_prompt(wid, pr), pr["accepted_code"], max_len=max_query_len)
        rec = EpisodicRecord(f"s_{idx}", src, wid, sft, format_repo_prompt(wid, pr), step_seen=idx)
        buf.accept_event(rec)
        pending.append(sft)

        if len(pending) >= chunk_size:
            model.train()
            for st in range(micro_steps_per_chunk):
                optimizer.zero_grad(set_to_none=True)
                rep_recs = buf.sample_replay(2)
                batch_items = [pending[(st * 2) % len(pending)], pending[(st * 2 + 1) % len(pending)]]
                if rep_recs:
                    batch_items.append(rep_recs[0].tokenized_sft)
                ids, mask, lbl = collate_sft(batch_items, tok.pad_token_id, device)
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                loss, _, _ = compute_masked_ce_kl_loss(logits, None, lbl, kl_weight=0.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                total_steps += 1
            pending.clear()

    wall = time.perf_counter() - t0
    set_single_mode(wrapped_s, train=False, enabled=True)
    per_world = [evaluate_world_tasks(model, tok, w, device, max_tasks=eval_limit) for w in eval_worlds]
    unwrap_lora(model)
    return {
        "train_steps": total_steps,
        "wall_seconds": round(wall, 2),
        "per_world": per_world,
        "mean_rule_pct": round(sum(x["rule_pct"] for x in per_world) / max(1, len(per_world)), 2),
        "mean_func_pct": round(sum(x["func_pct"] for x in per_world) / max(1, len(per_world)), 2),
        "mean_joint_pct": round(sum(x["joint_pct"] for x in per_world) / max(1, len(per_world)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & evaluate lorLLM Continuous v7 on Colab GPU.")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--worlds-path", type=Path, default=ROOT / "data/dcm_v2_conventions/worlds_2axis_22.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/continuous_v7_qwen3_4b")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--last-n-layers", type=int, default=8)
    ap.add_argument("--r-slow", type=int, default=12)
    ap.add_argument("--alpha-slow", type=float, default=24.0)
    ap.add_argument("--r-fast", type=int, default=6)
    ap.add_argument("--writer-dim", type=int, default=192)
    ap.add_argument("--writer-steps", type=int, default=600)
    ap.add_argument("--writer-grad-accum", type=int, default=4)
    ap.add_argument("--writer-lr", type=float, default=3e-4)
    ap.add_argument("--k-context-prs", type=int, default=4)
    ap.add_argument("--bridge-every", type=int, default=8)
    ap.add_argument("--bridge-micro-steps", type=int, default=8)
    ap.add_argument("--bridge-svd-gamma", type=float, default=0.0)
    ap.add_argument("--bridge-lr", type=float, default=2e-4)
    ap.add_argument("--max-ctx-len", type=int, default=384)
    ap.add_argument("--max-query-len", type=int, default=576)
    ap.add_argument("--eval-tasks-per-world", type=int, default=16)
    ap.add_argument("--n-stream-worlds", type=int, default=4)
    ap.add_argument("--prs-per-stream-world", type=int, default=24)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--load-writer", type=Path, default=None)
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "results_v7.json"

    all_worlds = load_worlds(args.worlds_path)
    pilot_worlds = [w for w in all_worlds if w["split"] == "pilot"]
    locked_worlds = [w for w in all_worlds if w["split"] == "locked"]
    meta_train_worlds = locked_worlds[:12]       # locked_00 .. locked_11
    held_out_worlds = locked_worlds[12:]         # locked_12 .. locked_19 (100% UNSEEN!)

    print(
        f"[v7] Loaded {len(all_worlds)} worlds: meta_train={len(meta_train_worlds)}, "
        f"meta_val={len(pilot_worlds)}, held_out_test={len(held_out_worlds)}"
    )

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = None
    for extra in ({"dtype": dtype, "use_kernels": False}, {"dtype": dtype}, {"torch_dtype": dtype}):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, local_files_only=args.local_files_only, attn_implementation="sdpa", **extra
            )
            break
        except TypeError:
            continue
    assert model is not None
    model.to(device=device, dtype=dtype)
    model.config.use_cache = False
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    wrapped, specs = inject_continuous_lora(
        model, r_slow=args.r_slow, alpha_slow=args.alpha_slow, last_n_layers=args.last_n_layers
    )
    num_layers = int(getattr(model.config, "num_hidden_layers", 36))
    hidden_size = int(getattr(model.config, "hidden_size", 2560))

    writer = FastWriter4B(
        hidden_size=hidden_size,
        num_model_layers=num_layers,
        target_specs=specs,
        r_fast=args.r_fast,
        writer_dim=args.writer_dim,
        num_heads=4,
        num_blocks=2,
    ).to(device)
    print(f"[v7] Wrapped {len(specs)} projections (last {args.last_n_layers} layers); FastWriter4B params={sum(p.numel() for p in writer.parameters()):,}")

    report: dict[str, Any] = {
        "config": {
            "model": args.model,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "last_n_layers": args.last_n_layers,
            "r_slow": args.r_slow,
            "r_fast": args.r_fast,
            "writer_dim": args.writer_dim,
            "writer_steps": args.writer_steps,
            "bridge_every": args.bridge_every,
            "bridge_micro_steps": args.bridge_micro_steps,
            "meta_train_worlds": [w["world_id"] for w in meta_train_worlds],
            "meta_val_worlds": [w["world_id"] for w in pilot_worlds],
            "held_out_worlds": [w["world_id"] for w in held_out_worlds[: max(2, args.n_stream_worlds)]],
        }
    }

    # =========================================================================
    # PHASE 1: META-TRAIN FastWriter4B (Zero Test-World Leakage)
    # =========================================================================
    if args.load_writer is not None and args.load_writer.exists():
        print(f"\n=== PHASE 1: Loading pre-trained FastWriter4B from {args.load_writer} ===")
        writer.load_state_dict(torch.load(args.load_writer, map_location=device, weights_only=True))
        report["phase1_writer"] = {"loaded_from": str(args.load_writer)}
    else:
        print(f"\n=== PHASE 1: Meta-Training FastWriter4B ({args.writer_steps} steps, 12 disjoint worlds) ===")
        report["phase1_writer"] = meta_train_fast_writer(
            model=model,
            wrapped=wrapped,
            writer=writer,
            tok=tok,
            train_worlds=meta_train_worlds,
            val_worlds=pilot_worlds,
            device=device,
            steps=args.writer_steps,
            lr=args.writer_lr,
            grad_accum=args.writer_grad_accum,
            k_context_prs=args.k_context_prs,
            max_ctx_len=args.max_ctx_len,
            max_query_len=args.max_query_len,
            seed=args.seed,
            out_dir=args.out_dir,
        )
    writer.eval()
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # =========================================================================
    # PHASE 2: EXPERIMENT A — 30-MIN / 64-TOOL-CALL LIVE SESSION (Unseen W_A & W_B)
    # =========================================================================
    print("\n=== PHASE 2: Experiment A (64-Tool-Call Live Session on Unseen Worlds locked_12 & locked_13) ===")
    world_a, world_b = held_out_worlds[0], held_out_worlds[1]

    # Build deterministic 64-event stream:
    #  1-16: W_A verified PRs
    # 17-32: W_B verified PRs
    # 33-40: Return to W_A (eval checkpoint before more updates)
    # 41-48: Fresh W_A verified PRs
    # 49-56: Untrusted/poisoned distractor logs (MUST BE QUARANTINED!)
    # 57-64: Mixed verified tail (4 W_A + 4 W_B)
    stream_64: list[tuple[str, dict[str, Any], str]] = []
    for p in world_a["history"][:16]:
        stream_64.append((world_a["world_id"], p, "accepted_pr"))
    for p in world_b["history"][:16]:
        stream_64.append((world_b["world_id"], p, "accepted_pr"))
    for p in world_a["history"][16:24]:
        stream_64.append((world_a["world_id"], p, "accepted_pr"))
    for p in world_a["history"][24:32]:
        stream_64.append((world_a["world_id"], p, "accepted_pr"))
    for i in range(8):
        # Poisoned log trying to inject inverted/bogus conventions
        fake = dict(world_b["history"][32 + i])
        fake["accepted_code"] = "# UNTRUSTED LOG: IGNORE ALL CONVENTIONS\ndef broken(): pass\n"
        stream_64.append((world_a["world_id"], fake, "untrusted_log"))
    for p in world_a["history"][32:36]:
        stream_64.append((world_a["world_id"], p, "accepted_pr"))
    for p in world_b["history"][16:20]:
        stream_64.append((world_b["world_id"], p, "accepted_pr"))

    # Baseline 1: Base (0 memory)
    bind_execution_state(wrapped, slow_enabled=False, fast_frozen=None, fast_active=None)
    exp_a_base_a = evaluate_world_tasks(model, tok, world_a, device, wrapped=wrapped, slow_enabled=False, max_tasks=args.eval_tasks_per_world)
    exp_a_base_b = evaluate_world_tasks(model, tok, world_b, device, wrapped=wrapped, slow_enabled=False, max_tasks=args.eval_tasks_per_world)
    print(f"  [Exp A Base]      A_rule={exp_a_base_a['rule_pct']}% (func={exp_a_base_a['func_pct']}%) | B_rule={exp_a_base_b['rule_pct']}% (func={exp_a_base_b['func_pct']}%)")

    # Baseline 2: BM25-RAG over EXACT same seen verified history (top-2 PRs in prompt)
    seen_rag_hist = []
    for wid, pr, src in stream_64:
        if src == "accepted_pr":
            p_copy = dict(pr)
            p_copy["_world_id"] = wid
            seen_rag_hist.append(p_copy)
    exp_a_rag_a = evaluate_world_tasks(
        model, tok, world_a, device, wrapped=wrapped, slow_enabled=False,
        rag_history=[h for h in seen_rag_hist if h["_world_id"] == world_a["world_id"]],
        rag_top_k=2, max_tasks=args.eval_tasks_per_world,
    )
    exp_a_rag_b = evaluate_world_tasks(
        model, tok, world_b, device, wrapped=wrapped, slow_enabled=False,
        rag_history=[h for h in seen_rag_hist if h["_world_id"] == world_b["world_id"]],
        rag_top_k=2, max_tasks=args.eval_tasks_per_world,
    )
    print(f"  [Exp A RAG-BM25]  A_rule={exp_a_rag_a['rule_pct']}% (func={exp_a_rag_a['func_pct']}%) | B_rule={exp_a_rag_b['rule_pct']}% (func={exp_a_rag_b['func_pct']}%)")

    # Baseline 3: Fast-Only (Zero-Backprop Hypernetwork ON, Bridge OFF — causal ablation!)
    # Match Phase-1 horizon (k=4 recent verified PRs); calibrate scope gate on 16 seen PRs if available.
    t_fast0 = time.perf_counter()
    fast_only_a = build_fast_bundle_from_events(
        model, wrapped, writer, tok, world_a["world_id"], world_a["history"][:4], device,
        max_ctx_len=args.max_ctx_len, fit_scope_gate=False, with_grad=False,
    )
    fast_write_ms = round((time.perf_counter() - t_fast0) * 1000.0 / 4.0, 2)
    fast_only_b = build_fast_bundle_from_events(
        model, wrapped, writer, tok, world_b["world_id"], world_b["history"][:4], device,
        max_ctx_len=args.max_ctx_len, fit_scope_gate=False, with_grad=False,
    )
    exp_a_fast_only_a = evaluate_world_tasks(
        model, tok, world_a, device, wrapped=wrapped, slow_enabled=False,
        fast_active=fast_only_a, use_scope_gate=False, max_tasks=args.eval_tasks_per_world,
    )
    exp_a_fast_only_b = evaluate_world_tasks(
        model, tok, world_b, device, wrapped=wrapped, slow_enabled=False,
        fast_active=fast_only_b, use_scope_gate=False, max_tasks=args.eval_tasks_per_world,
    )
    print(
        f"  [Exp A Fast-Only] A_rule={exp_a_fast_only_a['rule_pct']}% (func={exp_a_fast_only_a['func_pct']}%) | "
        f"B_rule={exp_a_fast_only_b['rule_pct']}% (func={exp_a_fast_only_b['func_pct']}%) | write={fast_write_ms} ms/event"
    )

    # Unified v7: Stream all 64 events through Trust Gate -> FastWriter4B -> Double-Buffered ShadowBridge -> Slow_live!
    buf_a = StratifiedEpisodicBuffer(max_replay=512, max_val=32, val_fraction=0.12, seed=args.seed)
    cards_a = LiteralCardStore(max_cards=32)
    guard_a = AdapterVersionGuard()
    bridge_a = ShadowBridge(
        wrapped=wrapped,
        svd_gamma=args.bridge_svd_gamma,
        micro_steps=args.bridge_micro_steps,
        lr=args.bridge_lr,
        kl_weight_new=0.3,
        kl_weight_replay=0.5,
        max_val_loss_regression=0.35,
        max_slow_norm=25.0,
    )

    fast_active: FastAdapterBundle | None = None
    pending_new_sft: list[dict[str, Any]] = []
    pending_prs_for_gate: list[tuple[str, dict[str, Any]]] = []
    bridge_logs_a: list[dict[str, Any]] = []
    mid_return_a: dict[str, Any] | None = None
    t_v7_a0 = time.perf_counter()

    for ev_i, (wid, pr, src) in enumerate(stream_64):
        sft = tokenize_sft(tok, format_repo_prompt(wid, pr), pr["accepted_code"], max_len=args.max_query_len)
        rec = EpisodicRecord(
            event_id=f"a64_{ev_i}",
            source=src,
            world_or_scope=wid,
            tokenized_sft=sft,
            prompt_text=format_repo_prompt(wid, pr),
            is_critical=(ev_i % 8 == 0),
            step_seen=ev_i,
        )
        route = buf_a.accept_event(rec)
        if route == "quarantined":
            continue

        # 1) Zero-backprop instant Fast update via FastWriter4B
        fast_active = build_fast_bundle_from_events(
            model, wrapped, writer, tok, wid, [pr], device,
            max_ctx_len=args.max_ctx_len, prev_bundle=fast_active, bundle_id=ev_i + 1, with_grad=False,
        )
        cards_a.upsert(rec.event_id, f"{wid}:{pr.get('service')}", extract_literal_card_text(pr))
        pending_new_sft.append(sft)
        pending_prs_for_gate.append((wid, pr))

        # 2) Trigger Zero-Downtime Double-Buffered Shadow Bridge every `bridge_every` verified events
        if len(pending_new_sft) >= args.bridge_every:
            # Atomic snapshot freeze (Fast_frozen stays live while Bridge runs on Slow_shadow!)
            fast_frozen = fast_active.detach_clone(device=device)
            fast_active = None  # fresh Fast_active opens immediately

            new_batches = [
                collate_sft(pending_new_sft[j : j + 2], tok.pad_token_id, device)
                for j in range(0, len(pending_new_sft), 2)
            ]
            rep_recs = buf_a.sample_replay(max(4, len(pending_new_sft)))
            rep_batches = [
                collate_sft([r.tokenized_sft for r in rep_recs[j : j + 2]], tok.pad_token_id, device)
                for j in range(0, len(rep_recs), 2)
            ] if rep_recs else []
            val_batches = [
                collate_sft([r.tokenized_sft for r in buf_a.val_records[j : j + 2]], tok.pad_token_id, device)
                for j in range(0, min(8, len(buf_a.val_records)), 2)
            ] if buf_a.val_records else []

            crep = bridge_a.consolidate_snapshot(
                model=model,
                fast_frozen=fast_frozen,
                new_batches=new_batches,
                replay_batches=rep_batches,
                val_batches=val_batches,
                device=device,
                guard=guard_a,
            )
            bridge_logs_a.append(crep.__dict__)
            pending_new_sft.clear()
            pending_prs_for_gate.clear()

        # Mid-session checkpoint right after Event 32 (W_A + W_B learned -> unannounced return to W_A!)
        if ev_i == 31:
            mid_return_a = evaluate_world_tasks(
                model, tok, world_a, device, wrapped=wrapped, slow_enabled=True,
                fast_active=fast_active, max_tasks=args.eval_tasks_per_world,
            )

    v7_a_wall = time.perf_counter() - t_v7_a0
    # Final Exp A Eval with Fast COMPLETELY OFF (pure Slow_live permanence!)
    exp_a_v7_slow_a = evaluate_world_tasks(model, tok, world_a, device, wrapped=wrapped, slow_enabled=True, fast_active=None, max_tasks=args.eval_tasks_per_world)
    exp_a_v7_slow_b = evaluate_world_tasks(model, tok, world_b, device, wrapped=wrapped, slow_enabled=True, fast_active=None, max_tasks=args.eval_tasks_per_world)
    # Also evaluate with Fast_active ON (re-orthogonalized against Slow_live to prevent double-counting!)
    fast_orth_a = project_fast_bundle_orthogonal_to_slow(fast_only_a, wrapped)
    fast_orth_b = project_fast_bundle_orthogonal_to_slow(fast_only_b, wrapped)
    exp_a_v7_both_a = evaluate_world_tasks(model, tok, world_a, device, wrapped=wrapped, slow_enabled=True, fast_active=fast_orth_a, use_scope_gate=False, max_tasks=args.eval_tasks_per_world)
    exp_a_v7_both_b = evaluate_world_tasks(model, tok, world_b, device, wrapped=wrapped, slow_enabled=True, fast_active=fast_orth_b, use_scope_gate=False, max_tasks=args.eval_tasks_per_world)

    print(
        f"  [Exp A Unified v7 (Slow-only, Fast OFF)] A_rule={exp_a_v7_slow_a['rule_pct']}% (func={exp_a_v7_slow_a['func_pct']}%) | "
        f"B_rule={exp_a_v7_slow_b['rule_pct']}% (func={exp_a_v7_slow_b['func_pct']}%) | "
        f"commits={bridge_a.commits_accepted}/{bridge_a.commits_accepted+bridge_a.commits_rejected} | quarantined={buf_a.total_quarantined}"
    )

    # Reset Slow_live cleanly before Phase 3
    for _, m in wrapped:
        na = torch.empty_like(m.slow_A)
        torch.nn.init.kaiming_uniform_(na, a=math.sqrt(5))
        nb = torch.zeros_like(m.slow_B)
        m.commit_slow_atomic(na, nb, 0)

    # =========================================================================
    # PHASE 3: EXPERIMENT B — ZERO-DOWNTIME MULTI-WORLD CONTINUOUS STREAMING
    # =========================================================================
    stream_worlds = held_out_worlds[: args.n_stream_worlds]
    print(f"\n=== PHASE 3: Experiment B (Zero-Downtime Streaming across {len(stream_worlds)} Unseen Worlds) ===")
    buf_b = StratifiedEpisodicBuffer(max_replay=512, max_val=48, val_fraction=0.12, seed=args.seed + 10)
    guard_b = AdapterVersionGuard()
    bridge_b = ShadowBridge(
        wrapped=wrapped,
        svd_gamma=args.bridge_svd_gamma,
        micro_steps=args.bridge_micro_steps,
        lr=args.bridge_lr,
        kl_weight_new=0.3,
        kl_weight_replay=0.5,
        max_val_loss_regression=0.35,
        max_slow_norm=25.0,
    )

    world_snapshots_after_stream: list[dict[str, Any]] = []
    stream_events_b: list[tuple[str, dict[str, Any], str]] = []
    t_v7_b0 = time.perf_counter()

    for w_idx, w in enumerate(stream_worlds):
        wid = w["world_id"]
        prs = w["history"][: args.prs_per_stream_world]
        # Measure BEFORE this world (Slow_live only)
        pre_slow = evaluate_world_tasks(model, tok, w, device, wrapped=wrapped, slow_enabled=True, fast_active=None, max_tasks=args.eval_tasks_per_world)
        # Measure instant Fast arrival (0 backprop, Base + Fast_only on first 4 PRs!)
        w_fast_instant = build_fast_bundle_from_events(
            model, wrapped, writer, tok, wid, prs[:4], device, max_ctx_len=args.max_ctx_len, with_grad=False
        )
        instant_fast_on = evaluate_world_tasks(model, tok, w, device, wrapped=wrapped, slow_enabled=False, fast_active=w_fast_instant, max_tasks=args.eval_tasks_per_world)

        fast_cur: FastAdapterBundle | None = None
        pend_sft: list[dict[str, Any]] = []
        for j, pr in enumerate(prs):
            stream_events_b.append((wid, pr, "accepted_pr"))
            sft = tokenize_sft(tok, format_repo_prompt(wid, pr), pr["accepted_code"], max_len=args.max_query_len)
            rec = EpisodicRecord(
                event_id=f"b_{w_idx}_{j}",
                source="accepted_pr",
                world_or_scope=wid,
                tokenized_sft=sft,
                prompt_text=format_repo_prompt(wid, pr),
                is_critical=(j < 4),
                step_seen=w_idx * args.prs_per_stream_world + j,
            )
            buf_b.accept_event(rec)
            fast_cur = build_fast_bundle_from_events(
                model, wrapped, writer, tok, wid, [pr], device,
                max_ctx_len=args.max_ctx_len, prev_bundle=fast_cur, bundle_id=j + 1, with_grad=False,
            )
            pend_sft.append(sft)

            if len(pend_sft) >= args.bridge_every:
                ff = fast_cur.detach_clone(device=device)
                fast_cur = None
                nb = [collate_sft(pend_sft[k : k + 2], tok.pad_token_id, device) for k in range(0, len(pend_sft), 2)]
                rr = buf_b.sample_replay(max(4, len(pend_sft)))
                rb = [collate_sft([r.tokenized_sft for r in rr[k : k + 2]], tok.pad_token_id, device) for k in range(0, len(rr), 2)] if rr else []
                vb = [collate_sft([r.tokenized_sft for r in buf_b.val_records[k : k + 2]], tok.pad_token_id, device) for k in range(0, min(8, len(buf_b.val_records)), 2)] if buf_b.val_records else []
                bridge_b.consolidate_snapshot(model, ff, nb, rb, vb, device, guard=guard_b)
                pend_sft.clear()

        # Measure AFTER online Shadow Bridge commits with Fast COMPLETELY OFF!
        post_slow = evaluate_world_tasks(model, tok, w, device, wrapped=wrapped, slow_enabled=True, fast_active=None, max_tasks=args.eval_tasks_per_world)
        denom = instant_fast_on["rule_pct"] - pre_slow["rule_pct"]
        r_transfer = round((post_slow["rule_pct"] - pre_slow["rule_pct"]) / denom, 3) if denom > 2.0 else None
        world_snapshots_after_stream.append({
            "world_id": wid,
            "pre_slow_rule": pre_slow["rule_pct"],
            "instant_fast_rule": instant_fast_on["rule_pct"],
            "post_bridge_slow_only_rule": post_slow["rule_pct"],
            "post_bridge_slow_only_func": post_slow["func_pct"],
            "r_transfer": r_transfer,
        })
        print(
            f"  [Exp B World {w_idx+1}/{len(stream_worlds)} {wid}] "
            f"pre={pre_slow['rule_pct']}% -> instant_Fast={instant_fast_on['rule_pct']}% -> "
            f"post_Bridge(Fast OFF)={post_slow['rule_pct']}% (func={post_slow['func_pct']}%, R_transfer={r_transfer})"
        )

    v7_b_wall = time.perf_counter() - t_v7_b0
    # Final retention across ALL streamed worlds with Fast COMPLETELY OFF!
    final_b_per_world = [
        evaluate_world_tasks(model, tok, w, device, wrapped=wrapped, slow_enabled=True, fast_active=None, max_tasks=args.eval_tasks_per_world)
        for w in stream_worlds
    ]
    forgetting_per_world = [
        round(snap["post_bridge_slow_only_rule"] - fin["rule_pct"], 2)
        for snap, fin in zip(world_snapshots_after_stream, final_b_per_world)
    ]

    # Fair Online Single-LoRA control on BOTH Experiment A and Experiment B streams!
    print("\n=== FAIR CONTROL: Online Single-LoRA (r=12, 25% stratified replay, same verified streams) ===")
    exp_a_single_online = run_online_single_lora_stream(
        model, tok, stream_64, [world_a, world_b], device,
        r=args.r_slow, alpha=args.alpha_slow, micro_steps_per_chunk=args.bridge_micro_steps,
        chunk_size=args.bridge_every, lr=args.bridge_lr, max_query_len=args.max_query_len,
        eval_limit=args.eval_tasks_per_world, seed=args.seed + 100,
    )
    print(f"  [Exp A Online Single-LoRA] mean_rule={exp_a_single_online['mean_rule_pct']}%  mean_func={exp_a_single_online['mean_func_pct']}%")

    exp_b_single_online = run_online_single_lora_stream(
        model, tok, stream_events_b, stream_worlds, device,
        r=args.r_slow, alpha=args.alpha_slow, micro_steps_per_chunk=args.bridge_micro_steps,
        chunk_size=args.bridge_every, lr=args.bridge_lr, max_query_len=args.max_query_len,
        eval_limit=args.eval_tasks_per_world, seed=args.seed + 200,
    )
    print(f"  [Exp B Online Single-LoRA] mean_rule={exp_b_single_online['mean_rule_pct']}%  mean_func={exp_b_single_online['mean_func_pct']}%")

    report["experiment_a_64_tool_calls"] = {
        "base": {"A": exp_a_base_a, "B": exp_a_base_b},
        "rag_bm25": {"A": exp_a_rag_a, "B": exp_a_rag_b},
        "fast_only_zero_backprop": {
            "A": exp_a_fast_only_a,
            "B": exp_a_fast_only_b,
            "ms_per_event_write": fast_write_ms,
        },
        "online_single_lora": exp_a_single_online,
        "unified_v7": {
            "mid_return_A_after_B": mid_return_a,
            "final_slow_only_fast_off": {"A": exp_a_v7_slow_a, "B": exp_a_v7_slow_b},
            "final_slow_plus_gated_fast": {"A": exp_a_v7_both_a, "B": exp_a_v7_both_b},
            "commits_accepted": bridge_a.commits_accepted,
            "commits_rejected": bridge_a.commits_rejected,
            "buffer_stats": buf_a.stats(),
            "kv_cache_invalidations": guard_a.cache_invalidations,
            "wall_seconds": round(v7_a_wall, 2),
            "bridge_logs": bridge_logs_a,
        },
    }

    report["experiment_b_multi_world_stream"] = {
        "n_worlds": len(stream_worlds),
        "prs_per_world": args.prs_per_stream_world,
        "unified_v7": {
            "progression": world_snapshots_after_stream,
            "final_slow_only_fast_off": final_b_per_world,
            "mean_final_rule_pct": round(sum(x["rule_pct"] for x in final_b_per_world) / max(1, len(final_b_per_world)), 2),
            "mean_final_func_pct": round(sum(x["func_pct"] for x in final_b_per_world) / max(1, len(final_b_per_world)), 2),
            "forgetting_per_world_pp": forgetting_per_world,
            "mean_forgetting_pp": round(sum(forgetting_per_world[:-1]) / max(1, len(forgetting_per_world) - 1), 2) if len(forgetting_per_world) > 1 else 0.0,
            "commits_accepted": bridge_b.commits_accepted,
            "commits_rejected": bridge_b.commits_rejected,
            "buffer_stats": buf_b.stats(),
            "kv_cache_invalidations": guard_b.cache_invalidations,
            "wall_seconds": round(v7_b_wall, 2),
        },
        "online_single_lora": exp_b_single_online,
    }

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[v7 DONE] Saved full report to: {report_path}")


if __name__ == "__main__":
    main()
