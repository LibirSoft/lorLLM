#!/usr/bin/env python3
"""DCM v2 Kill-Switch Ceiling Benchmark on Qwen/Qwen3-8B (RTX 5090 bf16).

Evaluates 7 arms across independent Python Repo Worlds (2 pilot + 20 locked):
  1. zero_shot         (task prompt only, ~150 tok)
  2. dense_rag         (question-only bge-small-en-v1.5 top-6 same-repo PRs, ~3.3K tok)
  3. auto_claude_md    (Qwen3-8B-distilled style guide from 20 balanced PRs, ~1.2K tok)
  4. full_prompt       (largest balanced PR history window up to ~28K tok, 0 truncation)
  5. oracle_claude_md  (ground-truth 34-rule CLAUDE.md ceiling, ~900 tok)
  6. per_world_lora    (standard LoRA r=32 SFT on 120 accepted PRs; 0 context tokens at inference!)
  7. wrong_repo_lora   (causal swap: previous world's LoRA applied to current world's tasks)

100% deterministic evaluation: Python AST checker (16 simultaneous conventions per task)
+ isolated executable functional unit tests (3 per task). Zero LLM-as-a-judge!

Usage:
  python eval_dcm_v2_killswitch_8b.py --split pilot
  python eval_dcm_v2_killswitch_8b.py --split locked
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/libir/Desktop/lor/src")

from dcm.v2_conventions import (
    ALL_RULES,
    DOMAIN_RULES,
    DOMAINS,
    GLOBAL_RULES,
    LAYER_RULES,
    PARTIAL_SLICES,
    SERVICE_RULES,
    TRAIN_SL_PAIRS,
    check_conventions_ast,
    evaluate_functional_tests,
    extract_python_code,
)

MODEL_ID = "Qwen/Qwen3-8B"
EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"
WORLDS_PATH = Path("/home/libir/Desktop/lor/data/dcm_v2_conventions/worlds_22.jsonl")
OUT_DIR = Path("/home/libir/Desktop/lor/runs/dcm_v2_killswitch_8b")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

SYSTEM_MSG = (
    "You are a senior Python engineer working in a repository with strict house coding conventions. "
    "Output ONLY a single valid, self-contained Python module implementing the requested function. "
    "Do not include explanations or markdown prose outside the code."
)


# ---------------------------------------------------------------------------
# Pure-PyTorch Toggleable LoRA Wrapper (0 external deps, instant reset!)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.scaling = alpha / float(r)
        self.enabled = False
        in_f = base.in_features
        out_f = base.out_features
        dev = base.weight.device
        # Keep LoRA params in fp32 for rock-solid AdamW stability; cast in forward
        self.lora_A = nn.Parameter(torch.empty((r, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, r), device=dev, dtype=torch.float32))
        self.reset_lora()

    def reset_lora(self) -> None:
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.lora_B.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        # Compute low-rank delta in input dtype (bf16)
        a = self.lora_A.to(dtype=x.dtype)
        b = self.lora_B.to(dtype=x.dtype)
        delta = F.linear(F.linear(x, a), b) * self.scaling
        return out + delta


TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def attach_lora(model: nn.Module, r: int = 32, alpha: float = 64.0) -> list[LoRALinear]:
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers: list[LoRALinear] = []
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in TARGET_MODULES and isinstance(child, nn.Linear):
                w = LoRALinear(child, r=r, alpha=alpha)
                setattr(mod, child_name, w)
                wrappers.append(w)
    return wrappers


def set_lora_enabled(wrappers: list[LoRALinear], enabled: bool) -> None:
    for w in wrappers:
        w.enabled = enabled


def reset_all_lora(wrappers: list[LoRALinear]) -> None:
    for w in wrappers:
        w.reset_lora()


def export_lora_cpu(wrappers: list[LoRALinear]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(w.lora_A.detach().cpu().clone(), w.lora_B.detach().cpu().clone()) for w in wrappers]


def import_lora_cpu(wrappers: list[LoRALinear], state: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    with torch.no_grad():
        for w, (a, b) in zip(wrappers, state):
            w.lora_A.copy_(a.to(w.lora_A.device))
            w.lora_B.copy_(b.to(w.lora_B.device))


# ---------------------------------------------------------------------------
# Prompting & Batched Generation Helpers
# ---------------------------------------------------------------------------
def build_chat_prompt(tok: Any, sys_msg: str, user_msg: str) -> str:
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]
    return tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@torch.no_grad()
def batch_generate_code(
    model: Any,
    tok: Any,
    prompts: list[str],
    max_new_tokens: int = 440,
    batch_size: int = 8,
    max_input_tokens: int = 32768,
) -> tuple[list[str], list[int]]:
    prev_side = tok.padding_side
    tok.padding_side = "left"
    outputs: list[str] = []
    prompt_lens: list[int] = []

    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tok(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_tokens,
        ).to(model.device)
        in_len = int(enc["input_ids"].shape[1])
        attn_lens = enc["attention_mask"].sum(dim=1).cpu().tolist()
        prompt_lens.extend(int(x) for x in attn_lens)

        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        for i in range(len(batch)):
            gen_ids = out[i, in_len:]
            outputs.append(tok.decode(gen_ids, skip_special_tokens=True).strip())
        del enc, out
        torch.cuda.empty_cache()

    tok.padding_side = prev_side
    return outputs, prompt_lens


@torch.no_grad()
def generate_with_shared_prefix(
    model: Any,
    tok: Any,
    sys_msg: str,
    shared_prefix_body: str,
    task_prompts: list[str],
    max_new_tokens: int = 440,
    chunk_size: int = 4096,
) -> tuple[list[str], list[int]]:
    """Chunk-prefill a long shared prefix ONCE (~22K tok, <1 GiB activation VRAM!),
    then greedy-decode all 16 tasks by cropping the KV cache back to prefix_len."""
    sentinel = "<<<DCM_V2_TASK_SENTINEL>>>"
    full_tpl = build_chat_prompt(tok, sys_msg, shared_prefix_body + "\n\n### New Task to Implement\n" + sentinel)
    prefix_str, tail_after = full_tpl.split(sentinel, 1)

    prefix_ids = tok(prefix_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    prefix_len = int(prefix_ids.shape[1])

    pkv = None
    for start in range(0, prefix_len, chunk_size):
        chunk = prefix_ids[:, start : start + chunk_size]
        base_out = model.model(input_ids=chunk, past_key_values=pkv, use_cache=True)
        pkv = base_out.past_key_values
        del base_out, chunk
    torch.cuda.empty_cache()

    eos_ids = {int(tok.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    outputs: list[str] = []
    prompt_lens: list[int] = []

    for tp in task_prompts:
        suffix_str = tp + tail_after
        suffix_ids = tok(suffix_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        tot_len = prefix_len + int(suffix_ids.shape[1])
        prompt_lens.append(tot_len)

        cur_len = pkv.get_seq_length()
        if cur_len > prefix_len:
            pkv.crop(-(cur_len - prefix_len))

        out = model(input_ids=suffix_ids, past_key_values=pkv, use_cache=True, logits_to_keep=1)
        next_tok = int(torch.argmax(out.logits[0, -1, :]).item())
        del suffix_ids, out

        gen_ids: list[int] = []
        for _ in range(max_new_tokens):
            if next_tok in eos_ids:
                break
            gen_ids.append(next_tok)
            step_in = torch.tensor([[next_tok]], dtype=torch.long, device=model.device)
            out = model(input_ids=step_in, past_key_values=pkv, use_cache=True, logits_to_keep=1)
            next_tok = int(torch.argmax(out.logits[0, -1, :]).item())
            del step_in, out

        outputs.append(tok.decode(gen_ids, skip_special_tokens=True).strip())

    del prefix_ids, pkv
    torch.cuda.empty_cache()
    return outputs, prompt_lens


# ---------------------------------------------------------------------------
# CPU Dense Retrieval Precomputation (bge-small-en-v1.5, Question-Only!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def precompute_dense_top_k(
    worlds: list[dict[str, Any]],
    top_k: int = 6,
    cache_path: Path | None = None,
) -> dict[str, dict[str, list[int]]]:
    if cache_path and cache_path.exists():
        print(f"[retrieval] Loaded cached top-{top_k} from {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print(f"[retrieval] Loading {EMBED_MODEL_ID} on CPU...", flush=True)
    emb_tok = AutoTokenizer.from_pretrained(EMBED_MODEL_ID, local_files_only=True)
    emb_model = AutoModel.from_pretrained(EMBED_MODEL_ID, local_files_only=True)
    emb_model.eval()

    def embed(texts: list[str], bs: int = 64, max_len: int = 256) -> np.ndarray:
        vecs = []
        for s in range(0, len(texts), bs):
            enc = emb_tok(texts[s : s + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            out = emb_model(**enc)
            cls = F.normalize(out.last_hidden_state[:, 0], p=2, dim=1)
            vecs.append(cls.cpu().numpy())
        return np.vstack(vecs)

    result: dict[str, dict[str, list[int]]] = {}
    for w in worlds:
        wid = w["world_id"]
        doc_texts = [f"{h['task_prompt']}\n\n{h['accepted_code']}" for h in w["history"]]
        q_texts = [BGE_QUERY_PREFIX + t["task_prompt"] for t in w["test_tasks"]]
        d_vecs = embed(doc_texts, bs=64, max_len=256)
        q_vecs = embed(q_texts, bs=16, max_len=160)
        sims = q_vecs @ d_vecs.T
        w_map: dict[str, list[int]] = {}
        for ti, t in enumerate(w["test_tasks"]):
            ranked = sorted(range(len(doc_texts)), key=lambda i: (-float(sims[ti, i]), i))
            w_map[t["func_name"]] = ranked[:top_k]
        result[wid] = w_map

    del emb_model, emb_tok
    gc.collect()
    if cache_path:
        cache_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[retrieval] Precomputed top-{top_k} for {len(worlds)} worlds in {time.perf_counter()-t0:.1f}s", flush=True)
    return result


# ---------------------------------------------------------------------------
# Auto-CLAUDE.md Distillation (32 balanced partial PRs: 2 per domain x slice!)
# ---------------------------------------------------------------------------
def distill_auto_claude_md(model: Any, tok: Any, world: dict[str, Any]) -> str:
    if world.get("mode") == "2axis_compositional":
        # Pick 3 balanced complete PRs from EVERY train (service, layer) pair (8x3 = 24 PRs = ~10K tokens, 0 truncation!)
        by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for h in world["history"]:
            by_pair[h["pair"]].append(h)
        blocks = []
        for svc, lay in TRAIN_SL_PAIRS:
            pk = f"{svc}__{lay}"
            for idx, ex in enumerate(by_pair[pk][:3]):
                blocks.append(f"### Example (Service: `{svc}` | Layer: `{lay}` #{idx+1})\n```python\n{ex['accepted_code'].strip()}\n```")
        sys_msg = (
            "You are a principal software architect reverse-engineering a repository's exact 2-axis coding conventions "
            "purely from accepted PR code examples. Be exhaustive and precise."
        )
        user_msg = (
            "Analyze these 24 accepted Python modules from our repository (3 each across 8 `(Service, Layer)` pairs). "
            "In this repository, 8 conventions depend purely on `Service` (`billing`, `analytics`, `ingest`, `audit`) "
            "and 8 orthogonal conventions depend purely on `Layer` (`public_api`, `worker`, `admin`, `sdk`).\n"
            "Factorize the two axes and write a concise, exhaustive `CLAUDE.md` style guide listing:\n"
            "1. For EACH `Service` (`billing`, `analytics`, `ingest`, `audit`): exact conventions for keyword-only `*` args, "
            "`raise ValueError` vs `assert`, error message prefix (`[INVALID] ` vs `ERR_INPUT: `), null check (`is None or len == 0` vs `if not`), "
            "wrapper dict keys (`status/data` vs `ok/result`), `payload = ...; return payload` vs inline `return`, rounding precision (2 vs 4), and `logging`.\n"
            "2. For EACH `Layer` (`public_api`, `worker`, `admin`, `sdk`): exact conventions for `from __future__ import annotations`, "
            "PEP 585 lowercase vs `typing.List/Dict`, `__all__`, Google vs NumPy docstrings, f-strings vs `.format()`, "
            "list comprehensions vs explicit `for/append`, module-level UPPER_CASE constants, and private `_extract_*` helpers.\n\n"
            + "\n\n".join(blocks)
            + "\n\nWrite ONLY the `CLAUDE.md` style guide:"
        )
        prompt = build_chat_prompt(tok, sys_msg, user_msg)
        outs, _ = batch_generate_code(model, tok, [prompt], max_new_tokens=1200, batch_size=1, max_input_tokens=16384)
        return outs[0]

    # Pick 2 balanced examples from EVERY (domain, slice) bucket (4x4x2 = 32 PRs = ~6K tokens, zero truncation!)
    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for h in world["history"]:
        by_bucket[(h["domain"], h.get("slice", "full"))].append(h)

    blocks = []
    for dom in DOMAINS:
        for sl in PARTIAL_SLICES:
            for idx, ex in enumerate(by_bucket[(dom, sl)][:2]):
                blocks.append(f"### Example ({dom} / {sl} #{idx+1})\n```python\n{ex['accepted_code'].strip()}\n```")

    sys_msg = (
        "You are a principal software architect reverse-engineering a repository's exact coding conventions "
        "purely from focused partial PR snippets. Be exhaustive and precise."
    )
    user_msg = (
        "Analyze these 32 accepted Python PR snippets from our repository (2 per concern slice across all 4 domains "
        "`billing`, `analytics`, `ingest`, and `audit`). Each PR shows only one focused concern (validation, telemetry/formatting, "
        "numeric computation, or module header/response envelope).\n"
        "Write a concise, exhaustive `CLAUDE.md` style guide capturing:\n"
        "1. ALL global coding conventions shared across every domain (imports, `__future__`, `__all__`, "
        "typing syntax, docstrings, constants, private helper decomposition, null checks, error prefixes, "
        "list building style, string formatting).\n"
        "2. ALL domain-specific conventions that differ across `billing`, `analytics`, `ingest`, and `audit` "
        "(keyword-only args `*`, raise vs assert validation, return dict wrapper keys, rounding precision, "
        "logging usage, `payload = ...; return payload` vs inline `return {...}`).\n\n"
        + "\n\n".join(blocks)
        + "\n\nWrite ONLY the `CLAUDE.md` style guide:"
    )
    prompt = build_chat_prompt(tok, sys_msg, user_msg)
    outs, _ = batch_generate_code(model, tok, [prompt], max_new_tokens=950, batch_size=1, max_input_tokens=16384)
    return outs[0]


# ---------------------------------------------------------------------------
# Per-World LoRA SFT (120 accepted PRs, assistant-only masked CE loss!)
# ---------------------------------------------------------------------------
def train_world_lora(
    model: Any,
    tok: Any,
    wrappers: list[LoRALinear],
    world: dict[str, Any],
    epochs: int = 3,
    lr: float = 2e-4,
    grad_accum: int = 4,
    batch_size: int = 2,
    seed: int = 42,
) -> dict[str, float]:
    t0 = time.perf_counter()
    reset_all_lora(wrappers)
    set_lora_enabled(wrappers, True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    # Tokenize all 120 (prompt -> accepted_code) pairs with assistant-only loss mask
    examples: list[tuple[list[int], list[int]]] = []
    eos_id = tok.eos_token_id
    for h in world["history"]:
        prompt_str = build_chat_prompt(tok, SYSTEM_MSG, h["task_prompt"])
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        a_ids = tok.encode(h["accepted_code"], add_special_tokens=False) + [eos_id]
        input_ids = p_ids + a_ids
        labels = [-100] * len(p_ids) + a_ids
        examples.append((input_ids, labels))

    params = [p for w in wrappers for p in (w.lora_A, w.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = math.ceil((len(examples) * epochs) / (batch_size * grad_accum))
    warmup_steps = max(2, int(0.1 * total_steps))

    rng = random.Random(seed)
    step_idx = 0
    losses: list[float] = []
    pad_id = tok.pad_token_id

    opt.zero_grad(set_to_none=True)
    micro = 0
    for ep in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            max_l = max(len(examples[i][0]) for i in batch_idx)
            in_batch = torch.full((len(batch_idx), max_l), pad_id, dtype=torch.long, device=model.device)
            am_batch = torch.zeros((len(batch_idx), max_l), dtype=torch.long, device=model.device)
            lb_batch = torch.full((len(batch_idx), max_l), -100, dtype=torch.long, device=model.device)
            for bi, idx in enumerate(batch_idx):
                ids, lbs = examples[idx]
                L = len(ids)
                in_batch[bi, :L] = torch.tensor(ids, dtype=torch.long)
                am_batch[bi, :L] = 1
                lb_batch[bi, :L] = torch.tensor(lbs, dtype=torch.long)

            out = model(input_ids=in_batch, attention_mask=am_batch, labels=lb_batch, use_cache=False)
            loss = out.loss / grad_accum
            loss.backward()
            losses.append(float(out.loss.detach().cpu()))
            del in_batch, am_batch, lb_batch, out, loss
            micro += 1

            if micro % grad_accum == 0 or (ep == epochs - 1 and start + batch_size >= len(order)):
                step_idx += 1
                if step_idx <= warmup_steps:
                    cur_lr = lr * (step_idx / warmup_steps)
                else:
                    prog = (step_idx - warmup_steps) / max(1, total_steps - warmup_steps)
                    cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

    model.gradient_checkpointing_disable()
    model.eval()
    del opt
    torch.cuda.empty_cache()
    return {
        "train_seconds": round(time.perf_counter() - t0, 1),
        "first_10_loss": round(sum(losses[:10]) / max(1, len(losses[:10])), 4),
        "last_10_loss": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 4),
    }


# ---------------------------------------------------------------------------
# Evaluation Scoring & Paired Bootstrap
# ---------------------------------------------------------------------------
def evaluate_arm_outputs(
    world_id: str,
    arm: str,
    test_tasks: list[dict[str, Any]],
    raw_outputs: list[str],
    prompt_tokens: list[int],
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for task, raw, ptok in zip(test_tasks, raw_outputs, prompt_tokens):
        code = extract_python_code(raw)
        ast_res = check_conventions_ast(code, task["func_name"], task["target_rules"])
        fn_res = evaluate_functional_tests(code, task["func_name"], task["arg2_name"], task["test_cases"])
        g_pass = sum(1 for r in GLOBAL_RULES if ast_res["rule_pass"][r]) / len(GLOBAL_RULES)
        d_pass = sum(1 for r in DOMAIN_RULES if ast_res["rule_pass"][r]) / len(DOMAIN_RULES)
        recs.append({
            "world_id": world_id,
            "arm": arm,
            "domain": task["domain"],
            "func_name": task["func_name"],
            "prompt_tokens": ptok,
            "parse_ok": ast_res["parse_ok"],
            "func_pass": fn_res["all_tests_passed"],
            "rule_acc": ast_res["n_passed"] / ast_res["n_total"],
            "global_rule_acc": g_pass,
            "domain_rule_acc": d_pass,
            "all_rules_pass": ast_res["all_passed"],
            "strict_ship_pass": ast_res["all_passed"] and fn_res["all_tests_passed"],
            "rule_pass": ast_res["rule_pass"],
            "func_error": fn_res["error"],
            "ast_error": ast_res["error"],
        })
    return recs


def summarize_arm(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(records))
    per_rule = {
        r: round(100.0 * sum(1 for x in records if x["rule_pass"][r]) / n, 1)
        for r in ALL_RULES
    }
    return {
        "n_tasks": len(records),
        "avg_prompt_tokens": round(sum(x["prompt_tokens"] for x in records) / n, 1),
        "parse_ok_pct": round(100.0 * sum(1 for x in records if x["parse_ok"]) / n, 2),
        "func_pass_pct": round(100.0 * sum(1 for x in records if x["func_pass"]) / n, 2),
        "per_rule_macro_pct": round(100.0 * sum(x["rule_acc"] for x in records) / n, 2),
        "global_rule_acc_pct": round(100.0 * sum(x["global_rule_acc"] for x in records) / n, 2),
        "domain_rule_acc_pct": round(100.0 * sum(x["domain_rule_acc"] for x in records) / n, 2),
        "strict_all_rules_pct": round(100.0 * sum(1 for x in records if x["all_rules_pass"]) / n, 2),
        "strict_ship_pass_pct": round(100.0 * sum(1 for x in records if x["strict_ship_pass"]) / n, 2),
        "per_rule_breakdown_pct": per_rule,
    }


def paired_bootstrap_ci(vals_a: list[float], vals_b: list[float], n_boot: int = 5000, seed: int = 42) -> dict[str, float]:
    rng = random.Random(seed)
    n = len(vals_a)
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    obs = sum(diffs) / max(1, n)
    boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    p_le = sum(1 for x in boots if x <= 0.0) / n_boot
    p_ge = sum(1 for x in boots if x >= 0.0) / n_boot
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "diff_pp": round(obs * 100.0, 2),
        "ci95_lo_pp": round(lo * 100.0, 2),
        "ci95_hi_pp": round(hi * 100.0, 2),
        "p_value": round(p_val, 4),
    }


def build_full_prompt_history_block(world: dict[str, Any], max_per_bucket: int = 8) -> str:
    """Balanced raw PR window fitting cleanly inside 32K with 0 truncation."""
    if world.get("mode") == "2axis_compositional":
        # 6 PRs per train (service, layer) pair = 48 complete PRs (~23K tokens, 0 truncation!)
        by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for h in world["history"]:
            by_pair[h["pair"]].append(h)
        parts = []
        for i in range(6):
            for svc, lay in TRAIN_SL_PAIRS:
                pk = f"{svc}__{lay}"
                if i < len(by_pair[pk]):
                    ex = by_pair[pk][i]
                    parts.append(
                        f"### Past Accepted PR (Service: `{svc}` | Layer: `{lay}` | `{ex['func_name']}`)\n"
                        f"Task: {ex['task_prompt']}\n"
                        f"```python\n{ex['accepted_code'].strip()}\n```"
                    )
        return "\n\n".join(parts)

    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for h in world["history"]:
        by_bucket[(h["domain"], h.get("slice", "full"))].append(h)
    parts = []
    for i in range(max_per_bucket):
        for dom in DOMAINS:
            for sl in PARTIAL_SLICES:
                if i < len(by_bucket[(dom, sl)]):
                    ex = by_bucket[(dom, sl)][i]
                    parts.append(
                        f"### Past Accepted PR ({dom} / {sl}: {ex['func_name']})\n"
                        f"Task: {ex['task_prompt']}\n"
                        f"```python\n{ex['accepted_code'].strip()}\n```"
                    )
    return "\n\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["pilot", "locked"], default="pilot")
    parser.add_argument("--worlds-path", type=str, default=str(WORLDS_PATH))
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-epochs", type=int, default=3)
    parser.add_argument("--lora-lr", type=float, default=2e-4)
    parser.add_argument("--max-worlds", type=int, default=0)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    worlds_path = Path(args.worlds_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_worlds = [json.loads(line) for line in worlds_path.open("r", encoding="utf-8") if line.strip()]
    worlds = [w for w in all_worlds if w["split"] == args.split]
    if args.max_worlds > 0:
        worlds = worlds[: args.max_worlds]
    print(f"[init] Split={args.split} | mode={worlds[0].get('mode','1axis')} | n_worlds={len(worlds)} | tasks/world={len(worlds[0]['test_tasks'])}", flush=True)

    ret_cache = out_dir / f"dense_top6_{args.split}.json"
    dense_map = precompute_dense_top_k(worlds, top_k=6, cache_path=ret_cache)

    print(f"[init] Loading {MODEL_ID} (bf16) on cuda...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        use_kernels=False,
        local_files_only=True,
    )
    model.eval()
    wrappers = attach_lora(model, r=args.lora_r, alpha=float(args.lora_r * 2))
    n_lora_params = sum(w.lora_A.numel() + w.lora_B.numel() for w in wrappers)
    print(f"[init] Attached {len(wrappers)} LoRA modules (r={args.lora_r}, params={n_lora_params/1e6:.2f}M)", flush=True)

    arms = [
        "zero_shot",
        "dense_rag",
        "auto_claude_md",
        "full_prompt",
        "oracle_claude_md",
        "per_world_lora",
        "wrong_repo_lora",
    ]

    # Resume support per world
    ckpt_path = out_dir / f"world_records_{args.split}.jsonl"
    done_worlds: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.open("r", encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                done_worlds[rec["world_id"]] = rec
        print(f"[resume] Loaded {len(done_worlds)}/{len(worlds)} completed worlds from {ckpt_path}", flush=True)

    # First pass: train + eval all worlds (saving first & previous LoRA in CPU RAM for circular wrong_repo_lora!)
    prev_lora_cpu: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    first_world_pending: dict[str, Any] | None = None
    t_all = time.perf_counter()

    for wi, w in enumerate(worlds):
        wid = w["world_id"]
        if wid in done_worlds:
            continue

        t_w = time.perf_counter()
        tasks = w["test_tasks"]
        world_arm_recs: dict[str, list[dict[str, Any]]] = {}

        # Disable LoRA for all text-only baselines
        set_lora_enabled(wrappers, False)

        # 1. zero_shot
        zs_prompts = [build_chat_prompt(tok, SYSTEM_MSG, t["task_prompt"]) for t in tasks]
        zs_out, zs_toks = batch_generate_code(model, tok, zs_prompts, max_new_tokens=440, batch_size=16)
        world_arm_recs["zero_shot"] = evaluate_arm_outputs(wid, "zero_shot", tasks, zs_out, zs_toks)

        # 2. dense_rag (top-6 bge-small same-repo PRs)
        rag_prompts = []
        for t in tasks:
            hit_idxs = dense_map[wid][t["func_name"]]
            ex_blocks = []
            for rank_i, hidx in enumerate(hit_idxs):
                ex = w["history"][hidx]
                hdr = f"Service: {ex['service']} | Layer: {ex['layer']}" if "layer" in ex else ex["domain"]
                ex_blocks.append(f"### Past PR #{rank_i+1} ({hdr})\n```python\n{ex['accepted_code'].strip()}\n```")
            u_msg = (
                "Follow the exact coding conventions demonstrated by these accepted PRs from this repository:\n\n"
                + "\n\n".join(ex_blocks)
                + "\n\n### New Task to Implement\n"
                + t["task_prompt"]
            )
            rag_prompts.append(build_chat_prompt(tok, SYSTEM_MSG, u_msg))
        rag_out, rag_toks = batch_generate_code(model, tok, rag_prompts, max_new_tokens=440, batch_size=8, max_input_tokens=6144)
        world_arm_recs["dense_rag"] = evaluate_arm_outputs(wid, "dense_rag", tasks, rag_out, rag_toks)

        # 3. auto_claude_md (8B distills style guide from 20 balanced PRs, never sees test tasks!)
        auto_md = distill_auto_claude_md(model, tok, w)
        amd_prompts = [
            build_chat_prompt(
                tok,
                SYSTEM_MSG,
                f"### Repository Style Guide (CLAUDE.md)\n{auto_md}\n\n### New Task to Implement\n{t['task_prompt']}",
            )
            for t in tasks
        ]
        amd_out, amd_toks = batch_generate_code(model, tok, amd_prompts, max_new_tokens=440, batch_size=16, max_input_tokens=4096)
        world_arm_recs["auto_claude_md"] = evaluate_arm_outputs(wid, "auto_claude_md", tasks, amd_out, amd_toks)

        # 4. full_prompt (ALL 128 balanced partial PRs = ~23K tokens, shared-prefix chunked prefill!)
        full_block = build_full_prompt_history_block(w, max_per_bucket=8)
        fp_out, fp_toks = generate_with_shared_prefix(
            model,
            tok,
            SYSTEM_MSG,
            f"### Repository Accepted PR History (follow all implicit global & domain conventions):\n\n{full_block}",
            [t["task_prompt"] for t in tasks],
            max_new_tokens=440,
            chunk_size=4096,
        )
        world_arm_recs["full_prompt"] = evaluate_arm_outputs(wid, "full_prompt", tasks, fp_out, fp_toks)

        # 5. oracle_claude_md (ground-truth explicit 34-rule style guide ceiling)
        omd_prompts = [
            build_chat_prompt(
                tok,
                SYSTEM_MSG,
                f"{w['oracle_claude_md']}\n\n### New Task to Implement\n{t['task_prompt']}",
            )
            for t in tasks
        ]
        omd_out, omd_toks = batch_generate_code(model, tok, omd_prompts, max_new_tokens=440, batch_size=16, max_input_tokens=4096)
        world_arm_recs["oracle_claude_md"] = evaluate_arm_outputs(wid, "oracle_claude_md", tasks, omd_out, omd_toks)

        # 6. wrong_repo_lora (if we already have previous world's LoRA in CPU RAM)
        if prev_lora_cpu is not None:
            import_lora_cpu(wrappers, prev_lora_cpu)
            set_lora_enabled(wrappers, True)
            wl_out, wl_toks = batch_generate_code(model, tok, zs_prompts, max_new_tokens=440, batch_size=16)
            world_arm_recs["wrong_repo_lora"] = evaluate_arm_outputs(wid, "wrong_repo_lora", tasks, wl_out, wl_toks)

        # 7. per_world_lora (train LoRA on this world's 120 accepted PRs, infer with 0 context!)
        train_stats = train_world_lora(
            model, tok, wrappers, w,
            epochs=args.lora_epochs,
            lr=args.lora_lr,
            grad_accum=4,
            batch_size=2,
            seed=1000 + wi,
        )
        set_lora_enabled(wrappers, True)
        lora_out, lora_toks = batch_generate_code(model, tok, zs_prompts, max_new_tokens=440, batch_size=16)
        world_arm_recs["per_world_lora"] = evaluate_arm_outputs(wid, "per_world_lora", tasks, lora_out, lora_toks)
        prev_lora_cpu = export_lora_cpu(wrappers)

        w_rec = {
            "world_id": wid,
            "train_stats": train_stats,
            "auto_claude_md": auto_md,
            "arm_records": world_arm_recs,
        }

        if "wrong_repo_lora" not in world_arm_recs:
            # First world: defer writing until we wrap around with the last world's LoRA!
            first_world_pending = {"w_rec": w_rec, "world": w, "zs_prompts": zs_prompts}
        else:
            done_worlds[wid] = w_rec
            with ckpt_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(w_rec, ensure_ascii=False) + "\n")

        # Live concise progress line
        s_zs = summarize_arm(world_arm_recs["zero_shot"])
        s_rg = summarize_arm(world_arm_recs["dense_rag"])
        s_am = summarize_arm(world_arm_recs["auto_claude_md"])
        s_fp = summarize_arm(world_arm_recs["full_prompt"])
        s_om = summarize_arm(world_arm_recs["oracle_claude_md"])
        s_lo = summarize_arm(world_arm_recs["per_world_lora"])
        print(
            f"[{wid}] ({time.perf_counter()-t_w:.1f}s | train={train_stats['train_seconds']}s loss {train_stats['first_10_loss']}->{train_stats['last_10_loss']}) "
            f"RuleMacro / ShipPass: "
            f"ZS={s_zs['per_rule_macro_pct']:.1f}/{s_zs['strict_ship_pass_pct']:.1f} | "
            f"RAG={s_rg['per_rule_macro_pct']:.1f}/{s_rg['strict_ship_pass_pct']:.1f} | "
            f"AutoMD={s_am['per_rule_macro_pct']:.1f}/{s_am['strict_ship_pass_pct']:.1f} | "
            f"Full={s_fp['per_rule_macro_pct']:.1f}/{s_fp['strict_ship_pass_pct']:.1f} | "
            f"OracleMD={s_om['per_rule_macro_pct']:.1f}/{s_om['strict_ship_pass_pct']:.1f} | "
            f"LoRA={s_lo['per_rule_macro_pct']:.1f}/{s_lo['strict_ship_pass_pct']:.1f} (Fn={s_lo['func_pass_pct']:.1f}%)",
            flush=True,
        )

    # Complete first world's wrong_repo_lora using last world's LoRA!
    if first_world_pending is not None and prev_lora_cpu is not None:
        fw = first_world_pending["world"]
        f_rec = first_world_pending["w_rec"]
        import_lora_cpu(wrappers, prev_lora_cpu)
        set_lora_enabled(wrappers, True)
        wl_out, wl_toks = batch_generate_code(model, tok, first_world_pending["zs_prompts"], max_new_tokens=440, batch_size=16)
        f_rec["arm_records"]["wrong_repo_lora"] = evaluate_arm_outputs(fw["world_id"], "wrong_repo_lora", fw["test_tasks"], wl_out, wl_toks)
        done_worlds[fw["world_id"]] = f_rec
        with ckpt_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(f_rec, ensure_ascii=False) + "\n")

    # Aggregate across all completed worlds in deterministic order
    ordered_wids = [w["world_id"] for w in worlds if w["world_id"] in done_worlds]
    all_arm_recs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    world_rule_macro: dict[str, list[float]] = {a: [] for a in arms}
    world_ship_pass: dict[str, list[float]] = {a: [] for a in arms}
    world_func_pass: dict[str, list[float]] = {a: [] for a in arms}

    for wid in ordered_wids:
        ar = done_worlds[wid]["arm_records"]
        for a in arms:
            recs = ar[a]
            all_arm_recs[a].extend(recs)
            world_rule_macro[a].append(sum(x["rule_acc"] for x in recs) / len(recs))
            world_ship_pass[a].append(sum(1.0 for x in recs if x["strict_ship_pass"]) / len(recs))
            world_func_pass[a].append(sum(1.0 for x in recs if x["func_pass"]) / len(recs))

    summary = {a: summarize_arm(all_arm_recs[a]) for a in arms}
    practical_text_arms = ["zero_shot", "dense_rag", "auto_claude_md", "full_prompt"]
    best_text_rule = max(practical_text_arms, key=lambda a: summary[a]["per_rule_macro_pct"])
    best_text_ship = max(practical_text_arms, key=lambda a: summary[a]["strict_ship_pass_pct"])

    comparisons = {
        "lora_minus_best_text_rule_macro": {
            "best_text_arm": best_text_rule,
            **paired_bootstrap_ci(world_rule_macro["per_world_lora"], world_rule_macro[best_text_rule]),
        },
        "lora_minus_best_text_ship_pass": {
            "best_text_arm": best_text_ship,
            **paired_bootstrap_ci(world_ship_pass["per_world_lora"], world_ship_pass[best_text_ship]),
        },
        "lora_minus_dense_rag_rule_macro": paired_bootstrap_ci(world_rule_macro["per_world_lora"], world_rule_macro["dense_rag"]),
        "lora_minus_auto_md_rule_macro": paired_bootstrap_ci(world_rule_macro["per_world_lora"], world_rule_macro["auto_claude_md"]),
        "lora_minus_full_prompt_rule_macro": paired_bootstrap_ci(world_rule_macro["per_world_lora"], world_rule_macro["full_prompt"]),
        "lora_minus_oracle_md_rule_macro": paired_bootstrap_ci(world_rule_macro["per_world_lora"], world_rule_macro["oracle_claude_md"]),
        "lora_minus_wrong_lora_rule_macro": paired_bootstrap_ci(world_rule_macro["per_world_lora"], world_rule_macro["wrong_repo_lora"]),
        "lora_minus_zs_func_pass": paired_bootstrap_ci(world_func_pass["per_world_lora"], world_func_pass["zero_shot"]),
    }

    rm_ci = comparisons["lora_minus_best_text_rule_macro"]
    sp_ci = comparisons["lora_minus_best_text_ship_pass"]
    fn_drop = summary["zero_shot"]["func_pass_pct"] - summary["per_world_lora"]["func_pass_pct"]
    go_flag = (
        (rm_ci["diff_pp"] >= 15.0 and rm_ci["ci95_lo_pp"] > 5.0)
        or (sp_ci["diff_pp"] >= 15.0 and sp_ci["ci95_lo_pp"] > 5.0)
    ) and (fn_drop <= 2.0)

    go_nogo = {
        "split": args.split,
        "n_worlds": len(ordered_wids),
        "lora_rule_macro_pct": summary["per_world_lora"]["per_rule_macro_pct"],
        "best_text_rule_arm": best_text_rule,
        "best_text_rule_macro_pct": summary[best_text_rule]["per_rule_macro_pct"],
        "rule_macro_gain_pp": rm_ci["diff_pp"],
        "rule_macro_ci95_lo_pp": rm_ci["ci95_lo_pp"],
        "lora_ship_pass_pct": summary["per_world_lora"]["strict_ship_pass_pct"],
        "best_text_ship_arm": best_text_ship,
        "best_text_ship_pass_pct": summary[best_text_ship]["strict_ship_pass_pct"],
        "ship_pass_gain_pp": sp_ci["diff_pp"],
        "ship_pass_ci95_lo_pp": sp_ci["ci95_lo_pp"],
        "func_pass_drop_vs_zs_pp": round(fn_drop, 2),
        "verdict": "GO_BUILD_DCM_V2_WRITER" if go_flag else "NO_GO_TEXT_MATCHES_LORA",
    }

    out_path = out_dir / f"results_{args.split}.json"
    out_obj = {
        "model": MODEL_ID,
        "split": args.split,
        "lora_r": args.lora_r,
        "lora_epochs": args.lora_epochs,
        "lora_lr": args.lora_lr,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "summary": summary,
        "paired_bootstrap_ci95": comparisons,
        "go_nogo_gate": go_nogo,
    }
    out_path.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n================ DCM v2 KILL-SWITCH RESULTS ({args.split}, n={len(ordered_wids)} worlds) ================")
    for a in arms:
        s = summary[a]
        print(
            f"  {a:18s} | Tok={s['avg_prompt_tokens']:7.0f} | Func={s['func_pass_pct']:5.1f}% | "
            f"RuleMacro={s['per_rule_macro_pct']:5.1f}% (G={s['global_rule_acc_pct']:5.1f} D={s['domain_rule_acc_pct']:5.1f}) | "
            f"All16={s['strict_all_rules_pct']:5.1f}% | ShipPass={s['strict_ship_pass_pct']:5.1f}%"
        )
    print("\nGO/NO-GO GATE:", json.dumps(go_nogo, indent=2))


if __name__ == "__main__":
    main()
