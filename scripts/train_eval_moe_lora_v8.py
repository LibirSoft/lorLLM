#!/usr/bin/env python3
"""Train and fairly evaluate lorLLM MoE-LoRA v8 (8-Arm Fair Matrix, Natural & Blind Modes).

Co-audited with Astra:
  - Budget: Last 16 layers (v_proj + up_proj = 32 projections) on Qwen3-4B.
    * MoE K=4 experts x (r=8, alpha=16) == Monolithic (r=32, alpha=64) exact parameter parity!
    * Fast Expert: Reuses pre-trained `fast_writer_4b_best.pt` (last 8 layers, r=6, 0 retraining!)
      under strict Hard Top-1 exclusive routing (ZERO Slow+Fast collision!).
  - Exact 8 Fair Arms on the SAME 96-event 4-world stream (locked_12..15, A->B->C->D->A):
    1. Base                         (lower bound, 0 memory)
    2. RAG top-2 (True BM25)        (unified 4-world shared history, NO world_id pre-filter!)
    3. Fast-Only                    (0 backprop, 0 extra prompt tokens, 113 ms/event)
    4. Online Single-LoRA (r=32)    (parameter-matched monolithic online baseline)
    5. ShadowBridge K=1 (r=32)      (parameter-matched consolidation-method control)
    6. MoE K=4 (r=8) Slow-Only      (pure specialization gain via PrototypeMoERouter)
    7. MoE K=4 (r=8) + Fast Top-1   (Full v8 with PrototypeMoERouter + Parity Handoff!)
    8. Path-Dictionary MoE          (Natural-mode shortcut control)
  - Two Mandatory Eval Modes:
    * `natural`: workspace repo path visible (`Repo: workspace/{world_id}/{service}/{layer}.py`)
    * `blind`:   `world_id` completely stripped from write, train, retrieval, and test queries
                 (also reports exact count & separate scores for colliding identical-input pairs!)
  - Zero Validation Leakage: records routed to `val` NEVER enter `new_batches` or `replay`.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dcm.continuous_v7 import (
    EpisodicRecord,
    FastAdapterBundle,
    FastWriter4B,
    LayerSpec,
    StratifiedEpisodicBuffer,
)
from src.dcm.dual_lora import (
    SingleLoRALinear,
    compute_masked_ce_kl_loss,
    unwrap_lora,
)
from src.dcm.moe_lora_v8 import (
    MoELoRALinear,
    MoEShadowBridge,
    MoEVersionGuard,
    PathDictionaryRouter,
    PrototypeMoERouter,
    RouteDecision,
    bind_moe_route,
    inject_moe_lora,
    unwrap_moe_lora,
)
from src.dcm.v2_conventions import check_conventions_ast, evaluate_functional_tests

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


def format_prompt_mode(world_id: str, item: dict[str, Any], mode: str, extra_context: str = "") -> str:
    svc = item.get("service", item.get("domain", "core"))
    lay = item.get("layer", "module")
    if mode == "natural":
        header = f"Repo: workspace/{world_id}/{svc}/{lay}.py\n"
    elif mode == "blind":
        header = f"File: {svc}/{lay}.py\n"
    else:
        raise ValueError(f"Unknown mode: {mode!r}")
    if extra_context:
        return f"{header}\n{extra_context}\n\n{item['task_prompt']}"
    return f"{header}{item['task_prompt']}"


def format_pr_event_mode(world_id: str, pr: dict[str, Any], mode: str) -> str:
    return (
        f"{format_prompt_mode(world_id, pr, mode)}\n\n"
        f"Accepted implementation:\n```python\n{pr['accepted_code'].strip()}\n```"
    )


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


def tokenize_sft(tok: Any, prompt_text: str, answer_code: str, max_len: int = 576) -> dict[str, list[int]]:
    p_str = format_chat_prompt(tok, prompt_text)
    ans_str = f"```python\n{answer_code.strip()}\n```"
    p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
    a_ids = tok(ans_str, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]

    if len(p_ids) + len(a_ids) > max_len:
        keep_p = max(64, max_len - len(a_ids))
        p_ids = p_ids[-keep_p:]
        if len(p_ids) + len(a_ids) > max_len:
            a_ids = a_ids[: max(32, max_len - len(p_ids))]

    ids = p_ids + a_ids
    labels = ([-100] * len(p_ids)) + a_ids
    return {"input_ids": ids, "labels": labels}


def collate_sft(
    items: Sequence[dict[str, list[int]]], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_l = max(len(x["input_ids"]) for x in items)
    ids_b, mask_b, lbl_b = [], [], []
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


# =============================================================================
# True IDF-Weighted BM25 over Shared Unified History (ZERO world_id pre-filter!)
# =============================================================================
class SharedBM25Retriever:
    """Standard Okapi BM25 over ALL seen verified PRs across all worlds (no world_id filtering)."""

    def __init__(self, docs: list[tuple[str, dict[str, Any]]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs  # list of (doc_text_for_index, pr_dict)
        self.k1 = k1
        self.b = b
        self.toks_list: list[list[str]] = [self._tokenize(t) for t, _ in docs]
        self.n_docs = max(1, len(docs))
        self.avgdl = sum(len(t) for t in self.toks_list) / self.n_docs
        self.df: Counter[str] = Counter()
        self.tfs: list[Counter[str]] = []
        for toks in self.toks_list:
            c = Counter(toks)
            self.tfs.append(c)
            for term in c:
                self.df[term] += 1

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9_]+", text.lower())

    def retrieve_context(self, query_text: str, top_k: int = 2) -> str:
        if not self.docs or top_k <= 0:
            return ""
        q_toks = self._tokenize(query_text)
        scored: list[tuple[float, int]] = []
        for idx, tf in enumerate(self.tfs):
            dl = len(self.toks_list[idx])
            score = 0.0
            for term in q_toks:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                df = self.df[term]
                idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, self.avgdl)))
                score += idf * (f * (self.k1 + 1.0) / max(1e-8, denom))
            scored.append((score, idx))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        parts = ["Reference accepted PRs from repository history:"]
        for _, idx in scored[:top_k]:
            pr = self.docs[idx][1]
            parts.append(f"```python\n{pr['accepted_code'].strip()}\n```")
        return "\n".join(parts)


# =============================================================================
# Frozen Base Embeddings (Layer-0 or Layer-27) & FastWriter4B Encoding
# =============================================================================
@torch.no_grad()
def embed_prompts_base(
    model: Any,
    wrapped: list[tuple[str, MoELoRALinear]],
    tok: Any,
    prompts: list[str],
    device: torch.device,
    layer_idx: int = 0,
    max_len: int = 384,
) -> torch.Tensor:
    """Mean-pooled frozen Base representations at `layer_idx` (0=embed_tokens, 27=pre-last-8)."""
    bind_moe_route(wrapped, route_mode="base")
    model.eval()
    prev_side = tok.padding_side
    tok.padding_side = "left"
    try:
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_len, add_special_tokens=False)
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        m = mask.unsqueeze(-1).float()
        if layer_idx == 0:
            h = model.get_input_embeddings()(ids).float()
        else:
            out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            idx = min(max(0, int(layer_idx)), len(hs) - 1)
            h = hs[idx].float()
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
    finally:
        tok.padding_side = prev_side


@torch.no_grad()
def build_fast_bundle_moe(
    model: Any,
    wrapped: list[tuple[str, MoELoRALinear]],
    writer: FastWriter4B,
    tok: Any,
    world_id: str,
    prs: list[dict[str, Any]],
    mode: str,
    device: torch.device,
    max_ctx_len: int = 384,
    prev_bundle: FastAdapterBundle | None = None,
    bundle_id: int = 1,
) -> FastAdapterBundle:
    """Stream PRs through frozen Base + FastWriter4B (0 backprop!)."""
    bundle = prev_bundle
    bind_moe_route(wrapped, route_mode="base")
    model.eval()
    for pr in prs:
        ev_text = format_pr_event_mode(world_id, pr, mode)
        enc = tok(ev_text, return_tensors="pt", truncation=True, max_length=max_ctx_len, add_special_tokens=False)
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        hs = [h.detach() for h in out.hidden_states]
        bundle = writer.encode_event(hs, mask, prev_bundle=bundle, bundle_id=bundle_id)
    assert bundle is not None
    return bundle


# =============================================================================
# Pilot-Only Layer-0 vs Layer-27 Prototype Calibration (Zero Test-World Leakage!)
# =============================================================================
@torch.no_grad()
def calibrate_router_on_pilots(
    model: Any,
    wrapped: list[tuple[str, MoELoRALinear]],
    tok: Any,
    pilot_worlds: list[dict[str, Any]],
    mode: str,
    device: torch.device,
    candidate_layers: Sequence[int] = (0, 27),
) -> dict[str, Any]:
    """Compare Layer-0 vs Layer-27 cosine prototype separation strictly on pilot_00 & pilot_01."""
    results: dict[str, Any] = {}
    best_layer = candidate_layers[0]
    best_gap = -1e9
    best_alloc_thr = 0.5

    for lyr in candidate_layers:
        world_vecs: list[torch.Tensor] = []
        for w in pilot_worlds:
            ps = [format_prompt_mode(w["world_id"], p, mode) for p in w["history"][:16]]
            embs = embed_prompts_base(model, wrapped, tok, ps, device, layer_idx=lyr)
            embs = F.normalize(embs.float().cpu(), p=2, dim=-1, eps=1e-8)
            world_vecs.append(embs)

        all_v = torch.cat(world_vecs, dim=0)
        g_mean = all_v.mean(dim=0, keepdim=True)
        centered = [F.normalize(v - g_mean, p=2, dim=-1, eps=1e-8) for v in world_vecs]

        # Chunk-level (8 PRs) within-world vs cross-world cosine similarity
        within_sims: list[float] = []
        cross_sims: list[float] = []
        for i, c in enumerate(centered):
            c1 = F.normalize(c[:8].mean(dim=0), p=2, dim=0)
            c2 = F.normalize(c[8:16].mean(dim=0), p=2, dim=0)
            within_sims.append(float(torch.dot(c1, c2).item()))
            for j, c_other in enumerate(centered):
                if j <= i:
                    continue
                o1 = F.normalize(c_other[:8].mean(dim=0), p=2, dim=0)
                o2 = F.normalize(c_other[8:16].mean(dim=0), p=2, dim=0)
                cross_sims.append(float(torch.dot(c1, o1).item()))
                cross_sims.append(float(torch.dot(c2, o2).item()))

        w_mean = sum(within_sims) / max(1, len(within_sims))
        x_mean = sum(cross_sims) / max(1, len(cross_sims))
        gap = w_mean - x_mean
        alloc_thr = max(0.05, min(0.90, 0.5 * (w_mean + x_mean)))

        # Per-query top-1 accuracy on held-out pilot test_tasks
        centroids = [F.normalize(c.mean(dim=0), p=2, dim=0) for c in centered]
        correct, total = 0, 0
        for wi, w in enumerate(pilot_worlds):
            qps = [format_prompt_mode(w["world_id"], t, mode) for t in w["test_tasks"][:16]]
            q_embs = embed_prompts_base(model, wrapped, tok, qps, device, layer_idx=lyr)
            q_embs = F.normalize(q_embs.float().cpu(), p=2, dim=-1, eps=1e-8)
            q_c = F.normalize(q_embs - g_mean, p=2, dim=-1, eps=1e-8)
            for row in q_c:
                sims = [float(torch.dot(row, ct).item()) for ct in centroids]
                if int(max(range(len(sims)), key=lambda k: sims[k])) == wi:
                    correct += 1
                total += 1
        acc = round(100.0 * correct / max(1, total), 2)
        results[f"layer_{lyr}"] = {
            "within_chunk_sim": round(w_mean, 4),
            "cross_chunk_sim": round(x_mean, 4),
            "separation_gap": round(gap, 4),
            "auto_allocate_threshold": round(alloc_thr, 4),
            "pilot_top1_route_acc_pct": acc,
        }
        if gap > best_gap:
            best_gap = gap
            best_layer = lyr
            best_alloc_thr = alloc_thr

    return {
        "mode": mode,
        "selected_layer": best_layer,
        "selected_allocate_threshold": round(best_alloc_thr, 4),
        "candidates": results,
    }


# =============================================================================
# Blind-Mode Colliding Input Detector (Astra Audit Requirement!)
# =============================================================================
def detect_colliding_queries(worlds: Sequence[dict[str, Any]], mode: str, max_tasks: int) -> set[tuple[str, int]]:
    """Return (world_id, task_idx) pairs whose stripped prompt appears in >1 world with DIFFERENT rules."""
    by_prompt: dict[str, list[tuple[str, int, str]]] = {}
    for w in worlds:
        wid = w["world_id"]
        for ti, t in enumerate(w["test_tasks"][:max_tasks]):
            p = format_prompt_mode(wid, t, mode)
            rules_sig = json.dumps(t["target_rules"], sort_keys=True)
            by_prompt.setdefault(p, []).append((wid, ti, rules_sig))

    colliding: set[tuple[str, int]] = set()
    for p, occs in by_prompt.items():
        if len({r for _, _, r in occs}) > 1:
            for wid, ti, _ in occs:
                colliding.add((wid, ti))
    return colliding


# =============================================================================
# Unified Evaluation Helper (Supports Hard Top-1 Per-Query Routing!)
# =============================================================================
@torch.no_grad()
def evaluate_worlds_v8(
    model: Any,
    tok: Any,
    worlds: Sequence[dict[str, Any]],
    mode: str,
    device: torch.device,
    wrapped: list[tuple[str, MoELoRALinear]] | None = None,
    route_policy: str = "base",  # "base" | "fixed_fast" | "fixed_slow_0" | "proto_router" | "path_dict" | "single_lora"
    router: PrototypeMoERouter | None = None,
    path_router: PathDictionaryRouter | None = None,
    router_layer: int = 0,
    allow_fast: bool = True,
    allow_slow: bool = True,
    active_fast_bundle: FastAdapterBundle | None = None,
    unretired_fast_bundles: dict[int, FastAdapterBundle] | None = None,
    per_world_fast_bundles: dict[str, FastAdapterBundle] | None = None,
    bm25: SharedBM25Retriever | None = None,
    rag_top_k: int = 0,
    guard: MoEVersionGuard | None = None,
    max_tasks: int = 16,
    batch_size: int = 8,
    max_new_tokens: int = 448,
    colliding_set: set[tuple[str, int]] | None = None,
) -> dict[str, Any]:
    """Deterministic AST 16-rule + functional unit test eval with route diagnostics & latency/token stats."""
    model.eval()
    prev_side = tok.padding_side
    tok.padding_side = "left"
    t0 = time.perf_counter()

    per_world_out: list[dict[str, Any]] = []
    route_counts: Counter[str] = Counter()
    prompt_token_lens: list[int] = []

    non_colliding_rules_ok = 0
    non_colliding_rules_all = 0
    non_colliding_func_ok = 0
    non_colliding_n = 0
    colliding_rules_ok = 0
    colliding_rules_all = 0
    colliding_func_ok = 0
    colliding_n = 0

    try:
        for w in worlds:
            wid = w["world_id"]
            tasks = w["test_tasks"][:max_tasks]
            w_rules_ok, w_rules_all, w_all16, w_func, w_joint, w_parse = 0, 0, 0, 0, 0, 0
            w_routes: Counter[str] = Counter()

            # Build prompts & route decisions per query
            raw_prompts: list[str] = []
            chat_prompts: list[str] = []
            for t in tasks:
                base_p = format_prompt_mode(wid, t, mode)
                ctx = bm25.retrieve_context(base_p, top_k=rag_top_k) if (bm25 is not None and rag_top_k > 0) else ""
                full_p = format_prompt_mode(wid, t, mode, extra_context=ctx)
                raw_prompts.append(base_p)
                chat_prompts.append(format_chat_prompt(tok, full_p))

            # Decide Top-1 route for each task
            decisions: list[tuple[str, int]] = []
            if route_policy == "proto_router":
                assert wrapped is not None and router is not None
                q_embs = embed_prompts_base(model, wrapped, tok, raw_prompts, device, layer_idx=router_layer)
                for row in q_embs:
                    dec: RouteDecision = router.route(row, allow_fast=allow_fast, allow_slow=allow_slow)
                    decisions.append((dec.route_mode, dec.expert_idx))
            elif route_policy == "path_dict":
                assert path_router is not None
                for rp in raw_prompts:
                    dec = path_router.route(rp)
                    decisions.append((dec.route_mode, dec.expert_idx))
            elif route_policy == "fixed_fast":
                decisions = [("fast", -1) for _ in tasks]
            elif route_policy == "fixed_slow_0":
                decisions = [("slow", 0) for _ in tasks]
            elif route_policy == "single_lora":
                decisions = [("single", 0) for _ in tasks]
            else:
                decisions = [("base", -1) for _ in tasks]

            # Group task indices by identical Top-1 route so we can batch generation cleanly!
            groups: dict[tuple[str, int], list[int]] = {}
            for ti, rk in enumerate(decisions):
                groups.setdefault(rk, []).append(ti)
                tag = f"{rk[0]}_{rk[1]}" if rk[0] in ("slow", "fast") and rk[1] >= 0 else rk[0]
                route_counts[tag] += 1
                w_routes[tag] += 1

            decoded_by_idx: dict[int, str] = {}
            for (rmode, eidx), idxs in groups.items():
                if wrapped is not None and route_policy != "single_lora":
                    fb: FastAdapterBundle | None = None
                    if rmode == "fast":
                        if per_world_fast_bundles is not None and wid in per_world_fast_bundles:
                            fb = per_world_fast_bundles[wid]
                        elif eidx >= 0 and unretired_fast_bundles is not None and eidx in unretired_fast_bundles:
                            fb = unretired_fast_bundles[eidx]
                        else:
                            fb = active_fast_bundle
                    bind_moe_route(wrapped, route_mode=rmode, expert_idx=max(0, eidx), fast_bundle=fb)
                    if guard is not None:
                        ev = wrapped[0][1].expert_versions[eidx] if (rmode == "slow" and eidx >= 0) else 0
                        fid = fb.bundle_id if fb is not None else 0
                        guard.check_or_invalidate(rmode, eidx, ev, fid)

                for start in range(0, len(idxs), batch_size):
                    sub_i = idxs[start : start + batch_size]
                    sub_p = [chat_prompts[i] for i in sub_i]
                    enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=False)
                    ids = enc["input_ids"].to(device)
                    mask = enc["attention_mask"].to(device)
                    prompt_token_lens.extend(mask.sum(dim=1).cpu().tolist())
                    in_len = ids.shape[1]
                    gen = model.generate(
                        input_ids=ids,
                        attention_mask=mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                        use_cache=True,
                    )
                    dec_texts = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
                    for i_loc, txt in zip(sub_i, dec_texts):
                        decoded_by_idx[i_loc] = txt

            for ti, t in enumerate(tasks):
                code = extract_python_code(decoded_by_idx[ti])
                ast_res = check_conventions_ast(code, t["func_name"], t["target_rules"])
                fn_res = evaluate_functional_tests(code, t["func_name"], t["arg2_name"], t["test_cases"])
                if ast_res["parse_ok"]:
                    w_parse += 1
                w_rules_ok += int(ast_res["n_passed"])
                w_rules_all += int(ast_res["n_total"])
                if ast_res["all_passed"]:
                    w_all16 += 1
                if fn_res["all_tests_passed"]:
                    w_func += 1
                if ast_res["all_passed"] and fn_res["all_tests_passed"]:
                    w_joint += 1

                if colliding_set is not None:
                    if (wid, ti) in colliding_set:
                        colliding_rules_ok += int(ast_res["n_passed"])
                        colliding_rules_all += int(ast_res["n_total"])
                        colliding_func_ok += int(bool(fn_res["all_tests_passed"]))
                        colliding_n += 1
                    else:
                        non_colliding_rules_ok += int(ast_res["n_passed"])
                        non_colliding_rules_all += int(ast_res["n_total"])
                        non_colliding_func_ok += int(bool(fn_res["all_tests_passed"]))
                        non_colliding_n += 1

            n = max(1, len(tasks))
            per_world_out.append({
                "world_id": wid,
                "n_tasks": len(tasks),
                "rule_pct": round(100.0 * w_rules_ok / max(1, w_rules_all), 2),
                "all16_pct": round(100.0 * w_all16 / n, 2),
                "func_pct": round(100.0 * w_func / n, 2),
                "joint_pct": round(100.0 * w_joint / n, 2),
                "parse_pct": round(100.0 * w_parse / n, 2),
                "routes": dict(w_routes),
            })
    finally:
        tok.padding_side = prev_side
        if wrapped is not None and route_policy != "single_lora":
            bind_moe_route(wrapped, route_mode="base")

    elapsed = time.perf_counter() - t0
    nw = max(1, len(per_world_out))
    out: dict[str, Any] = {
        "mean_rule_pct": round(sum(x["rule_pct"] for x in per_world_out) / nw, 2),
        "mean_all16_pct": round(sum(x["all16_pct"] for x in per_world_out) / nw, 2),
        "mean_func_pct": round(sum(x["func_pct"] for x in per_world_out) / nw, 2),
        "mean_joint_pct": round(sum(x["joint_pct"] for x in per_world_out) / nw, 2),
        "mean_parse_pct": round(sum(x["parse_pct"] for x in per_world_out) / nw, 2),
        "mean_prompt_tokens": round(sum(prompt_token_lens) / max(1, len(prompt_token_lens)), 1),
        "eval_seconds": round(elapsed, 2),
        "route_counts": dict(route_counts),
        "per_world": per_world_out,
    }
    if colliding_set is not None and colliding_n > 0:
        out["collision_split"] = {
            "non_colliding_n": non_colliding_n,
            "non_colliding_rule_pct": round(100.0 * non_colliding_rules_ok / max(1, non_colliding_rules_all), 2),
            "non_colliding_func_pct": round(100.0 * non_colliding_func_ok / max(1, non_colliding_n), 2),
            "colliding_n": colliding_n,
            "colliding_rule_pct": round(100.0 * colliding_rules_ok / max(1, colliding_rules_all), 2),
            "colliding_func_pct": round(100.0 * colliding_func_ok / max(1, colliding_n), 2),
        }
    return out


# =============================================================================
# Parameter-Matched Online Single-LoRA (Last 16 Layers, r=32, alpha=64, 96 Steps)
# =============================================================================
def run_online_single_lora_last_k(
    model: Any,
    tok: Any,
    stream_events: list[tuple[str, dict[str, Any]]],
    eval_worlds: Sequence[dict[str, Any]],
    mode: str,
    device: torch.device,
    last_n_layers: int,
    r: int,
    alpha: float,
    chunk_size: int,
    micro_steps: int,
    lr: float,
    max_query_len: int,
    eval_limit: int,
    seed: int,
    colliding_set: set[tuple[str, int]] | None,
) -> dict[str, Any]:
    """Exact parameter-matched monolithic Online Single-LoRA on the SAME last_n_layers & stream."""
    set_all_seeds(seed)
    unwrap_moe_lora(model)
    unwrap_lora(model)

    # Wrap exact same last_n_layers v_proj + up_proj
    for p in model.parameters():
        p.requires_grad_(False)
    candidates = []
    max_layer = -1
    for full_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in ("v_proj", "up_proj") and isinstance(child, torch.nn.Linear):
                key = f"{full_name}.{child_name}" if full_name else child_name
                m = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
                lidx = int(m.group(1)) if m else -1
                max_layer = max(max_layer, lidx)
                candidates.append((lidx, key, module, child_name, child))
    min_layer = max_layer - last_n_layers + 1
    params: list[torch.nn.Parameter] = []
    n_wrapped = 0
    for lidx, key, module, child_name, child in candidates:
        if lidx >= min_layer:
            w = SingleLoRALinear(child, r=r, alpha=alpha, dropout=0.0)
            setattr(module, child_name, w)
            w.lora_A.requires_grad_(True)
            w.lora_B.requires_grad_(True)
            w.enabled = True
            params.extend([w.lora_A, w.lora_B])
            n_wrapped += 1

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    buf = StratifiedEpisodicBuffer(max_replay=512, max_val=32, val_fraction=0.12, seed=seed)
    pending: list[dict[str, Any]] = []
    total_steps = 0
    t0 = time.perf_counter()

    world_after_scores: list[dict[str, Any]] = []
    world_boundaries = {23, 47, 71, 95}

    for idx, (wid, pr) in enumerate(stream_events):
        p_txt = format_prompt_mode(wid, pr, mode)
        sft = tokenize_sft(tok, p_txt, pr["accepted_code"], max_len=max_query_len)
        rec = EpisodicRecord(f"s_{idx}", "accepted_pr", wid, sft, p_txt, is_critical=(idx % 8 == 0), step_seen=idx)
        route = buf.accept_event(rec)
        # ZERO val leakage: match MoE exact same disjoint val split!
        if route != "val":
            pending.append(sft)

        if (idx + 1) % chunk_size == 0 and pending:
            model.train()
            for st in range(micro_steps):
                optimizer.zero_grad(set_to_none=True)
                n_batch = [pending[(st * 2) % len(pending)]]
                if len(pending) > 1:
                    n_batch.append(pending[(st * 2 + 1) % len(pending)])
                rep = buf.sample_replay(2)
                if rep:
                    n_batch.append(rep[0].tokenized_sft)
                ids, mask, lbl = collate_sft(n_batch, tok.pad_token_id, device)
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                loss, _, _ = compute_masked_ce_kl_loss(logits, None, lbl, kl_weight=0.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                total_steps += 1
            pending.clear()

        if idx in world_boundaries:
            wi = idx // 24
            if wi < len(eval_worlds):
                snap = evaluate_worlds_v8(
                    model, tok, [eval_worlds[wi]], mode, device, route_policy="single_lora", max_tasks=eval_limit
                )
                world_after_scores.append({"world_id": eval_worlds[wi]["world_id"], "rule_pct": snap["mean_rule_pct"], "func_pct": snap["mean_func_pct"]})

    train_wall = time.perf_counter() - t0
    final_eval = evaluate_worlds_v8(
        model, tok, eval_worlds, mode, device, route_policy="single_lora", max_tasks=eval_limit, colliding_set=colliding_set
    )
    unwrap_lora(model)

    forgetting_pp = [
        round(snap["rule_pct"] - fin["rule_pct"], 2)
        for snap, fin in zip(world_after_scores, final_eval["per_world"])
    ]
    return {
        "n_wrapped": n_wrapped,
        "trainable_params": sum(p.numel() for p in params),
        "train_steps": total_steps,
        "train_wall_seconds": round(train_wall, 2),
        "after_each_world": world_after_scores,
        "forgetting_per_world_pp": forgetting_pp,
        "mean_old_forgetting_pp": round(sum(forgetting_pp[:-1]) / max(1, len(forgetting_pp) - 1), 2) if len(forgetting_pp) > 1 else 0.0,
        "final": final_eval,
    }


# =============================================================================
# Streaming MoE / ShadowBridge Runner (Handles K=1 r=32, K=4 r=8, & PathDict!)
# =============================================================================
def run_moe_stream_arm(
    model: Any,
    tok: Any,
    writer: FastWriter4B,
    stream_events: list[tuple[str, dict[str, Any]]],
    eval_worlds: Sequence[dict[str, Any]],
    mode: str,
    device: torch.device,
    num_experts: int,
    r_expert: int,
    alpha_expert: float,
    last_n_layers: int,
    router_layer: int,
    allocate_threshold: float,
    use_path_dict: bool,
    chunk_size: int,
    micro_steps: int,
    lr: float,
    max_ctx_len: int,
    max_query_len: int,
    eval_limit: int,
    seed: int,
    colliding_set: set[tuple[str, int]] | None,
) -> dict[str, Any]:
    """Run one complete streaming ShadowBridge/MoE arm with ZERO validation leakage & Parity Handoff."""
    set_all_seeds(seed)
    unwrap_lora(model)
    unwrap_moe_lora(model)
    wrapped, _ = inject_moe_lora(
        model, num_experts=num_experts, r_expert=r_expert, alpha_expert=alpha_expert, last_n_layers=last_n_layers
    )
    total_slow_params = sum(m.slow_A.numel() + m.slow_B.numel() for _, m in wrapped)

    router = PrototypeMoERouter(
        num_experts=num_experts,
        allocate_threshold=allocate_threshold,
        min_sim_threshold=-0.5 if num_experts == 1 else 0.05,  # K=1 always routes to Slow_0 once committed
        min_margin=0.0 if num_experts == 1 else 0.005,
        use_centering=(num_experts > 1),
    )
    path_router = PathDictionaryRouter(num_experts=num_experts) if use_path_dict else None
    guard = MoEVersionGuard()
    bridge = MoEShadowBridge(
        wrapped=wrapped,
        micro_steps=micro_steps,
        lr=lr,
        kl_weight_new=0.25,
        kl_weight_replay=0.5,
        max_val_loss_regression=0.35,
        parity_margin=0.15,
        max_expert_norm=25.0,
    )

    # Strictly per-expert stratified buffers (ZERO val leakage!)
    expert_bufs = [StratifiedEpisodicBuffer(max_replay=256, max_val=24, val_fraction=0.12, seed=seed + k) for k in range(num_experts)]
    unretired_fast_bundles: dict[int, FastAdapterBundle] = {}

    pending_events: list[tuple[str, dict[str, Any], str, dict[str, Any]]] = []
    chunk_logs: list[dict[str, Any]] = []
    expert_world_map: dict[int, list[str]] = {k: [] for k in range(num_experts)}
    after_each_world: list[dict[str, Any]] = []
    world_boundaries = {23, 47, 71, 95}

    t0 = time.perf_counter()
    for idx, (wid, pr) in enumerate(stream_events):
        p_txt = format_prompt_mode(wid, pr, mode)
        sft = tokenize_sft(tok, p_txt, pr["accepted_code"], max_len=max_query_len)
        pending_events.append((wid, pr, p_txt, sft))

        if len(pending_events) >= chunk_size:
            # 1) Assign chunk to an expert online (ZERO hidden world_id for PrototypeMoERouter!)
            chunk_prompts = [x[2] for x in pending_events]
            chunk_embs = embed_prompts_base(model, wrapped, tok, chunk_prompts, device, layer_idx=router_layer)
            if use_path_dict:
                assert path_router is not None
                k_sel = path_router.assign(chunk_prompts[0])
                assign_sim = 1.0
            elif num_experts == 1:
                k_sel = 0
                assign_sim = 1.0
                router.assign_or_allocate_expert([row for row in chunk_embs])
            else:
                k_sel, assign_sim = router.assign_or_allocate_expert([row for row in chunk_embs])

            expert_world_map[k_sel].append(pending_events[0][0])

            # 2) Route records cleanly into strictly disjoint val vs new/replay! (Fixes Astra Catch #1!)
            new_sft_clean: list[dict[str, Any]] = []
            buf_k = expert_bufs[k_sel]
            for j, (e_wid, e_pr, e_ptxt, e_sft) in enumerate(pending_events):
                rec = EpisodicRecord(
                    event_id=f"m_{idx}_{j}",
                    source="accepted_pr",
                    world_or_scope="online",
                    tokenized_sft=e_sft,
                    prompt_text=e_ptxt,
                    is_critical=(j == 0),
                    step_seen=idx,
                )
                r_dest = buf_k.accept_event(rec)
                if r_dest != "val":
                    new_sft_clean.append(e_sft)

            # 3) Build zero-backprop Fast_frozen snapshot on up to 4 verified PRs in this chunk
            prs_for_fast = [x[1] for x in pending_events[:4]]
            fast_frozen = build_fast_bundle_moe(
                model, wrapped, writer, tok, pending_events[0][0], prs_for_fast, mode, device,
                max_ctx_len=max_ctx_len, bundle_id=idx + 1,
            )

            # 4) Consolidate into Slow_shadow[k_sel]
            new_batches = [
                collate_sft(new_sft_clean[j : j + 2], tok.pad_token_id, device)
                for j in range(0, len(new_sft_clean), 2)
            ]
            rep_recs = buf_k.sample_replay(max(4, len(new_sft_clean)))
            rep_batches = [
                collate_sft([r.tokenized_sft for r in rep_recs[j : j + 2]], tok.pad_token_id, device)
                for j in range(0, len(rep_recs), 2)
            ] if rep_recs else []
            val_batches = [
                collate_sft([r.tokenized_sft for r in buf_k.val_records[j : j + 2]], tok.pad_token_id, device)
                for j in range(0, min(8, len(buf_k.val_records)), 2)
            ] if buf_k.val_records else []

            crep = bridge.consolidate_expert(
                model=model,
                expert_idx=k_sel,
                fast_frozen=fast_frozen,
                new_batches=new_batches,
                replay_batches=rep_batches,
                val_batches=val_batches,
                device=device,
                guard=guard,
            )

            if crep.committed:
                if use_path_dict:
                    assert path_router is not None
                    path_router.mark_committed(k_sel)
                else:
                    router.mark_expert_consolidated(k_sel, parity_reached=crep.parity_reached)
                if not crep.parity_reached:
                    # Parity Handoff Gate: keep Fast alive for this domain until Slow_k catches up!
                    unretired_fast_bundles[k_sel] = fast_frozen.detach_clone(device=device)
                    router.register_unretired_fast(k_sel, [row for row in chunk_embs])
                else:
                    unretired_fast_bundles.pop(k_sel, None)

            chunk_logs.append({
                "event_idx": idx,
                "true_world_diag": pending_events[0][0],
                "assigned_expert": k_sel,
                "assign_sim": round(assign_sim, 4),
                **crep.__dict__,
            })
            pending_events.clear()

        if idx in world_boundaries:
            wi = idx // 24
            if wi < len(eval_worlds):
                rp = "path_dict" if use_path_dict else ("fixed_slow_0" if num_experts == 1 else "proto_router")
                snap = evaluate_worlds_v8(
                    model, tok, [eval_worlds[wi]], mode, device, wrapped=wrapped,
                    route_policy=rp, router=router, path_router=path_router, router_layer=router_layer,
                    allow_fast=False, allow_slow=True, guard=guard, max_tasks=eval_limit,
                )
                after_each_world.append({
                    "world_id": eval_worlds[wi]["world_id"],
                    "rule_pct": snap["mean_rule_pct"],
                    "func_pct": snap["mean_func_pct"],
                    "routes": snap["route_counts"],
                })

    train_wall = time.perf_counter() - t0

    # Final evaluation: (1) Slow-Only, AND (2) Full v8 (Slow + Unretired/Active Fast Top-1) if MoE!
    rp_final = "path_dict" if use_path_dict else ("fixed_slow_0" if num_experts == 1 else "proto_router")
    final_slow_only = evaluate_worlds_v8(
        model, tok, eval_worlds, mode, device, wrapped=wrapped,
        route_policy=rp_final, router=router, path_router=path_router, router_layer=router_layer,
        allow_fast=False, allow_slow=True, guard=guard, max_tasks=eval_limit, colliding_set=colliding_set,
    )

    final_with_fast = None
    if (not use_path_dict) and num_experts > 1:
        final_with_fast = evaluate_worlds_v8(
            model, tok, eval_worlds, mode, device, wrapped=wrapped,
            route_policy="proto_router", router=router, router_layer=router_layer,
            allow_fast=True, allow_slow=True, unretired_fast_bundles=unretired_fast_bundles,
            guard=guard, max_tasks=eval_limit, colliding_set=colliding_set,
        )

    forgetting_pp = [
        round(snap["rule_pct"] - fin["rule_pct"], 2)
        for snap, fin in zip(after_each_world, final_slow_only["per_world"])
    ]

    unwrap_moe_lora(model)
    return {
        "num_experts": num_experts,
        "r_expert": r_expert,
        "total_slow_params": total_slow_params,
        "commits_accepted": bridge.commits_accepted,
        "commits_rejected": bridge.commits_rejected,
        "parity_handoffs": bridge.parity_handoffs,
        "unretired_fast_experts": sorted(unretired_fast_bundles.keys()),
        "kv_cache_invalidations": guard.cache_invalidations,
        "train_wall_seconds": round(train_wall, 2),
        "expert_world_assignments_diag": expert_world_map,
        "after_each_world": after_each_world,
        "forgetting_per_world_pp": forgetting_pp,
        "mean_old_forgetting_pp": round(sum(forgetting_pp[:-1]) / max(1, len(forgetting_pp) - 1), 2) if len(forgetting_pp) > 1 else 0.0,
        "final_slow_only": final_slow_only,
        "final_slow_plus_fast_top1": final_with_fast,
        "chunk_logs": chunk_logs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fair 8-arm MoE-LoRA v8 evaluation (Natural & Blind modes).")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--worlds-path", type=Path, default=ROOT / "data/dcm_v2_conventions/worlds_2axis_22.jsonl")
    ap.add_argument("--load-writer", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/moe_lora_v8_qwen3_4b_seed42")
    ap.add_argument("--modes", nargs="+", default=["natural", "blind"], choices=["natural", "blind"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--last-n-layers", type=int, default=16)
    ap.add_argument("--num-experts", type=int, default=4)
    ap.add_argument("--r-expert", type=int, default=8)
    ap.add_argument("--alpha-expert", type=float, default=16.0)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--micro-steps", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--eval-tasks-per-world", type=int, default=16)
    ap.add_argument("--prs-per-world", type=int, default=24)
    ap.add_argument("--max-ctx-len", type=int, default=384)
    ap.add_argument("--max-query-len", type=int, default=576)
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / f"results_v8_seed{args.seed}.json"

    all_worlds = load_worlds(args.worlds_path)
    pilot_worlds = [w for w in all_worlds if w["split"] == "pilot"]
    locked_worlds = [w for w in all_worlds if w["split"] == "locked"]
    test_worlds = locked_worlds[12:16]  # locked_12, locked_13, locked_14, locked_15 (100% unseen!)
    print(f"[v8] Loaded {len(all_worlds)} worlds; pilots={[w['world_id'] for w in pilot_worlds]}, unseen_test={[w['world_id'] for w in test_worlds]}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = None
    for extra in ({"dtype": dtype, "use_kernels": False}, {"dtype": dtype}, {"torch_dtype": dtype}):
        try:
            model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation="sdpa", **extra)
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

    # Discover exact specs of last 8 layers for loading pre-trained FastWriter4B (0 retraining!)
    tmp_w8, specs8 = inject_moe_lora(model, num_experts=1, r_expert=8, alpha_expert=16.0, last_n_layers=8)
    unwrap_moe_lora(model)
    num_layers = int(getattr(model.config, "num_hidden_layers", 36))
    hidden_size = int(getattr(model.config, "hidden_size", 2560))
    writer = FastWriter4B(
        hidden_size=hidden_size,
        num_model_layers=num_layers,
        target_specs=specs8,
        r_fast=6,
        writer_dim=192,
        num_heads=4,
        num_blocks=2,
    ).to(device)
    writer.load_state_dict(torch.load(args.load_writer, map_location=device, weights_only=True))
    writer.eval()
    print(f"[v8] Loaded pre-trained FastWriter4B ({sum(p.numel() for p in writer.parameters()):,} params) from {args.load_writer}")

    # Deterministic 96-event stream across 4 unseen worlds (24 PRs each)
    stream_96: list[tuple[str, dict[str, Any]]] = []
    for w in test_worlds:
        for pr in w["history"][: args.prs_per_world]:
            stream_96.append((w["world_id"], pr))

    report: dict[str, Any] = {
        "config": {
            "model": args.model,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "seed": args.seed,
            "modes": args.modes,
            "last_n_layers": args.last_n_layers,
            "num_experts": args.num_experts,
            "r_expert": args.r_expert,
            "alpha_expert": args.alpha_expert,
            "monolithic_r": args.num_experts * args.r_expert,
            "monolithic_alpha": args.num_experts * args.alpha_expert,
            "chunk_size": args.chunk_size,
            "micro_steps": args.micro_steps,
            "lr": args.lr,
            "n_stream_events": len(stream_96),
            "test_worlds": [w["world_id"] for w in test_worlds],
        },
        "modes": {},
    }

    for mode in args.modes:
        print(f"\n==================== MODE: {mode.upper()} ====================")
        colliding_set = detect_colliding_queries(test_worlds, mode, args.eval_tasks_per_world)
        print(f"  [{mode}] Identical-input conflicting queries detected: {len(colliding_set)} / {len(test_worlds) * args.eval_tasks_per_world}")

        # 0) Pilot-only Layer-0 vs Layer-27 prototype calibration (ZERO test-world leakage!)
        w_cal, _ = inject_moe_lora(model, num_experts=1, r_expert=8, alpha_expert=16.0, last_n_layers=args.last_n_layers)
        cal = calibrate_router_on_pilots(model, w_cal, tok, pilot_worlds, mode, device, candidate_layers=(0, 27))
        router_layer = int(cal["selected_layer"])
        alloc_thr = float(cal["selected_allocate_threshold"])
        print(f"  [{mode}] Pilot calibration: selected layer={router_layer}, alloc_thr={alloc_thr}, details={cal['candidates']}")

        # Arm 1: Base (0 memory)
        arm_base = evaluate_worlds_v8(
            model, tok, test_worlds, mode, device, wrapped=w_cal, route_policy="base",
            max_tasks=args.eval_tasks_per_world, colliding_set=colliding_set,
        )
        print(f"  [1. Base]                rule={arm_base['mean_rule_pct']}%  func={arm_base['mean_func_pct']}%  toks={arm_base['mean_prompt_tokens']}")

        # Arm 2: True Shared-History BM25 RAG top-2 (NO world_id pre-filter!)
        bm25_docs = [(format_pr_event_mode(wid, pr, mode), pr) for wid, pr in stream_96]
        bm25 = SharedBM25Retriever(bm25_docs)
        arm_rag = evaluate_worlds_v8(
            model, tok, test_worlds, mode, device, wrapped=w_cal, route_policy="base",
            bm25=bm25, rag_top_k=2, max_tasks=args.eval_tasks_per_world, colliding_set=colliding_set,
        )
        print(f"  [2. RAG-BM25 Shared]     rule={arm_rag['mean_rule_pct']}%  func={arm_rag['mean_func_pct']}%  toks={arm_rag['mean_prompt_tokens']}")

        # Arm 3: Fast-Only (0 backprop, per-world 4 PRs, 0 extra prompt tokens)
        t_f0 = time.perf_counter()
        per_w_fast: dict[str, FastAdapterBundle] = {}
        for w in test_worlds:
            per_w_fast[w["world_id"]] = build_fast_bundle_moe(
                model, w_cal, writer, tok, w["world_id"], w["history"][:4], mode, device, max_ctx_len=args.max_ctx_len
            )
        fast_ms = round((time.perf_counter() - t_f0) * 1000.0 / (4 * len(test_worlds)), 2)
        arm_fast = evaluate_worlds_v8(
            model, tok, test_worlds, mode, device, wrapped=w_cal, route_policy="fixed_fast",
            per_world_fast_bundles=per_w_fast, max_tasks=args.eval_tasks_per_world, colliding_set=colliding_set,
        )
        arm_fast["ms_per_event_write"] = fast_ms
        print(f"  [3. Fast-Only]           rule={arm_fast['mean_rule_pct']}%  func={arm_fast['mean_func_pct']}%  write={fast_ms}ms  toks={arm_fast['mean_prompt_tokens']}")
        unwrap_moe_lora(model)

        # Arm 4: Parameter-Matched Online Single-LoRA (r=32, alpha=64, last 16 layers)
        r_mono = args.num_experts * args.r_expert
        alpha_mono = args.num_experts * args.alpha_expert
        arm_single = run_online_single_lora_last_k(
            model, tok, stream_96, test_worlds, mode, device,
            last_n_layers=args.last_n_layers, r=r_mono, alpha=alpha_mono,
            chunk_size=args.chunk_size, micro_steps=args.micro_steps, lr=args.lr,
            max_query_len=args.max_query_len, eval_limit=args.eval_tasks_per_world,
            seed=args.seed + 100, colliding_set=colliding_set,
        )
        print(f"  [4. Online Single r={r_mono}] rule={arm_single['final']['mean_rule_pct']}%  func={arm_single['final']['mean_func_pct']}%  forget={arm_single['mean_old_forgetting_pp']}pp")

        # Arm 5: ShadowBridge K=1 (r=32, alpha=64, last 16 layers — consolidation control!)
        arm_sb_k1 = run_moe_stream_arm(
            model, tok, writer, stream_96, test_worlds, mode, device,
            num_experts=1, r_expert=r_mono, alpha_expert=alpha_mono, last_n_layers=args.last_n_layers,
            router_layer=router_layer, allocate_threshold=alloc_thr, use_path_dict=False,
            chunk_size=args.chunk_size, micro_steps=args.micro_steps, lr=args.lr,
            max_ctx_len=args.max_ctx_len, max_query_len=args.max_query_len,
            eval_limit=args.eval_tasks_per_world, seed=args.seed + 200, colliding_set=colliding_set,
        )
        print(f"  [5. ShadowBridge K=1]    rule={arm_sb_k1['final_slow_only']['mean_rule_pct']}%  func={arm_sb_k1['final_slow_only']['mean_func_pct']}%  forget={arm_sb_k1['mean_old_forgetting_pp']}pp  commits={arm_sb_k1['commits_accepted']}/12")

        # Arm 6 & 7: MoE K=4 (r=8 each, last 16 layers) — Slow-Only AND Full v8 (+ Fast Top-1 Parity Handoff)!
        arm_moe = run_moe_stream_arm(
            model, tok, writer, stream_96, test_worlds, mode, device,
            num_experts=args.num_experts, r_expert=args.r_expert, alpha_expert=args.alpha_expert,
            last_n_layers=args.last_n_layers, router_layer=router_layer, allocate_threshold=alloc_thr,
            use_path_dict=False, chunk_size=args.chunk_size, micro_steps=args.micro_steps, lr=args.lr,
            max_ctx_len=args.max_ctx_len, max_query_len=args.max_query_len,
            eval_limit=args.eval_tasks_per_world, seed=args.seed + 300, colliding_set=colliding_set,
        )
        print(f"  [6. MoE K=4 Slow-Only]   rule={arm_moe['final_slow_only']['mean_rule_pct']}%  func={arm_moe['final_slow_only']['mean_func_pct']}%  forget={arm_moe['mean_old_forgetting_pp']}pp  commits={arm_moe['commits_accepted']}/12")
        if arm_moe["final_slow_plus_fast_top1"] is not None:
            f7 = arm_moe["final_slow_plus_fast_top1"]
            print(f"  [7. MoE K=4 + Fast Top1] rule={f7['mean_rule_pct']}%  func={f7['mean_func_pct']}%  routes={f7['route_counts']}")

        # Arm 8: Path-Dictionary MoE (Natural shortcut control!)
        arm_path = None
        if mode == "natural":
            arm_path = run_moe_stream_arm(
                model, tok, writer, stream_96, test_worlds, mode, device,
                num_experts=args.num_experts, r_expert=args.r_expert, alpha_expert=args.alpha_expert,
                last_n_layers=args.last_n_layers, router_layer=router_layer, allocate_threshold=alloc_thr,
                use_path_dict=True, chunk_size=args.chunk_size, micro_steps=args.micro_steps, lr=args.lr,
                max_ctx_len=args.max_ctx_len, max_query_len=args.max_query_len,
                eval_limit=args.eval_tasks_per_world, seed=args.seed + 400, colliding_set=colliding_set,
            )
            print(f"  [8. Path-Dict MoE]       rule={arm_path['final_slow_only']['mean_rule_pct']}%  func={arm_path['final_slow_only']['mean_func_pct']}%  forget={arm_path['mean_old_forgetting_pp']}pp")

        report["modes"][mode] = {
            "colliding_query_count": len(colliding_set),
            "pilot_calibration": cal,
            "1_base": arm_base,
            "2_rag_bm25_shared": arm_rag,
            "3_fast_only": arm_fast,
            "4_online_single_r32": arm_single,
            "5_shadow_bridge_k1_r32": arm_sb_k1,
            "6_7_moe_k4_r8_proto": arm_moe,
            "8_path_dict_moe": arm_path,
        }
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [v8] Saved checkpoint report to {report_path}")

    print(f"\n[v8 DONE] Full report saved: {report_path}")


if __name__ == "__main__":
    main()
