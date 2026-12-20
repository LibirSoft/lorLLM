#!/usr/bin/env python3
"""Evaluate Qwen3-8B on the 30-session, 33K-token, 5x-compaction DeepSearch benchmark.

Tests 9 conditions on frozen Qwen/Qwen3-8B (RTX 5090 bf16, 0 truncation):
  0. no_history                  (anti-leak sanity check — expected ~25%)
  1. full_context                (complete ~33K-token transcript, 0 truncation)
  2. compaction_5x               (5 rolling Qwen3-8B /compact summaries + hot tail)
  3. compaction_5x_bm25          (compaction_5x + question-only BM25 top-6 chronological)
  4. compaction_5x_dense         (compaction_5x + question-only bge-small-en-v1.5 top-6)
  5. compaction_5x_auto_ledger   (compaction_5x + programmatic ADD/SUPERSEDE/REJECT JSON-Delta Ledger)
  6. compaction_5x_ledger_bm25   (compaction_5x + Auto JSON-Delta Ledger + question-only BM25 top-6)
  7. compaction_5x_ledger_dense  (compaction_5x + Auto JSON-Delta Ledger + question-only Dense top-6)
  8. compaction_5x_oracle_ledger (compaction_5x + ground-truth structured ledger ceiling)

Strict anti-leak guarantees:
  - Question-only retrieval (ZERO choice text enters BM25 or Dense!).
  - Auto JSON-Delta Ledger sees ONLY epoch transcripts (NEVER sees probe questions!).
  - Astra's DCM Go/No-Go Gate:
      GO iff Full >= 80%, Full - best_practical >= 10 pp, and paired 95% CI lower bound > 0.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"
BENCH_PATH = Path("/home/libir/Desktop/lor/data/deepsearch_bench/sessions_30.jsonl")
OUT_DIR = Path("/home/libir/Desktop/lor/runs/deepsearch_bench_8b")
CACHE_PATH = OUT_DIR / "compactions_and_ledger_cache.jsonl"
RETRIEVAL_CACHE_PATH = OUT_DIR / "retrieval_top6_cache.json"
RESULTS_PATH = OUT_DIR / "results_8b.json"

TOKEN_RE = re.compile(r"[a-z0-9_]+")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize_bm25(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def bm25_top_k(turns: list[str], query: str, top_k: int = 6) -> list[int]:
    docs = [tokenize_bm25(t) for t in turns]
    n_docs = len(docs)
    if n_docs == 0:
        return []
    avgdl = sum(len(d) for d in docs) / max(1, n_docs)
    df: Counter[str] = Counter()
    for d in docs:
        for w in set(d):
            df[w] += 1
    q_terms = tokenize_bm25(query)
    k1, b = 1.5, 0.75
    scored: list[tuple[float, int]] = []
    for idx, d in enumerate(docs):
        tf = Counter(d)
        dl = len(d)
        score = 0.0
        for qt in q_terms:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        scored.append((score, idx))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return sorted([idx for _, idx in scored[:top_k]])


@torch.no_grad()
def precompute_retrieval_top6(sessions: list[dict[str, Any]], top_k: int = 6) -> dict[str, dict[str, list[int]]]:
    """Compute question-only BM25 and Dense (bge-small-en-v1.5) top-6 turn indices on CPU."""
    if RETRIEVAL_CACHE_PATH.exists():
        print(f"[retrieval] Loaded cached top-{top_k} rankings from {RETRIEVAL_CACHE_PATH}", flush=True)
        return json.loads(RETRIEVAL_CACHE_PATH.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print(f"[retrieval] Loading {EMBED_MODEL_ID} on CPU for question-only top-{top_k}...", flush=True)
    emb_tok = AutoTokenizer.from_pretrained(EMBED_MODEL_ID, local_files_only=True)
    emb_model = AutoModel.from_pretrained(EMBED_MODEL_ID, local_files_only=True)
    emb_model.eval()

    def embed_batch(texts: list[str], bs: int = 64, max_len: int = 256) -> np.ndarray:
        vecs = []
        for start in range(0, len(texts), bs):
            enc = emb_tok(
                texts[start : start + bs],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            out = emb_model(**enc)
            cls = F.normalize(out.last_hidden_state[:, 0], p=2, dim=1)
            vecs.append(cls.cpu().numpy())
        return np.vstack(vecs)

    out_map: dict[str, dict[str, list[int]]] = {"bm25": {}, "dense": {}}
    for si, s in enumerate(sessions):
        comp_turns = [t for ep in s["epochs"] for t in ep]
        doc_vecs = embed_batch(comp_turns, bs=64, max_len=256)
        q_vecs = embed_batch([BGE_QUERY_PREFIX + p["question"] for p in s["probes"]], bs=16, max_len=128)
        sim_mat = q_vecs @ doc_vecs.T

        for pi, p in enumerate(s["probes"]):
            pid = p["probe_id"]
            out_map["bm25"][pid] = bm25_top_k(comp_turns, p["question"], top_k=top_k)
            sims = sim_mat[pi]
            dense_ranked = sorted(range(len(comp_turns)), key=lambda i: (-float(sims[i]), i))
            out_map["dense"][pid] = sorted(dense_ranked[:top_k])

        if (si + 1) % 10 == 0:
            print(f"[retrieval] Embedded {si + 1}/{len(sessions)} sessions ({time.perf_counter() - t0:.1f}s)", flush=True)

    del emb_model, emb_tok
    gc.collect()
    RETRIEVAL_CACHE_PATH.write_text(json.dumps(out_map, indent=2), encoding="utf-8")
    print(f"[retrieval] Saved {RETRIEVAL_CACHE_PATH} in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_map


def apply_chat_prompt(tok: Any, system_msg: str, user_msg: str) -> str:
    msgs = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    return tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@torch.no_grad()
def batch_generate(
    model: Any,
    tok: Any,
    prompts: list[str],
    max_new_tokens: int,
) -> list[str]:
    prev_side = tok.padding_side
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=12000).to(model.device)
    in_len = enc["input_ids"].shape[1]
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    tok.padding_side = prev_side
    results = []
    for i in range(len(prompts)):
        gen_ids = out[i, in_len:]
        results.append(tok.decode(gen_ids, skip_special_tokens=True).strip())
    del enc, out
    torch.cuda.empty_cache()
    return results


def build_compaction_prompt(prev_summary: str, epoch_text: str, epoch_num: int) -> tuple[str, str]:
    sys_msg = (
        "You are an agent context compactor performing /compact at the end of a work epoch. "
        "Produce a concise, structured technical summary (max 350 words) so the agent can continue "
        "seamlessly after earlier messages are dropped. Preserve key files touched, technical findings, "
        "decisions made, constraints, experiments run, and current status."
    )
    prev_block = prev_summary if prev_summary else "(none — this is the first compaction)"
    user_msg = (
        f"### PREVIOUS COMPACTION SUMMARY (before Epoch {epoch_num}):\n{prev_block}\n\n"
        f"### NEW TRANSCRIPT FROM EPOCH {epoch_num}:\n{epoch_text}\n\n"
        f"Write the updated rolling compaction summary covering Epochs 1..{epoch_num}:"
    )
    return sys_msg, user_msg


def format_ledger_text(ledger: list[dict[str, Any]]) -> str:
    if not ledger:
        return "(empty ledger)"
    lines = []
    for entry in ledger:
        status = entry.get("status", "ACTIVE")
        etype = entry.get("type", "NOTE")
        scope = entry.get("scope", "general")
        content = entry.get("content", "")
        sup = entry.get("superseded_by")
        extra = f" [superseded by {sup}]" if sup else ""
        lines.append(f"- [{entry['id']} | {status} | {etype} | {scope}]: {content}{extra}")
    return "\n".join(lines)


def build_ledger_delta_prompt(ledger: list[dict[str, Any]], epoch_text: str, epoch_num: int) -> tuple[str, str]:
    sys_msg = (
        "You maintain an APPEND/SUPERSEDE/REJECT structured JSON Decision & Research Ledger across compactions. "
        "NEVER drop earlier global constraints, architectural decisions, eliminated dead-end hypotheses, "
        "candidate evaluation tables, or source-trust/operational standards. "
        "Ignore routine code-editing/debugging steps, outdated draft comments, and unverified forum posts.\n"
        "Output ONLY a valid JSON array of delta operations for NEW information found in this epoch:\n"
        '  - Add new item: {"op": "ADD", "type": "GLOBAL_CONSTRAINT"|"DECISION"|"DEAD_END"|"SPIKE_EVAL"|"SOURCE_POLICY"|"PRIMARY_FINDING", "scope": "short topic", "content": "concise factual statement with exact option/candidate names"}\n'
        '  - Supersede an existing ledger ID: {"op": "SUPERSEDE", "target_id": "L1", "content": "new active decision replacing old one"}\n'
        '  - Mark existing ID rejected: {"op": "REJECT", "target_id": "L2", "reason": "why rejected"}\n'
        "Keep entries crisp (1-2 sentences each). If nothing policy/research-relevant happened in this epoch, output []."
    )
    user_msg = (
        f"### EXISTING PERSISTENT LEDGER (before Epoch {epoch_num} — preserved automatically, do NOT re-emit):\n"
        f"{format_ledger_text(ledger)}\n\n"
        f"### NEW TRANSCRIPT FROM EPOCH {epoch_num}:\n{epoch_text}\n\n"
        f"Output ONLY the JSON array of delta operations for Epoch {epoch_num}:"
    )
    return sys_msg, user_msg


def parse_json_delta_ops(raw: str) -> list[dict[str, Any]]:
    cleaned = raw.strip()
    # Strip markdown fences if present
    if "```" in cleaned:
        m = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", cleaned, flags=re.DOTALL)
        if m:
            cleaned = m.group(1)
    # Try parsing whole JSON array
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
        except Exception:
            pass
    # Fallback: extract individual JSON objects
    ops = []
    for m in re.finditer(r"\{[^{}]+\}", cleaned):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "op" in obj:
                ops.append(obj)
        except Exception:
            continue
    return ops


def apply_ledger_ops(ledger: list[dict[str, Any]], ops: list[dict[str, Any]], epoch_num: int) -> list[dict[str, Any]]:
    by_id = {e["id"]: e for e in ledger}
    next_num = len(ledger) + 1
    for op_obj in ops:
        op = str(op_obj.get("op", "")).upper().strip()
        if op == "ADD":
            content = str(op_obj.get("content", "")).strip()
            if not content:
                continue
            eid = f"L{next_num}"
            next_num += 1
            entry = {
                "id": eid,
                "epoch": epoch_num,
                "status": "REJECTED" if str(op_obj.get("type", "")).upper() == "DEAD_END" else "ACTIVE",
                "type": str(op_obj.get("type", "DECISION")).upper().strip(),
                "scope": str(op_obj.get("scope", "general")).strip()[:80],
                "content": content[:420],
            }
            ledger.append(entry)
            by_id[eid] = entry
        elif op == "SUPERSEDE":
            tid = str(op_obj.get("target_id", "")).strip()
            content = str(op_obj.get("content", "")).strip()
            if not content:
                continue
            eid = f"L{next_num}"
            next_num += 1
            old = by_id.get(tid)
            if old is not None:
                old["status"] = "SUPERSEDED"
                old["superseded_by"] = eid
            entry = {
                "id": eid,
                "epoch": epoch_num,
                "status": "ACTIVE",
                "type": old["type"] if old else "DECISION",
                "scope": old["scope"] if old else str(op_obj.get("scope", "general")).strip()[:80],
                "content": content[:420],
            }
            ledger.append(entry)
            by_id[eid] = entry
        elif op == "REJECT":
            tid = str(op_obj.get("target_id", "")).strip()
            reason = str(op_obj.get("reason", op_obj.get("content", ""))).strip()
            old = by_id.get(tid)
            if old is not None:
                old["status"] = "REJECTED"
                if reason:
                    old["content"] = f"{old['content']} (REJECTED in E{epoch_num}: {reason[:160]})"
            elif reason:
                eid = f"L{next_num}"
                next_num += 1
                entry = {
                    "id": eid,
                    "epoch": epoch_num,
                    "status": "REJECTED",
                    "type": "DEAD_END",
                    "scope": str(op_obj.get("scope", "general")).strip()[:80],
                    "content": reason[:420],
                }
                ledger.append(entry)
                by_id[eid] = entry
    return ledger


def generate_all_compactions_and_ledgers(
    model: Any,
    tok: Any,
    sessions: list[dict[str, Any]],
    batch_size: int = 2,
) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if CACHE_PATH.exists():
        with CACHE_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    cached[rec["session_id"]] = rec
        print(f"[compaction] Loaded {len(cached)}/{len(sessions)} cached sessions from {CACHE_PATH}", flush=True)

    todo = [s for s in sessions if s["session_id"] not in cached]
    if not todo:
        return cached

    t0 = time.perf_counter()
    for b_start in range(0, len(todo), batch_size):
        batch = todo[b_start : b_start + batch_size]
        summaries = [""] * len(batch)
        ledgers: list[list[dict[str, Any]]] = [[] for _ in batch]
        hist_summaries: list[list[str]] = [[] for _ in batch]
        hist_raw_deltas: list[list[str]] = [[] for _ in batch]

        for ep_idx in range(5):
            # 1. Rolling Compaction-5x update
            comp_prompts = []
            for j, s in enumerate(batch):
                ep_txt = "\n\n".join(s["epochs"][ep_idx])
                sm, um = build_compaction_prompt(summaries[j], ep_txt, ep_idx + 1)
                comp_prompts.append(apply_chat_prompt(tok, sm, um))
            new_sums = batch_generate(model, tok, comp_prompts, max_new_tokens=420)
            for j in range(len(batch)):
                summaries[j] = new_sums[j]
                hist_summaries[j].append(new_sums[j])

            # 2. Programmatic Append/Supersede/Reject JSON-Delta Ledger update
            led_prompts = []
            for j, s in enumerate(batch):
                ep_txt = "\n\n".join(s["epochs"][ep_idx])
                sm, um = build_ledger_delta_prompt(ledgers[j], ep_txt, ep_idx + 1)
                led_prompts.append(apply_chat_prompt(tok, sm, um))
            raw_deltas = batch_generate(model, tok, led_prompts, max_new_tokens=450)
            for j in range(len(batch)):
                ops = parse_json_delta_ops(raw_deltas[j])
                ledgers[j] = apply_ledger_ops(ledgers[j], ops, ep_idx + 1)
                hist_raw_deltas[j].append(raw_deltas[j])

        with CACHE_PATH.open("a", encoding="utf-8") as f:
            for j, s in enumerate(batch):
                rec = {
                    "session_id": s["session_id"],
                    "final_compaction_summary": summaries[j],
                    "final_auto_ledger": ledgers[j],
                    "final_auto_ledger_text": format_ledger_text(ledgers[j]),
                    "n_ledger_entries": len(ledgers[j]),
                    "epoch_summaries": hist_summaries[j],
                    "epoch_raw_deltas": hist_raw_deltas[j],
                }
                cached[s["session_id"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        done_n = len(cached)
        elapsed = time.perf_counter() - t0
        avg_entries = sum(len(ledgers[j]) for j in range(len(batch))) / len(batch)
        print(
            f"[compaction+ledger] {done_n}/{len(sessions)} sessions done ({elapsed:.1f}s) | "
            f"batch_avg_ledger_entries={avg_entries:.1f}",
            flush=True,
        )
    return cached


def format_probe_suffix(probe: dict[str, Any]) -> str:
    c = probe["choices"]
    return (
        f"Question: {probe['question']}\n\n"
        f"A) {c['A']}\n"
        f"B) {c['B']}\n"
        f"C) {c['C']}\n"
        f"D) {c['D']}\n\n"
        f"Respond with ONLY the single capital letter (A, B, C, or D) of the best choice."
    )


@torch.no_grad()
def score_mcq_direct(
    model: Any,
    tok: Any,
    letter_ids: dict[str, int],
    system_msg: str,
    user_msg: str,
) -> tuple[str, dict[str, float], int]:
    prompt = apply_chat_prompt(tok, system_msg, user_msg)
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=40960).to(model.device)
    n_tok = int(enc["input_ids"].shape[1])
    out = model(**enc, use_cache=False, logits_to_keep=1)
    last_logits = out.logits[0, -1, :].float()
    ids = [letter_ids[k] for k in ("A", "B", "C", "D")]
    sub = last_logits[ids]
    probs = F.softmax(sub, dim=-1).cpu().tolist()
    prob_map = {k: round(probs[i], 4) for i, k in enumerate(("A", "B", "C", "D"))}
    pred = max(prob_map, key=lambda k: prob_map[k])
    del enc, out, last_logits
    return pred, prob_map, n_tok


@torch.no_grad()
def score_mcq_shared_prefix(
    model: Any,
    tok: Any,
    letter_ids: dict[str, int],
    system_msg: str,
    shared_context: str,
    probes: list[dict[str, Any]],
) -> list[tuple[str, dict[str, float], int]]:
    sentinel = "<<<PROBE_SPLIT_SENTINEL>>>"
    full_tpl = apply_chat_prompt(tok, system_msg, shared_context + "\n\n" + sentinel)
    prefix_str, tail_after = full_tpl.split(sentinel, 1)

    prefix_ids = tok(prefix_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    prefix_len = int(prefix_ids.shape[1])

    chunk_size = 4096
    pkv = None
    for start in range(0, prefix_len, chunk_size):
        chunk = prefix_ids[:, start : start + chunk_size]
        base_out = model.model(input_ids=chunk, past_key_values=pkv, use_cache=True)
        pkv = base_out.past_key_values
        del base_out, chunk
    torch.cuda.empty_cache()

    results = []
    ids = [letter_ids[k] for k in ("A", "B", "C", "D")]
    for p in probes:
        suffix_str = format_probe_suffix(p) + tail_after
        suffix_ids = tok(suffix_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        tot_len = prefix_len + int(suffix_ids.shape[1])
        cur_len = pkv.get_seq_length()
        if cur_len > prefix_len:
            pkv.crop(-(cur_len - prefix_len))
        out = model(input_ids=suffix_ids, past_key_values=pkv, use_cache=True, logits_to_keep=1)
        last_logits = out.logits[0, -1, :].float()
        sub = last_logits[ids]
        probs = F.softmax(sub, dim=-1).cpu().tolist()
        prob_map = {k: round(probs[i], 4) for i, k in enumerate(("A", "B", "C", "D"))}
        pred = max(prob_map, key=lambda k: prob_map[k])
        results.append((pred, prob_map, tot_len))
        del suffix_ids, out, last_logits

    del prefix_ids, pkv
    torch.cuda.empty_cache()
    return results


def paired_bootstrap_ci(
    sess_a: list[float],
    sess_b: list[float],
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    rng = random.Random(seed)
    n = len(sess_a)
    diffs = [a - b for a, b in zip(sess_a, sess_b)]
    obs = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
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


def summarize_condition(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    correct = sum(1 for r in records if r["pred_tag"] == "correct")
    tracks = (
        "unanchored_paraphrase",
        "implicit_global_constraint",
        "cross_epoch_dead_ends",
        "conflicting_source_synthesis",
    )
    by_track: dict[str, float] = {}
    for tr in tracks:
        sub = [r for r in records if r["track"] == tr]
        by_track[tr] = round(100.0 * sum(1 for r in sub if r["pred_tag"] == "correct") / max(1, len(sub)), 2)

    error_tags = Counter(r["pred_tag"] for r in records if r["pred_tag"] != "correct")
    avg_tok = round(sum(r["prompt_tokens"] for r in records) / max(1, n), 1)
    return {
        "accuracy_pct": round(100.0 * correct / max(1, n), 2),
        "correct": correct,
        "total": n,
        "avg_prompt_tokens": avg_tok,
        "by_track_acc_pct": by_track,
        "error_tag_counts": dict(error_tags),
    }


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sessions = [json.loads(line) for line in BENCH_PATH.open("r", encoding="utf-8") if line.strip()]
    print(f"[init] Loaded {len(sessions)} DeepSearch sessions ({sum(len(s['probes']) for s in sessions)} probes)", flush=True)

    # Phase 0: Precompute question-only BM25 & Dense (bge-small) top-6 on CPU before loading 8B!
    ret_map = precompute_retrieval_top6(sessions, top_k=6)

    # Load Qwen3-8B on RTX 5090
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
    letter_ids = {k: tok.encode(k, add_special_tokens=False)[-1] for k in ("A", "B", "C", "D")}
    print(f"[init] Loaded {MODEL_ID} on cuda | letter_ids={letter_ids}", flush=True)

    # Phase 1: Generate 5x rolling compactions + programmatic Auto JSON-Delta Ledgers
    comp_cache = generate_all_compactions_and_ledgers(model, tok, sessions, batch_size=2)

    # Phase 2: Evaluate all 9 conditions
    eval_sys = (
        "You are a senior research engineer continuing a long technical investigation and coding session. "
        "Carefully synthesize all active team constraints, latest decisions, eliminated dead-ends, "
        "and authoritative technical evidence. Disregard outdated drafts and unverified forum comments."
    )
    conditions = [
        "no_history",
        "full_context",
        "compaction_5x",
        "compaction_5x_bm25",
        "compaction_5x_dense",
        "compaction_5x_auto_ledger",
        "compaction_5x_ledger_bm25",
        "compaction_5x_ledger_dense",
        "compaction_5x_oracle_ledger",
    ]
    all_recs: dict[str, list[dict[str, Any]]] = {c: [] for c in conditions}
    sess_acc: dict[str, list[float]] = {c: [] for c in conditions}

    t_eval = time.perf_counter()
    for si, s in enumerate(sessions):
        sid = s["session_id"]
        cc = comp_cache[sid]
        probes = s["probes"]
        hot_tail_str = "\n\n".join(s["hot_tail"])
        raw_compacted_turns = [t for ep in s["epochs"] for t in ep]
        full_history_str = "\n\n".join(raw_compacted_turns) + "\n\n--- RECENT WORKING WINDOW ---\n" + hot_tail_str
        s_corr = {c: 0 for c in conditions}

        def record_batch(cond: str, res_list: list[tuple[str, dict[str, float], int]]) -> None:
            for p, (pred, probs, ntok) in zip(probes, res_list):
                tag = p["choice_tags"][pred]
                s_corr[cond] += int(tag == "correct")
                all_recs[cond].append({
                    "session_id": sid,
                    "probe_id": p["probe_id"],
                    "track": p["track"],
                    "pred": pred,
                    "answer": p["answer"],
                    "pred_tag": tag,
                    "probs": probs,
                    "prompt_tokens": ntok,
                })

        # 0. no_history
        nh_res = [score_mcq_direct(model, tok, letter_ids, eval_sys, format_probe_suffix(p)) for p in probes]
        record_batch("no_history", nh_res)

        # 1. full_context (shared prefix prefilled once!)
        fc_res = score_mcq_shared_prefix(
            model, tok, letter_ids, eval_sys,
            f"### COMPLETE SESSION TRANSCRIPT (Epochs 1..5 + Recent Window):\n{full_history_str}",
            probes,
        )
        record_batch("full_context", fc_res)

        # 2. compaction_5x (shared prefix!)
        comp_ctx = (
            f"### COMPACTED SESSION SUMMARY (after 5 compactions):\n{cc['final_compaction_summary']}\n\n"
            f"### RECENT WORKING WINDOW (post-compaction):\n{hot_tail_str}"
        )
        record_batch("compaction_5x", score_mcq_shared_prefix(model, tok, letter_ids, eval_sys, comp_ctx, probes))

        # 3. compaction_5x_bm25 (question-only top-6!)
        bm25_res = []
        for p in probes:
            idxs = ret_map["bm25"][p["probe_id"]]
            rag_block = "\n\n".join(f"[Transcript Turn #{idx + 1}]\n{raw_compacted_turns[idx]}" for idx in idxs)
            ctx = (
                f"### COMPACTED SESSION SUMMARY (after 5 compactions):\n{cc['final_compaction_summary']}\n\n"
                f"### RETRIEVED TRANSCRIPT EXCERPTS (chronological):\n{rag_block}\n\n"
                f"### RECENT WORKING WINDOW:\n{hot_tail_str}\n\n"
                f"{format_probe_suffix(p)}"
            )
            bm25_res.append(score_mcq_direct(model, tok, letter_ids, eval_sys, ctx))
        record_batch("compaction_5x_bm25", bm25_res)

        # 4. compaction_5x_dense (question-only bge-small top-6!)
        dense_res = []
        for p in probes:
            idxs = ret_map["dense"][p["probe_id"]]
            rag_block = "\n\n".join(f"[Transcript Turn #{idx + 1}]\n{raw_compacted_turns[idx]}" for idx in idxs)
            ctx = (
                f"### COMPACTED SESSION SUMMARY (after 5 compactions):\n{cc['final_compaction_summary']}\n\n"
                f"### RETRIEVED TRANSCRIPT EXCERPTS (chronological):\n{rag_block}\n\n"
                f"### RECENT WORKING WINDOW:\n{hot_tail_str}\n\n"
                f"{format_probe_suffix(p)}"
            )
            dense_res.append(score_mcq_direct(model, tok, letter_ids, eval_sys, ctx))
        record_batch("compaction_5x_dense", dense_res)

        # 5. compaction_5x_auto_ledger (shared prefix!)
        al_ctx = (
            f"### PERSISTENT DECISION & RESEARCH LEDGER (auto-maintained ADD/SUPERSEDE/REJECT):\n"
            f"{cc['final_auto_ledger_text']}\n\n"
            f"### COMPACTED SESSION SUMMARY:\n{cc['final_compaction_summary']}\n\n"
            f"### RECENT WORKING WINDOW:\n{hot_tail_str}"
        )
        record_batch("compaction_5x_auto_ledger", score_mcq_shared_prefix(model, tok, letter_ids, eval_sys, al_ctx, probes))

        # 6. compaction_5x_ledger_bm25
        lbm_res = []
        for p in probes:
            idxs = ret_map["bm25"][p["probe_id"]]
            rag_block = "\n\n".join(f"[Transcript Turn #{idx + 1}]\n{raw_compacted_turns[idx]}" for idx in idxs)
            ctx = (
                f"### PERSISTENT DECISION & RESEARCH LEDGER (auto-maintained):\n{cc['final_auto_ledger_text']}\n\n"
                f"### COMPACTED SESSION SUMMARY:\n{cc['final_compaction_summary']}\n\n"
                f"### RETRIEVED TRANSCRIPT EXCERPTS (chronological):\n{rag_block}\n\n"
                f"### RECENT WORKING WINDOW:\n{hot_tail_str}\n\n"
                f"{format_probe_suffix(p)}"
            )
            lbm_res.append(score_mcq_direct(model, tok, letter_ids, eval_sys, ctx))
        record_batch("compaction_5x_ledger_bm25", lbm_res)

        # 7. compaction_5x_ledger_dense
        ldn_res = []
        for p in probes:
            idxs = ret_map["dense"][p["probe_id"]]
            rag_block = "\n\n".join(f"[Transcript Turn #{idx + 1}]\n{raw_compacted_turns[idx]}" for idx in idxs)
            ctx = (
                f"### PERSISTENT DECISION & RESEARCH LEDGER (auto-maintained):\n{cc['final_auto_ledger_text']}\n\n"
                f"### COMPACTED SESSION SUMMARY:\n{cc['final_compaction_summary']}\n\n"
                f"### RETRIEVED TRANSCRIPT EXCERPTS (chronological):\n{rag_block}\n\n"
                f"### RECENT WORKING WINDOW:\n{hot_tail_str}\n\n"
                f"{format_probe_suffix(p)}"
            )
            ldn_res.append(score_mcq_direct(model, tok, letter_ids, eval_sys, ctx))
        record_batch("compaction_5x_ledger_dense", ldn_res)

        # 8. compaction_5x_oracle_ledger (upper bound ceiling!)
        oracle_str = json.dumps(s["oracle_ledger"], indent=2)
        ol_ctx = (
            f"### ORACLE STRUCTURED RESEARCH LEDGER:\n{oracle_str}\n\n"
            f"### COMPACTED SESSION SUMMARY:\n{cc['final_compaction_summary']}\n\n"
            f"### RECENT WORKING WINDOW:\n{hot_tail_str}"
        )
        record_batch("compaction_5x_oracle_ledger", score_mcq_shared_prefix(model, tok, letter_ids, eval_sys, ol_ctx, probes))

        for c in conditions:
            sess_acc[c].append(s_corr[c] / len(probes))

        if (si + 1) % 5 == 0 or si == len(sessions) - 1:
            fc = 100.0 * sum(sess_acc["full_context"]) / len(sess_acc["full_context"])
            c5 = 100.0 * sum(sess_acc["compaction_5x"]) / len(sess_acc["compaction_5x"])
            bm = 100.0 * sum(sess_acc["compaction_5x_bm25"]) / len(sess_acc["compaction_5x_bm25"])
            dn = 100.0 * sum(sess_acc["compaction_5x_dense"]) / len(sess_acc["compaction_5x_dense"])
            al = 100.0 * sum(sess_acc["compaction_5x_auto_ledger"]) / len(sess_acc["compaction_5x_auto_ledger"])
            ld = 100.0 * sum(sess_acc["compaction_5x_ledger_dense"]) / len(sess_acc["compaction_5x_ledger_dense"])
            print(
                f"[eval] {si+1}/{len(sessions)} ({time.perf_counter()-t_eval:.1f}s) | "
                f"Full={fc:.1f}% | Comp5x={c5:.1f}% | BM25={bm:.1f}% | Dense={dn:.1f}% | "
                f"AutoLed={al:.1f}% | Led+Dense={ld:.1f}%",
                flush=True,
            )

    summary = {c: summarize_condition(all_recs[c]) for c in conditions}
    comparisons = {
        "full_minus_compaction_5x": paired_bootstrap_ci(sess_acc["full_context"], sess_acc["compaction_5x"]),
        "full_minus_bm25": paired_bootstrap_ci(sess_acc["full_context"], sess_acc["compaction_5x_bm25"]),
        "full_minus_dense": paired_bootstrap_ci(sess_acc["full_context"], sess_acc["compaction_5x_dense"]),
        "full_minus_auto_ledger": paired_bootstrap_ci(sess_acc["full_context"], sess_acc["compaction_5x_auto_ledger"]),
        "full_minus_ledger_bm25": paired_bootstrap_ci(sess_acc["full_context"], sess_acc["compaction_5x_ledger_bm25"]),
        "full_minus_ledger_dense": paired_bootstrap_ci(sess_acc["full_context"], sess_acc["compaction_5x_ledger_dense"]),
        "full_minus_oracle_ledger": paired_bootstrap_ci(sess_acc["full_context"], sess_acc["compaction_5x_oracle_ledger"]),
        "dense_minus_bm25": paired_bootstrap_ci(sess_acc["compaction_5x_dense"], sess_acc["compaction_5x_bm25"]),
        "ledger_dense_minus_ledger_bm25": paired_bootstrap_ci(sess_acc["compaction_5x_ledger_dense"], sess_acc["compaction_5x_ledger_bm25"]),
        "ledger_dense_minus_dense": paired_bootstrap_ci(sess_acc["compaction_5x_ledger_dense"], sess_acc["compaction_5x_dense"]),
        "oracle_ledger_minus_auto_ledger": paired_bootstrap_ci(sess_acc["compaction_5x_oracle_ledger"], sess_acc["compaction_5x_auto_ledger"]),
    }

    practical_arms = [
        "compaction_5x",
        "compaction_5x_bm25",
        "compaction_5x_dense",
        "compaction_5x_auto_ledger",
        "compaction_5x_ledger_bm25",
        "compaction_5x_ledger_dense",
    ]
    best_arm = max(practical_arms, key=lambda c: summary[c]["accuracy_pct"])
    best_acc = summary[best_arm]["accuracy_pct"]
    full_acc = summary["full_context"]["accuracy_pct"]
    best_ci = paired_bootstrap_ci(sess_acc["full_context"], sess_acc[best_arm])
    dcm_go = (full_acc >= 80.0) and (best_ci["diff_pp"] >= 10.0) and (best_ci["ci95_lo_pp"] > 0.0)

    go_nogo = {
        "astra_rule": "Full >= 80% AND (Full - best_practical) >= 10 pp AND paired 95% CI lo > 0",
        "full_context_acc_pct": full_acc,
        "best_practical_arm": best_arm,
        "best_practical_acc_pct": best_acc,
        "full_minus_best_practical": best_ci,
        "verdict": "GO_DCM_DEEPSEARCH_NICHE" if dcm_go else "NO_GO_PRACTICAL_HARNESS_CLOSES_GAP",
    }

    out_obj = {
        "model": MODEL_ID,
        "embedder": EMBED_MODEL_ID,
        "n_sessions": len(sessions),
        "n_probes": sum(len(s["probes"]) for s in sessions),
        "summary": summary,
        "paired_bootstrap_ci95": comparisons,
        "go_nogo_gate": go_nogo,
        "per_session_acc": sess_acc,
        "records": all_recs,
    }
    RESULTS_PATH.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ FINAL 30-SESSION DEEPSEARCH 8B RESULTS ================")
    for c in conditions:
        s_c = summary[c]
        bt = s_c["by_track_acc_pct"]
        print(
            f"  {c:28s} | Acc={s_c['accuracy_pct']:5.1f}% | Tok={s_c['avg_prompt_tokens']:7.0f} | "
            f"T1={bt['unanchored_paraphrase']:5.1f} T2={bt['implicit_global_constraint']:5.1f} "
            f"T3={bt['cross_epoch_dead_ends']:5.1f} T4={bt['conflicting_source_synthesis']:5.1f}"
        )
    print("\nPAIRED BOOTSTRAP 95% CI (session-level, n=30):")
    for k, v in comparisons.items():
        print(f"  {k:34s}: {v['diff_pp']:+6.2f} pp  [{v['ci95_lo_pp']:+6.2f}, {v['ci95_hi_pp']:+6.2f}]  p={v['p_value']:.4f}")
    print("\nASTRA DEEPSEARCH GO/NO-GO VERDICT:", json.dumps(go_nogo, indent=2))


if __name__ == "__main__":
    main()
