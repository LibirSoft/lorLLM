#!/usr/bin/env python3
"""CPU-only Step 1 retrieval audit for the 30-session DeepSearch / Unanchored benchmark.

Zero GPU usage! Measures:
  1. Anti-shortcut diagnostics (evidence vs background turn word length, role mix,
     non-stopword lexical overlap between query and required evidence).
  2. Question-only (ZERO choice leak!) retrieval across 3 retrievers at K=6 and K=10:
       - BM25 (k1=1.5, b=0.75)
       - Dense (BAAI/bge-small-en-v1.5 on CPU, CLS pooling + L2 norm)
       - Hybrid RRF (Reciprocal Rank Fusion of BM25 + Dense, k=60)
  3. Both strict `All-Evidence Recall@K` (ALL required turns retrieved together)
     and `Mean Fraction@K` / `Any-Evidence Recall@K`, broken down by track AND
     specifically separating `t2_global` vs `t2_eval` on Track 2!
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

TOKEN_RE = re.compile(r"[a-z0-9_]+")
STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "that", "this",
    "we", "our", "is", "are", "was", "were", "be", "been", "by", "as", "at", "from", "it",
    "its", "not", "no", "into", "which", "should", "can", "will", "do", "does", "have",
    "has", "had", "but", "when", "where", "how", "what", "who", "all", "both", "each",
    "other", "more", "most", "earlier", "session", "approach", "strategy", "option",
    "candidate", "design", "following", "based", "using", "across", "during", "while",
    "user", "assistant", "tool", "just", "also", "only", "than", "their", "them", "they",
}


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def content_words(text: str) -> set[str]:
    return {w for w in tokenize(text) if len(w) >= 3 and w not in STOPWORDS}


def bm25_rank(docs: list[str], query: str) -> list[int]:
    tokenized_docs = [tokenize(d) for d in docs]
    n_docs = len(tokenized_docs)
    avgdl = sum(len(d) for d in tokenized_docs) / max(1, n_docs)
    df: Counter[str] = Counter()
    for d in tokenized_docs:
        for t in set(d):
            df[t] += 1
    q_terms = tokenize(query)
    k1, b = 1.5, 0.75
    scores = np.zeros(n_docs, dtype=np.float64)
    for i, doc_toks in enumerate(tokenized_docs):
        tf = Counter(doc_toks)
        dl = len(doc_toks)
        s = 0.0
        for qt in q_terms:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        scores[i] = s
    # Deterministic tie-break by turn index
    return sorted(range(n_docs), key=lambda i: (-scores[i], i))


@torch.no_grad()
def embed_texts_cpu(
    texts: list[str],
    tokenizer: AutoTokenizer,
    model: AutoModel,
    batch_size: int = 64,
    max_length: int = 256,
) -> np.ndarray:
    vecs = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        out = model(**enc)
        # BGE-small-en-v1.5 uses CLS pooling + L2 normalization
        cls = out.last_hidden_state[:, 0]
        cls = torch.nn.functional.normalize(cls, p=2, dim=1)
        vecs.append(cls.cpu().numpy())
    return np.vstack(vecs)


def rrf_rank(rank_a: list[int], rank_b: list[int], k: int = 60) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for r, idx in enumerate(rank_a):
        scores[idx] += 1.0 / (k + r + 1)
    for r, idx in enumerate(rank_b):
        scores[idx] += 1.0 / (k + r + 1)
    return sorted(scores.keys(), key=lambda i: (-scores[i], i))


def eval_rankings(
    sessions: list[dict[str, Any]],
    rankings_by_method: dict[str, dict[str, list[int]]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for method, probe_ranks in rankings_by_method.items():
        by_track: dict[str, list[dict[str, float]]] = defaultdict(list)
        all_rows: list[dict[str, float]] = []
        tag_hits_k6: dict[str, list[int]] = defaultdict(list)
        tag_hits_k10: dict[str, list[int]] = defaultdict(list)

        for sess in sessions:
            for p in sess["probes"]:
                pid = p["probe_id"]
                track = p["track"]
                req = p["required_evidence_indices"]
                tags = p["required_evidence_tags"]
                ranked = probe_ranks[pid]
                top6 = set(ranked[:6])
                top10 = set(ranked[:10])

                hits6 = [1 if idx in top6 else 0 for idx in req]
                hits10 = [1 if idx in top10 else 0 for idx in req]
                for tag, h6, h10 in zip(tags, hits6, hits10):
                    tag_hits_k6[tag].append(h6)
                    tag_hits_k10[tag].append(h10)

                row = {
                    "all_at_6": 1.0 if all(hits6) else 0.0,
                    "any_at_6": 1.0 if any(hits6) else 0.0,
                    "frac_at_6": sum(hits6) / len(hits6),
                    "all_at_10": 1.0 if all(hits10) else 0.0,
                    "frac_at_10": sum(hits10) / len(hits10),
                }
                by_track[track].append(row)
                all_rows.append(row)

        def agg(rows: list[dict[str, float]]) -> dict[str, float]:
            n = len(rows)
            return {
                "n": n,
                "all_recall_at_6_pct": round(100.0 * sum(r["all_at_6"] for r in rows) / n, 1),
                "frac_recall_at_6_pct": round(100.0 * sum(r["frac_at_6"] for r in rows) / n, 1),
                "any_recall_at_6_pct": round(100.0 * sum(r["any_at_6"] for r in rows) / n, 1),
                "all_recall_at_10_pct": round(100.0 * sum(r["all_at_10"] for r in rows) / n, 1),
                "frac_recall_at_10_pct": round(100.0 * sum(r["frac_at_10"] for r in rows) / n, 1),
            }

        out[method] = {
            "overall": agg(all_rows),
            "by_track": {t: agg(rows) for t, rows in sorted(by_track.items())},
            "by_evidence_tag_at_6_pct": {
                t: round(100.0 * sum(v) / len(v), 1) for t, v in sorted(tag_hits_k6.items())
            },
            "by_evidence_tag_at_10_pct": {
                t: round(100.0 * sum(v) / len(v), 1) for t, v in sorted(tag_hits_k10.items())
            },
        }
    return out


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(min(16, torch.get_num_threads()))
    data_path = Path("/home/libir/Desktop/lor/data/deepsearch_bench/sessions_30.jsonl")
    sessions = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # 1. Anti-shortcut diagnostics
    role_counts: Counter[str] = Counter()
    overlap_by_track: dict[str, list[float]] = defaultdict(list)
    ev_words, bg_words = [], []
    all_caps_tags = 0
    for s in sessions:
        comp_turns = [t for ep in s["epochs"] for t in ep]
        req_set = {idx for p in s["probes"] for idx in p["required_evidence_indices"]}
        for idx, txt in enumerate(comp_turns):
            wc = len(txt.split())
            if idx in req_set:
                ev_words.append(wc)
                role = txt.splitlines()[0].strip()
                role_counts[role] += 1
                if any(k in txt for k in ("DECISION UPDATE", "DEAD-END RECORDED", "HARD REPOSITORY", "FINAL POLICY")):
                    all_caps_tags += 1
            else:
                bg_words.append(wc)
        for p in s["probes"]:
            qw = content_words(p["question"])
            for idx in p["required_evidence_indices"]:
                ew = content_words(comp_turns[idx])
                jacc = len(qw & ew) / max(1, len(qw | ew))
                overlap_by_track[p["track"]].append(jacc)

    diagnostics = {
        "n_sessions": len(sessions),
        "n_probes": sum(len(s["probes"]) for s in sessions),
        "avg_evidence_words": round(float(np.mean(ev_words)), 1),
        "avg_background_words": round(float(np.mean(bg_words)), 1),
        "evidence_role_counts": dict(role_counts),
        "all_caps_synthetic_headers": all_caps_tags,
        "mean_query_evidence_jaccard_by_track": {
            t: round(float(np.mean(vals)), 4) for t, vals in sorted(overlap_by_track.items())
        },
    }
    print("=== ANTI-SHORTCUT DIAGNOSTICS ===")
    print(json.dumps(diagnostics, indent=2))

    # 2. Load local BGE-small-en-v1.5 on CPU (100% offline!)
    print("\nLoading BAAI/bge-small-en-v1.5 on CPU...")
    model_id = "BAAI/bge-small-en-v1.5"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, local_files_only=True)
    model.eval()

    bge_prefix = "Represent this sentence for searching relevant passages: "

    rankings: dict[str, dict[str, list[int]]] = {
        "bm25": {},
        "dense_bge_small": {},
        "hybrid_rrf": {},
    }

    for si, s in enumerate(sessions):
        comp_turns = [t for ep in s["epochs"] for t in ep]
        doc_vecs = embed_texts_cpu(comp_turns, tokenizer, model, batch_size=64, max_length=256)
        q_texts = [bge_prefix + p["question"] for p in s["probes"]]
        q_vecs = embed_texts_cpu(q_texts, tokenizer, model, batch_size=16, max_length=128)
        sim_mat = q_vecs @ doc_vecs.T  # (4, n_turns)

        for pi, p in enumerate(s["probes"]):
            pid = p["probe_id"]
            r_bm25 = bm25_rank(comp_turns, p["question"])
            sims = sim_mat[pi]
            r_dense = sorted(range(len(comp_turns)), key=lambda i: (-float(sims[i]), i))
            r_hybrid = rrf_rank(r_bm25, r_dense, k=60)

            rankings["bm25"][pid] = r_bm25
            rankings["dense_bge_small"][pid] = r_dense
            rankings["hybrid_rrf"][pid] = r_hybrid

        if (si + 1) % 10 == 0:
            print(f"  Embedded & ranked {si + 1}/{len(sessions)} sessions ({time.time() - t0:.1f}s)")

    results = eval_rankings(sessions, rankings)
    out_dir = Path("/home/libir/Desktop/lor/runs/deepsearch_bench_8b")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "embedder": model_id,
        "device": "cpu",
        "elapsed_sec": round(time.time() - t0, 1),
        "diagnostics": diagnostics,
        "retrieval_results": results,
    }
    out_path = out_dir / "retrieval_cpu_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== CPU RETRIEVAL RESULTS (QUESTION-ONLY, ZERO CHOICE LEAK) ===")
    print(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
