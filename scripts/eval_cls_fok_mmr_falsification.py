#!/usr/bin/env python3
"""Astra's 10-Minute Falsification Test #1:
Selective "I Forgot" (Token Entropy) + ModeGate (LoRA OFF during RAG) + 100% Blind MMR-RAG.

Evaluates BOTH v2 (distributed partial PRs, 2 pilot worlds = 32 tasks) and
v3 (2-axis compositional unseen pairs, 2 pilot worlds = 32 tasks) = 64 tasks total.

Zero metadata leakage:
  - Strips `PR Scope:` lines from every historical PR prompt for BOTH LoRA training & RAG indexing.
  - RAG headers use ONLY `### Past PR #k` (ZERO domain / slice / scope tags!).
  - MMR-RAG (top-6, lambda=0.55) uses pure bge-small-en-v1.5 cosine similarity (ZERO oracle filters!).
  - Both arms share the exact same explicit, convention-free Function Contract.

Pre-registered GO gates (per suite, using ONLY mean generated token entropy `H_mean`):
  1. AUROC(H_mean -> [Joint(B) - Joint(A) > 0]) >= 0.75
  2. Joint(Selective top-25% entropy) - E[Joint(Random 25%)] >= +5.0 pp
  3. Joint(Selective top-25% entropy) >= Joint(Always Blind MMR-RAG) - 2.0 pp
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/libir/Desktop/lor/src")
sys.path.insert(0, "/home/libir/Desktop/lor/scripts")

from dcm.v2_conventions import ALL_RULES
from eval_dcm_v2_killswitch_8b import (
    BGE_QUERY_PREFIX,
    EMBED_MODEL_ID,
    MODEL_ID,
    SYSTEM_MSG,
    attach_lora,
    build_chat_prompt,
    evaluate_arm_outputs,
    set_lora_enabled,
    train_world_lora,
)
from eval_dcm_v2_astra_control import make_explicit_contract_prompt

OUT_DIR = Path("/home/libir/Desktop/lor/runs/cls_fok_mmr_falsification")
SUITES = [
    ("v2_partial", Path("/home/libir/Desktop/lor/data/dcm_v2_conventions/worlds_22.jsonl")),
    ("v3_2axis", Path("/home/libir/Desktop/lor/data/dcm_v2_conventions/worlds_2axis_22.jsonl")),
]


def strip_pr_scope_line(prompt: str) -> str:
    """Remove `PR Scope: ...` line so neither LoRA nor RAG gets slice-scope metadata leakage."""
    lines = [ln for ln in prompt.splitlines() if not ln.strip().startswith("PR Scope:")]
    return "\n".join(lines).strip()


def clean_world_history(world: dict[str, Any]) -> dict[str, Any]:
    """Return shallow copy of world with `PR Scope:` stripped from every historical PR prompt."""
    w2 = dict(world)
    cleaned_hist = []
    for h in world["history"]:
        h2 = dict(h)
        h2["task_prompt"] = strip_pr_scope_line(h["task_prompt"])
        cleaned_hist.append(h2)
    w2["history"] = cleaned_hist
    return w2


def mmr_select(q_sims: np.ndarray, doc_sim_mat: np.ndarray, k: int = 6, lam: float = 0.55) -> list[int]:
    """Standard 100% blind unlabeled Maximal Marginal Relevance (Carbonell & Goldstein 1998)."""
    n = len(q_sims)
    selected: list[int] = []
    candidates = set(range(n))
    first = int(np.argmax(q_sims))
    selected.append(first)
    candidates.remove(first)

    while len(selected) < min(k, n) and candidates:
        best_i = -1
        best_score = -1e18
        for i in sorted(candidates):
            rel = float(q_sims[i])
            red = max(float(doc_sim_mat[i, j]) for j in selected)
            score = lam * rel - (1.0 - lam) * red
            if score > best_score:
                best_score = score
                best_i = i
        selected.append(best_i)
        candidates.remove(best_i)
    return selected


@torch.no_grad()
def precompute_blind_retrievals(
    worlds: list[dict[str, Any]],
    top_k: int = 6,
    mmr_lambda: float = 0.55,
) -> tuple[dict[str, dict[str, list[int]]], dict[str, dict[str, list[int]]], dict[str, Any]]:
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

    dense_map: dict[str, dict[str, list[int]]] = {}
    mmr_map: dict[str, dict[str, list[int]]] = {}
    diag = {
        "dense_avg_unique_slices": [],
        "mmr_avg_unique_slices": [],
        "dense_same_domain_hits": [],
        "mmr_same_domain_hits": [],
    }

    for w in worlds:
        wid = w["world_id"]
        # Pure cleaned prompt + code (ZERO slice headers!)
        doc_texts = [f"{h['task_prompt']}\n\n{h['accepted_code']}" for h in w["history"]]
        q_texts = [BGE_QUERY_PREFIX + t["task_prompt"] for t in w["test_tasks"]]
        d_vecs = embed(doc_texts, bs=64, max_len=256)
        q_vecs = embed(q_texts, bs=16, max_len=160)
        q_sims = q_vecs @ d_vecs.T
        d_sims = d_vecs @ d_vecs.T

        dm: dict[str, list[int]] = {}
        mm: dict[str, list[int]] = {}
        for ti, t in enumerate(w["test_tasks"]):
            ranked = sorted(range(len(doc_texts)), key=lambda i: (-float(q_sims[ti, i]), i))
            d_hits = ranked[:top_k]
            m_hits = mmr_select(q_sims[ti], d_sims, k=top_k, lam=mmr_lambda)
            dm[t["func_name"]] = d_hits
            mm[t["func_name"]] = m_hits

            # Diagnostics (for audit only, never used in selection!)
            d_slices = {w["history"][i].get("slice", w["history"][i].get("pair", "")) for i in d_hits}
            m_slices = {w["history"][i].get("slice", w["history"][i].get("pair", "")) for i in m_hits}
            diag["dense_avg_unique_slices"].append(len(d_slices))
            diag["mmr_avg_unique_slices"].append(len(m_slices))
            diag["dense_same_domain_hits"].append(sum(1 for i in d_hits if w["history"][i]["domain"] == t["domain"]))
            diag["mmr_same_domain_hits"].append(sum(1 for i in m_hits if w["history"][i]["domain"] == t["domain"]))

        dense_map[wid] = dm
        mmr_map[wid] = mm

    del emb_model, emb_tok
    gc.collect()
    diag_summary = {k: round(float(np.mean(v)), 2) for k, v in diag.items()}
    return dense_map, mmr_map, diag_summary


@torch.no_grad()
def batch_generate_with_entropy(
    model: Any,
    tok: Any,
    prompts: list[str],
    max_new_tokens: int = 480,
    batch_size: int = 8,
    max_input_tokens: int = 6144,
) -> tuple[list[str], list[int], list[dict[str, float]]]:
    """Greedy generation returning exact per-sequence Shannon token entropy diagnostics."""
    prev_side = tok.padding_side
    tok.padding_side = "left"
    eos_ids = {int(tok.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    outputs: list[str] = []
    prompt_lens: list[int] = []
    uncertainties: list[dict[str, float]] = []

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

        gen_out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
        seqs = gen_out.sequences[:, in_len:]  # [B, T]
        scores = gen_out.scores  # tuple of T tensors [B, V]
        T = len(scores)
        B = len(batch)

        # Compute per-step entropy & top-1 NLL cleanly in float32
        step_ent = np.zeros((B, T), dtype=np.float32)
        step_nll = np.zeros((B, T), dtype=np.float32)
        for t_idx, logits in enumerate(scores):
            log_probs = F.log_softmax(logits.float(), dim=-1)
            probs = log_probs.exp()
            ent = -(probs * log_probs).sum(dim=-1)  # [B]
            chosen = seqs[:, t_idx]
            nll = -log_probs.gather(1, chosen.unsqueeze(1)).squeeze(1)
            step_ent[:, t_idx] = ent.cpu().numpy()
            step_nll[:, t_idx] = nll.cpu().numpy()

        for bi in range(B):
            tok_ids = seqs[bi].cpu().tolist()
            # Truncate strictly at first EOS token (exclusive of EOS padding)
            valid_len = len(tok_ids)
            for pos, tid in enumerate(tok_ids):
                if tid in eos_ids:
                    valid_len = max(1, pos)
                    break
            valid_len = min(valid_len, T)
            ents = step_ent[bi, :valid_len]
            nlls = step_nll[bi, :valid_len]

            # Max 16-token sliding window entropy (captures localized "Wait, what rule here?" spikes)
            if len(ents) >= 16:
                cs = np.cumsum(np.insert(ents, 0, 0.0))
                max_win16 = float(np.max((cs[16:] - cs[:-16]) / 16.0))
            else:
                max_win16 = float(np.mean(ents))

            outputs.append(tok.decode(seqs[bi], skip_special_tokens=True).strip())
            uncertainties.append({
                "n_gen_tokens": int(valid_len),
                "H_mean": round(float(np.mean(ents)), 5),
                "H_p90": round(float(np.percentile(ents, 90)), 5),
                "H_max_win16": round(max_win16, 5),
                "H_first40": round(float(np.mean(ents[:40])), 5),
                "nll_mean": round(float(np.mean(nlls)), 5),
            })

        del enc, gen_out, scores, seqs
        torch.cuda.empty_cache()

    tok.padding_side = prev_side
    return outputs, prompt_lens, uncertainties


def compute_auroc(scores: list[float], labels: list[int]) -> float | None:
    """Exact rank-based Mann-Whitney U AUROC (handles ties properly)."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def task_joint(rec: dict[str, Any]) -> float:
    return (1.0 if rec["func_pass"] else 0.0) * float(rec["rule_acc"])


def evaluate_selective_suite(
    arm_a_recs: list[dict[str, Any]],
    arm_b_recs: list[dict[str, Any]],
    arm_dense_recs: list[dict[str, Any]],
    uncertainties_a: list[dict[str, float]],
) -> dict[str, Any]:
    n = len(arm_a_recs)
    ja = [task_joint(r) for r in arm_a_recs]
    jb = [task_joint(r) for r in arm_b_recs]
    jd = [task_joint(r) for r in arm_dense_recs]
    deltas = [b - a for a, b in zip(ja, jb)]
    pos_labels = [1 if d > 1e-9 else 0 for d in deltas]

    # Pre-registered primary signal: H_mean
    h_mean = [u["H_mean"] for u in uncertainties_a]
    auroc_primary = compute_auroc(h_mean, pos_labels)

    # Secondary diagnostic signals (exploratory ONLY, NOT used for GO gate!)
    diag_aurocs = {
        k: compute_auroc([u[k] for u in uncertainties_a], pos_labels)
        for k in ("H_mean", "H_p90", "H_max_win16", "H_first40", "nll_mean")
    }
    # Pearson correlation between H_mean and continuous benefit delta
    corr_r = float(np.corrcoef(h_mean, deltas)[0, 1]) if np.std(h_mean) > 1e-12 and np.std(deltas) > 1e-12 else 0.0

    def route_eval(budget_frac: float, per_world: bool = False) -> dict[str, Any]:
        if per_world:
            by_w: dict[str, list[int]] = {}
            for idx, r in enumerate(arm_a_recs):
                by_w.setdefault(r["world_id"], []).append(idx)
            chosen_b: set[int] = set()
            for wid, idxs in by_w.items():
                k = max(1, int(round(len(idxs) * budget_frac)))
                ranked = sorted(idxs, key=lambda i: (-h_mean[i], i))
                chosen_b.update(ranked[:k])
        else:
            k = max(1, int(round(n * budget_frac)))
            ranked = sorted(range(n), key=lambda i: (-h_mean[i], i))
            chosen_b = set(ranked[:k])

        actual_frac = len(chosen_b) / n
        sel_joint = sum(jb[i] if i in chosen_b else ja[i] for i in range(n)) / n
        sel_rule = sum(arm_b_recs[i]["rule_acc"] if i in chosen_b else arm_a_recs[i]["rule_acc"] for i in range(n)) / n
        sel_func = sum((1.0 if arm_b_recs[i]["func_pass"] else 0.0) if i in chosen_b else (1.0 if arm_a_recs[i]["func_pass"] else 0.0) for i in range(n)) / n
        sel_toks = sum(arm_b_recs[i]["prompt_tokens"] if i in chosen_b else arm_a_recs[i]["prompt_tokens"] for i in range(n)) / n

        # Exact analytical expectation of random routing at the same budget fraction
        rand_joint = (1.0 - actual_frac) * (sum(ja) / n) + actual_frac * (sum(jb) / n)
        # Oracle routing upper bound at the same budget fraction (pick top-k true deltas)
        top_true = set(sorted(range(n), key=lambda i: (-deltas[i], i))[: len(chosen_b)])
        oracle_joint = sum(jb[i] if i in top_true else ja[i] for i in range(n)) / n

        return {
            "budget_frac": round(actual_frac, 4),
            "n_rag_calls": len(chosen_b),
            "avg_tokens": round(sel_toks, 1),
            "func_pass_pct": round(100.0 * sel_func, 2),
            "rule_macro_pct": round(100.0 * sel_rule, 2),
            "joint_pct": round(100.0 * sel_joint, 2),
            "random_expected_joint_pct": round(100.0 * rand_joint, 2),
            "gain_vs_random_pp": round(100.0 * (sel_joint - rand_joint), 2),
            "gap_vs_always_rag_pp": round(100.0 * (sel_joint - (sum(jb) / n)), 2),
            "oracle_same_budget_joint_pct": round(100.0 * oracle_joint, 2),
        }

    r25_global = route_eval(0.25, per_world=False)
    r25_per_world = route_eval(0.25, per_world=True)
    r50_global = route_eval(0.50, per_world=False)

    # Astra's 3 exact GO conditions on global top-25%
    c1 = (auroc_primary is not None) and (auroc_primary >= 0.75)
    c2 = r25_global["gain_vs_random_pp"] >= 5.0
    c3 = r25_global["gap_vs_always_rag_pp"] >= -2.0
    verdict = "GO_SELECTIVE_FOK_RAG" if (c1 and c2 and c3) else "NO_GO_ENTROPY_TRIGGER"

    def arm_stats(recs: list[dict[str, Any]], js: list[float]) -> dict[str, Any]:
        return {
            "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / n, 1),
            "func_pass_pct": round(100.0 * sum(1 for r in recs if r["func_pass"]) / n, 2),
            "rule_macro_pct": round(100.0 * sum(r["rule_acc"] for r in recs) / n, 2),
            "joint_pct": round(100.0 * sum(js) / n, 2),
            "ship_pass_pct": round(100.0 * sum(1 for r in recs if r["strict_ship_pass"]) / n, 2),
        }

    return {
        "n_tasks": n,
        "n_pos_benefit_tasks": sum(pos_labels),
        "n_neg_benefit_tasks": sum(1 for d in deltas if d < -1e-9),
        "n_tie_tasks": sum(1 for d in deltas if abs(d) <= 1e-9),
        "arms": {
            "A_lora_only": arm_stats(arm_a_recs, ja),
            "B_blind_mmr_rag": arm_stats(arm_b_recs, jb),
            "C_blind_dense_rag": arm_stats(arm_dense_recs, jd),
        },
        "uncertainty_prediction": {
            "primary_H_mean_auroc_pos_benefit": auroc_primary,
            "pearson_r_H_mean_vs_delta": round(corr_r, 4),
            "exploratory_signal_aurocs": diag_aurocs,
        },
        "selective_routing": {
            "top25_global": r25_global,
            "top25_per_world": r25_per_world,
            "top50_global": r50_global,
        },
        "astra_go_gate": {
            "cond1_auroc_ge_075": c1,
            "cond2_gain_vs_random_ge_5pp": c2,
            "cond3_gap_vs_always_rag_ge_neg2pp": c3,
            "verdict": verdict,
        },
        "per_task_rows": [
            {
                "world_id": arm_a_recs[i]["world_id"],
                "func_name": arm_a_recs[i]["func_name"],
                "H_mean": h_mean[i],
                "joint_A": round(100.0 * ja[i], 2),
                "joint_B": round(100.0 * jb[i], 2),
                "delta_B_minus_A": round(100.0 * deltas[i], 2),
                "rule_A": round(100.0 * arm_a_recs[i]["rule_acc"], 2),
                "rule_B": round(100.0 * arm_b_recs[i]["rule_acc"], 2),
                "func_A": arm_a_recs[i]["func_pass"],
                "func_B": arm_b_recs[i]["func_pass"],
            }
            for i in range(n)
        ],
    }


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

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
    wrappers = attach_lora(model, r=32, alpha=64.0)

    suite_results: dict[str, Any] = {}
    pooled_a, pooled_b, pooled_d, pooled_u = [], [], [], []

    for suite_name, wpath in SUITES:
        t_s = time.perf_counter()
        raw_worlds = [json.loads(l) for l in wpath.open("r", encoding="utf-8") if l.strip()]
        worlds = [clean_world_history(w) for w in raw_worlds if w["split"] == "pilot"]
        print(f"\n[suite:{suite_name}] Precomputing 100% blind Dense + MMR(lam=0.55) top-6 for {len(worlds)} pilot worlds...", flush=True)
        dense_map, mmr_map, ret_diag = precompute_blind_retrievals(worlds, top_k=6, mmr_lambda=0.55)
        print(f"[suite:{suite_name}] Retrieval diagnostics (audit only): {ret_diag}", flush=True)

        recs_a: list[dict[str, Any]] = []
        recs_b: list[dict[str, Any]] = []
        recs_d: list[dict[str, Any]] = []
        uncs_a: list[dict[str, float]] = []
        train_secs = 0.0

        for wi, w in enumerate(worlds):
            wid = w["world_id"]
            tasks = w["test_tasks"]
            contract_prompts = [make_explicit_contract_prompt(t) for t in tasks]

            # Build 100% metadata-free RAG prompts (header = ONLY `### Past PR #k`)
            def make_blind_rag_chats(hit_map: dict[str, list[int]]) -> list[str]:
                chats = []
                for t, cp in zip(tasks, contract_prompts):
                    blocks = [
                        f"### Past PR #{ri+1}\n```python\n{w['history'][hi]['accepted_code'].strip()}\n```"
                        for ri, hi in enumerate(hit_map[t["func_name"]])
                    ]
                    u = (
                        "Follow the coding conventions demonstrated in these past accepted PRs from this repository:\n\n"
                        + "\n\n".join(blocks)
                        + "\n\n### New Task to Implement\n"
                        + cp
                    )
                    chats.append(build_chat_prompt(tok, SYSTEM_MSG, u))
                return chats

            # Arm B: ModeGate = LoRA OFF, 100% blind MMR-RAG ON
            set_lora_enabled(wrappers, False)
            mmr_chats = make_blind_rag_chats(mmr_map[wid])
            b_out, b_toks, _ = batch_generate_with_entropy(model, tok, mmr_chats, max_new_tokens=480, batch_size=8)
            recs_b.extend(evaluate_arm_outputs(wid, "B_blind_mmr_rag", tasks, b_out, b_toks))

            # Arm C: LoRA OFF, 100% blind vanilla Dense top-6 (comparison baseline)
            dense_chats = make_blind_rag_chats(dense_map[wid])
            d_out, d_toks, _ = batch_generate_with_entropy(model, tok, dense_chats, max_new_tokens=480, batch_size=8)
            recs_d.extend(evaluate_arm_outputs(wid, "C_blind_dense_rag", tasks, d_out, d_toks))

            # Arm A: Per-World LoRA ON, 0 history context + exact token entropy
            t_stats = train_world_lora(model, tok, wrappers, w, epochs=3, lr=2e-4, grad_accum=4, batch_size=2, seed=1000 + wi)
            train_secs += t_stats["train_seconds"]
            set_lora_enabled(wrappers, True)
            a_chats = [build_chat_prompt(tok, SYSTEM_MSG, cp) for cp in contract_prompts]
            a_out, a_toks, a_unc = batch_generate_with_entropy(model, tok, a_chats, max_new_tokens=480, batch_size=8)
            recs_a.extend(evaluate_arm_outputs(wid, "A_lora_only", tasks, a_out, a_toks))
            uncs_a.extend(a_unc)
            print(
                f"  [{suite_name}/{wid}] train={t_stats['train_seconds']}s loss {t_stats['first_10_loss']}->{t_stats['last_10_loss']} | "
                f"mean H={np.mean([u['H_mean'] for u in a_unc]):.4f}",
                flush=True,
            )

        res = evaluate_selective_suite(recs_a, recs_b, recs_d, uncs_a)
        res["retrieval_diagnostics"] = ret_diag
        res["train_seconds_total"] = round(train_secs, 1)
        res["elapsed_sec"] = round(time.perf_counter() - t_s, 1)
        suite_results[suite_name] = res

        pooled_a.extend(recs_a)
        pooled_b.extend(recs_b)
        pooled_d.extend(recs_d)
        pooled_u.extend(uncs_a)

    pooled_res = evaluate_selective_suite(pooled_a, pooled_b, pooled_d, pooled_u)
    out_obj = {
        "experiment": "astra_cls_fok_mmr_falsification_v1",
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "suites": suite_results,
        "pooled_64_tasks": pooled_res,
    }
    out_path = OUT_DIR / "results_falsification.json"
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    print("\n================ ASTRA 10-MIN FALSIFICATION RESULTS ================")
    for label, r in [("v2_partial (32)", suite_results["v2_partial"]), ("v3_2axis (32)", suite_results["v3_2axis"]), ("POOLED (64)", pooled_res)]:
        a = r["arms"]["A_lora_only"]
        b = r["arms"]["B_blind_mmr_rag"]
        c = r["arms"]["C_blind_dense_rag"]
        s25 = r["selective_routing"]["top25_global"]
        s50 = r["selective_routing"]["top50_global"]
        up = r["uncertainty_prediction"]
        gate = r["astra_go_gate"]
        print(f"\n--- {label} ---")
        print(f"  A (LoRA only, 0 RAG):   Tok={a['avg_prompt_tokens']:6.0f} | Func={a['func_pass_pct']:5.1f}% | Rule={a['rule_macro_pct']:5.1f}% | Joint={a['joint_pct']:5.1f}%")
        print(f"  B (Blind MMR-RAG):      Tok={b['avg_prompt_tokens']:6.0f} | Func={b['func_pass_pct']:5.1f}% | Rule={b['rule_macro_pct']:5.1f}% | Joint={b['joint_pct']:5.1f}%")
        print(f"  C (Blind Dense top-6):  Tok={c['avg_prompt_tokens']:6.0f} | Func={c['func_pass_pct']:5.1f}% | Rule={c['rule_macro_pct']:5.1f}% | Joint={c['joint_pct']:5.1f}%")
        print(f"  Benefit split: +{r['n_pos_benefit_tasks']} pos / -{r['n_neg_benefit_tasks']} neg / ={r['n_tie_tasks']} tie")
        print(f"  H_mean AUROC(pos Δ) = {up['primary_H_mean_auroc_pos_benefit']} | Pearson r = {up['pearson_r_H_mean_vs_delta']} | diag={up['exploratory_signal_aurocs']}")
        print(f"  Top-25% Entropy Route:  Joint={s25['joint_pct']:5.1f}% (Rand25={s25['random_expected_joint_pct']:5.1f}%, vsRand={s25['gain_vs_random_pp']:+.2f}pp, vsAllRAG={s25['gap_vs_always_rag_pp']:+.2f}pp, Oracle25={s25['oracle_same_budget_joint_pct']:5.1f}%)")
        print(f"  Top-50% Entropy Route:  Joint={s50['joint_pct']:5.1f}% (Rand50={s50['random_expected_joint_pct']:5.1f}%, vsRand={s50['gain_vs_random_pp']:+.2f}pp, vsAllRAG={s50['gap_vs_always_rag_pp']:+.2f}pp)")
        print(f"  ASTRA GATE: {gate}")


if __name__ == "__main__":
    main()
