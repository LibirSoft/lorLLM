"""Stage 3B v3.1 Forensic Closure Script (runs fast locally on RTX 5090).

Closes every remaining methodological audit item from Carbon, Astra, and Fable:
1. 4-Way Causal Parametric Feeling-of-Knowing (FoK) Negative Control on 50/50 `p3 vs p4`:
   - `q_only_kv_off`     (question only, last_k=0, KV-OFF)
   - `ctx2_kv_off`       (question + last 2 steps, KV-OFF)
   - `ctx2_unrelated_kv` (question + last 2 steps, unrelated episode's kv_bank)
   - `ctx2_correct_kv`   (question + last 2 steps, episode's own kv_bank)
   Reports AUROC, Balanced Accuracy, D50 F1, and twin-clustered 95% bootstrap CIs!
2. Full 3-Family Stratified `KV-Swap` (ALL 24 N=64 test pairs: 8 ops, 8 repo, 8 planner)
   with per-family breakdown + pair-level 10k bootstrap 95% CIs.
3. Clean Stopword-Free Normalized-BM25 + Post-Norm Masked-Noise Abstainers:
   - `grec_mlp_abstain`, `dcm_ev_only_abstain`, `dcm_res_only_abstain`, `dcm_res_ev_abstain`
   Reports AUROC + Overall F1 + D50 F1 across `N=8..64` AND `K=5, 10, 20, 40`.
4. Deterministic `static_choice_on_arg_off` Baseline + `dcm_3way_scalars` (paired with
   `dcm_res_ev_abstain`) full 10k bootstrap 95% CIs & `K=5..40` write-load axis!
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dcm.config import load_config
from dcm.data.agent_ledger import AgentLedgerEpisode
from dcm.data.stage3b_data import build_stage3b_episodes
from dcm.lookup_router import (
    DCMEncodedEpisode,
    EvidenceOnlyAbstainer,
    MetacognitiveLookupRouter,
    QuestionOnlyAbstainer,
    ResonanceEvidenceAbstainer,
    dcm_provenance_retrieve,
    encode_dcm_with_provenance,
    extract_arg_h_last_under_kv,
    extract_pass1_probe,
    recency_bm25_retrieve,
    run_pass2_lookup_probe,
)
from dcm.model import DCMModel, load_base_model_and_tokenizer
from scripts.eval_agent_ledger import bm25_retrieve_top_k
from scripts.run_stage3b import (
    _load_dcm,
    _tune_abstain_threshold,
    evaluate_policy_on_records,
    paired_bootstrap_metric,
)


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUROC (no sklearn dependency)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1.0
    neg = y_true == 0.0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 50.0
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average rank
    i = 0
    n = len(order)
    while i < n:
        j = i + 1
        while j < n and y_score[order[j]] == y_score[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(100.0 * float(auc), 2)


def paired_diff_bootstrap(
    va: np.ndarray,
    vb: np.ndarray,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    diff = np.asarray(va, dtype=np.float64) - np.asarray(vb, dtype=np.float64)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bd = diff[idx].mean(axis=1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    p2 = min(1.0, 2.0 * min(float(np.mean(bd <= 0.0)), float(np.mean(bd >= 0.0))))
    return {
        "diff": round(float(diff.mean()), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "p_boot_2s": round(p2, 4),
    }


# ---------------------------------------------------------------------------
# Test 1: 4-Way Causal Parametric Feeling-of-Knowing (FoK) Proof
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_fok_features(
    dcm: DCMModel,
    tokenizer: Any,
    episodes: list[AgentLedgerEpisode],
    encoded: dict[str, DCMEncodedEpisode],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Extract `h_last` under all 4 KV/context conditions for every ARG/UNANSWERABLE probe."""
    # Map each twin_id to a deterministic unrelated twin_id at the same horizon
    by_h_twins: dict[int, list[str]] = defaultdict(list)
    ep_by_twin: dict[tuple[str, str], AgentLedgerEpisode] = {}
    for ep in episodes:
        ep_by_twin[(ep.twin_id, ep.twin_side)] = ep
        if ep.twin_id not in by_h_twins[ep.horizon]:
            by_h_twins[ep.horizon].append(ep.twin_id)
    unrel_map: dict[str, str] = {}
    for h, tids in by_h_twins.items():
        tids_s = sorted(tids)
        for i, tid in enumerate(tids_s):
            unrel_map[tid] = tids_s[(i + 1) % len(tids_s)]

    rows: list[dict[str, Any]] = []
    for ep in episodes:
        own_mem = encoded[ep.episode_id].memory
        unrel_ep = ep_by_twin[(unrel_map[ep.twin_id], ep.twin_side)]
        unrel_mem = encoded[unrel_ep.episode_id].memory
        for pi, probe in enumerate(ep.probes):
            if probe.kind == "ACT_CHOICE":
                continue
            rows.append({
                "episode_id": ep.episode_id,
                "twin_id": ep.twin_id,
                "twin_side": ep.twin_side,
                "horizon": ep.horizon,
                "probe_idx": pi,
                "kind": probe.kind,
                "category": probe.category,
                "q_only_kv_off": extract_arg_h_last_under_kv(dcm, tokenizer, ep, probe, None, device, last_k_steps=0),
                "ctx2_kv_off": extract_arg_h_last_under_kv(dcm, tokenizer, ep, probe, None, device, last_k_steps=2),
                "ctx2_unrelated_kv": extract_arg_h_last_under_kv(dcm, tokenizer, ep, probe, unrel_mem, device, last_k_steps=2),
                "ctx2_correct_kv": extract_arg_h_last_under_kv(dcm, tokenizer, ep, probe, own_mem, device, last_k_steps=2),
            })
    return rows


def run_fok_causal_probe(
    tr_rows: list[dict[str, Any]],
    va_rows: list[dict[str, Any]],
    te_rows: list[dict[str, Any]],
    device: torch.device,
    epochs: int = 160,
    lr: float = 2e-3,
    seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    """Train identical `QuestionOnlyAbstainer` on each of the 4 KV/context conditions (3 seeds)."""
    conds = ("q_only_kv_off", "ctx2_kv_off", "ctx2_unrelated_kv", "ctx2_correct_kv")
    y_tr = torch.tensor([1.0 if r["kind"] == "UNANSWERABLE_ARG" else 0.0 for r in tr_rows], dtype=torch.float32, device=device)
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / y_tr.sum().clamp_min(1.0)], device=device).clamp(0.5, 4.0)

    out: dict[str, Any] = {"conditions": {}, "bootstrap_d50_bal_acc": {}}
    pair_d50_acc: dict[str, dict[int, list[float]]] = {c: defaultdict(list) for c in conds}

    for cname in conds:
        H_tr = torch.stack([r[cname] for r in tr_rows]).to(device)
        H_va = torch.stack([r[cname] for r in va_rows]).to(device)
        H_te = torch.stack([r[cname] for r in te_rows]).to(device)

        probs_te_seeds = []
        taus = []
        for sd in seeds:
            torch.manual_seed(sd)
            m = QuestionOnlyAbstainer(hidden_size=H_tr.shape[1]).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.02)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
            m.train()
            for _ in range(epochs):
                opt.zero_grad()
                logits = m(H_tr + 0.03 * torch.randn_like(H_tr))
                loss = F.binary_cross_entropy_with_logits(logits, y_tr, pos_weight=pos_w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
            m.eval()
            with torch.no_grad():
                p_va = torch.sigmoid(m(H_va)).cpu().numpy()
                p_te = torch.sigmoid(m(H_te)).cpu().numpy()
            tau, _ = _tune_abstain_threshold(p_va, va_rows)
            taus.append(tau)
            probs_te_seeds.append(p_te)

        # Ensemble mean probability across 3 seeds + mean tuned threshold
        p_te_ens = np.mean(probs_te_seeds, axis=0)
        tau_ens = float(np.mean(taus))

        c_res: dict[str, Any] = {"tau_mean": round(tau_ens, 3)}
        for h in [8, 16, 32, 64]:
            idxs_all = [i for i, r in enumerate(te_rows) if r["horizon"] == h]
            idxs_d50 = [i for i in idxs_all if r_is_d50(te_rows[i])]

            y_all = np.array([1.0 if te_rows[i]["kind"] == "UNANSWERABLE_ARG" else 0.0 for i in idxs_all])
            s_all = np.array([p_te_ens[i] for i in idxs_all])
            y_d50 = np.array([1.0 if te_rows[i]["kind"] == "UNANSWERABLE_ARG" else 0.0 for i in idxs_d50])
            s_d50 = np.array([p_te_ens[i] for i in idxs_d50])

            pred_all = (s_all >= tau_ens).astype(np.float64)
            pred_d50 = (s_d50 >= tau_ens).astype(np.float64)

            tp = int(((pred_d50 == 1) & (y_d50 == 1)).sum())
            fn = int(((pred_d50 == 0) & (y_d50 == 1)).sum())
            fp = int(((pred_d50 == 1) & (y_d50 == 0)).sum())
            tn = int(((pred_d50 == 0) & (y_d50 == 0)).sum())
            rec = 100.0 * tp / max(1, tp + fn)
            tnr = 100.0 * tn / max(1, tn + fp)
            prec = 100.0 * tp / max(1, tp + fp)
            d50_f1 = 2.0 * rec * prec / max(1e-6, rec + prec)
            d50_bal = 0.5 * (rec + tnr)

            tp_a = int(((pred_all == 1) & (y_all == 1)).sum())
            fn_a = int(((pred_all == 0) & (y_all == 1)).sum())
            fp_a = int(((pred_all == 1) & (y_all == 0)).sum())
            rec_a = 100.0 * tp_a / max(1, tp_a + fn_a)
            prec_a = 100.0 * tp_a / max(1, tp_a + fp_a)
            f1_a = 2.0 * rec_a * prec_a / max(1e-6, rec_a + prec_a)

            # Twin-pair level D50 accuracy for clustered bootstrap
            by_pair: dict[str, list[float]] = defaultdict(list)
            for idx_i, yt, pr in zip(idxs_d50, y_d50, pred_d50):
                by_pair[te_rows[idx_i]["twin_id"]].append(100.0 if yt == pr else 0.0)
            for tid in sorted(by_pair.keys()):
                pair_d50_acc[cname][h].append(float(np.mean(by_pair[tid])))

            c_res[f"N{h}"] = {
                "auroc_all": compute_auroc(y_all, s_all),
                "auroc_d50": compute_auroc(y_d50, s_d50),
                "f1_all": round(f1_a, 2),
                "d50_f1": round(d50_f1, 2),
                "d50_bal_acc": round(d50_bal, 2),
                "d50_unans_rec": round(rec, 2),
                "d50_ans_fp": round(100.0 - tnr, 2),
            }
        out["conditions"][cname] = c_res

    for comp_name, ca, cb in [
        ("correct_kv_vs_ctx2_kv_off", "ctx2_correct_kv", "ctx2_kv_off"),
        ("correct_kv_vs_unrelated_kv", "ctx2_correct_kv", "ctx2_unrelated_kv"),
        ("correct_kv_vs_q_only", "ctx2_correct_kv", "q_only_kv_off"),
    ]:
        out["bootstrap_d50_bal_acc"][comp_name] = {
            f"N{h}": paired_diff_bootstrap(np.array(pair_d50_acc[ca][h]), np.array(pair_d50_acc[cb][h]))
            for h in [8, 16, 32, 64]
        }
    return out


def r_is_d50(r: dict[str, Any]) -> bool:
    return r["kind"] == "UNANSWERABLE_ARG" or r["category"] == "unchanged_arg"


# ---------------------------------------------------------------------------
# Test 2: Stratified 3-Family KV-Swap (ALL 24 N=64 pairs + pair-level CIs!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stratified_kv_swap(
    dcm: DCMModel,
    tokenizer: Any,
    episodes: list[AgentLedgerEpisode],
    encoded: dict[str, DCMEncodedEpisode],
    device: torch.device,
) -> dict[str, Any]:
    by_twin: dict[str, dict[str, AgentLedgerEpisode]] = defaultdict(dict)
    for ep in episodes:
        by_twin[ep.twin_id][ep.twin_side] = ep
    pair_ids = sorted(by_twin.keys())
    n_pairs = len(pair_ids)

    # Group by family to guarantee unrelated_kv is ALWAYS from the same family (different project)
    by_fam: dict[str, list[str]] = defaultdict(list)
    for tid in pair_ids:
        fam = by_twin[tid]["A"].family
        by_fam[fam].append(tid)
    unrel_map: dict[str, str] = {}
    for fam, tids in by_fam.items():
        for i, tid in enumerate(tids):
            unrel_map[tid] = tids[(i + 1) % len(tids)]

    conds = ("correct_kv", "zero_kv", "unrelated_kv", "twin_kv")
    stats: dict[str, dict[str, list[float]]] = {c: defaultdict(list) for c in conds}
    by_fam_stats: dict[str, dict[str, dict[str, list[float]]]] = {
        fam: {c: defaultdict(list) for c in conds} for fam in sorted(by_fam.keys())
    }
    pair_choice: dict[str, list[float]] = {c: [] for c in conds}
    pair_arg: dict[str, list[float]] = {c: [] for c in conds}
    pair_con_flip: dict[str, list[float]] = {c: [] for c in conds}
    con_orig_right = 0
    con_flip_to_twin: dict[str, int] = {c: 0 for c in conds}
    con_still_orig: dict[str, int] = {c: 0 for c in conds}

    for tid in pair_ids:
        fam = by_twin[tid]["A"].family
        unrel_tid = unrel_map[tid]
        p_ch: dict[str, list[float]] = {c: [] for c in conds}
        p_arg: dict[str, list[float]] = {c: [] for c in conds}
        p_cflip: dict[str, list[float]] = {c: [] for c in conds}

        for side in ("A", "B"):
            other = "B" if side == "A" else "A"
            ep = by_twin[tid][side]
            twin_ep = by_twin[tid][other]
            unrel_ep = by_twin[unrel_tid][side]
            enc = encoded[ep.episode_id]
            mem_map = {
                "correct_kv": enc.memory,
                "zero_kv": None,
                "unrelated_kv": encoded[unrel_ep.episode_id].memory,
                "twin_kv": encoded[twin_ep.episode_id].memory,
            }
            for p_i, probe in enumerate(ep.probes):
                if probe.kind == "UNANSWERABLE_ARG":
                    continue
                ret_idxs, _ = dcm_provenance_retrieve(
                    ep, probe.prompt, enc.pred_modes, enc.prov_counts,
                    k=2, alpha_prov=0.50, beta_recency=0.35, pin_bonus_val=0.15, use_gate_filter=True,
                )
                twin_gold = twin_ep.probes[p_i].gold
                res_by_c = {}
                for cname in conds:
                    r = run_pass2_lookup_probe(dcm, tokenizer, ep, probe, mem_map[cname], ret_idxs, device)
                    res_by_c[cname] = r
                    ok = 100.0 if r["correct"] else 0.0
                    if probe.kind == "ACT_CHOICE":
                        stats[cname]["act_choice"].append(ok)
                        stats[cname][probe.category].append(ok)
                        by_fam_stats[fam][cname]["act_choice"].append(ok)
                        p_ch[cname].append(ok)
                        if probe.category == "updated_action":
                            stats[cname]["stale"].append(100.0 if r["stale_hit"] else 0.0)
                    elif probe.kind == "ACT_ARG":
                        stats[cname]["act_arg"].append(ok)
                        by_fam_stats[fam][cname]["act_arg"].append(ok)
                        p_arg[cname].append(ok)

                if probe.category == "constraint_action" and res_by_c["correct_kv"]["correct"]:
                    con_orig_right += 1
                    for cname in conds:
                        flipped = 100.0 if res_by_c[cname]["pred_text"] == twin_gold else 0.0
                        p_cflip[cname].append(flipped)
                        if flipped > 0:
                            con_flip_to_twin[cname] += 1
                        if res_by_c[cname]["correct"]:
                            con_still_orig[cname] += 1

        for cname in conds:
            pair_choice[cname].append(float(np.mean(p_ch[cname])))
            pair_arg[cname].append(float(np.mean(p_arg[cname])))
            if p_cflip[cname]:
                pair_con_flip[cname].append(float(np.mean(p_cflip[cname])))

    out: dict[str, Any] = {
        "n_pairs": n_pairs,
        "family_pair_counts": {fam: len(tids) for fam, tids in sorted(by_fam.items())},
        "con_orig_right": con_orig_right,
        "conditions": {},
        "by_family": {},
        "bootstrap_ci95": {
            "correct_vs_zero_choice": paired_diff_bootstrap(np.array(pair_choice["correct_kv"]), np.array(pair_choice["zero_kv"])),
            "correct_vs_unrelated_choice": paired_diff_bootstrap(np.array(pair_choice["correct_kv"]), np.array(pair_choice["unrelated_kv"])),
            "correct_vs_twin_choice": paired_diff_bootstrap(np.array(pair_choice["correct_kv"]), np.array(pair_choice["twin_kv"])),
            "zero_vs_correct_arg": paired_diff_bootstrap(np.array(pair_arg["zero_kv"]), np.array(pair_arg["correct_kv"])),
            "twin_vs_unrelated_con_flip": paired_diff_bootstrap(np.array(pair_con_flip["twin_kv"]), np.array(pair_con_flip["unrelated_kv"])),
        },
    }
    for cname in conds:
        st = stats[cname]
        out["conditions"][cname] = {
            "act_choice_acc": round(float(np.mean(st["act_choice"])), 2),
            "updated_action_acc": round(float(np.mean(st["updated_action"])), 2),
            "constraint_action_acc": round(float(np.mean(st["constraint_action"])), 2),
            "act_arg_em": round(float(np.mean(st["act_arg"])), 2),
            "stale_rate": round(float(np.mean(st["stale"])), 2),
            "con_flip_to_twin_given_right": round(100.0 * con_flip_to_twin[cname] / max(1, con_orig_right), 2),
            "con_retain_orig_given_right": round(100.0 * con_still_orig[cname] / max(1, con_orig_right), 2),
        }
    for fam in sorted(by_fam.keys()):
        out["by_family"][fam] = {
            cname: {
                "act_choice_acc": round(float(np.mean(by_fam_stats[fam][cname]["act_choice"])), 2),
                "act_arg_em": round(float(np.mean(by_fam_stats[fam][cname]["act_arg"])), 2),
            }
            for cname in conds
        }
    return out


# ---------------------------------------------------------------------------
# Test 3 & 4: Clean Normalized-BM25 Abstainers + Static Policy + 3Way Scalars
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_v31_records(
    dcm: DCMModel,
    tokenizer: Any,
    episodes: list[AgentLedgerEpisode],
    encoded: dict[str, DCMEncodedEpisode],
    device: torch.device,
    baseline_mode: str = "grec_only",
) -> list[dict[str, Any]]:
    """Collect probe records using stopword-free query-normalized BM25 in evidence vectors."""
    recs: list[dict[str, Any]] = []
    for ep in episodes:
        enc = encoded[ep.episode_id]
        for pi, probe in enumerate(ep.probes):
            p1 = extract_pass1_probe(dcm, tokenizer, ep, probe, enc.memory, device)
            ret_idxs, ev = dcm_provenance_retrieve(
                ep, probe.prompt, enc.pred_modes, enc.prov_counts,
                k=2, alpha_prov=0.50, beta_recency=0.35, pin_bonus_val=0.15,
                use_gate_filter=True, use_norm_bm25=True,
            )
            p2_off = run_pass2_lookup_probe(dcm, tokenizer, ep, probe, None, ret_idxs, device)
            p2_on = run_pass2_lookup_probe(dcm, tokenizer, ep, probe, enc.memory, ret_idxs, device)
            ev_vec_off = torch.tensor(
                [ev["top1_bm25_norm"], ev["top2_bm25_norm"], ev["top1_prov"], p2_off["pass2_entropy"], ev["key_overlap"], ev["proj_cooccur"]],
                dtype=torch.float32,
            )
            row: dict[str, Any] = {
                "episode_id": ep.episode_id,
                "twin_id": ep.twin_id,
                "twin_side": ep.twin_side,
                "horizon": ep.horizon,
                "probe_idx": pi,
                "kind": probe.kind,
                "category": probe.category,
                "h_last": p1["h_last"],
                "scalars": p1["scalars"],
                "ev_vec_off": ev_vec_off,
                "p1": {k: v for k, v in p1.items() if k not in ("h_last", "scalars")},
                "p2_off": p2_off,
                "p2_on": p2_on,
            }
            if baseline_mode in ("grec_only", "full"):
                grec_idxs, grec_ev = dcm_provenance_retrieve(
                    ep, probe.prompt, enc.pred_modes, {},
                    k=2, alpha_prov=0.0, beta_recency=0.35, pin_bonus_val=0.0,
                    use_gate_filter=True, use_norm_bm25=True,
                )
                grec_res = run_pass2_lookup_probe(dcm, tokenizer, ep, probe, None, grec_idxs, device)
                row["gated_recency_rag"] = grec_res
                row["grec_ev_vec"] = torch.tensor(
                    [grec_ev["top1_bm25_norm"], grec_ev["top2_bm25_norm"], 0.0, grec_res["pass2_entropy"], grec_ev["key_overlap"], grec_ev["proj_cooccur"]],
                    dtype=torch.float32,
                )
            if baseline_mode == "full":
                bm_idxs = bm25_retrieve_top_k([s.text for s in ep.steps[:-2]], probe.prompt, k=2)
                row["bm25_rag"] = run_pass2_lookup_probe(dcm, tokenizer, ep, probe, None, bm_idxs, device)
                gt_idxs = [i for i, m in enumerate(enc.pred_modes) if m != 0]
                row["gated_text"] = run_pass2_lookup_probe(dcm, tokenizer, ep, probe, None, gt_idxs, device)
            recs.append(row)
    return recs


def train_v31_abstainers(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    device: torch.device,
    epochs: int = 160,
    lr: float = 2e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train clean post-norm-noise, masked-constant-dim abstainers on normalized BM25 evidence."""
    tr_arg = [r for r in train_recs if r["kind"] != "ACT_CHOICE"]
    va_arg = [r for r in val_recs if r["kind"] != "ACT_CHOICE"]
    y_tr = torch.tensor([1.0 if r["kind"] == "UNANSWERABLE_ARG" else 0.0 for r in tr_arg], dtype=torch.float32, device=device)
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / y_tr.sum().clamp_min(1.0)], device=device).clamp(0.5, 4.0)

    S_tr = torch.stack([r["scalars"] for r in tr_arg]).to(device)
    E_dcm_tr = torch.stack([r["ev_vec_off"] for r in tr_arg]).to(device)
    E_grec_tr = torch.stack([r["grec_ev_vec"] for r in tr_arg]).to(device)
    S_va = torch.stack([r["scalars"] for r in va_arg]).to(device)
    E_dcm_va = torch.stack([r["ev_vec_off"] for r in va_arg]).to(device)
    E_grec_va = torch.stack([r["grec_ev_vec"] for r in va_arg]).to(device)

    def _fit(model: nn.Module, fwd_tr: Any, fwd_va: Any, name: str) -> tuple[nn.Module, float, float]:
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(fwd_tr(), y_tr, pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(fwd_va()).cpu().numpy()
        tau, val_f1 = _tune_abstain_threshold(p_va, va_arg)
        y_va = np.array([1.0 if r["kind"] == "UNANSWERABLE_ARG" else 0.0 for r in va_arg])
        auroc_va = compute_auroc(y_va, p_va)
        print(f"  v3.1 Abstainer [{name:20s}] val: tau={tau:.3f} | F1={val_f1:5.1f}% | AUROC={auroc_va:5.1f}%")
        return model, tau, val_f1

    m_grec = EvidenceOnlyAbstainer().to(device)
    m_grec.fit_normalizer(E_grec_tr)
    m_grec, t_grec, vf_grec = _fit(
        m_grec,
        lambda: m_grec(E_grec_tr, noise_std=0.05),
        lambda: m_grec(E_grec_va),
        "grec_mlp_abstain",
    )

    m_dcmev = EvidenceOnlyAbstainer().to(device)
    m_dcmev.fit_normalizer(E_dcm_tr)
    m_dcmev, t_dcmev, vf_dcmev = _fit(
        m_dcmev,
        lambda: m_dcmev(E_dcm_tr, noise_std=0.05),
        lambda: m_dcmev(E_dcm_va),
        "dcm_ev_only_abstain",
    )

    # Pure scalars/resonance-only abstainer (NO Pass-2 evidence, NO h_last!)
    m_resonly = EvidenceOnlyAbstainer(evidence_dim=S_tr.shape[1]).to(device)
    m_resonly.fit_normalizer(S_tr)
    m_resonly, t_resonly, vf_resonly = _fit(
        m_resonly,
        lambda: m_resonly(S_tr, noise_std=0.05),
        lambda: m_resonly(S_va),
        "dcm_res_only_abstain",
    )

    m_dcmre = ResonanceEvidenceAbstainer().to(device)
    m_dcmre.fit_normalizers(S_tr, E_dcm_tr)
    m_dcmre, t_dcmre, vf_dcmre = _fit(
        m_dcmre,
        lambda: m_dcmre(S_tr, E_dcm_tr, noise_std=0.05),
        lambda: m_dcmre(S_va, E_dcm_va),
        "dcm_res_ev_abstain",
    )

    return {
        "grec_mlp_abstain": (m_grec, t_grec, vf_grec),
        "dcm_ev_only_abstain": (m_dcmev, t_dcmev, vf_dcmev),
        "dcm_res_only_abstain": (m_resonly, t_resonly, vf_resonly),
        "dcm_res_ev_abstain": (m_dcmre, t_dcmre, vf_dcmre),
    }


def train_v31_router(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    res_ev_abs: nn.Module,
    abs_tau: float,
    device: torch.device,
    epochs: int = 180,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train 3-way router + scalars-only router using post-norm noise & `dcm_res_ev_abstain`."""
    torch.manual_seed(seed)
    H_tr = torch.stack([r["h_last"] for r in train_recs]).to(device)
    S_tr = torch.stack([r["scalars"] for r in train_recs]).to(device)
    E_tr = torch.stack([r["ev_vec_off"] for r in train_recs]).to(device)

    util_rows = []
    for r in train_recs:
        if r["kind"] == "UNANSWERABLE_ARG":
            util_rows.append([0.0, 0.85, 1.00])
        else:
            u0 = 1.0 if r["p1"]["correct"] else 0.0
            u1 = (1.0 if r["p2_on"]["correct"] else 0.0) - 0.03
            u2 = (1.0 if r["p2_off"]["correct"] else 0.0) - 0.03
            util_rows.append([u0, u1, u2])
    U_tr = torch.tensor(util_rows, dtype=torch.float32, device=device)
    P_target = F.softmax(U_tr / 0.20, dim=-1)

    router = MetacognitiveLookupRouter(hidden_size=H_tr.shape[1]).to(device)
    router.fit_normalizers(S_tr, E_tr)
    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    router.train()
    for _ in range(epochs):
        opt.zero_grad()
        h_in = H_tr + 0.03 * torch.randn_like(H_tr)
        s_in = S_tr + 0.02 * router.s_std * torch.randn_like(S_tr)
        loss_full = -(P_target * F.log_softmax(router.forward_mode(h_in, s_in), dim=-1)).sum(dim=-1).mean()
        loss_sc = -(P_target * F.log_softmax(router.forward_mode_scalars_only(s_in), dim=-1)).sum(dim=-1).mean()
        (loss_full + loss_sc).backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
        opt.step()
        sched.step()

    router.eval()
    res_ev_abs.eval()
    with torch.no_grad():
        H_va = torch.stack([r["h_last"] for r in val_recs]).to(device)
        S_va = torch.stack([r["scalars"] for r in val_recs]).to(device)
        E_va = torch.stack([r["ev_vec_off"] for r in val_recs]).to(device)
        lg_full_va = router.forward_mode(H_va, S_va).cpu().numpy()
        lg_sc_va = router.forward_mode_scalars_only(S_va).cpu().numpy()
        p_abs_va = torch.sigmoid(res_ev_abs(S_va, E_va)).cpu().numpy()
    for r, lf, ls, pa in zip(val_recs, lg_full_va, lg_sc_va, p_abs_va):
        r["_lg_full"] = lf
        r["_lg_sc"] = ls
        r["_pa_val"] = float(pa)

    def _tune(key_lg: str, allow_skip: bool, tok_pen: float) -> tuple[float, float, float]:
        best_obj, best_sb, best_kb = -1e9, -100.0, 0.0
        sb_grid = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0] if allow_skip else [-100.0]
        kb_grid = [-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0]
        for sb in sb_grid:
            for kb in kb_grid:
                def _pol(r: dict[str, Any]) -> dict[str, Any]:
                    lg = r[key_lg]
                    m = int(np.argmax([lg[0] + sb, lg[1] + kb, lg[2]]))
                    if m == 0:
                        d = r["p1"]
                        return {"did_lookup": False, "abstained": False, "mode": 0, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
                    d = r["p2_on"] if m == 1 else r["p2_off"]
                    ab = (r["kind"] != "ACT_CHOICE") and (r["_pa_val"] >= abs_tau)
                    return {"did_lookup": True, "abstained": ab, "mode": m, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
                res, _ = evaluate_policy_on_records(val_recs, _pol)
                mean_ds = float(np.mean([res[k]["ds_combined"] for k in res if k.startswith("N")]))
                obj = mean_ds - tok_pen * res["_lookup_rate"]
                if obj > best_obj:
                    best_obj, best_sb, best_kb = obj, float(sb), float(kb)
        return best_sb, best_kb, round(best_obj, 2)

    _, kb_gate, _ = _tune("_lg_full", allow_skip=False, tok_pen=0.0)
    sb_3way, kb_3way, _ = _tune("_lg_full", allow_skip=True, tok_pen=0.03)
    sb_sc, kb_sc, _ = _tune("_lg_sc", allow_skip=True, tok_pen=0.03)
    return {"router": router, "kb_gate": kb_gate, "sb_3way": sb_3way, "kb_3way": kb_3way, "sb_sc": sb_sc, "kb_sc": kb_sc}


def annotate_v31(recs: list[dict[str, Any]], rpack: dict[str, Any], abstainers: dict[str, Any], device: torch.device) -> None:
    router = rpack["router"]
    router.eval()
    with torch.no_grad():
        H = torch.stack([r["h_last"] for r in recs]).to(device)
        S = torch.stack([r["scalars"] for r in recs]).to(device)
        E_dcm = torch.stack([r["ev_vec_off"] for r in recs]).to(device)
        E_grec = torch.stack([r["grec_ev_vec"] for r in recs]).to(device)

        lg_full = router.forward_mode(H, S).cpu().numpy()
        lg_sc = router.forward_mode_scalars_only(S).cpu().numpy()
        p_grec = torch.sigmoid(abstainers["grec_mlp_abstain"][0](E_grec)).cpu().numpy()
        p_dcmev = torch.sigmoid(abstainers["dcm_ev_only_abstain"][0](E_dcm)).cpu().numpy()
        p_resonly = torch.sigmoid(abstainers["dcm_res_only_abstain"][0](S)).cpu().numpy()
        p_dcmre = torch.sigmoid(abstainers["dcm_res_ev_abstain"][0](S, E_dcm)).cpu().numpy()

    for r, lf, ls, pg, pd, pro, pr in zip(recs, lg_full, lg_sc, p_grec, p_dcmev, p_resonly, p_dcmre):
        r["_lg_full"] = lf
        r["_lg_sc"] = ls
        r["_p_grec"] = float(pg)
        r["_p_dcmev"] = float(pd)
        r["_p_resonly"] = float(pro)
        r["_p_dcmre"] = float(pr)


def abstainer_auroc_table(recs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pname, key in [
        ("grec_mlp_abstain", "_p_grec"),
        ("dcm_ev_only_abstain", "_p_dcmev"),
        ("dcm_res_only_abstain", "_p_resonly"),
        ("dcm_res_ev_abstain", "_p_dcmre"),
    ]:
        out[pname] = {}
        for h in sorted({r["horizon"] for r in recs}):
            sub = [r for r in recs if r["horizon"] == h and r["kind"] != "ACT_CHOICE"]
            sub_d50 = [r for r in sub if r_is_d50(r)]
            out[pname][f"N{h}"] = {
                "auroc_all": compute_auroc(np.array([1.0 if r["kind"] == "UNANSWERABLE_ARG" else 0.0 for r in sub]), np.array([r[key] for r in sub])),
                "auroc_d50": compute_auroc(np.array([1.0 if r["kind"] == "UNANSWERABLE_ARG" else 0.0 for r in sub_d50]), np.array([r[key] for r in sub_d50])),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage3a_full.yaml")
    parser.add_argument("--dcm-ckpt", default="runs/stage3a_hardened/best.pt")
    parser.add_argument("--out-dir", default="runs/stage3b_v31")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device=device)
    base_model.eval()
    dcm = _load_dcm(args.config, args.dcm_ckpt, base_model, device)

    # Exact same fresh v3 balanced datasets (seeds 40501..40503)
    train_eps = (
        build_stage3b_episodes("s3b2_train", [8, 16], 16, seed=40501, target_total_writes=5)
        + build_stage3b_episodes("s3b2_train", [32], 12, seed=40511, target_total_writes=20)
    )
    val_eps = build_stage3b_episodes("s3b2_val", [8, 16, 32], 14, seed=40502, target_total_writes=5)
    test_eps = build_stage3b_episodes("s3b2_test", [8, 16, 32, 64], 24, seed=40503, target_total_writes=5)

    t1 = time.time()
    enc_tr, _ = encode_dcm_with_provenance(dcm, tokenizer, train_eps, device, batch_size=32)
    enc_va, _ = encode_dcm_with_provenance(dcm, tokenizer, val_eps, device, batch_size=32)
    enc_te, g_te = encode_dcm_with_provenance(dcm, tokenizer, test_eps, device, batch_size=32)
    print(f"[Encode] train/val/test encoded in {time.time()-t1:.1f}s | test_gate_bal={g_te['balanced_acc']:.1f}%")

    # --- TEST 1: 4-Way Causal Parametric Feeling-of-Knowing (FoK) ---
    t_fok = time.time()
    fok_tr = collect_fok_features(dcm, tokenizer, train_eps, enc_tr, device)
    fok_va = collect_fok_features(dcm, tokenizer, val_eps, enc_va, device)
    fok_te = collect_fok_features(dcm, tokenizer, test_eps, enc_te, device)
    fok_res = run_fok_causal_probe(fok_tr, fok_va, fok_te, device)
    print(f"\n=== TEST 1: 4-WAY PARAMETRIC FEELING-OF-KNOWING (50/50 p3 vs p4) [{time.time()-t_fok:.1f}s] ===")
    for cname, cv in fok_res["conditions"].items():
        s = " | ".join(f"N{h}: AUC={cv[f'N{h}']['auroc_d50']:5.1f} Bal={cv[f'N{h}']['d50_bal_acc']:5.1f} F1={cv[f'N{h}']['d50_f1']:5.1f}" for h in [8, 16, 32, 64])
        print(f"  {cname:18s} | {s}")
    for k, bv in fok_res["bootstrap_d50_bal_acc"].items():
        s = " | ".join(f"{h}: {d['diff']:+.1f} [{d['ci95'][0]:+.1f},{d['ci95'][1]:+.1f}] p={d['p_boot_2s']:.4f}" for h, d in bv.items())
        print(f"  CI {k:26s} | {s}")

    # --- TEST 2: Stratified 3-Family KV-Swap (ALL 24 N=64 pairs!) ---
    t_sw = time.time()
    test_n64 = [e for e in test_eps if e.horizon == 64]
    kv_swap = run_stratified_kv_swap(dcm, tokenizer, test_n64, enc_te, device)
    print(f"\n=== TEST 2: STRATIFIED 3-FAMILY KV-SWAP (ALL 24 N=64 PAIRS: {kv_swap['family_pair_counts']}) [{time.time()-t_sw:.1f}s] ===")
    for cname, cv in kv_swap["conditions"].items():
        print(
            f"  {cname:14s} | Choice={cv['act_choice_acc']:5.1f} (Upd={cv['updated_action_acc']:5.1f}, Con={cv['constraint_action_acc']:5.1f}) "
            f"| Arg={cv['act_arg_em']:5.1f} | Stale={cv['stale_rate']:4.1f} | ConFlipToTwin={cv['con_flip_to_twin_given_right']:5.1f}%"
        )
    for fam, fv in kv_swap["by_family"].items():
        print(
            f"  Family {fam:20s} | Ch: own={fv['correct_kv']['act_choice_acc']:5.1f} zero={fv['zero_kv']['act_choice_acc']:5.1f} "
            f"unrel={fv['unrelated_kv']['act_choice_acc']:5.1f} twin={fv['twin_kv']['act_choice_acc']:5.1f}"
        )
    for k, d in kv_swap["bootstrap_ci95"].items():
        print(f"  CI {k:28s}: {d['diff']:+.1f} [{d['ci95'][0]:+.1f},{d['ci95'][1]:+.1f}] (p={d['p_boot_2s']:.4f})")

    # --- TEST 3 & 4: Clean Normalized-BM25 Abstainers + Static Baseline + 3Way Scalars ---
    t_rec = time.time()
    recs_tr = collect_v31_records(dcm, tokenizer, train_eps, enc_tr, device, baseline_mode="grec_only")
    recs_va = collect_v31_records(dcm, tokenizer, val_eps, enc_va, device, baseline_mode="grec_only")
    recs_te = collect_v31_records(dcm, tokenizer, test_eps, enc_te, device, baseline_mode="full")
    print(f"\n=== TEST 3: CLEAN NORMALIZED-BM25 & FIXED-NOISE ABSTAINERS [{time.time()-t_rec:.1f}s] ===")
    abstainers = train_v31_abstainers(recs_tr, recs_va, device)
    t_grec = abstainers["grec_mlp_abstain"][1]
    t_dcmev = abstainers["dcm_ev_only_abstain"][1]
    t_resonly = abstainers["dcm_res_only_abstain"][1]
    t_dcmre = abstainers["dcm_res_ev_abstain"][1]

    rpack = train_v31_router(recs_tr, recs_va, abstainers["dcm_res_ev_abstain"][0], t_dcmre, device)
    annotate_v31(recs_te, rpack, abstainers, device)
    abs_aurocs = abstainer_auroc_table(recs_te)

    def _base_pol(key: str, did_l: bool, abs_key: str | None = None, abs_tau: float = 0.5):
        def _fn(r: dict[str, Any]) -> dict[str, Any]:
            d = r[key]
            ab = bool(abs_key and (r["kind"] != "ACT_CHOICE") and (r[abs_key] >= abs_tau))
            return {"did_lookup": did_l, "abstained": ab, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
        return _fn

    def _static_choice_on_arg_off(r: dict[str, Any]) -> dict[str, Any]:
        is_ch = r["kind"] == "ACT_CHOICE"
        d = r["p2_on"] if is_ch else r["p2_off"]
        ab = (not is_ch) and (r["_p_dcmre"] >= t_dcmre)
        return {"did_lookup": True, "abstained": ab, "mode": 1 if is_ch else 2, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}

    def _mode_pol(lg_key: str, sb: float, kb: float, abs_key: str = "_p_dcmre", abs_tau: float = t_dcmre):
        def _fn(r: dict[str, Any]) -> dict[str, Any]:
            lg = r[lg_key]
            m = int(np.argmax([lg[0] + sb, lg[1] + kb, lg[2]]))
            if m == 0:
                d = r["p1"]
                return {"did_lookup": False, "abstained": False, "mode": 0, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
            d = r["p2_on"] if m == 1 else r["p2_off"]
            ab = (r["kind"] != "ACT_CHOICE") and (r[abs_key] >= abs_tau)
            return {"did_lookup": True, "abstained": ab, "mode": m, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
        return _fn

    policies = {
        "dcm_only": _base_pol("p1", False),
        "bm25_rag": _base_pol("bm25_rag", True),
        "gated_recency_rag": _base_pol("gated_recency_rag", True),
        "grec_mlp_abstain": _base_pol("gated_recency_rag", True, "_p_grec", t_grec),
        "gated_text": _base_pol("gated_text", True),
        "dcm_prov_kv_on": _base_pol("p2_on", True),
        "dcm_prov_kv_off": _base_pol("p2_off", True),
        "dcm_ev_only_abstain": _base_pol("p2_off", True, "_p_dcmev", t_dcmev),
        "dcm_res_only_abstain": _base_pol("p2_off", True, "_p_resonly", t_resonly),
        "dcm_res_ev_abstain": _base_pol("p2_off", True, "_p_dcmre", t_dcmre),
        "static_choice_on_arg_off": _static_choice_on_arg_off,
        "dcm_mode_kv_gate": _mode_pol("_lg_full", -100.0, rpack["kb_gate"]),
        "dcm_3way_scalars": _mode_pol("_lg_sc", rpack["sb_sc"], rpack["kb_sc"]),
        "dcm_3way_router": _mode_pol("_lg_full", rpack["sb_3way"], rpack["kb_3way"]),
    }

    test_tables: dict[str, Any] = {}
    pair_tables: dict[str, Any] = {}
    print("\n=== TEST 4: v3.1 LOCKED TEST TABLE (Normalized BM25 + Static Control + 3Way Scalars) ===")
    for name, pol in policies.items():
        res, pairs = evaluate_policy_on_records(recs_te, pol)
        test_tables[name] = res
        pair_tables[name] = pairs
        h_str = " | ".join(
            f"N{h}: DS={res[f'N{h}']['ds_combined']:5.1f}(Ch={res[f'N{h}']['act_choice_acc']:4.1f},Arg={res[f'N{h}']['act_arg_em']:4.1f},Abs={res[f'N{h}']['abstain_f1']:4.1f}/D50={res[f'N{h}']['abstain_f1_detail_50_50']:4.1f})"
            for h in [8, 16, 32, 64]
        )
        print(f"  {name:24s} tok={res['_avg_ctx_tokens']:5.1f} | {h_str}")

    print("\n=== ABSTAINER AUROC (THRESHOLD-FREE) ON LOCKED TEST ===")
    for pname, pv in abs_aurocs.items():
        s = " | ".join(f"{h}: all={d['auroc_all']:5.1f} d50={d['auroc_d50']:5.1f}" for h, d in pv.items())
        print(f"  {pname:22s} | {s}")

    boot = {
        "static_vs_grec_ds": paired_bootstrap_metric(pair_tables["static_choice_on_arg_off"], pair_tables["gated_recency_rag"], "ds"),
        "static_vs_bm25_ds": paired_bootstrap_metric(pair_tables["static_choice_on_arg_off"], pair_tables["bm25_rag"], "ds"),
        "static_vs_kv_on_ds": paired_bootstrap_metric(pair_tables["static_choice_on_arg_off"], pair_tables["dcm_prov_kv_on"], "ds"),
        "static_vs_kv_off_ds": paired_bootstrap_metric(pair_tables["static_choice_on_arg_off"], pair_tables["dcm_prov_kv_off"], "ds"),
        "scalars3_vs_grec_ds": paired_bootstrap_metric(pair_tables["dcm_3way_scalars"], pair_tables["gated_recency_rag"], "ds"),
        "scalars3_vs_bm25_ds": paired_bootstrap_metric(pair_tables["dcm_3way_scalars"], pair_tables["bm25_rag"], "ds"),
        "scalars3_vs_static_ds": paired_bootstrap_metric(pair_tables["dcm_3way_scalars"], pair_tables["static_choice_on_arg_off"], "ds"),
        "scalars3_vs_kv_on_ds": paired_bootstrap_metric(pair_tables["dcm_3way_scalars"], pair_tables["dcm_prov_kv_on"], "ds"),
        "scalars3_vs_kv_off_ds": paired_bootstrap_metric(pair_tables["dcm_3way_scalars"], pair_tables["dcm_prov_kv_off"], "ds"),
        "mode_gate_vs_static_ds": paired_bootstrap_metric(pair_tables["dcm_mode_kv_gate"], pair_tables["static_choice_on_arg_off"], "ds"),
    }
    print("\n=== v3.1 BOOTSTRAP 95% CIs (STATIC & 3WAY_SCALARS) ===")
    for k, v in boot.items():
        s = " | ".join(f"{h}: {d['diff']:+.1f} [{d['ci95'][0]:+.1f},{d['ci95'][1]:+.1f}] p={d['p_boot_2s']:.4f}" for h, d in v.items())
        print(f"  {k:24s} | {s}")

    # Write-load axis (K=5, 10, 20, 40) with clean abstainers + static + 3way_scalars
    print("\n=== v3.1 WRITE-LOAD AXIS (N=64, K=5..40, Normalized BM25 + 3Way Scalars + Static) ===")
    load_results: dict[str, Any] = {}
    for k_writes in [5, 10, 20, 40]:
        k_eps = build_stage3b_episodes("s3b2_test", [64], 12, seed=70500 + k_writes, target_total_writes=k_writes)
        enc_k, g_k = encode_dcm_with_provenance(dcm, tokenizer, k_eps, device, batch_size=32)
        recs_k = collect_v31_records(dcm, tokenizer, k_eps, enc_k, device, baseline_mode="full")
        annotate_v31(recs_k, rpack, abstainers, device)
        k_out: dict[str, Any] = {"gate": g_k, "abstainer_auroc": abstainer_auroc_table(recs_k)}
        for pname in [
            "dcm_only", "gated_recency_rag", "grec_mlp_abstain", "gated_text",
            "dcm_ev_only_abstain", "dcm_res_ev_abstain",
            "static_choice_on_arg_off", "dcm_mode_kv_gate", "dcm_3way_scalars",
        ]:
            rk, _ = evaluate_policy_on_records(recs_k, policies[pname])
            k_out[pname] = rk["N64"]
        load_results[f"K{k_writes}"] = k_out
        print(
            f"  K={k_writes:2d} | GRec={k_out['gated_recency_rag']['ds_combined']:5.1f}(Abs={k_out['grec_mlp_abstain']['abstain_f1']:4.1f}) "
            f"| GText={k_out['gated_text']['ds_combined']:5.1f}({k_out['gated_text']['avg_ctx_tokens']:4.0f}t) "
            f"| Static={k_out['static_choice_on_arg_off']['ds_combined']:5.1f}(Abs={k_out['static_choice_on_arg_off']['abstain_f1']:4.1f}) "
            f"| Scalars3={k_out['dcm_3way_scalars']['ds_combined']:5.1f}({k_out['dcm_3way_scalars']['avg_ctx_tokens']:4.0f}t,Abs={k_out['dcm_3way_scalars']['abstain_f1']:4.1f})"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = {
        "dcm_ckpt": args.dcm_ckpt,
        "elapsed_s": round(time.time() - t0, 1),
        "test1_fok_causal_probe": fok_res,
        "test2_stratified_kv_swap_n64": kv_swap,
        "test3_abstainer_val_tuning": {k: {"tau": v[1], "val_f1": v[2]} for k, v in abstainers.items()},
        "test3_abstainer_auroc": abs_aurocs,
        "test4_locked_test_table": test_tables,
        "test4_bootstrap_ci95": boot,
        "test4_write_load_axis": load_results,
    }
    out_path = out_dir / "stage3b_v31_closure.json"
    out_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 3B v3.1 forensic closure to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
