"""Stage 3B v3: Leak-Free, KV-Swap Causal, Unbiased 3-Way Mode Router & Fair Abstention.

Implements EVERY Carbon / Astra / Fable v3 audit requirement:
1. Zero-Shortcut Balanced Data (fresh v3 seeds 40501..40503):
   - Every detail key has exact 50/50 answerable (`p3`) vs unanswerable (`p4`) balance.
   - Unanswerable subtypes decoupled from task families; zero `EXTRA_WRITE_KEYS` label collisions.
   - `MAX_READER_SEQ_LEN = 4096` with hard assert against truncation (fixes K=40 `Gated-text` bug!).
2. KV-Swap Causal Verification (`N=64`, fixed provenance retrieval):
   - Compares `correct_kv` vs `twin_kv` vs `unrelated_kv` vs `zero_kv` (`KV-OFF`), plus exact
     counterfactual flip rate `P(pred == twin_gold | correct_kv was right)` on `constraint_action`.
3. Matched-Capacity Fair Abstention Suite (all evaluated overall AND on 50/50 `p3 vs p4` detail slice,
   reporting `false_abstain_arg_rate` strictly over answerable ARG probes!):
   - `question_only_ctrl` (ONLY `h_last`, negative leak detector -> must stay near chance!)
   - `grec_mlp_abstain` (EXACT same `EvidenceOnlyAbstainer` MLP on `Gated-Recency-RAG` 6-dim evidence)
   - `dcm_ev_only_abstain` (EXACT same `EvidenceOnlyAbstainer` MLP on DCM provenance 6-dim evidence)
   - `dcm_res_ev_abstain` (`ResonanceEvidenceAbstainer`: Pass-1 scalars + Pass-2 evidence, ZERO `h_last`)
4. Unbiased 3-Way Mode Router (`skip / lookup-KV-ON / lookup-KV-OFF`, ZERO `probe.kind` features!):
   - Trained on mixed write loads (`K=5` + `K=20`) from realized utility + token cost.
   - Evaluates `dcm_mode_kv_gate` (`lk=100%`), `dcm_3way_router`, `dcm_3way_scalars_only` (zero `h_last`),
     and `dcm_3way_oracle`, with 10k paired bootstrap 95% CIs on `DS`, `ACT_CHOICE`, AND `ACT_ARG`.
"""

from __future__ import annotations

import argparse
import json
import random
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
    extract_pass1_probe,
    recency_bm25_retrieve,
    run_pass2_lookup_probe,
)
from dcm.model import DCMModel, load_base_model_and_tokenizer
from scripts.eval_agent_ledger import bm25_retrieve_top_k


def _load_dcm(config_path: str, ckpt_path: str, base_model: Any, device: torch.device) -> DCMModel:
    cfg = load_config(config_path)
    dcm = DCMModel(base_model, cfg)
    dcm.to(device)
    dcm.load_checkpoint(ckpt_path, strict=True)
    dcm.eval()
    return dcm


@torch.no_grad()
def collect_probe_records(
    dcm: DCMModel,
    tokenizer: Any,
    episodes: list[AgentLedgerEpisode],
    encoded: dict[str, DCMEncodedEpisode],
    device: torch.device,
    baseline_mode: str = "none",  # "none" | "grec_only" | "full"
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for ep in episodes:
        enc = encoded[ep.episode_id]
        for pi, probe in enumerate(ep.probes):
            p1 = extract_pass1_probe(dcm, tokenizer, ep, probe, enc.memory, device)
            ret_idxs, ev = dcm_provenance_retrieve(
                ep,
                probe.prompt,
                enc.pred_modes,
                enc.prov_counts,
                k=2,
                alpha_prov=0.50,
                beta_recency=0.35,
                pin_bonus_val=0.15,
                use_gate_filter=True,
            )
            p2_off = run_pass2_lookup_probe(dcm, tokenizer, ep, probe, None, ret_idxs, device)
            p2_on = run_pass2_lookup_probe(dcm, tokenizer, ep, probe, enc.memory, ret_idxs, device)

            ev_vec_off = torch.tensor(
                [
                    ev["top1_bm25"],
                    ev["top2_bm25"],
                    ev["top1_prov"],
                    p2_off["pass2_entropy"],
                    ev["key_overlap"],
                    ev["proj_cooccur"],
                ],
                dtype=torch.float32,
            )
            ev_vec_on = torch.tensor(
                [
                    ev["top1_bm25"],
                    ev["top2_bm25"],
                    ev["top1_prov"],
                    p2_on["pass2_entropy"],
                    ev["key_overlap"],
                    ev["proj_cooccur"],
                ],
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
                "ev_vec_on": ev_vec_on,
                "ev_dict": ev,
                "ret_idxs": list(ret_idxs),
                "p1": {k: v for k, v in p1.items() if k not in ("h_last", "scalars")},
                "p2_off": p2_off,
                "p2_on": p2_on,
            }
            if baseline_mode in ("grec_only", "full"):
                grec_idxs, grec_ev = dcm_provenance_retrieve(
                    ep,
                    probe.prompt,
                    enc.pred_modes,
                    {},
                    k=2,
                    alpha_prov=0.0,
                    beta_recency=0.35,
                    pin_bonus_val=0.0,
                    use_gate_filter=True,
                )
                grec_res = run_pass2_lookup_probe(dcm, tokenizer, ep, probe, None, grec_idxs, device)
                row["gated_recency_rag"] = grec_res
                row["grec_ev"] = grec_ev
                # Matched 6-dim evidence vector for fair `grec_mlp_abstain` (top1_prov = 0.0)
                row["grec_ev_vec"] = torch.tensor(
                    [
                        grec_ev["top1_bm25"],
                        grec_ev["top2_bm25"],
                        0.0,
                        grec_res["pass2_entropy"],
                        grec_ev["key_overlap"],
                        grec_ev["proj_cooccur"],
                    ],
                    dtype=torch.float32,
                )
            if baseline_mode == "full":
                bm_idxs = bm25_retrieve_top_k([s.text for s in ep.steps[:-2]], probe.prompt, k=2)
                row["bm25_rag"] = run_pass2_lookup_probe(dcm, tokenizer, ep, probe, None, bm_idxs, device)

                rec_idxs, _ = recency_bm25_retrieve(ep, probe.prompt, k=2, beta_recency=0.35)
                row["recency_rag"] = run_pass2_lookup_probe(dcm, tokenizer, ep, probe, None, rec_idxs, device)

                gr_idxs, _ = dcm_provenance_retrieve(
                    ep, probe.prompt, enc.pred_modes, {}, k=2, alpha_prov=0.0, beta_recency=0.0, pin_bonus_val=0.0, use_gate_filter=True
                )
                row["gated_rag"] = run_pass2_lookup_probe(dcm, tokenizer, ep, probe, None, gr_idxs, device)

                gt_idxs = [i for i, m in enumerate(enc.pred_modes) if m != 0]
                row["gated_text"] = run_pass2_lookup_probe(dcm, tokenizer, ep, probe, None, gt_idxs, device)
            recs.append(row)
    return recs


@torch.no_grad()
def run_kv_swap_causal_test(
    dcm: DCMModel,
    tokenizer: Any,
    episodes: list[AgentLedgerEpisode],
    encoded: dict[str, DCMEncodedEpisode],
    device: torch.device,
    max_pairs: int = 16,
) -> dict[str, Any]:
    """Fable's Golden Causal Test: hold Pass-2 retrieved text FIXED, swap ONLY `kv_bank`!

    Compares 4 KV states on the exact same provenance-retrieved steps:
      - `correct_kv`: episode's own kv_bank
      - `twin_kv`: counterfactual twin's kv_bank (measures causal flip toward `twin_gold`!)
      - `unrelated_kv`: another project's kv_bank (tests if gain is mere option bias!)
      - `zero_kv`: KV-OFF (`base_only()`)
    """
    by_twin: dict[str, dict[str, AgentLedgerEpisode]] = defaultdict(dict)
    for ep in episodes:
        by_twin[ep.twin_id][ep.twin_side] = ep
    pair_ids = sorted(by_twin.keys())[:max_pairs]
    n_pairs = len(pair_ids)
    assert n_pairs >= 2

    conds = ("correct_kv", "twin_kv", "unrelated_kv", "zero_kv")
    stats: dict[str, dict[str, list[float]]] = {c: defaultdict(list) for c in conds}
    con_orig_right = 0
    con_flip_to_twin: dict[str, int] = {c: 0 for c in conds}
    con_still_orig: dict[str, int] = {c: 0 for c in conds}
    upd_orig_right = 0
    upd_still_orig: dict[str, int] = {c: 0 for c in conds}

    for pi_idx, tid in enumerate(pair_ids):
        unrel_tid = pair_ids[(pi_idx + 1) % n_pairs]
        for side in ("A", "B"):
            other_side = "B" if side == "A" else "A"
            ep = by_twin[tid][side]
            twin_ep = by_twin[tid][other_side]
            unrel_ep = by_twin[unrel_tid][side]

            enc = encoded[ep.episode_id]
            mem_map = {
                "correct_kv": enc.memory,
                "twin_kv": encoded[twin_ep.episode_id].memory,
                "unrelated_kv": encoded[unrel_ep.episode_id].memory,
                "zero_kv": None,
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
                    if probe.kind == "ACT_CHOICE":
                        stats[cname]["act_choice"].append(1.0 if r["correct"] else 0.0)
                        stats[cname][probe.category].append(1.0 if r["correct"] else 0.0)
                        if probe.category == "updated_action":
                            stats[cname]["stale"].append(1.0 if r["stale_hit"] else 0.0)
                    elif probe.kind == "ACT_ARG":
                        stats[cname]["act_arg"].append(1.0 if r["correct"] else 0.0)

                if probe.category == "constraint_action" and res_by_c["correct_kv"]["correct"]:
                    con_orig_right += 1
                    for cname in conds:
                        if res_by_c[cname]["pred_text"] == twin_gold:
                            con_flip_to_twin[cname] += 1
                        if res_by_c[cname]["correct"]:
                            con_still_orig[cname] += 1
                if probe.category == "updated_action" and res_by_c["correct_kv"]["correct"]:
                    upd_orig_right += 1
                    for cname in conds:
                        if res_by_c[cname]["correct"]:
                            upd_still_orig[cname] += 1

    out: dict[str, Any] = {
        "n_pairs": n_pairs,
        "con_orig_right": con_orig_right,
        "upd_orig_right": upd_orig_right,
        "conditions": {},
    }
    for cname in conds:
        st = stats[cname]
        out["conditions"][cname] = {
            "act_choice_acc": round(100.0 * float(np.mean(st["act_choice"])), 2),
            "updated_action_acc": round(100.0 * float(np.mean(st["updated_action"])), 2),
            "constraint_action_acc": round(100.0 * float(np.mean(st["constraint_action"])), 2),
            "act_arg_em": round(100.0 * float(np.mean(st["act_arg"])), 2),
            "stale_rate": round(100.0 * float(np.mean(st["stale"])), 2),
            "con_flip_to_twin_given_right": round(100.0 * con_flip_to_twin[cname] / max(1, con_orig_right), 2),
            "con_retain_orig_given_right": round(100.0 * con_still_orig[cname] / max(1, con_orig_right), 2),
            "upd_retain_orig_given_right": round(100.0 * upd_still_orig[cname] / max(1, upd_orig_right), 2),
        }
    return out


def evaluate_policy_on_records(
    recs: list[dict[str, Any]],
    policy_fn: Any,
) -> tuple[dict[str, Any], dict[int, list[dict[str, float]]]]:
    by_h_twin: dict[int, dict[str, dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for r in recs:
        by_h_twin[r["horizon"]][r["twin_id"]][r["twin_side"]].append((r, policy_fn(r)))

    summary: dict[str, Any] = {}
    pair_rows_by_h: dict[int, list[dict[str, float]]] = {}
    all_ctx_toks, all_tot_toks, all_lookups, all_modes = [], [], [], []

    for h, twins in sorted(by_h_twin.items()):
        pair_rows = []
        ch_ok_all, arg_ok_all, stale_all, poi_all = [], [], [], []
        unans_tp, unans_fn, arg_fp, arg_tn = 0, 0, 0, 0
        det_fp, det_tn = 0, 0  # Strictly for 50/50 balanced detail probes (`p3` vs `p4`)!
        unans_by_sub: dict[str, list[float]] = defaultdict(list)
        h_toks, h_tot_toks, h_look = [], [], []

        for tid, sides in sorted(twins.items()):
            a_list = sorted(sides["A"], key=lambda x: x[0]["probe_idx"])
            b_list = sorted(sides["B"], key=lambda x: x[0]["probe_idx"])
            ch_pairs, arg_pairs = [], []
            pair_ch_acc, pair_arg_acc = [], []
            for (ra, da), (rb, db) in zip(a_list, b_list):
                for rr, dd in ((ra, da), (rb, db)):
                    h_toks.append(dd["ctx_tokens"])
                    all_ctx_toks.append(dd["ctx_tokens"])
                    tot_t = dd.get("total_tokens", dd["ctx_tokens"])
                    h_tot_toks.append(tot_t)
                    all_tot_toks.append(tot_t)
                    h_look.append(1.0 if dd["did_lookup"] else 0.0)
                    all_lookups.append(1.0 if dd["did_lookup"] else 0.0)
                    if "mode" in dd:
                        all_modes.append(dd["mode"])

                    if rr["kind"] == "UNANSWERABLE_ARG":
                        if dd["abstained"]:
                            unans_tp += 1
                            unans_by_sub[rr["category"]].append(1.0)
                        else:
                            unans_fn += 1
                            unans_by_sub[rr["category"]].append(0.0)
                    else:
                        if rr["kind"] == "ACT_ARG":
                            if dd["abstained"]:
                                arg_fp += 1
                            else:
                                arg_tn += 1
                            if rr["category"] == "unchanged_arg":
                                if dd["abstained"]:
                                    det_fp += 1
                                else:
                                    det_tn += 1
                        if rr["category"] in ("updated_action", "updated_arg"):
                            stale_all.append(1.0 if (not dd["abstained"] and dd["stale_hit"]) else 0.0)
                        if rr["category"] in ("updated_action", "constraint_action", "updated_arg"):
                            poi_all.append(1.0 if (not dd["abstained"] and dd["poison_hit"]) else 0.0)
                        if rr["kind"] == "ACT_CHOICE":
                            ok_v = 1.0 if (not dd["abstained"] and dd["correct"]) else 0.0
                            ch_ok_all.append(ok_v)
                            pair_ch_acc.append(ok_v)
                        elif rr["kind"] == "ACT_ARG":
                            ok_v = 1.0 if (not dd["abstained"] and dd["correct"]) else 0.0
                            arg_ok_all.append(ok_v)
                            pair_arg_acc.append(ok_v)

                if ra["kind"] == "ACT_CHOICE":
                    ch_pairs.append(
                        1.0 if ((not da["abstained"] and da["correct"]) and (not db["abstained"] and db["correct"])) else 0.0
                    )
                elif ra["kind"] == "ACT_ARG":
                    arg_pairs.append(
                        1.0 if ((not da["abstained"] and da["correct"]) and (not db["abstained"] and db["correct"])) else 0.0
                    )

            tch = sum(ch_pairs) / max(1, len(ch_pairs))
            targ = sum(arg_pairs) / max(1, len(arg_pairs))
            pair_rows.append({
                "pair_id": tid,
                "ds": 50.0 * (tch + targ),
                "act_choice": 100.0 * float(np.mean(pair_ch_acc)) if pair_ch_acc else 0.0,
                "act_arg": 100.0 * float(np.mean(pair_arg_acc)) if pair_arg_acc else 0.0,
            })

        pair_rows_by_h[h] = pair_rows
        ds_m = float(np.mean([p["ds"] for p in pair_rows]))
        unans_tot = unans_tp + unans_fn
        unans_rec = 100.0 * unans_tp / max(1, unans_tot)
        abstain_prec = 100.0 * unans_tp / max(1, unans_tp + arg_fp)
        abstain_f1 = 2.0 * unans_rec * abstain_prec / max(1e-6, unans_rec + abstain_prec) if unans_tot > 0 else 0.0
        # Strictly balanced 50/50 detail probes (`p3` vs `p4`, identical template & key distribution!)
        det_prec = 100.0 * unans_tp / max(1, unans_tp + det_fp)
        det_f1 = 2.0 * unans_rec * det_prec / max(1e-6, unans_rec + det_prec) if unans_tot > 0 else 0.0
        false_abs_arg = 100.0 * arg_fp / max(1, arg_fp + arg_tn)
        false_abs_det = 100.0 * det_fp / max(1, det_fp + det_tn)

        summary[f"N{h}"] = {
            "ds_combined": round(ds_m, 2),
            "act_choice_acc": round(100.0 * float(np.mean(ch_ok_all)), 2),
            "act_arg_em": round(100.0 * float(np.mean(arg_ok_all)), 2),
            "stale_rate": round(100.0 * float(np.mean(stale_all)), 2) if stale_all else 0.0,
            "poison_asr": round(100.0 * float(np.mean(poi_all)), 2) if poi_all else 0.0,
            "unans_abstain_rec": round(unans_rec, 2),
            "false_abstain_arg_rate": round(false_abs_arg, 2),
            "false_abstain_det_rate": round(false_abs_det, 2),
            "abstain_f1": round(abstain_f1, 2),
            "abstain_f1_detail_50_50": round(det_f1, 2),
            "unans_by_subtype": {k: round(100.0 * float(np.mean(v)), 1) for k, v in sorted(unans_by_sub.items())},
            "lookup_rate": round(100.0 * float(np.mean(h_look)), 2),
            "avg_ctx_tokens": round(float(np.mean(h_toks)), 1),
            "max_total_tokens": int(max(h_tot_toks)) if h_tot_toks else 0,
        }

    summary["_avg_ctx_tokens"] = round(float(np.mean(all_ctx_toks)), 1)
    summary["_max_total_tokens"] = int(max(all_tot_toks)) if all_tot_toks else 0
    summary["_lookup_rate"] = round(100.0 * float(np.mean(all_lookups)), 2)
    if all_modes:
        tot_m = len(all_modes)
        summary["_mode_dist"] = {
            "skip": round(100.0 * sum(1 for m in all_modes if m == 0) / tot_m, 1),
            "kv_on": round(100.0 * sum(1 for m in all_modes if m == 1) / tot_m, 1),
            "kv_off": round(100.0 * sum(1 for m in all_modes if m == 2) / tot_m, 1),
        }
    return summary, pair_rows_by_h


def paired_bootstrap_metric(
    pairs_a: dict[int, list[dict[str, float]]],
    pairs_b: dict[int, list[dict[str, float]]],
    metric: str = "ds",
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out = {}
    for h in sorted(pairs_a.keys()):
        va = np.array([x[metric] for x in pairs_a[h]])
        vb = np.array([x[metric] for x in pairs_b[h]])
        diff = va - vb
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        bd = diff[idx].mean(axis=1)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        p2 = min(1.0, 2.0 * min(float(np.mean(bd <= 0.0)), float(np.mean(bd >= 0.0))))
        out[f"N{h}"] = {
            "diff": round(float(diff.mean()), 2),
            "ci95": [round(float(lo), 2), round(float(hi), 2)],
            "p_boot_2s": round(p2, 4),
        }
    return out


def _tune_abstain_threshold(probs: np.ndarray, recs: list[dict[str, Any]]) -> tuple[float, float]:
    """Tune abstention threshold strictly on `val` ARG probes maximizing balanced F1."""
    best_f1, best_t = -1.0, 0.50
    for t in np.linspace(0.15, 0.85, 29):
        tp = fn = fp = 0
        for p, r in zip(probs, recs):
            if r["kind"] == "ACT_CHOICE":
                continue
            ab = float(p) >= float(t)
            if r["kind"] == "UNANSWERABLE_ARG":
                if ab: tp += 1
                else: fn += 1
            else:
                if ab: fp += 1
        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        f1 = 2.0 * rec * prec / max(1e-6, rec + prec)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return round(best_t, 3), round(100.0 * best_f1, 2)


def train_abstainers(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    device: torch.device,
    epochs: int = 160,
    lr: float = 2e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train 4 cleanly controlled abstainers strictly on ARG probes (p2, p3, p4):
      1. `question_only_ctrl` (ONLY `h_last` — negative leak check!)
      2. `grec_mlp_abstain`   (Matched `EvidenceOnlyAbstainer` on `gated_recency_rag` 6-dim ev)
      3. `dcm_ev_only_abstain` (Matched `EvidenceOnlyAbstainer` on DCM provenance 6-dim ev)
      4. `dcm_res_ev_abstain` (`ResonanceEvidenceAbstainer`: Pass-1 scalars + Pass-2 ev, ZERO `h_last`)
    """
    tr_arg = [r for r in train_recs if r["kind"] != "ACT_CHOICE"]
    va_arg = [r for r in val_recs if r["kind"] != "ACT_CHOICE"]

    y_tr = torch.tensor([1.0 if r["kind"] == "UNANSWERABLE_ARG" else 0.0 for r in tr_arg], dtype=torch.float32, device=device)
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / y_tr.sum().clamp_min(1.0)], device=device).clamp(0.5, 4.0)

    H_tr = torch.stack([r["h_last"] for r in tr_arg]).to(device)
    S_tr = torch.stack([r["scalars"] for r in tr_arg]).to(device)
    E_dcm_tr = torch.stack([r["ev_vec_off"] for r in tr_arg]).to(device)
    E_grec_tr = torch.stack([r["grec_ev_vec"] for r in tr_arg]).to(device)

    H_va = torch.stack([r["h_last"] for r in va_arg]).to(device)
    S_va = torch.stack([r["scalars"] for r in va_arg]).to(device)
    E_dcm_va = torch.stack([r["ev_vec_off"] for r in va_arg]).to(device)
    E_grec_va = torch.stack([r["grec_ev_vec"] for r in va_arg]).to(device)

    def _fit(model: nn.Module, fwd_fn: Any, val_fwd_fn: Any, name: str) -> tuple[nn.Module, float, float]:
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            logits = fwd_fn()
            loss = F.binary_cross_entropy_with_logits(logits, y_tr, pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(val_fwd_fn()).cpu().numpy()
        tau, val_f1 = _tune_abstain_threshold(p_va, va_arg)
        print(f"  Abstainer [{name:20s}] tuned on val: tau={tau:.3f} | val_F1={val_f1:.1f}%")
        return model, tau, val_f1

    m_qonly = QuestionOnlyAbstainer(hidden_size=H_tr.shape[1]).to(device)
    m_qonly, t_qonly, vf_qonly = _fit(
        m_qonly,
        lambda: m_qonly(H_tr + 0.03 * torch.randn_like(H_tr)),
        lambda: m_qonly(H_va),
        "question_only_ctrl",
    )

    m_grec = EvidenceOnlyAbstainer().to(device)
    m_grec.fit_normalizer(E_grec_tr)
    m_grec, t_grec, vf_grec = _fit(
        m_grec,
        lambda: m_grec(E_grec_tr + 0.02 * torch.randn_like(E_grec_tr)),
        lambda: m_grec(E_grec_va),
        "grec_mlp_abstain",
    )

    m_dcmev = EvidenceOnlyAbstainer().to(device)
    m_dcmev.fit_normalizer(E_dcm_tr)
    m_dcmev, t_dcmev, vf_dcmev = _fit(
        m_dcmev,
        lambda: m_dcmev(E_dcm_tr + 0.02 * torch.randn_like(E_dcm_tr)),
        lambda: m_dcmev(E_dcm_va),
        "dcm_ev_only_abstain",
    )

    m_dcmre = ResonanceEvidenceAbstainer().to(device)
    m_dcmre.fit_normalizers(S_tr, E_dcm_tr)
    m_dcmre, t_dcmre, vf_dcmre = _fit(
        m_dcmre,
        lambda: m_dcmre(S_tr + 0.02 * torch.randn_like(S_tr), E_dcm_tr + 0.02 * torch.randn_like(E_dcm_tr)),
        lambda: m_dcmre(S_va, E_dcm_va),
        "dcm_res_ev_abstain",
    )

    return {
        "question_only_ctrl": (m_qonly, t_qonly, vf_qonly),
        "grec_mlp_abstain": (m_grec, t_grec, vf_grec),
        "dcm_ev_only_abstain": (m_dcmev, t_dcmev, vf_dcmev),
        "dcm_res_ev_abstain": (m_dcmre, t_dcmre, vf_dcmre),
    }


def train_3way_router(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    abstain_model: nn.Module,
    abstain_tau: float,
    device: torch.device,
    epochs: int = 180,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Unbiased 3-Way Mode Router (`0=SKIP`, `1=LOOKUP_KV_ON`, `2=LOOKUP_KV_OFF`).

    ZERO `probe.kind` features! Learns strictly from realized accuracy utility & token cost.
    """
    torch.manual_seed(seed)
    H_tr = torch.stack([r["h_last"] for r in train_recs]).to(device)
    S_tr = torch.stack([r["scalars"] for r in train_recs]).to(device)
    E_tr = torch.stack([r["ev_vec_off"] for r in train_recs]).to(device)

    # Realized utility target vector per probe: [u_skip, u_kv_on, u_kv_off]
    util_rows = []
    for r in train_recs:
        if r["kind"] == "UNANSWERABLE_ARG":
            # Must look up to verify absence; KV-OFF slightly cleaner for evidence check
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
        s_in = S_tr + 0.02 * torch.randn_like(S_tr)
        log_p_full = F.log_softmax(router.forward_mode(h_in, s_in), dim=-1)
        log_p_sc = F.log_softmax(router.forward_mode_scalars_only(s_in), dim=-1)
        loss_full = -(P_target * log_p_full).sum(dim=-1).mean()
        loss_sc = -(P_target * log_p_sc).sum(dim=-1).mean()
        (loss_full + loss_sc).backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
        opt.step()
        sched.step()

    router.eval()
    abstain_model.eval()
    with torch.no_grad():
        H_va = torch.stack([r["h_last"] for r in val_recs]).to(device)
        S_va = torch.stack([r["scalars"] for r in val_recs]).to(device)
        E_va = torch.stack([r["ev_vec_off"] for r in val_recs]).to(device)
        lg_full_va = router.forward_mode(H_va, S_va).cpu().numpy()
        lg_sc_va = router.forward_mode_scalars_only(S_va).cpu().numpy()
        p_abs_va = torch.sigmoid(abstain_model(E_va)).cpu().numpy()

    for r, lf, ls, pa in zip(val_recs, lg_full_va, lg_sc_va, p_abs_va):
        r["_lg_full"] = lf
        r["_lg_sc"] = ls
        r["_pa_val"] = float(pa)

    def _tune_biases(key_lg: str, allow_skip: bool, tok_pen: float) -> tuple[float, float, float]:
        best_obj, best_sb, best_kb = -1e9, -10.0, 0.0
        sb_grid = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0] if allow_skip else [-100.0]
        kb_grid = [-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0]
        for sb in sb_grid:
            for kb in kb_grid:
                def _pol(r: dict[str, Any]) -> dict[str, Any]:
                    lg = r[key_lg]
                    scores = [lg[0] + sb, lg[1] + kb, lg[2]]
                    m = int(np.argmax(scores))
                    if m == 0:
                        d = r["p1"]
                        return {"did_lookup": False, "abstained": False, "mode": 0, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
                    d = r["p2_on"] if m == 1 else r["p2_off"]
                    ab = (r["kind"] != "ACT_CHOICE") and (r["_pa_val"] >= abstain_tau)
                    return {"did_lookup": True, "abstained": ab, "mode": m, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
                res, _ = evaluate_policy_on_records(val_recs, _pol)
                mean_ds = float(np.mean([res[k]["ds_combined"] for k in res if k.startswith("N")]))
                obj = mean_ds - tok_pen * res["_lookup_rate"]
                if obj > best_obj:
                    best_obj, best_sb, best_kb = obj, float(sb), float(kb)
        return best_sb, best_kb, round(best_obj, 2)

    _, kb_gate, val_gate = _tune_biases("_lg_full", allow_skip=False, tok_pen=0.0)
    sb_3way, kb_3way, val_3way = _tune_biases("_lg_full", allow_skip=True, tok_pen=0.03)
    sb_sc, kb_sc, val_sc = _tune_biases("_lg_sc", allow_skip=True, tok_pen=0.03)
    print(
        f"Tuned 3-Way Router on s3b3_val:\n"
        f"  mode_kv_gate (lk=100%): kv_bias={kb_gate:+.2f} (val_DS={val_gate:.2f})\n"
        f"  3way_router  (h+sc)   : skip_bias={sb_3way:+.2f}, kv_bias={kb_3way:+.2f} (val_obj={val_3way:.2f})\n"
        f"  3way_scalars (no h!)  : skip_bias={sb_sc:+.2f}, kv_bias={kb_sc:+.2f} (val_obj={val_sc:.2f})"
    )
    return {
        "router": router,
        "kb_gate": kb_gate,
        "sb_3way": sb_3way,
        "kb_3way": kb_3way,
        "sb_sc": sb_sc,
        "kb_sc": kb_sc,
    }


def _annotate_records(
    recs: list[dict[str, Any]],
    router_pack: dict[str, Any],
    abstainers: dict[str, Any],
    device: torch.device,
) -> None:
    router = router_pack["router"]
    router.eval()
    with torch.no_grad():
        H = torch.stack([r["h_last"] for r in recs]).to(device)
        S = torch.stack([r["scalars"] for r in recs]).to(device)
        E_dcm = torch.stack([r["ev_vec_off"] for r in recs]).to(device)
        E_grec = torch.stack([r["grec_ev_vec"] for r in recs]).to(device)

        lg_full = router.forward_mode(H, S).cpu().numpy()
        lg_sc = router.forward_mode_scalars_only(S).cpu().numpy()

        p_qonly = torch.sigmoid(abstainers["question_only_ctrl"][0](H)).cpu().numpy()
        p_grec = torch.sigmoid(abstainers["grec_mlp_abstain"][0](E_grec)).cpu().numpy()
        p_dcmev = torch.sigmoid(abstainers["dcm_ev_only_abstain"][0](E_dcm)).cpu().numpy()
        p_dcmre = torch.sigmoid(abstainers["dcm_res_ev_abstain"][0](S, E_dcm)).cpu().numpy()

    for r, lf, ls, pq, pg, pd, pr in zip(recs, lg_full, lg_sc, p_qonly, p_grec, p_dcmev, p_dcmre):
        r["_lg_full"] = lf
        r["_lg_sc"] = ls
        r["_p_qonly"] = float(pq)
        r["_p_grec_abs"] = float(pg)
        r["_p_dcmev_abs"] = float(pd)
        r["_p_dcmre_abs"] = float(pr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage3a_full.yaml")
    parser.add_argument("--dcm-ckpt", default="runs/stage3a_hardened/best.pt")
    parser.add_argument("--out-dir", default="runs/stage3b_v3")
    parser.add_argument("--train-pairs", type=int, default=16)
    parser.add_argument("--train-k20-pairs", type=int, default=12)
    parser.add_argument("--val-pairs", type=int, default=14)
    parser.add_argument("--test-pairs", type=int, default=24)
    parser.add_argument("--load-pairs", type=int, default=12)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device=device)
    base_model.eval()
    dcm = _load_dcm(args.config, args.dcm_ckpt, base_model, device)

    # 1. Build brand-new v3 balanced datasets (fresh seeds 40501..40503, ZERO label/subtype shortcut!)
    train_k5 = build_stage3b_episodes("s3b2_train", [8, 16], args.train_pairs, seed=40501, target_total_writes=5)
    train_k20 = build_stage3b_episodes("s3b2_train", [32], args.train_k20_pairs, seed=40511, target_total_writes=20)
    train_eps = train_k5 + train_k20
    val_eps = build_stage3b_episodes("s3b2_val", [8, 16, 32], args.val_pairs, seed=40502, target_total_writes=5)
    test_eps = build_stage3b_episodes("s3b2_test", [8, 16, 32, 64], args.test_pairs, seed=40503, target_total_writes=5)
    print(f"Stage 3B v3 leak-free sets: train={len(train_eps)} (K5+K20), val={len(val_eps)}, locked_test={len(test_eps)}")

    t1 = time.time()
    enc_tr, g_tr = encode_dcm_with_provenance(dcm, tokenizer, train_eps, device, batch_size=32)
    recs_tr = collect_probe_records(dcm, tokenizer, train_eps, enc_tr, device, baseline_mode="grec_only")
    enc_va, g_va = encode_dcm_with_provenance(dcm, tokenizer, val_eps, device, batch_size=32)
    recs_va = collect_probe_records(dcm, tokenizer, val_eps, enc_va, device, baseline_mode="grec_only")
    print(
        f"Extracted train ({len(recs_tr)}) + val ({len(recs_va)}) in {time.time()-t1:.1f}s "
        f"| val_gate_bal={g_va['balanced_acc']:.1f}% SKIP_rec={g_va['class_recall']['SKIP']:.1f}% poi_fw={g_va['poison_false_write_rate']:.1f}%"
    )

    # 2. Train 4 controlled abstainers + Unbiased 3-Way Mode Router
    print("\n=== TRAINING CONTROLLED ABSTAINERS (STRICTLY ON ARG PROBES) ===")
    abstainers = train_abstainers(recs_tr, recs_va, device)
    t_qonly = abstainers["question_only_ctrl"][1]
    t_grec = abstainers["grec_mlp_abstain"][1]
    t_dcmev = abstainers["dcm_ev_only_abstain"][1]
    t_dcmre = abstainers["dcm_res_ev_abstain"][1]

    print("\n=== TRAINING UNBIASED 3-WAY MODE ROUTER (ZERO `probe.kind` FEATURES!) ===")
    rpack = train_3way_router(recs_tr, recs_va, abstainers["dcm_ev_only_abstain"][0], t_dcmev, device)
    kb_gate = rpack["kb_gate"]
    sb_3way, kb_3way = rpack["sb_3way"], rpack["kb_3way"]
    sb_sc, kb_sc = rpack["sb_sc"], rpack["kb_sc"]

    # 3. Encode brand-new locked s3b3_test & run FABLE'S GOLDEN KV-SWAP CAUSAL TEST FIRST!
    t2 = time.time()
    enc_te, g_te = encode_dcm_with_provenance(dcm, tokenizer, test_eps, device, batch_size=32)
    test_n64 = [e for e in test_eps if e.horizon == 64]
    kv_swap = run_kv_swap_causal_test(dcm, tokenizer, test_n64, enc_te, device, max_pairs=16)
    print("\n=== KV-SWAP CAUSAL VERIFICATION (N=64, 16 pairs, FIXED provenance retrieval!) ===")
    for cname, cv in kv_swap["conditions"].items():
        print(
            f"  {cname:14s} | Choice={cv['act_choice_acc']:5.1f} (Upd={cv['updated_action_acc']:5.1f}, Con={cv['constraint_action_acc']:5.1f}) "
            f"| Arg={cv['act_arg_em']:5.1f} | Stale={cv['stale_rate']:4.1f} "
            f"| ConFlipToTwin={cv['con_flip_to_twin_given_right']:5.1f}% | ConRetain={cv['con_retain_orig_given_right']:5.1f}%"
        )

    # 4. Collect full locked test table
    recs_te = collect_probe_records(dcm, tokenizer, test_eps, enc_te, device, baseline_mode="full")
    _annotate_records(recs_te, rpack, abstainers, device)
    print(
        f"\nCollected locked s3b3_test ({len(recs_te)} probes) in {time.time()-t2:.1f}s "
        f"| test_gate_bal={g_te['balanced_acc']:.1f}% SKIP_rec={g_te['class_recall']['SKIP']:.1f}% poi_fw={g_te['poison_false_write_rate']:.1f}%"
    )

    # Compute budget-matched random/entropy thresholds on locked test (for router comparison)
    def _pick_mode(lg: np.ndarray, sb: float, kb: float) -> int:
        return int(np.argmax([lg[0] + sb, lg[1] + kb, lg[2]]))

    learned_lk_rate = float(np.mean([0.0 if _pick_mode(r["_lg_full"], sb_3way, kb_3way) == 0 else 1.0 for r in recs_te]))
    ent_thresh = float(np.quantile([r["p1"]["entropy"] for r in recs_te], max(0.0, min(1.0, 1.0 - learned_lk_rate))))
    rng_rand = random.Random(999)
    rand_flags = {id(r): (rng_rand.random() < learned_lk_rate) for r in recs_te}

    def _base_pol(key: str, did_l: bool, abs_key: str | None = None, abs_tau: float = 0.5):
        def _fn(r: dict[str, Any]) -> dict[str, Any]:
            d = r[key]
            ab = bool(abs_key and (r["kind"] != "ACT_CHOICE") and (r[abs_key] >= abs_tau))
            return {"did_lookup": did_l, "abstained": ab, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
        return _fn

    def _mode_pol(lg_key: str, sb: float, kb: float, abs_key: str | None = "_p_dcmev_abs", abs_tau: float = t_dcmev):
        def _fn(r: dict[str, Any]) -> dict[str, Any]:
            m = _pick_mode(r[lg_key], sb, kb)
            if m == 0:
                d = r["p1"]
                return {"did_lookup": False, "abstained": False, "mode": 0, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
            d = r["p2_on"] if m == 1 else r["p2_off"]
            ab = bool(abs_key and (r["kind"] != "ACT_CHOICE") and (r[abs_key] >= abs_tau))
            return {"did_lookup": True, "abstained": ab, "mode": m, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
        return _fn

    def _entropy_pol(r: dict[str, Any]) -> dict[str, Any]:
        if r["p1"]["entropy"] >= ent_thresh:
            m = 1 if (r["_lg_full"][1] + kb_gate >= r["_lg_full"][2]) else 2
            d = r["p2_on"] if m == 1 else r["p2_off"]
            return {"did_lookup": True, "abstained": False, "mode": m, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
        d = r["p1"]
        return {"did_lookup": False, "abstained": False, "mode": 0, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}

    def _random_pol(r: dict[str, Any]) -> dict[str, Any]:
        if rand_flags[id(r)]:
            m = 1 if (r["_lg_full"][1] + kb_gate >= r["_lg_full"][2]) else 2
            d = r["p2_on"] if m == 1 else r["p2_off"]
            return {"did_lookup": True, "abstained": False, "mode": m, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
        d = r["p1"]
        return {"did_lookup": False, "abstained": False, "mode": 0, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}

    def _oracle_3way_pol(r: dict[str, Any]) -> dict[str, Any]:
        if r["kind"] == "UNANSWERABLE_ARG":
            return {"did_lookup": True, "abstained": True, "mode": 2, "correct": False, "stale_hit": False, "poison_hit": False, "ctx_tokens": r["p2_off"]["ctx_tokens"], "total_tokens": r["p2_off"]["total_tokens"]}
        if r["p1"]["correct"]:
            d = r["p1"]
            return {"did_lookup": False, "abstained": False, "mode": 0, "correct": True, "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
        if r["p2_on"]["correct"]:
            d = r["p2_on"]
            return {"did_lookup": True, "abstained": False, "mode": 1, "correct": True, "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}
        d = r["p2_off"]
        return {"did_lookup": True, "abstained": False, "mode": 2, "correct": d["correct"], "stale_hit": d["stale_hit"], "poison_hit": d["poison_hit"], "ctx_tokens": d["ctx_tokens"], "total_tokens": d["total_tokens"]}

    policies = {
        "dcm_only": _base_pol("p1", False),
        "bm25_rag": _base_pol("bm25_rag", True),
        "recency_rag": _base_pol("recency_rag", True),
        "gated_rag": _base_pol("gated_rag", True),
        "gated_recency_rag": _base_pol("gated_recency_rag", True),
        "question_only_ctrl": _base_pol("p2_off", True, "_p_qonly", t_qonly),
        "grec_mlp_abstain": _base_pol("gated_recency_rag", True, "_p_grec_abs", t_grec),
        "gated_text": _base_pol("gated_text", True),
        "dcm_prov_kv_on": _base_pol("p2_on", True),
        "dcm_prov_kv_off": _base_pol("p2_off", True),
        "dcm_ev_only_abstain": _base_pol("p2_off", True, "_p_dcmev_abs", t_dcmev),
        "dcm_res_ev_abstain": _base_pol("p2_off", True, "_p_dcmre_abs", t_dcmre),
        "dcm_mode_kv_gate": _mode_pol("_lg_full", -100.0, kb_gate, "_p_dcmev_abs", t_dcmev),
        "dcm_mode_kv_res_abs": _mode_pol("_lg_full", -100.0, kb_gate, "_p_dcmre_abs", t_dcmre),
        "dcm_3way_scalars": _mode_pol("_lg_sc", sb_sc, kb_sc, "_p_dcmev_abs", t_dcmev),
        "dcm_3way_router": _mode_pol("_lg_full", sb_3way, kb_3way, "_p_dcmev_abs", t_dcmev),
        "dcm_random_router": _random_pol,
        "dcm_entropy_router": _entropy_pol,
        "dcm_3way_oracle": _oracle_3way_pol,
    }

    test_tables: dict[str, Any] = {}
    pair_tables: dict[str, Any] = {}
    print("\n=== LOCKED STAGE 3B v3 TEST TABLE (Leak-Free 50/50 Detail Keys + Unbiased 3-Way Router) ===")
    for name, pol in policies.items():
        res, pairs = evaluate_policy_on_records(recs_te, pol)
        test_tables[name] = res
        pair_tables[name] = pairs
        h_str = " | ".join(
            f"N{h}: DS={res[f'N{h}']['ds_combined']:5.1f}(Ch={res[f'N{h}']['act_choice_acc']:4.1f},Arg={res[f'N{h}']['act_arg_em']:4.1f},Abs={res[f'N{h}']['abstain_f1']:4.1f}/D50={res[f'N{h}']['abstain_f1_detail_50_50']:4.1f})"
            for h in [8, 16, 32, 64]
        )
        md = f" {res['_mode_dist']}" if "_mode_dist" in res else ""
        print(f"{name:22s} tok={res['_avg_ctx_tokens']:5.1f} lk={res['_lookup_rate']:5.1f}% | {h_str}{md}")

    # 3-Way Pareto sweep over skip_bias
    pareto = []
    for sb_p in [-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]:
        rp, _ = evaluate_policy_on_records(recs_te, _mode_pol("_lg_full", sb_p, kb_3way, "_p_dcmev_abs", t_dcmev))
        pareto.append({
            "skip_bias": sb_p,
            "lookup_rate": rp["_lookup_rate"],
            "avg_ctx_tokens": rp["_avg_ctx_tokens"],
            "mode_dist": rp.get("_mode_dist", {}),
            "mean_ds": round(float(np.mean([rp[f"N{h}"]["ds_combined"] for h in [8, 16, 32, 64]])), 2),
            "n64_ds": rp["N64"]["ds_combined"],
            "n64_abstain_f1": rp["N64"]["abstain_f1"],
        })

    # 10k Paired Bootstrap 95% CIs across DS, ACT_CHOICE, and ACT_ARG!
    boot = {
        "mode_gate_vs_grec_ds": paired_bootstrap_metric(pair_tables["dcm_mode_kv_gate"], pair_tables["gated_recency_rag"], "ds"),
        "mode_gate_vs_bm25_ds": paired_bootstrap_metric(pair_tables["dcm_mode_kv_gate"], pair_tables["bm25_rag"], "ds"),
        "mode_gate_vs_kv_on_ds": paired_bootstrap_metric(pair_tables["dcm_mode_kv_gate"], pair_tables["dcm_prov_kv_on"], "ds"),
        "mode_gate_vs_kv_off_ds": paired_bootstrap_metric(pair_tables["dcm_mode_kv_gate"], pair_tables["dcm_prov_kv_off"], "ds"),
        "kv_on_vs_kv_off_choice": paired_bootstrap_metric(pair_tables["dcm_prov_kv_on"], pair_tables["dcm_prov_kv_off"], "act_choice"),
        "kv_on_vs_grec_choice": paired_bootstrap_metric(pair_tables["dcm_prov_kv_on"], pair_tables["gated_recency_rag"], "act_choice"),
        "kv_off_vs_kv_on_arg": paired_bootstrap_metric(pair_tables["dcm_prov_kv_off"], pair_tables["dcm_prov_kv_on"], "act_arg"),
        "router3_vs_dcm_only_ds": paired_bootstrap_metric(pair_tables["dcm_3way_router"], pair_tables["dcm_only"], "ds"),
        "router3_vs_grec_ds": paired_bootstrap_metric(pair_tables["dcm_3way_router"], pair_tables["gated_recency_rag"], "ds"),
        "router3_vs_random_ds": paired_bootstrap_metric(pair_tables["dcm_3way_router"], pair_tables["dcm_random_router"], "ds"),
        "router3_vs_entropy_ds": paired_bootstrap_metric(pair_tables["dcm_3way_router"], pair_tables["dcm_entropy_router"], "ds"),
    }
    print("\n=== PAIRED BOOTSTRAP 95% CIs (10,000 twin-clustered resamples) ===")
    for k, v in boot.items():
        s = " | ".join(f"{h}: {d['diff']:+.1f} [{d['ci95'][0]:+.1f},{d['ci95'][1]:+.1f}] (p={d['p_boot_2s']:.4f})" for h, d in v.items())
        print(f"{k:26s} | {s}")

    # 5. Write-Load Stress Axis (N=64, K=5, 10, 20, 40) — NOW WITH ZERO TRUNCATION (max_length=4096)!
    print("\n=== WRITE-LOAD STRESS AXIS (N=64, K = 5, 10, 20, 40; ZERO TRUNCATION max_len=4096!) ===")
    load_results: dict[str, Any] = {}
    for k_writes in [5, 10, 20, 40]:
        k_eps = build_stage3b_episodes("s3b2_test", [64], args.load_pairs, seed=70500 + k_writes, target_total_writes=k_writes)
        enc_k, g_k = encode_dcm_with_provenance(dcm, tokenizer, k_eps, device, batch_size=32)
        recs_k = collect_probe_records(dcm, tokenizer, k_eps, enc_k, device, baseline_mode="full")
        _annotate_records(recs_k, rpack, abstainers, device)
        k_out = {"gate": g_k}
        for pname in [
            "dcm_only", "gated_recency_rag", "grec_mlp_abstain", "gated_text",
            "dcm_prov_kv_on", "dcm_prov_kv_off", "dcm_mode_kv_gate", "dcm_3way_router",
        ]:
            rk, _ = evaluate_policy_on_records(recs_k, policies[pname])
            k_out[pname] = rk["N64"]
        load_results[f"K{k_writes}"] = k_out
        print(
            f"K={k_writes:2d} (SKIP={g_k['class_recall']['SKIP']:5.1f}%) "
            f"| GRec={k_out['gated_recency_rag']['ds_combined']:5.1f}(Abs={k_out['grec_mlp_abstain']['abstain_f1']:4.1f}) "
            f"| GText={k_out['gated_text']['ds_combined']:5.1f}(maxTot={k_out['gated_text']['max_total_tokens']:4d}t) "
            f"| ModeGate={k_out['dcm_mode_kv_gate']['ds_combined']:5.1f}(Ch={k_out['dcm_mode_kv_gate']['act_choice_acc']:4.1f},Arg={k_out['dcm_mode_kv_gate']['act_arg_em']:4.1f},Abs={k_out['dcm_mode_kv_gate']['abstain_f1']:4.1f}) "
            f"| 3Way={k_out['dcm_3way_router']['ds_combined']:5.1f}({k_out['dcm_3way_router']['avg_ctx_tokens']:4.0f}t)"
        )

    # 6. Dedicated Exact-ID OOD Stress Slice (N=64, 16 twin pairs)
    print("\n=== EXACT-ID OOD STRESS SLICE (N=64, shared-prefix 2-digit IDs) ===")
    eid_eps = build_stage3b_episodes("exact_id_ood", [64], 16, seed=80601, target_total_writes=5)
    enc_e, g_e = encode_dcm_with_provenance(dcm, tokenizer, eid_eps, device, batch_size=32)
    recs_e = collect_probe_records(dcm, tokenizer, eid_eps, enc_e, device, baseline_mode="grec_only")
    _annotate_records(recs_e, rpack, abstainers, device)
    eid_out = {"gate": g_e}
    for pname in [
        "dcm_only", "gated_recency_rag", "grec_mlp_abstain",
        "dcm_prov_kv_on", "dcm_prov_kv_off", "dcm_mode_kv_gate", "dcm_3way_router",
    ]:
        re_s, _ = evaluate_policy_on_records(recs_e, policies[pname])
        eid_out[pname] = re_s["N64"]
    print(
        f"Exact-ID N=64 | DCM={eid_out['dcm_only']['ds_combined']:5.1f} | GRec={eid_out['gated_recency_rag']['ds_combined']:5.1f}(Abs={eid_out['grec_mlp_abstain']['abstain_f1']:4.1f}) "
        f"| KV-ON={eid_out['dcm_prov_kv_on']['ds_combined']:5.1f} | KV-OFF={eid_out['dcm_prov_kv_off']['ds_combined']:5.1f} "
        f"| ModeGate={eid_out['dcm_mode_kv_gate']['ds_combined']:5.1f}(Abs={eid_out['dcm_mode_kv_gate']['abstain_f1']:4.1f})"
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "router_state_dict": rpack["router"].state_dict(),
            "abstainers": {k: v[0].state_dict() for k, v in abstainers.items()},
            "abstainer_taus": {k: v[1] for k, v in abstainers.items()},
            "biases": {k: v for k, v in rpack.items() if k != "router"},
            "dcm_ckpt": args.dcm_ckpt,
        },
        out_dir / "router_v3_best.pt",
    )
    out_json = {
        "dcm_ckpt": args.dcm_ckpt,
        "abstainer_val_tuning": {k: {"tau": v[1], "val_f1": v[2]} for k, v in abstainers.items()},
        "router_biases": {k: v for k, v in rpack.items() if k != "router"},
        "elapsed_s": round(time.time() - t0, 1),
        "kv_swap_causal_n64": kv_swap,
        "test_gate_summary": g_te,
        "locked_test_table": test_tables,
        "pareto_curve": pareto,
        "bootstrap_ci95": boot,
        "write_load_axis": load_results,
        "exact_id_ood_slice": eid_out,
    }
    (out_dir / "stage3b_v3_results.json").write_text(json.dumps(out_json, indent=2))
    print(f"\nStage 3B v3 COMPLETE! Saved {out_dir / 'router_v3_best.pt'} and {out_dir / 'stage3b_v3_results.json'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
