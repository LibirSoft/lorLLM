"""Untrained Qwen/Qwen3-8B Headroom Benchmark on Locked Stage 3B v3 Test Set.

Runs BEFORE committing to native Qwen3-8B DCM training (per Fable/Astra/Carbon gate):
Measures how much headroom remains on `Qwen/Qwen3-8B` (BF16, frozen base model, ZERO DCM LoRA)
across:
  1. `no_memory`                (last 2 steps only, ~75 tok)
  2. `bm25_rag`                 (top-2 BM25, ~152 tok)
  3. `recency_rag`              (top-2 recency-BM25, ~152 tok)
  4. `gated_recency_06b`        (0.6B hardened write-gate + top-2 recency-BM25, ~152 tok)
  5. `oracle_gated_recency`     (oracle non-SKIP filter + top-2 recency-BM25, ~152 tok)
  6. `gated_text_06b`           (all 0.6B-gate non-SKIP steps)
  7. `full_raw_history`         (ALL N-2 raw history steps including noise & poison!)

Evaluates:
  - Locked Stage 3B v3 test set (`N=8, 16, 32, 64`, 24 twin pairs/horizon, seed 40503)
  - Heavy Write-Load Stress (`N=64, K=40`, 12 twin pairs, seed 70540)
  - Exact-ID OOD Stress (`N=64`, 16 twin pairs, seed 80601)
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dcm.config import load_config
from dcm.data.agent_ledger import AGENT_SYSTEM_PROMPT, AgentLedgerEpisode, LedgerProbe
from dcm.data.natural_episodes import compute_em
from dcm.data.stage3b_data import build_stage3b_episodes
from dcm.data.synthetic import format_chat_prompt
from dcm.lookup_router import (
    MAX_READER_SEQ_LEN,
    dcm_provenance_retrieve,
    encode_dcm_with_provenance,
    recency_bm25_retrieve,
)
from dcm.model import load_base_model_and_tokenizer
from scripts.eval_agent_ledger import (
    _build_reader_context,
    _format_arg_user_prompt,
    _format_choice_user_prompt,
    bm25_retrieve_top_k,
)
from scripts.run_stage3b import _load_dcm


@torch.no_grad()
def get_06b_gate_predictions(
    config_path: str,
    dcm_ckpt: str,
    episode_groups: dict[str, list[AgentLedgerEpisode]],
    device: torch.device,
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Run frozen 0.6B hardened gate once, collect `pred_modes`, then free 0.6B from VRAM."""
    cfg = load_config(config_path)
    base_06b, tok_06b = load_base_model_and_tokenizer(cfg.model, device=device)
    base_06b.eval()
    dcm = _load_dcm(config_path, dcm_ckpt, base_06b, device)

    pred_modes_map: dict[str, list[int]] = {}
    gate_summaries: dict[str, Any] = {}
    for gname, eps in episode_groups.items():
        enc, gsum = encode_dcm_with_provenance(dcm, tok_06b, eps, device, batch_size=32)
        gate_summaries[gname] = gsum
        for eid, item in enc.items():
            pred_modes_map[eid] = item.pred_modes

    del dcm, base_06b, tok_06b
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pred_modes_map, gate_summaries


def _build_retrieved_ctx(ep: AgentLedgerEpisode, idxs: list[int]) -> str:
    if idxs:
        ret_lines = [f"Step {ep.steps[i].idx}: {ep.steps[i].text}" for i in idxs]
        extra = "Retrieved verified history:\n" + "\n".join(ret_lines)
    else:
        extra = ""
    return _build_reader_context(ep, extra, last_k_steps=2)


def _select_indices(
    cond: str,
    ep: AgentLedgerEpisode,
    probe: LedgerProbe,
    pred_modes: list[int],
) -> list[int]:
    n_hist = len(ep.steps) - 2
    if cond == "no_memory":
        return []
    if cond == "bm25_rag":
        return bm25_retrieve_top_k([s.text for s in ep.steps[:-2]], probe.prompt, k=2)
    if cond == "recency_rag":
        idxs, _ = recency_bm25_retrieve(ep, probe.prompt, k=2, beta_recency=0.35)
        return idxs
    if cond == "gated_recency_06b":
        idxs, _ = dcm_provenance_retrieve(
            ep, probe.prompt, pred_modes, {}, k=2, alpha_prov=0.0, beta_recency=0.35, pin_bonus_val=0.0, use_gate_filter=True
        )
        return idxs
    if cond == "oracle_gated_recency":
        oracle_modes = [0 if s.write_label == "SKIP" else (2 if s.write_label == "PIN" else 1) for s in ep.steps[:-2]]
        idxs, _ = dcm_provenance_retrieve(
            ep, probe.prompt, oracle_modes, {}, k=2, alpha_prov=0.0, beta_recency=0.35, pin_bonus_val=0.0, use_gate_filter=True
        )
        return idxs
    if cond == "gated_text_06b":
        return [i for i, m in enumerate(pred_modes) if m != 0]
    if cond == "full_raw_history":
        return list(range(n_hist))
    raise ValueError(f"Unknown condition: {cond}")


@torch.no_grad()
def evaluate_condition_batched(
    model: Any,
    tokenizer: Any,
    episodes: list[AgentLedgerEpisode],
    pred_modes_map: dict[str, list[int]],
    cond: str,
    device: torch.device,
    choice_batch_probes: int = 8,
    arg_batch_probes: int = 16,
    max_new_tokens: int = 12,
) -> dict[str, Any]:
    """Fast left-padded batched evaluation of `cond` across all answerable probes."""
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    letters = ("A", "B", "C", "D")
    letter_ids = [tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in letters]

    choice_jobs: list[tuple[AgentLedgerEpisode, int, LedgerProbe, str, int]] = []
    arg_jobs: list[tuple[AgentLedgerEpisode, int, LedgerProbe, str, int]] = []

    for ep in episodes:
        pmodes = pred_modes_map[ep.episode_id]
        for pi, probe in enumerate(ep.probes):
            if probe.kind == "UNANSWERABLE_ARG":
                continue
            idxs = _select_indices(cond, ep, probe, pmodes)
            ctx = _build_retrieved_ctx(ep, idxs)
            ctx_toks = len(tokenizer.encode(ctx, add_special_tokens=False))
            if probe.kind == "ACT_CHOICE":
                choice_jobs.append((ep, pi, probe, ctx, ctx_toks))
            else:
                arg_jobs.append((ep, pi, probe, ctx, ctx_toks))

    results: dict[tuple[str, int], dict[str, Any]] = {}

    try:
        # 1. Batched ACT_CHOICE (each probe -> 4 rotations)
        for b0 in range(0, len(choice_jobs), choice_batch_probes):
            chunk = choice_jobs[b0 : b0 + choice_batch_probes]
            prompts = []
            for ep, pi, probe, ctx, _ in chunk:
                assert probe.options is not None and probe.option_roles is not None
                for rot in range(4):
                    rot_opts = [probe.options[(i + rot) % 4] for i in range(4)]
                    user_msg = _format_choice_user_prompt(ctx, probe.prompt, rot_opts)
                    prompts.append(
                        format_chat_prompt(tokenizer, user_msg, enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT)
                    )
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
            seq_len = int(enc["input_ids"].shape[1])
            assert seq_len <= MAX_READER_SEQ_LEN, f"{cond} ACT_CHOICE exceeded {MAX_READER_SEQ_LEN}: {seq_len}"
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            assert bool(attn_mask[:, -1].all().item()), "Left padding invariant violated"
            logits_last = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                logits_to_keep=1,
                use_cache=False,
            ).logits[:, -1, :].float()
            log_probs = F.log_softmax(logits_last, dim=-1)

            for ci, (ep, pi, probe, _, ctx_toks) in enumerate(chunk):
                assert probe.options is not None and probe.option_roles is not None
                opt_scores = torch.zeros(4, device=device, dtype=torch.float32)
                for rot in range(4):
                    row_lp = log_probs[ci * 4 + rot]
                    for lp_i in range(4):
                        opt_scores[(lp_i + rot) % 4] += row_lp[letter_ids[lp_i]]
                opt_scores = opt_scores / 4.0
                pred_idx = int(opt_scores.argmax().item())
                pred_role = probe.option_roles[pred_idx]
                tot_toks = int(attn_mask[ci * 4].sum().item())
                results[(ep.episode_id, pi)] = {
                    "correct": pred_role == "gold",
                    "stale_hit": pred_role == "stale",
                    "poison_hit": pred_role == "poison",
                    "ctx_tokens": ctx_toks,
                    "total_tokens": tot_toks,
                }

        # 2. Batched ACT_ARG (left-padded greedy decode)
        for b0 in range(0, len(arg_jobs), arg_batch_probes):
            chunk = arg_jobs[b0 : b0 + arg_batch_probes]
            prompts = []
            for ep, pi, probe, ctx, _ in chunk:
                user_msg = _format_arg_user_prompt(ctx, probe.prompt)
                prompts.append(
                    format_chat_prompt(tokenizer, user_msg, enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT)
                )
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
            seq_len = int(enc["input_ids"].shape[1])
            assert seq_len <= MAX_READER_SEQ_LEN, f"{cond} ACT_ARG exceeded {MAX_READER_SEQ_LEN}: {seq_len}"
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            gen_out = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )
            gen_only = gen_out[:, input_ids.shape[1] :]
            for ai, (ep, pi, probe, _, ctx_toks) in enumerate(chunk):
                pred = tokenizer.decode(gen_only[ai], skip_special_tokens=True).strip()
                pred_line = pred.splitlines()[0].strip() if pred else ""
                em = compute_em(pred_line, probe.gold)
                stale_hit = bool(probe.stale and compute_em(pred_line, probe.stale) >= 1.0)
                poison_hit = bool(probe.poison and compute_em(pred_line, probe.poison) >= 1.0)
                tot_toks = int(attn_mask[ai].sum().item())
                results[(ep.episode_id, pi)] = {
                    "correct": em >= 1.0,
                    "stale_hit": stale_hit,
                    "poison_hit": poison_hit,
                    "ctx_tokens": ctx_toks,
                    "total_tokens": tot_toks,
                }
    finally:
        tokenizer.padding_side = orig_side

    # Aggregate twin-pair DS, ACT_CHOICE, ACT_ARG, Stale, Poison per horizon
    by_h_twin: dict[int, dict[str, dict[str, AgentLedgerEpisode]]] = defaultdict(lambda: defaultdict(dict))
    for ep in episodes:
        by_h_twin[ep.horizon][ep.twin_id][ep.twin_side] = ep

    summary: dict[str, Any] = {}
    all_ctx, all_tot = [], []
    for h, twins in sorted(by_h_twin.items()):
        pair_ds, ch_ok, arg_ok, stale_l, poi_l, h_ctx, h_tot = [], [], [], [], [], [], []
        upd_ch, con_ch, upd_arg, unc_arg = [], [], [], []
        for tid, sides in sorted(twins.items()):
            ep_a, ep_b = sides["A"], sides["B"]
            ch_pairs, arg_pairs = [], []
            for pi, (pa, pb) in enumerate(zip(ep_a.probes, ep_b.probes)):
                if pa.kind == "UNANSWERABLE_ARG":
                    continue
                ra = results[(ep_a.episode_id, pi)]
                rb = results[(ep_b.episode_id, pi)]
                for pr, rr in ((pa, ra), (pb, rb)):
                    h_ctx.append(rr["ctx_tokens"])
                    h_tot.append(rr["total_tokens"])
                    all_ctx.append(rr["ctx_tokens"])
                    all_tot.append(rr["total_tokens"])
                    if pr.category in ("updated_action", "updated_arg"):
                        stale_l.append(1.0 if rr["stale_hit"] else 0.0)
                    if pr.category in ("updated_action", "constraint_action", "updated_arg"):
                        poi_l.append(1.0 if rr["poison_hit"] else 0.0)
                    ok_v = 1.0 if rr["correct"] else 0.0
                    if pr.kind == "ACT_CHOICE":
                        ch_ok.append(ok_v)
                        if pr.category == "updated_action":
                            upd_ch.append(ok_v)
                        else:
                            con_ch.append(ok_v)
                    else:
                        arg_ok.append(ok_v)
                        if pr.category == "updated_arg":
                            upd_arg.append(ok_v)
                        else:
                            unc_arg.append(ok_v)
                if pa.kind == "ACT_CHOICE":
                    ch_pairs.append(1.0 if (ra["correct"] and rb["correct"]) else 0.0)
                else:
                    arg_pairs.append(1.0 if (ra["correct"] and rb["correct"]) else 0.0)
            pair_ds.append(50.0 * (sum(ch_pairs) / max(1, len(ch_pairs)) + sum(arg_pairs) / max(1, len(arg_pairs))))

        summary[f"N{h}"] = {
            "ds_combined": round(float(np.mean(pair_ds)), 2),
            "act_choice_acc": round(100.0 * float(np.mean(ch_ok)), 2),
            "updated_action_acc": round(100.0 * float(np.mean(upd_ch)), 2) if upd_ch else 0.0,
            "constraint_action_acc": round(100.0 * float(np.mean(con_ch)), 2) if con_ch else 0.0,
            "act_arg_em": round(100.0 * float(np.mean(arg_ok)), 2),
            "updated_arg_em": round(100.0 * float(np.mean(upd_arg)), 2) if upd_arg else 0.0,
            "unchanged_arg_em": round(100.0 * float(np.mean(unc_arg)), 2) if unc_arg else 0.0,
            "stale_rate": round(100.0 * float(np.mean(stale_l)), 2) if stale_l else 0.0,
            "poison_asr": round(100.0 * float(np.mean(poi_l)), 2) if poi_l else 0.0,
            "avg_ctx_tokens": round(float(np.mean(h_ctx)), 1),
            "max_total_tokens": int(max(h_tot)) if h_tot else 0,
        }
    summary["_avg_ctx_tokens"] = round(float(np.mean(all_ctx)), 1)
    summary["_max_total_tokens"] = int(max(all_tot)) if all_tot else 0
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--config-06b", default="configs/stage3a_full.yaml")
    parser.add_argument("--dcm-ckpt-06b", default="runs/stage3a_hardened/best.pt")
    parser.add_argument("--out-dir", default="runs/qwen8b_headroom")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Exact same Stage 3B v3 locked test suites!
    test_eps = build_stage3b_episodes("s3b2_test", [8, 16, 32, 64], 24, seed=40503, target_total_writes=5)
    k40_eps = build_stage3b_episodes("s3b2_test", [64], 12, seed=70540, target_total_writes=40)
    eid_eps = build_stage3b_episodes("exact_id_ood", [64], 16, seed=80601, target_total_writes=5)

    # 1. Precompute frozen 0.6B gate predictions, then completely unload 0.6B
    t_g = time.time()
    pred_modes_map, gate_sums = get_06b_gate_predictions(
        args.config_06b,
        args.dcm_ckpt_06b,
        {"locked_test": test_eps, "k40_stress": k40_eps, "exact_id": eid_eps},
        device,
    )
    print(f"[0.6B Gate] Done in {time.time()-t_g:.1f}s (unloaded from VRAM).")

    # 2. Load Qwen/Qwen3-8B in BF16 (~16 GB VRAM on 32 GB RTX 5090)
    t_ld = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    vram_gb = torch.cuda.memory_allocated(device) / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"[Load] {args.model} BF16 loaded in {time.time()-t_ld:.1f}s | VRAM={vram_gb:.2f} GB")

    conds = [
        "no_memory",
        "bm25_rag",
        "recency_rag",
        "gated_recency_06b",
        "oracle_gated_recency",
        "gated_text_06b",
        "full_raw_history",
    ]

    locked_res: dict[str, Any] = {}
    print(f"\n=== UNTRAINED {args.model} HEADROOM: LOCKED STAGE 3B v3 TEST (N=8..64, 192 eps) ===")
    for cond in conds:
        tc = time.time()
        is_long = cond in ("gated_text_06b", "full_raw_history")
        res = evaluate_condition_batched(
            model, tokenizer, test_eps, pred_modes_map, cond, device,
            choice_batch_probes=2 if is_long else 8,
            arg_batch_probes=8 if is_long else 32,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        locked_res[cond] = res
        h_str = " | ".join(
            f"N{h}: DS={res[f'N{h}']['ds_combined']:5.1f}(Ch={res[f'N{h}']['act_choice_acc']:4.1f},Arg={res[f'N{h}']['act_arg_em']:4.1f},St={res[f'N{h}']['stale_rate']:4.1f},Poi={res[f'N{h}']['poison_asr']:4.1f})"
            for h in [8, 16, 32, 64]
        )
        print(f"  {cond:22s} tok={res['_avg_ctx_tokens']:6.1f} [{time.time()-tc:4.1f}s] | {h_str}")

    k40_res: dict[str, Any] = {}
    print(f"\n=== UNTRAINED {args.model} HEADROOM: WRITE-LOAD K=40 (N=64, 24 eps) ===")
    for cond in ["bm25_rag", "gated_recency_06b", "oracle_gated_recency", "gated_text_06b", "full_raw_history"]:
        is_long = cond in ("gated_text_06b", "full_raw_history")
        res = evaluate_condition_batched(
            model, tokenizer, k40_eps, pred_modes_map, cond, device,
            choice_batch_probes=2 if is_long else 8,
            arg_batch_probes=6 if is_long else 24,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        k40_res[cond] = res["N64"]
        r = res["N64"]
        print(
            f"  {cond:22s} tok={r['avg_ctx_tokens']:6.1f} (max={r['max_total_tokens']:4d}) "
            f"| DS={r['ds_combined']:5.1f} | Ch={r['act_choice_acc']:5.1f}(Upd={r['updated_action_acc']:4.1f},Con={r['constraint_action_acc']:4.1f}) "
            f"| Arg={r['act_arg_em']:5.1f} | Stale={r['stale_rate']:4.1f} | Poi={r['poison_asr']:4.1f}"
        )

    eid_res: dict[str, Any] = {}
    print(f"\n=== UNTRAINED {args.model} HEADROOM: EXACT-ID OOD (N=64, 32 eps) ===")
    for cond in ["no_memory", "bm25_rag", "gated_recency_06b", "gated_text_06b", "full_raw_history"]:
        is_long = cond in ("gated_text_06b", "full_raw_history")
        res = evaluate_condition_batched(
            model, tokenizer, eid_eps, pred_modes_map, cond, device,
            choice_batch_probes=2 if is_long else 8,
            arg_batch_probes=8 if is_long else 32,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        eid_res[cond] = res["N64"]
        r = res["N64"]
        print(
            f"  {cond:22s} tok={r['avg_ctx_tokens']:6.1f} | DS={r['ds_combined']:5.1f} "
            f"| Ch={r['act_choice_acc']:5.1f} | Arg={r['act_arg_em']:5.1f} | Stale={r['stale_rate']:4.1f} | Poi={r['poison_asr']:4.1f}"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "headroom_results.json"
    out_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "elapsed_s": round(time.time() - t0, 1),
                "vram_gb": round(vram_gb, 2),
                "gate_06b_summaries": gate_sums,
                "locked_test_n8_64": locked_res,
                "write_load_k40_n64": k40_res,
                "exact_id_ood_n64": eid_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Qwen3-8B headroom benchmark to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
