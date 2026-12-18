"""Fair Pre-Test Candidate Selector + Astra's 3 Mandatory Stage 2B X-Ray Checks.

1. Evaluates B0, L4 best@1000, 5090 best, and 5090 last on the EXACT same
   strict BF16 validation suites (seed=42 and seed=142) with N=4 module ablation,
   so the primary test candidate is locked BEFORE touching stage2_test_v1.json.
2. Runs Astra's 3 mandatory X-Ray checks on B5 vs B0:
   (a) Geometry: eff_rank and cond_reg separately for RAW K and TRANSFORMED K_tilde.
   (b) Metric health: per-group gamma_eff, bounded gains g, sigma_min(U), cond(U).
   (c) Real B5 forward slot provenance on N=8: surviving V/Up slots per chunk c0..c7
       and fraction of layers with 0 surviving slots per chunk.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from dcm.config import load_config
from dcm.data.natural_episodes import SquadMultiChunkSource
from dcm.data.stage2_episodes import build_stage2_val_suites
from dcm.model import DCMModel, load_base_model_and_tokenizer
from scripts.train_stage2_kvbank import evaluate_stage2
from scripts.xray_stage2 import _tokenize_chunks


def _gram_stats(K: torch.Tensor, ridge: float = 0.02) -> tuple[float, float]:
    """Compute (eff_rank, cond_reg) for K of shape (B, G, R, D)."""
    Kf = F.normalize(K.float(), p=2, dim=-1, eps=1e-6)
    gram = torch.matmul(Kf, Kf.transpose(-1, -2))  # (B, G, R, R)
    evals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    probs = evals / evals.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
    eff_rank = float(ent.exp().mean().item())
    reg = evals + ridge
    cond_reg = float((reg[..., -1] / reg[..., 0].clamp_min(1e-6)).mean().item())
    return eff_rank, cond_reg


@torch.no_grad()
def inspect_metric_health(dcm: DCMModel) -> dict[str, Any]:
    w = dcm.writer
    out: dict[str, Any] = {}
    ramp = float(w.kv_center_ramp_factor.item()) if hasattr(w, "kv_center_ramp_factor") else 0.0
    out["kv_center_ramp_factor"] = ramp
    for head_key, _in_f, _out_f, _indices in w._group_specs:
        info: dict[str, Any] = {}
        if head_key in w.kv_center_gamma_logits:
            g_raw = torch.sigmoid(w.kv_center_gamma_logits[head_key].float()) * ramp
            info["gamma_eff_mean"] = float(g_raw.mean().item())
            info["gamma_eff_min"] = float(g_raw.min().item())
            info["gamma_eff_max"] = float(g_raw.max().item())
        if hasattr(w, f"key_ema_mean_{head_key}"):
            mu = getattr(w, f"key_ema_mean_{head_key}").float()
            info["mu_k_norm_mean"] = float(mu.norm(dim=-1).mean().item())
        if head_key in w.kv_metric_u:
            U = w.kv_metric_u[head_key].float()
            s = torch.linalg.svdvals(U)
            info["u_sigma_min"] = float(s.min().item())
            info["u_sigma_max"] = float(s.max().item())
            info["u_cond"] = float((s.max() / s.min().clamp_min(1e-8)).item())
        if head_key in w.kv_metric_gains:
            raw_g = w.kv_metric_gains[head_key].float()
            g = torch.where(raw_g >= 0.0, torch.tanh(raw_g), 0.95 * torch.tanh(raw_g))
            info["g_mean"] = float(g.mean().item())
            info["g_abs_mean"] = float(g.abs().mean().item())
            info["g_min"] = float(g.min().item())
            info["g_max"] = float(g.max().item())
        if head_key in w.erase_theta_logits:
            th = torch.sigmoid(w.erase_theta_logits[head_key].float())
            info["theta_mean"] = float(th.mean().item())
            info["theta_min"] = float(th.min().item())
            info["theta_max"] = float(th.max().item())
        out[head_key] = info
    return out


@torch.no_grad()
def run_b5_geometry_and_provenance_xray(
    dcm: DCMModel,
    tokenizer: Any,
    n8_episodes: list[Any],
    max_chunk_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    """Measure raw vs transformed geometry and exact surviving-slot provenance under real forward."""
    w = dcm.writer
    n_eps = len(n8_episodes)
    raw_stats: dict[str, list[tuple[float, float]]] = {hk: [] for hk, *_ in w._group_specs}
    tilde_stats: dict[str, list[tuple[float, float]]] = {hk: [] for hk, *_ in w._group_specs}
    prov_counts: dict[str, torch.Tensor] = {}
    zero_counts: dict[str, torch.Tensor] = {}
    for hk, _in_f, _out_f, indices in w._group_specs:
        prov_counts[hk] = torch.zeros(len(indices), 8, dtype=torch.float64)
        zero_counts[hk] = torch.zeros(len(indices), 8, dtype=torch.float64)

    for s2 in n8_episodes:
        chunks = s2.episode.chunks
        mem = None
        # Also record exact single-chunk K_bank candidates for each chunk c=0..7
        chunk_cand_k: dict[str, list[torch.Tensor]] = {hk: [] for hk, *_ in w._group_specs}
        for ci, ch in enumerate(chunks):
            c_ids, c_mask = _tokenize_chunks([ch], tokenizer, max_chunk_tokens, device)
            # Single-chunk candidate keys (for matching final surviving slots back to source chunk)
            solo_m = dcm.write_memory(c_ids, c_mask, prev_memory=None).strip_ephemeral().to(dtype=torch.bfloat16)
            for hk, _in_f, _out_f, indices in w._group_specs:
                K_c = torch.stack(
                    [solo_m.layers[w.target_specs[i].name].K_bank.float() for i in indices],
                    dim=1,
                )  # (1, G, R, D)
                chunk_cand_k[hk].append(F.normalize(K_c, p=2, dim=-1, eps=1e-6))
            mem = dcm.write_memory(c_ids, c_mask, prev_memory=mem)
            mem = mem.strip_ephemeral().to(dtype=torch.bfloat16)

        assert mem is not None
        for hk, _in_f, _out_f, indices in w._group_specs:
            K_fin = torch.stack(
                [mem.layers[w.target_specs[i].name].K_bank.to(device=device, dtype=torch.float32) for i in indices],
                dim=1,
            )  # (1, G, R, D)
            raw_stats[hk].append(_gram_stats(K_fin))
            K_tilde, _, _ = w._transform_kv_keys(hk, K_fin, update_ema=False)
            tilde_stats[hk].append(_gram_stats(K_tilde))

            # Exact provenance: match each surviving slot in K_fin to nearest chunk candidate (cos ~ 1.000)
            K_fin_n = F.normalize(K_fin, p=2, dim=-1, eps=1e-6)  # (1, G, R, D)
            # Stack all 8 chunks: (1, G, 8, R, D)
            all_c = torch.stack(chunk_cand_k[hk], dim=2).to(device=device)
            # Cosine similarity: (1, G, R_fin, 8, R_cand) -> max over R_cand -> argmax over 8
            sims = torch.einsum("bgrd,bgckd->bgrck", K_fin_n, all_c).amax(dim=-1)  # (1, G, R_fin, 8)
            best_c = sims.argmax(dim=-1).squeeze(0).cpu()  # (G, R_fin)
            G = best_c.shape[0]
            for c_idx in range(8):
                cnt = (best_c == c_idx).sum(dim=-1).to(torch.float64)  # (G,)
                prov_counts[hk][:, c_idx] += cnt
                zero_counts[hk][:, c_idx] += (cnt == 0).to(torch.float64)

    summary: dict[str, Any] = {"n_episodes": n_eps}
    for hk, _in_f, _out_f, indices in w._group_specs:
        r_eff = sum(x[0] for x in raw_stats[hk]) / max(1, len(raw_stats[hk]))
        r_cond = sum(x[1] for x in raw_stats[hk]) / max(1, len(raw_stats[hk]))
        t_eff = sum(x[0] for x in tilde_stats[hk]) / max(1, len(tilde_stats[hk]))
        t_cond = sum(x[1] for x in tilde_stats[hk]) / max(1, len(tilde_stats[hk]))
        mean_slots_per_chunk = (prov_counts[hk] / float(n_eps)).mean(dim=0).tolist()
        zero_frac_per_chunk = (zero_counts[hk] / float(n_eps)).mean(dim=0).tolist()
        summary[hk] = {
            "raw_eff_rank": round(r_eff, 3),
            "raw_cond_reg": round(r_cond, 2),
            "tilde_eff_rank": round(t_eff, 3),
            "tilde_cond_reg": round(t_cond, 2),
            "mean_slots_per_chunk_c0_c7": [round(v, 2) for v in mean_slots_per_chunk],
            "zero_slot_layer_frac_c0_c7": [round(v, 3) for v in zero_frac_per_chunk],
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="runs/phase4_s2b_b5_main_5090/pretest_selection_and_xray.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_b0 = load_config("configs/phase4_s2_v32_up8_kvbank.yaml")
    cfg_b5 = load_config("configs/phase4_s2b_b5_resume_5090.yaml")
    _, tokenizer = load_base_model_and_tokenizer(cfg_b5.model, device)
    torch.cuda.empty_cache()

    squad_val_42 = SquadMultiChunkSource(split="val", seed=42, max_chunk_words=160)
    suites_42 = build_stage2_val_suites(squad_val_42, seed=42)
    squad_val_142 = SquadMultiChunkSource(split="val", seed=142, max_chunk_words=160)
    suites_142 = build_stage2_val_suites(squad_val_142, seed=142)

    candidates = [
        ("B0_best", cfg_b0, "runs/phase4_s2_v32_up8_kvbank/best.pt"),
        ("B5_L4_best1000", cfg_b5, "runs/phase4_s2b_b5_main/l4_stage1/best.pt"),
        ("B5_5090_best", cfg_b5, "runs/phase4_s2b_b5_main_5090/best.pt"),
        ("B5_5090_last", cfg_b5, "runs/phase4_s2b_b5_main_5090/last.pt"),
    ]

    cached_42 = None
    cached_142 = None
    results: dict[str, Any] = {"val_comparison": {}, "xray": {}}

    for label, cfg, ckpt_path in candidates:
        t0 = time.time()
        print(f"\n=== Evaluating {label}: {ckpt_path} ===", flush=True)
        base_model, _ = load_base_model_and_tokenizer(cfg.model, device)
        dcm = DCMModel(base_model, cfg)
        extra = dcm.load_checkpoint(ckpt_path, strict=(label != "B0_best"))
        dcm.eval()
        dcm.writer.selection_noise_active = False

        rep42, cached_42 = evaluate_stage2(
            dcm, tokenizer, suites_42, cfg.data.max_chunk_tokens, cfg.train.max_new_tokens,
            device, cached_baselines=cached_42, run_module_ablation=True, strict_bf16=True,
        )
        rep142, cached_142 = evaluate_stage2(
            dcm, tokenizer, suites_142, cfg.data.max_chunk_tokens, cfg.train.max_new_tokens,
            device, cached_baselines=cached_142, run_module_ablation=True, strict_bf16=True,
        )
        results["val_comparison"][label] = {
            "checkpoint": ckpt_path,
            "saved_step": extra.get("step"),
            "seed42": rep42,
            "seed142": rep142,
            "avg_n8_f1": 0.5 * (rep42["multi"]["n8"]["f1"] + rep142["multi"]["n8"]["f1"]),
            "avg_n8_nll": 0.5 * (rep42["multi"]["n8"]["nll_all"] + rep142["multi"]["n8"]["nll_all"]),
            "avg_n4_f1": 0.5 * (rep42["multi"]["n4"]["f1"] + rep142["multi"]["n4"]["f1"]),
            "avg_upd_new_f1": 0.5 * (rep42["update"]["new_f1"] + rep142["update"]["new_f1"]),
            "avg_stale_em": 0.5 * (rep42["update"]["stale_em"] + rep142["update"]["stale_em"]),
            "avg_unch_f1": 0.5 * (rep42["update"]["unchanged_f1"] + rep142["update"]["unchanged_f1"]),
            "avg_collat_pct": 0.5 * (rep42["update"]["collateral_pct"] + rep142["update"]["collateral_pct"]),
        }
        v = results["val_comparison"][label]
        print(
            f"[{label}] ({time.time()-t0:.1f}s) | "
            f"s42: N4={rep42['multi']['n4']['f1']:.1f}%(V32={rep42['ablation']['n4_v32_only_f1']:.1f}%) N8={rep42['multi']['n8']['f1']:.1f}%(nll={rep42['multi']['n8']['nll_all']:.3f}) Upd={rep42['update']['new_f1']:.1f}% | "
            f"s142: N4={rep142['multi']['n4']['f1']:.1f}%(V32={rep142['ablation']['n4_v32_only_f1']:.1f}%) N8={rep142['multi']['n8']['f1']:.1f}%(nll={rep142['multi']['n8']['nll_all']:.3f}) Upd={rep142['update']['new_f1']:.1f}% | "
            f"AVG: N8={v['avg_n8_f1']:.2f}%(nll={v['avg_n8_nll']:.3f}) Upd={v['avg_upd_new_f1']:.2f}% Stale={v['avg_stale_em']:.1f}% Collat={v['avg_collat_pct']:.1f}%",
            flush=True,
        )

        if label in ("B0_best", "B5_5090_best", "B5_5090_last"):
            print(f"  Running Astra X-Ray on {label} (24 N=8 val episodes)...", flush=True)
            mh = inspect_metric_health(dcm)
            gx = run_b5_geometry_and_provenance_xray(
                dcm, tokenizer, suites_42["val_n8"] + suites_142["val_n8"],
                cfg.data.max_chunk_tokens, device,
            )
            results["xray"][label] = {"metric_health": mh, "geometry_and_provenance": gx}
        del dcm, base_model
        torch.cuda.empty_cache()

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
