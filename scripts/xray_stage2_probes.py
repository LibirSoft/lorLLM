"""Step 1A Zero-Training Probes requested by Astra before Stage 2B.

1. Thin-Slot Single-Chunk Compression Probe on val_n8 (96 QAs):
   - Solo 32V+8Up
   - Solo learned 16V+4Up / 8V+2Up / 4V+1Up
   - Solo random 4V+1Up
   - Solo oracle 16V+4Up / 8V+2Up / 4V+1Up (ranked by alpha_key mass on QA answer+question tokens)
   - M8 survivor-only (re-derived A) & M8 survivor-only (norm-matched to Solo)
2. Matched N=2 Delta_update & 5-Way Oracle Replace Control on val_update (40 eps):
   - Normal erase
   - Erase OFF
   - Oracle replace UNPROTECTED
   - Oracle replace PROTECTED
   - Random-slot protect (4V+2Up random new slots protected, normal erase)
3. BF16 provenance match % + Signed cosine distribution & PCA explained variance of K_bank.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from dcm.config import load_config
from dcm.data.natural_episodes import SquadMultiChunkSource
from dcm.data.stage2_episodes import Stage2Episode, build_stage2_val_suites
from dcm.dynamic_lora import DynamicLayerState, DynamicMemoryState
from dcm.model import DCMModel, load_base_model_and_tokenizer
from scripts.xray_stage2 import (
    _build_span_token_mask,
    _eval_qas_detailed,
    _extract_episode_candidates,
    _gather_kv_prov,
    _greedy_select_indices,
    _isolate_source_chunk_memory,
    _pack_group_state_to_memory,
    _replay_kv_bank,
    _tokenize_chunks,
)


def _select_thin_single_chunk(
    dcm: DCMModel,
    cand_chunk: dict[str, Any],
    r_v: int,
    r_up: int,
    policy: str,
    qa_spans: Optional[list[str]] = None,
    tokenizer: Any = None,
    max_chunk_tokens: int = 256,
    rng_seed: int = 42,
) -> DynamicMemoryState:
    writer = dcm.writer
    device = writer.base_queries.device
    gen = torch.Generator(device=device)
    gen.manual_seed(rng_seed)

    state_by_head: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for head_key, _in_f, _out_f, _indices in writer._group_specs:
        r_keep = r_v if "v_proj" in head_key else r_up
        beta = writer.diversity_beta_v if "v_proj" in head_key else writer.diversity_beta_up
        kc = cand_chunk["heads"][head_key]["K"]  # (1, G, r_cand, D)
        vc = cand_chunk["heads"][head_key]["V"]  # (1, G, out, r_cand)
        ak = cand_chunk["heads"][head_key]["alpha_key"]  # (1, G, r_cand, T)
        bsz, n_grp, r_cand, _ = kc.shape

        if r_keep >= r_cand:
            state_by_head[head_key] = (kc, vc)
            continue

        if policy == "learned":
            pc = writer._score_importance(head_key, kc, vc)
            idx = _greedy_select_indices(kc, pc, r_keep=r_keep, beta=beta)
        elif policy == "random":
            scores = torch.rand((bsz, n_grp, r_cand), generator=gen, device=device)
            idx = torch.topk(scores, k=r_keep, dim=-1).indices
        elif policy == "oracle":
            assert qa_spans is not None and tokenizer is not None
            mask = _build_span_token_mask(
                tokenizer, cand_chunk["text"], qa_spans, max_chunk_tokens, ak.shape[-1], device
            )
            if mask.sum().item() <= 0.0:
                pc = writer._score_importance(head_key, kc, vc)
                idx = _greedy_select_indices(kc, pc, r_keep=r_keep, beta=beta)
            else:
                w = (ak * mask.view(1, 1, 1, -1)).sum(dim=-1)  # (1, G, r_cand)
                idx = torch.topk(w, k=r_keep, dim=-1).indices
        else:
            raise ValueError(f"Unknown policy: {policy}")

        prov_dummy = torch.zeros((bsz, n_grp, r_cand), device=device, dtype=torch.long)
        orig_dummy = torch.arange(r_cand, device=device, dtype=torch.long).view(1, 1, -1).expand(bsz, n_grp, -1)
        k_sel, v_sel, _, _ = _gather_kv_prov(kc, vc, prov_dummy, orig_dummy, idx)
        state_by_head[head_key] = (k_sel, v_sel)

    mem, _ = _pack_group_state_to_memory(writer, state_by_head, None)
    return mem


def _norm_match_memory(mem_sub: DynamicMemoryState, mem_ref: DynamicMemoryState) -> DynamicMemoryState:
    """Scale each surviving layer's B in mem_sub to match mem_ref's Frobenius norm."""
    out_layers: dict[str, DynamicLayerState] = {}
    for name, st in mem_sub.layers.items():
        ref_st = mem_ref.layers.get(name)
        if st.B is None or st.A is None:
            continue
        B_out = st.B
        if ref_st is not None and ref_st.B is not None:
            n_sub = st.B.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            n_ref = ref_st.B.float().norm(dim=(-2, -1), keepdim=True)
            scale = (n_ref / n_sub).clamp(max=5.0)
            B_out = (st.B.float() * scale).to(dtype=st.B.dtype)
        out_layers[name] = DynamicLayerState(B=B_out, A=st.A)
    return DynamicMemoryState(layers=out_layers)


@torch.no_grad()
def _replay_update_control(
    dcm: DCMModel,
    cands: list[dict[str, Any]],
    spec: dict[str, Any],
    mode: str,
    tokenizer: Any,
    max_chunk_tokens: int,
    seed: int = 42,
) -> DynamicMemoryState:
    """Run controlled update replay: oracle_unprotected, oracle_protected, or random_protect."""
    writer = dcm.writer
    device = writer.base_queries.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    cur_state: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    cur_prov: dict[str, torch.Tensor] = {}
    cur_orig: dict[str, torch.Tensor] = {}

    for ci, c_obj in enumerate(cands):
        for head_key, _in_f, _out_f, _indices in writer._group_specs:
            r_target = 32 if "v_proj" in head_key else 8
            beta = writer.diversity_beta_v if "v_proj" in head_key else writer.diversity_beta_up
            k_cand = c_obj["heads"][head_key]["K"]
            v_cand = c_obj["heads"][head_key]["V"]
            e_cand = c_obj["heads"][head_key]["e"]
            bsz, n_grp, r_cand, _ = k_cand.shape
            prov_cand = torch.full((bsz, n_grp, r_cand), ci, device=device, dtype=torch.long)
            orig_cand = torch.arange(r_cand, device=device, dtype=torch.long).view(1, 1, -1).expand(bsz, n_grp, -1)

            if head_key not in cur_state:
                K_next, V_next, prov_next, orig_next = k_cand, v_cand, prov_cand, orig_cand
            else:
                K_old, V_old = cur_state[head_key]
                prov_old = cur_prov[head_key]
                orig_old = cur_orig[head_key]
                p_old = writer._score_importance(head_key, K_old, V_old)
                p_new = writer._score_importance(head_key, k_cand, v_cand)
                k_rep = 4 if "v_proj" in head_key else 2

                if ci == int(spec["new_chunk_idx"]) and mode in ("oracle_unprotected", "oracle_protected"):
                    old_ci = int(spec["old_chunk_idx"])
                    old_c_obj = cands[old_ci]
                    ak_old_full = old_c_obj["heads"][head_key]["alpha_key"]
                    ak_new = c_obj["heads"][head_key]["alpha_key"]
                    m_old = _build_span_token_mask(
                        tokenizer,
                        old_c_obj["text"],
                        [spec["updated_entity"], spec["updated_old_span"]],
                        max_chunk_tokens,
                        ak_old_full.shape[-1],
                        device,
                    )
                    m_new = _build_span_token_mask(
                        tokenizer,
                        c_obj["text"],
                        [spec["updated_entity"], spec["updated_new_span"]],
                        max_chunk_tokens,
                        ak_new.shape[-1],
                        device,
                    )
                    w_old_full = (ak_old_full * m_old.view(1, 1, 1, -1)).sum(dim=-1)
                    w_new = (ak_new * m_new.view(1, 1, 1, -1)).sum(dim=-1)
                    w_old_surv = torch.gather(w_old_full, 2, orig_old.clamp(max=w_old_full.shape[-1] - 1))
                    w_old_surv = torch.where(prov_old == old_ci, w_old_surv, torch.full_like(w_old_surv, -1.0))

                    K_old_mod = K_old.clone()
                    V_old_mod = V_old.clone()
                    prov_old_mod = prov_old.clone()
                    orig_old_mod = orig_old.clone()
                    p_old_adj = p_old.clone()
                    p_new_adj = p_new.clone()

                    for g in range(n_grp):
                        old_w_g = w_old_surv[0, g]
                        valid_old = (old_w_g > 0.02).nonzero(as_tuple=False).squeeze(-1)
                        new_w_g = w_new[0, g]
                        valid_new = (new_w_g > 0.02).nonzero(as_tuple=False).squeeze(-1)
                        k_act = min(k_rep, valid_old.numel(), valid_new.numel())
                        if k_act > 0:
                            old_top = valid_old[torch.topk(old_w_g[valid_old], k=k_act).indices]
                            new_top = valid_new[torch.topk(new_w_g[valid_new], k=k_act).indices]
                            K_old_mod[0, g, old_top] = k_cand[0, g, new_top]
                            V_old_mod[0, g, :, old_top] = v_cand[0, g, :, new_top]
                            prov_old_mod[0, g, old_top] = ci
                            orig_old_mod[0, g, old_top] = new_top
                            if mode == "oracle_protected":
                                p_old_adj[0, g, old_top] = 2.0
                            else:
                                # Unprotected: replaced slots carry their normal new importance p_new
                                p_old_adj[0, g, old_top] = p_new[0, g, new_top]
                            p_new_adj[0, g, new_top] = -1.0

                    K_pool = torch.cat([K_old_mod, k_cand], dim=2)
                    V_pool = torch.cat([V_old_mod, v_cand], dim=3)
                    p_pool = torch.cat([p_old_adj, p_new_adj], dim=2)
                    prov_pool = torch.cat([prov_old_mod, prov_cand], dim=2)
                    orig_pool = torch.cat([orig_old_mod, orig_cand], dim=2)
                else:
                    # Normal erase path
                    e_old = writer._project_conflict_keys(head_key, K_old)
                    sim_e = torch.matmul(e_old, e_cand.transpose(-1, -2))
                    theta = torch.sigmoid(writer.erase_theta_logits[head_key])
                    tau = F.softplus(writer.erase_tau_logits[head_key]) + 1.0
                    g_match = writer._deadzone_erase_gate(sim_e, theta, tau)
                    v_old_u = F.normalize(V_old.transpose(-1, -2), p=2, dim=-1, eps=1e-6)
                    v_new_u = F.normalize(v_cand.transpose(-1, -2), p=2, dim=-1, eps=1e-6)
                    sim_v = torch.matmul(v_old_u, v_new_u.transpose(-1, -2))
                    u_theta = torch.sigmoid(writer.update_v_theta_logits[head_key])
                    u_tau = F.softplus(writer.update_v_tau_logits[head_key]) + 1.0
                    g_update = torch.sigmoid(u_tau * (u_theta - sim_v))
                    e_mat = g_match * g_update
                    c_old_max, best_j = e_mat.max(dim=-1)
                    p_match_new = torch.gather(p_new, -1, best_j)
                    eff_erase = c_old_max * torch.sigmoid(8.0 * (p_match_new - p_old + 0.15))
                    p_old_adj = p_old * (1.0 - eff_erase)
                    c_new_max, best_i = e_mat.max(dim=-2)
                    p_old_matched = torch.gather(p_old, -1, best_i)
                    replace_boost = torch.sigmoid(12.0 * (c_new_max - 0.5)) * F.relu(
                        p_old_matched + 0.05 - p_new
                    )
                    p_new_adj = (p_new + replace_boost).clamp(max=1.0)

                    if ci == int(spec["new_chunk_idx"]) and mode == "random_protect":
                        # Protect k_rep random new slots without span info
                        r_scores = torch.rand((bsz, n_grp, r_cand), generator=gen, device=device)
                        r_top = torch.topk(r_scores, k=min(k_rep, r_cand), dim=-1).indices
                        p_new_adj = p_new_adj.scatter(2, r_top, 2.0)

                    K_pool = torch.cat([K_old, k_cand], dim=2)
                    V_pool = torch.cat([V_old, v_cand], dim=3)
                    p_pool = torch.cat([p_old_adj, p_new_adj], dim=2)
                    prov_pool = torch.cat([prov_old, prov_cand], dim=2)
                    orig_pool = torch.cat([orig_old, orig_cand], dim=2)

                idx = _greedy_select_indices(K_pool, p_pool, r_keep=r_target, beta=beta)
                K_next, V_next, prov_next, orig_next = _gather_kv_prov(K_pool, V_pool, prov_pool, orig_pool, idx)

            cur_state[head_key] = (K_next, V_next)
            cur_prov[head_key] = prov_next
            cur_orig[head_key] = orig_next

    mem_final, _ = _pack_group_state_to_memory(writer, cur_state, None)
    return mem_final


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    cfg = load_config("configs/phase4_s2_v32_up8_kvbank.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    dcm.load_checkpoint("runs/phase4_s2_v32_up8_kvbank/best.pt", strict=True)
    dcm.eval()
    dcm.writer.selection_noise_active = False

    squad_val = SquadMultiChunkSource(split="val", seed=cfg.data.seed)
    suites = build_stage2_val_suites(squad_val, seed=cfg.data.seed)
    val_n8: list[Stage2Episode] = suites["val_n8"]
    upd_n2: list[Stage2Episode] = suites["val_update_n2"]
    upd_n4: list[Stage2Episode] = suites["val_update_n4"]
    upd_all = upd_n2 + upd_n4

    report: dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # PROBE 1: Thin-Slot Single-Chunk Compression (val_n8, 96 QAs)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80, flush=True)
    print("PROBE 1: Thin-Slot Single-Chunk Compression (val_n8, 96 QAs)", flush=True)
    print("=" * 80, flush=True)

    all_n8_cands = [
        _extract_episode_candidates(dcm, tokenizer, s2.episode.chunks, cfg.data.max_chunk_tokens, device)
        for s2 in val_n8
    ]
    learned_replays = [
        _replay_kv_bank(dcm, cands, r_v=32, r_up=8, mode="learned", cap_mode="fixed80")
        for cands in all_n8_cands
    ]

    thin_configs = [
        ("Solo 32V+8Up (full)", 32, 8, "learned"),
        ("Solo learned 16V+4Up", 16, 4, "learned"),
        ("Solo oracle  16V+4Up", 16, 4, "oracle"),
        ("Solo learned  8V+2Up", 8, 2, "learned"),
        ("Solo oracle   8V+2Up", 8, 2, "oracle"),
        ("Solo learned  4V+1Up", 4, 1, "learned"),
        ("Solo random   4V+1Up", 4, 1, "random"),
        ("Solo oracle   4V+1Up", 4, 1, "oracle"),
    ]

    solo_full_mems: list[DynamicMemoryState] = []
    thin_out: dict[str, Any] = {}
    print(f"  {'Condition':<32} | {'F1':>6} | {'EM':>5} | {'NLL':>6} | {'Top1':>5} | {'Top5':>5}", flush=True)
    print("  " + "-" * 74, flush=True)

    for label, rv, rup, pol in thin_configs:
        items = []
        for ei, s2 in enumerate(val_n8):
            for qi, qa in enumerate(s2.episode.final_qas):
                sc = qa.source_chunk
                spans = [qa.answer] + list(qa.alt_answers or ()) + [w for w in qa.question.split() if len(w) >= 4]
                m = _select_thin_single_chunk(
                    dcm,
                    all_n8_cands[ei][sc],
                    r_v=rv,
                    r_up=rup,
                    policy=pol,
                    qa_spans=spans,
                    tokenizer=tokenizer,
                    max_chunk_tokens=cfg.data.max_chunk_tokens,
                    rng_seed=42 + ei * 100 + qi,
                )
                if label == "Solo 32V+8Up (full)":
                    solo_full_mems.append(m)
                items.append((qa, m))
        res = _eval_qas_detailed(dcm, tokenizer, items, device, max_new_tokens=cfg.train.max_new_tokens)
        thin_out[label] = {
            "f1": res["f1"], "em": res["em"], "nll": res["nll_all"],
            "tok0_top1": res["tok0_top1"], "tok0_top5": res["tok0_top5"],
        }
        print(
            f"  {label:<32} | {res['f1']:5.2f}% | {res['em']:4.1f}% | {res['nll_all']:6.3f} | {res['tok0_top1']:4.1f}% | {res['tok0_top5']:4.1f}%",
            flush=True,
        )

    # M8 survivor-only & norm-matched survivor-only
    items_m8_iso = []
    items_m8_norm = []
    idx_flat = 0
    for ei, s2 in enumerate(val_n8):
        mem8 = learned_replays[ei]["final_mem"]
        prov8 = learned_replays[ei]["final_prov"]
        for qa in s2.episode.final_qas:
            m_iso = _isolate_source_chunk_memory(dcm, mem8, prov8, qa.source_chunk, rederive_a=True)
            m_nm = _norm_match_memory(m_iso, solo_full_mems[idx_flat])
            items_m8_iso.append((qa, m_iso))
            items_m8_norm.append((qa, m_nm))
            idx_flat += 1

    for label, its in (
        ("M8 survivor-only (re-derived A)", items_m8_iso),
        ("M8 survivor-only (norm-matched)", items_m8_norm),
    ):
        res = _eval_qas_detailed(dcm, tokenizer, its, device, max_new_tokens=cfg.train.max_new_tokens)
        thin_out[label] = {
            "f1": res["f1"], "em": res["em"], "nll": res["nll_all"],
            "tok0_top1": res["tok0_top1"], "tok0_top5": res["tok0_top5"],
        }
        print(
            f"  {label:<32} | {res['f1']:5.2f}% | {res['em']:4.1f}% | {res['nll_all']:6.3f} | {res['tok0_top1']:4.1f}% | {res['tok0_top5']:4.1f}%",
            flush=True,
        )
    report["probe1_thin_compression"] = thin_out

    # -----------------------------------------------------------------------
    # PROBE 2: Matched N=2 Delta_update & 5-Way Oracle Replace Controls
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80, flush=True)
    print("PROBE 2: Matched N=2 Delta_update & 5-Way Oracle Replace Controls", flush=True)
    print("=" * 80, flush=True)

    all_upd_cands = [
        _extract_episode_candidates(dcm, tokenizer, s2.episode.chunks, cfg.data.max_chunk_tokens, device)
        for s2 in upd_all
    ]

    # Matched N=2 C_new only (first 24 eps) vs Normal N=2 (first 24 eps)
    mems_cnew_n2 = []
    for s2 in upd_n2:
        ni = int(s2.update_spec["new_chunk_idx"])
        c_ids, c_mask = _tokenize_chunks([s2.episode.chunks[ni]], tokenizer, cfg.data.max_chunk_tokens, device)
        mems_cnew_n2.append(dcm.write_memory(c_ids, c_mask, prev_memory=None))
    mems_norm_40 = [
        _replay_kv_bank(dcm, cands, r_v=32, r_up=8, mode="learned", cap_mode="fixed80")["final_mem"]
        for cands in all_upd_cands
    ]
    r_cnew_n2 = _eval_qas_detailed(
        dcm, tokenizer, [(s2.update_spec["updated_qa"], mems_cnew_n2[i]) for i, s2 in enumerate(upd_n2)],
        device, max_new_tokens=cfg.train.max_new_tokens, eval_old_nll=True,
    )
    r_norm_n2 = _eval_qas_detailed(
        dcm, tokenizer, [(s2.update_spec["updated_qa"], mems_norm_40[i]) for i, s2 in enumerate(upd_n2)],
        device, max_new_tokens=cfg.train.max_new_tokens, eval_old_nll=True,
    )
    delta_n2_matched = r_cnew_n2["f1"] - r_norm_n2["f1"]
    print(
        f"  [Matched N=2 (24 eps)] C_new only={r_cnew_n2['f1']:.2f}% (EM={r_cnew_n2['em']:.1f}%) vs "
        f"Normal N=2={r_norm_n2['f1']:.2f}% (EM={r_norm_n2['em']:.1f}%) => Matched Delta_update={delta_n2_matched:+.2f}pp",
        flush=True,
    )

    mems_erase_off = [
        _replay_kv_bank(dcm, cands, r_v=32, r_up=8, mode="learned", cap_mode="fixed80", disable_erase=True)["final_mem"]
        for cands in all_upd_cands
    ]
    mems_ora_unprot = [
        _replay_update_control(dcm, all_upd_cands[i], s2.update_spec, "oracle_unprotected", tokenizer, cfg.data.max_chunk_tokens, seed=42 + i)
        for i, s2 in enumerate(upd_all)
    ]
    mems_ora_prot = [
        _replay_update_control(dcm, all_upd_cands[i], s2.update_spec, "oracle_protected", tokenizer, cfg.data.max_chunk_tokens, seed=42 + i)
        for i, s2 in enumerate(upd_all)
    ]
    mems_rand_prot = [
        _replay_update_control(dcm, all_upd_cands[i], s2.update_spec, "random_protect", tokenizer, cfg.data.max_chunk_tokens, seed=42 + i)
        for i, s2 in enumerate(upd_all)
    ]

    ctrl_out: dict[str, Any] = {
        "matched_n2": {
            "c_new_only_f1": r_cnew_n2["f1"],
            "c_new_only_em": r_cnew_n2["em"],
            "normal_n2_f1": r_norm_n2["f1"],
            "normal_n2_em": r_norm_n2["em"],
            "delta_update_n2_pp": delta_n2_matched,
        }
    }
    print(f"\n  {'Update Control (40 eps)':<32} | {'NewF1':>6} | {'NewEM':>5} | {'Stale':>5} | {'Neith':>5} | {'NLL n/o':>11} | {'UnchF1':>6}", flush=True)
    print("  " + "-" * 88, flush=True)
    for label, mems in (
        ("1. Normal erase", mems_norm_40),
        ("2. Erase OFF", mems_erase_off),
        ("3. Random-slot protect (4V+2Up)", mems_rand_prot),
        ("4. Oracle replace UNPROTECTED", mems_ora_unprot),
        ("5. Oracle replace PROTECTED", mems_ora_prot),
    ):
        rn = _eval_qas_detailed(
            dcm, tokenizer, [(s2.update_spec["updated_qa"], mems[i]) for i, s2 in enumerate(upd_all)],
            device, max_new_tokens=cfg.train.max_new_tokens, eval_old_nll=True,
        )
        ru = _eval_qas_detailed(
            dcm,
            tokenizer,
            [
                (qa, mems[i])
                for i, s2 in enumerate(upd_all)
                for qa in (s2.update_spec["same_entity_unchanged_qa"], s2.update_spec["other_entity_unchanged_qa"])
            ],
            device,
            max_new_tokens=cfg.train.max_new_tokens,
        )
        ctrl_out[label] = {
            "new_f1": rn["f1"], "new_em": rn["em"], "stale_em": rn["stale_em"], "neither_em": rn["neither_em"],
            "new_nll": rn["nll_per_qa"], "old_nll": rn["old_nll_per_qa"],
            "new_beats_old_pct": rn["new_beats_old_nll_pct"],
            "unch_f1": ru["f1"], "unch_em": ru["em"],
        }
        print(
            f"  {label:<32} | {rn['f1']:5.2f}% | {rn['em']:4.1f}% | {rn['stale_em']:4.1f}% | {rn['neither_em']:4.1f}% | "
            f"{rn['nll_per_qa']:5.2f}/{rn['old_nll_per_qa']:5.2f} | {ru['f1']:5.2f}%",
            flush=True,
        )
    report["probe2_oracle_controls"] = ctrl_out

    # -----------------------------------------------------------------------
    # PROBE 3: Key Geometry (Signed Cosine + Top-PC Explained Variance) & BF16 Slot Match
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80, flush=True)
    print("PROBE 3: Key Signed Cosine, PCA Explained Variance & BF16 Slot Match", flush=True)
    print("=" * 80, flush=True)

    writer = dcm.writer
    geom_out: dict[str, Any] = {}
    for head_key, _in_f, _out_f, _indices in writer._group_specs:
        # Collect all single-chunk K_bank vectors across all 12*8 = 96 chunks -> (28, 96*r, D)
        all_k = torch.cat(
            [c["heads"][head_key]["K"][0] for ep_c in all_n8_cands for c in ep_c], dim=1
        )  # (28, N_slots, D)
        # Signed pairwise cosine between unrelated chunks (c0 vs c1 across 12 eps)
        cos_vals = []
        for ep_c in all_n8_cands:
            k0 = ep_c[0]["heads"][head_key]["K"][0]  # (28, r, D)
            k1 = ep_c[1]["heads"][head_key]["K"][0]
            sim = torch.matmul(k0, k1.transpose(-1, -2)).reshape(-1)
            cos_vals.append(sim)
        cos_all = torch.cat(cos_vals)
        q10, q50, q90 = torch.quantile(cos_all, torch.tensor([0.10, 0.50, 0.90], device=device)).tolist()

        # PCA explained variance averaged over 28 layers (uncentered & centered)
        pc1_u, pc5_u, pc10_u, pc32_u = [], [], [], []
        pc1_c, pc5_c, pc10_c, pc32_c = [], [], [], []
        mean_norm_sq = []
        for l_idx in range(all_k.shape[0]):
            X = all_k[l_idx].float()  # (N_slots, D)
            mu = X.mean(dim=0, keepdim=True)
            mean_norm_sq.append(float(mu.norm(p=2).item()))
            for mat, a1, a5, a10, a32 in (
                (X, pc1_u, pc5_u, pc10_u, pc32_u),
                (X - mu, pc1_c, pc5_c, pc10_c, pc32_c),
            ):
                svals = torch.linalg.svdvals(mat)
                ev = svals.square()
                ev = ev / ev.sum().clamp_min(1e-12)
                a1.append(float(ev[:1].sum().item()))
                a5.append(float(ev[:5].sum().item()))
                a10.append(float(ev[:10].sum().item()))
                a32.append(float(ev[:32].sum().item()))

        geom_out[head_key] = {
            "signed_cos_mean": float(cos_all.mean().item()),
            "signed_cos_std": float(cos_all.std().item()),
            "signed_cos_p10": q10,
            "signed_cos_p50": q50,
            "signed_cos_p90": q90,
            "abs_cos_mean": float(cos_all.abs().mean().item()),
            "mean_vec_norm": sum(mean_norm_sq) / len(mean_norm_sq),
            "uncentered_pca_ev": {
                "top1": 100.0 * sum(pc1_u) / len(pc1_u),
                "top5": 100.0 * sum(pc5_u) / len(pc5_u),
                "top10": 100.0 * sum(pc10_u) / len(pc10_u),
                "top32": 100.0 * sum(pc32_u) / len(pc32_u),
            },
            "centered_pca_ev": {
                "top1": 100.0 * sum(pc1_c) / len(pc1_c),
                "top5": 100.0 * sum(pc5_c) / len(pc5_c),
                "top10": 100.0 * sum(pc10_c) / len(pc10_c),
                "top32": 100.0 * sum(pc32_c) / len(pc32_c),
            },
        }
        g = geom_out[head_key]
        print(
            f"  {head_key}:\n"
            f"    Signed cos(c0,c1): mean={g['signed_cos_mean']:+.3f} std={g['signed_cos_std']:.3f} "
            f"[p10={q10:+.3f}, p50={q50:+.3f}, p90={q90:+.3f}] | |cos|={g['abs_cos_mean']:.3f} | ||mean(K)||={g['mean_vec_norm']:.3f}\n"
            f"    PCA EV (uncentered): top1={g['uncentered_pca_ev']['top1']:.1f}% top5={g['uncentered_pca_ev']['top5']:.1f}% "
            f"top10={g['uncentered_pca_ev']['top10']:.1f}% top32={g['uncentered_pca_ev']['top32']:.1f}%\n"
            f"    PCA EV (centered):   top1={g['centered_pca_ev']['top1']:.1f}% top5={g['centered_pca_ev']['top5']:.1f}% "
            f"top10={g['centered_pca_ev']['top10']:.1f}% top32={g['centered_pca_ev']['top32']:.1f}%",
            flush=True,
        )

    # BF16 vs FP32 exact slot-set overlap on N=8 (all 12 eps)
    bf16_match_v = []
    bf16_match_up = []
    for ei, s2 in enumerate(val_n8):
        mem_fp: Optional[DynamicMemoryState] = None
        mem_bf: Optional[DynamicMemoryState] = None
        for c_text in s2.episode.chunks:
            c_ids, c_mask = _tokenize_chunks([c_text], tokenizer, cfg.data.max_chunk_tokens, device)
            mem_fp = dcm.write_memory(c_ids, c_mask, prev_memory=mem_fp)
            mem_bf = dcm.write_memory(c_ids, c_mask, prev_memory=mem_bf)
            mem_bf = mem_bf.strip_ephemeral().to(dtype=torch.bfloat16)
        assert mem_fp is not None and mem_bf is not None
        for lname in mem_fp.layers:
            kf = mem_fp.layers[lname].K_bank[0].float()
            kb = mem_bf.layers[lname].K_bank[0].float()
            # Match slots order-invariantly: slot in kb matches a slot in kf if cosine > 0.9999
            sim = torch.matmul(F.normalize(kf, dim=-1), F.normalize(kb, dim=-1).T)
            matched = (sim.max(dim=-1).values > 0.9995).float().mean().item() * 100.0
            if "v_proj" in lname:
                bf16_match_v.append(matched)
            else:
                bf16_match_up.append(matched)

    geom_out["bf16_slot_set_overlap_pct"] = {
        "v_proj": sum(bf16_match_v) / len(bf16_match_v),
        "up_proj": sum(bf16_match_up) / len(bf16_match_up),
    }
    print(
        f"  BF16 vs FP32 N=8 surviving slot-set overlap: V={geom_out['bf16_slot_set_overlap_pct']['v_proj']:.2f}%, "
        f"Up={geom_out['bf16_slot_set_overlap_pct']['up_proj']:.2f}%",
        flush=True,
    )
    report["probe3_geometry_bf16"] = geom_out
    report["elapsed_sec"] = time.time() - t0

    out_path = Path("runs/phase4_s2_v32_up8_kvbank/xray_stage2_probes.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Step 1A Probes] Done in {report['elapsed_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
