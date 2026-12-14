"""Stage 2 X-Ray Diagnostic Suite (X-Ray 0, 1, 2, 3) on kv_bank checkpoint.

Runs four non-destructive diagnostics on runs/phase4_s2_v32_up8_kvbank/best.pt:
  - X-Ray 0: FP32 vs strict BF16 persistent round-trip (strip_ephemeral -> bf16 -> derive_read_views)
  - X-Ray 1: 28x8 slot provenance matrices (H^V, H^Up) + selection/capacity oracle on N=8
  - X-Ray 2: M_1..M_8 memory trajectory, R_{l,c}(q) read share, Gram cond, and M_8 source-slot isolation
  - X-Ray 3: Update mechanism breakdown (C_new only, normal, erase_off, oracle_hard_replace, +distractors)
             + 4 phrasing types (Clean overwrite, Explicit correction, Reversed order, No-op)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

from dcm.config import load_config
from dcm.data.multi_chunk import EpisodeQA
from dcm.data.natural_episodes import (
    EXTRACTIVE_SYSTEM_PROMPTS,
    SquadMultiChunkSource,
    compute_em,
    compute_token_f1,
    max_metric_over_golds,
)
from dcm.data.stage2_episodes import Stage2Episode, build_stage2_val_suites
from dcm.data.synthetic import format_chat_prompt
from dcm.dynamic_lora import DynamicLayerState, DynamicLoRALinear, DynamicMemoryState
from dcm.memory_writer import _safe_linalg_solve
from dcm.model import DCMModel, load_base_model_and_tokenizer


def _pad_sequences(
    seqs: list[list[int]], pad_value: int, left_pad: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    ids = torch.full((bsz, max_len), pad_value, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        if not s:
            continue
        if left_pad:
            ids[i, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
            mask[i, max_len - len(s) :] = 1
        else:
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
    return ids, mask


def _tokenize_chunks(
    texts: Sequence[str],
    tokenizer: Any,
    max_chunk_tokens: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs = [tokenizer.encode(t, add_special_tokens=False)[:max_chunk_tokens] for t in texts]
    seqs = [s if s else [pad_id] for s in seqs]
    ids, mask = _pad_sequences(seqs, pad_id, left_pad=False)
    return ids.to(device), mask.to(device)


def _build_span_token_mask(
    tokenizer: Any,
    chunk_text: str,
    spans: Sequence[str],
    max_chunk_tokens: int,
    padded_len: int,
    device: torch.device,
) -> torch.Tensor:
    full_ids = tokenizer.encode(chunk_text, add_special_tokens=False)[:max_chunk_tokens]
    mask = torch.zeros(padded_len, device=device, dtype=torch.float32)
    if not full_ids:
        return mask
    for sp in spans:
        sp_clean = sp.strip()
        if not sp_clean:
            continue
        for variant in (sp_clean, " " + sp_clean):
            sub_ids = tokenizer.encode(variant, add_special_tokens=False)
            if not sub_ids:
                continue
            for i in range(0, len(full_ids) - len(sub_ids) + 1):
                if full_ids[i : i + len(sub_ids)] == sub_ids:
                    for j in range(i, min(padded_len, i + len(sub_ids))):
                        mask[j] = 1.0
    return mask


def _split_batched_memory(mem: DynamicMemoryState, bsz: int) -> list[DynamicMemoryState]:
    return [
        DynamicMemoryState(
            layers={
                name: DynamicLayerState(
                    B=st.B[b : b + 1] if st.B is not None else None,
                    A=st.A[b : b + 1] if st.A is not None else None,
                    K_bank=st.K_bank[b : b + 1] if st.K_bank is not None else None,
                    V_raw=st.V_raw[b : b + 1] if st.V_raw is not None else None,
                )
                for name, st in mem.layers.items()
            }
        )
        for b in range(bsz)
    ]


def _cat_memories_eval(mems: Sequence[DynamicMemoryState], device: torch.device) -> DynamicMemoryState:
    """Concatenate single-item memories along batch dim, padding variable ranks per layer if needed."""
    all_names = set()
    for m in mems:
        all_names.update(m.layers.keys())
    out_layers: dict[str, DynamicLayerState] = {}
    for name in sorted(all_names):
        present = [m.layers.get(name) for m in mems]
        ref = next((st for st in present if st is not None and st.B is not None and st.A is not None), None)
        if ref is None:
            continue
        out_feat = ref.B.shape[1]
        in_feat = ref.A.shape[2]
        max_r = max(
            (st.B.shape[2] if (st is not None and st.B is not None) else 0)
            for st in present
        )
        if max_r == 0:
            continue
        B_list = []
        A_list = []
        for st in present:
            if st is None or st.B is None or st.A is None or st.B.shape[2] == 0:
                B_list.append(torch.zeros((1, out_feat, max_r), device=device, dtype=torch.bfloat16))
                A_list.append(torch.zeros((1, max_r, in_feat), device=device, dtype=torch.bfloat16))
            else:
                r_i = st.B.shape[2]
                b_t = st.B.to(device=device, dtype=torch.bfloat16)
                a_t = st.A.to(device=device, dtype=torch.bfloat16)
                if r_i < max_r:
                    b_pad = torch.zeros((1, out_feat, max_r - r_i), device=device, dtype=torch.bfloat16)
                    a_pad = torch.zeros((1, max_r - r_i, in_feat), device=device, dtype=torch.bfloat16)
                    b_t = torch.cat([b_t, b_pad], dim=2)
                    a_t = torch.cat([a_t, a_pad], dim=1)
                B_list.append(b_t)
                A_list.append(a_t)
        out_layers[name] = DynamicLayerState(
            B=torch.cat(B_list, dim=0),
            A=torch.cat(A_list, dim=0),
        )
    return DynamicMemoryState(layers=out_layers)


@torch.no_grad()
def _eval_qas_detailed(
    dcm: DCMModel,
    tokenizer: Any,
    items: Sequence[tuple[EpisodeQA, Optional[DynamicMemoryState]]],
    device: torch.device,
    max_query_tokens: int = 224,
    max_new_tokens: int = 24,
    eval_batch_size: int = 16,
    eval_old_nll: bool = False,
) -> dict[str, Any]:
    """Evaluate QAs returning F1, EM, StaleEM, NLL, tok0 Top-1/Top-5, and optional old_answer NLL."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_default = EXTRACTIVE_SYSTEM_PROMPTS[0]

    null_items = [(i, qa) for i, (qa, m) in enumerate(items) if m is None]
    mem_items = [(i, qa, m) for i, (qa, m) in enumerate(items) if m is not None]
    per_idx_res: dict[int, dict[str, Any]] = {}

    def _run_chunk(sub_pairs: list[tuple[int, EpisodeQA]], mem_batch: Optional[DynamicMemoryState]) -> None:
        seqs: list[list[int]] = []
        lbls: list[list[int]] = []
        prompts: list[list[int]] = []
        old_seqs: list[list[int]] = []
        old_lbls: list[list[int]] = []
        has_old_flags: list[bool] = []

        for _, qa in sub_pairs:
            ans_ids = tokenizer.encode(qa.answer.strip(), add_special_tokens=False)
            if eos_id is not None:
                ans_ids = ans_ids + [eos_id]
            p_str = format_chat_prompt(
                tokenizer,
                f"Question:\n{qa.question}",
                enable_thinking=False,
                system_prompt=qa.system_prompt or sys_default,
            )
            p_ids = tokenizer.encode(p_str, add_special_tokens=False)
            max_p = max(1, max_query_tokens - len(ans_ids))
            if len(p_ids) > max_p:
                p_ids = p_ids[-max_p:]
            seqs.append(p_ids + ans_ids)
            lbls.append([-100] * len(p_ids) + ans_ids)
            prompts.append(p_ids)

            if eval_old_nll and qa.old_answer:
                o_ids = tokenizer.encode(qa.old_answer.strip(), add_special_tokens=False)
                if eos_id is not None:
                    o_ids = o_ids + [eos_id]
                old_seqs.append(p_ids + o_ids)
                old_lbls.append([-100] * len(p_ids) + o_ids)
                has_old_flags.append(True)
            else:
                old_seqs.append(p_ids + ans_ids)
                old_lbls.append([-100] * len(p_ids) + ans_ids)
                has_old_flags.append(False)

        in_ids, in_mask = _pad_sequences(seqs, pad_id, left_pad=False)
        in_lbls, _ = _pad_sequences(lbls, -100, left_pad=False)
        gen_ids, gen_mask = _pad_sequences(prompts, pad_id, left_pad=True)

        ctx_mgr = (
            dcm.manager.base_only()
            if mem_batch is None
            else dcm.manager.with_memory(mem_batch, enable_static=False)
        )
        with ctx_mgr:
            out = dcm.base_model(
                input_ids=in_ids.to(device), attention_mask=in_mask.to(device), use_cache=False
            )
            shift_logits = out.logits[:, :-1, :]
            shift_labels = in_lbls[:, 1:].to(device)

            old_shift_logits = None
            old_shift_labels = None
            if eval_old_nll and any(has_old_flags):
                o_in, o_mask = _pad_sequences(old_seqs, pad_id, left_pad=False)
                o_lab, _ = _pad_sequences(old_lbls, -100, left_pad=False)
                o_out = dcm.base_model(
                    input_ids=o_in.to(device), attention_mask=o_mask.to(device), use_cache=False
                )
                old_shift_logits = o_out.logits[:, :-1, :]
                old_shift_labels = o_lab[:, 1:].to(device)

            gen_out = dcm.base_model.generate(
                input_ids=gen_ids.to(device),
                attention_mask=gen_mask.to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )

        preds = gen_out[:, gen_ids.shape[1] :]
        for b, (orig_i, qa) in enumerate(sub_pairs):
            vm = shift_labels[b] != -100
            vl = shift_logits[b][vm].float()
            vt = shift_labels[b][vm]
            losses = F.cross_entropy(vl, vt, reduction="none")
            tok0_top1 = float((vl[0].argmax(dim=-1) == vt[0]).item())
            top5_idx = torch.topk(vl[0], k=min(5, vl.shape[-1]), dim=-1).indices
            tok0_top5 = float((top5_idx == vt[0]).any().item())

            old_nll_mean = None
            if has_old_flags[b] and old_shift_logits is not None and old_shift_labels is not None:
                ovm = old_shift_labels[b] != -100
                ovl = old_shift_logits[b][ovm].float()
                ovt = old_shift_labels[b][ovm]
                old_nll_mean = float(F.cross_entropy(ovl, ovt, reduction="mean").item())

            pred_txt = tokenizer.decode(preds[b], skip_special_tokens=True)
            alts = qa.alt_answers if qa.alt_answers else (qa.answer,)
            f1 = max_metric_over_golds(compute_token_f1, pred_txt, alts)
            em = max_metric_over_golds(compute_em, pred_txt, alts)
            stale_em = compute_em(pred_txt, qa.old_answer) if qa.old_answer else 0.0
            per_idx_res[orig_i] = {
                "nll_sum": float(losses.sum().item()),
                "nll_mean": float(losses.mean().item()),
                "old_nll_mean": old_nll_mean,
                "tok_cnt": int(vt.numel()),
                "tok0_top1": tok0_top1,
                "tok0_top5": tok0_top5,
                "f1": f1,
                "em": em,
                "stale_em": stale_em,
                "pred": pred_txt,
                "gold": qa.answer,
                "old_answer": qa.old_answer,
                "source_chunk": qa.source_chunk,
                "task_type": qa.task_type,
            }

    for start in range(0, len(null_items), eval_batch_size):
        _run_chunk(null_items[start : start + eval_batch_size], None)

    for start in range(0, len(mem_items), eval_batch_size):
        sub = mem_items[start : start + eval_batch_size]
        mem_batch = _cat_memories_eval([m for _, _, m in sub], device)
        _run_chunk([(i, qa) for i, qa, _ in sub], mem_batch)

    ordered = [per_idx_res[i] for i in range(len(items))]
    n = max(1, len(ordered))
    tok_cnt = max(1, sum(r["tok_cnt"] for r in ordered))
    out_dict: dict[str, Any] = {
        "f1": 100.0 * sum(r["f1"] for r in ordered) / n,
        "em": 100.0 * sum(r["em"] for r in ordered) / n,
        "stale_em": 100.0 * sum(r["stale_em"] for r in ordered) / n,
        "neither_em": 100.0 * sum(1.0 for r in ordered if r["em"] < 1.0 and r["stale_em"] < 1.0) / n,
        "nll_all": sum(r["nll_sum"] for r in ordered) / tok_cnt,
        "nll_per_qa": sum(r["nll_mean"] for r in ordered) / n,
        "tok0_top1": 100.0 * sum(r["tok0_top1"] for r in ordered) / n,
        "tok0_top5": 100.0 * sum(r["tok0_top5"] for r in ordered) / n,
        "rows": ordered,
    }
    old_rows = [r for r in ordered if r["old_nll_mean"] is not None]
    if old_rows:
        out_dict["old_nll_per_qa"] = sum(r["old_nll_mean"] for r in old_rows) / len(old_rows)
        out_dict["new_beats_old_nll_pct"] = (
            100.0 * sum(1.0 for r in old_rows if r["nll_mean"] < r["old_nll_mean"]) / len(old_rows)
        )
    return out_dict


# ---------------------------------------------------------------------------
# Replayable kv_bank Engine with Provenance & Policy Control
# ---------------------------------------------------------------------------

def _derive_read_ab_custom(
    writer: Any,
    head_key: str,
    K_next: torch.Tensor,
    V_raw: torch.Tensor,
    cap_override: Optional[float] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    r_cur = K_next.shape[2]
    if r_cur == 0:
        return None, None
    device = K_next.device
    gram = torch.matmul(K_next, K_next.transpose(-1, -2))
    eye = torch.eye(r_cur, device=device, dtype=torch.float32).view(1, 1, r_cur, r_cur)
    ridge_logit = writer.key_ridge_logits[head_key].view(1, 1, 1, 1)
    if head_key in writer.layer_ridge_deltas:
        ridge_logit = ridge_logit + writer.layer_ridge_deltas[head_key]
    ridge = F.softplus(ridge_logit) + writer.key_ridge_floor
    scale = writer.key_log_scales[head_key].view(1, 1, 1, 1)
    if head_key in writer.layer_key_scale_deltas:
        scale = scale + writer.layer_key_scale_deltas[head_key]
    A_next = _safe_linalg_solve(gram + ridge * eye, K_next) * torch.exp(scale)
    B_next = V_raw

    cap = writer.max_memory_norm if cap_override is None else cap_override
    if cap is not None and cap > 0.0:
        a_norm = A_next.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        A_next = A_next * torch.clamp(cap / a_norm, max=1.0)
        b_norm = B_next.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        B_next = B_next * torch.clamp(cap / b_norm, max=1.0)
    return A_next, B_next


def _greedy_select_indices(
    K_pool: torch.Tensor,
    p_pool: torch.Tensor,
    r_keep: int,
    beta: float,
) -> torch.Tensor:
    """Exact deterministic eval-mode greedy selection matching writer._greedy_st_select."""
    bsz, n_grp, m_tot, _ = K_pool.shape
    device = K_pool.device
    r_eff = min(r_keep, m_tot)
    C2 = torch.matmul(K_pool, K_pool.transpose(-1, -2)).square()
    avail = torch.ones((bsz, n_grp, m_tot), device=device, dtype=torch.bool)
    max_sim2 = torch.zeros((bsz, n_grp, m_tot), device=device, dtype=torch.float32)
    idx_list: list[torch.Tensor] = []
    for step_idx in range(r_eff):
        cur_scores = p_pool if (step_idx == 0 or beta <= 0.0) else p_pool - beta * max_sim2
        idx = cur_scores.masked_fill(~avail, -1e9).argmax(dim=-1)  # (B, G)
        idx_list.append(idx)
        if step_idx + 1 < r_eff:
            avail = avail.scatter(2, idx.unsqueeze(-1), False)
            sel_sim2 = torch.gather(
                C2, 2, idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, m_tot)
            ).squeeze(2)
            max_sim2 = torch.maximum(max_sim2, sel_sim2)
    return torch.stack(idx_list, dim=2)  # (B, G, r_eff)


def _gather_kv_prov(
    K_pool: torch.Tensor,
    V_pool: torch.Tensor,
    prov_pool: torch.Tensor,
    slot_origin_pool: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    in_feat = K_pool.shape[-1]
    out_feat = V_pool.shape[2]
    K_out = torch.gather(K_pool, 2, idx.unsqueeze(-1).expand(-1, -1, -1, in_feat))
    V_out = torch.gather(V_pool, 3, idx.unsqueeze(2).expand(-1, -1, out_feat, -1))
    prov_out = torch.gather(prov_pool, 2, idx)
    orig_out = torch.gather(slot_origin_pool, 2, idx)
    return K_out, V_out, prov_out, orig_out


def _pack_group_state_to_memory(
    writer: Any,
    state_by_head: dict[str, tuple[torch.Tensor, torch.Tensor]],
    cap_by_head: Optional[dict[str, Optional[float]]] = None,
) -> tuple[DynamicMemoryState, dict[str, dict[str, float]]]:
    """Pack per-head (K_grp, V_grp) into DynamicMemoryState + norm/Gram stats."""
    out_layers: dict[str, DynamicLayerState] = {}
    stats: dict[str, dict[str, float]] = {}
    for head_key, _in_feat, _out_feat, indices in writer._group_specs:
        K_grp, V_grp = state_by_head[head_key]
        cap_ov = cap_by_head.get(head_key) if cap_by_head else None
        A_grp, B_grp = _derive_read_ab_custom(writer, head_key, K_grp, V_grp, cap_override=cap_ov)
        if A_grp is not None and B_grp is not None:
            # Gram condition stats
            gram = torch.matmul(K_grp, K_grp.transpose(-1, -2))  # (1, G, r, r)
            r_cur = K_grp.shape[2]
            eye = torch.eye(r_cur, device=K_grp.device, dtype=torch.float32).view(1, 1, r_cur, r_cur)
            ridge_logit = writer.key_ridge_logits[head_key].view(1, 1, 1, 1)
            if head_key in writer.layer_ridge_deltas:
                ridge_logit = ridge_logit + writer.layer_ridge_deltas[head_key]
            ridge = F.softplus(ridge_logit) + writer.key_ridge_floor
            eig_raw = torch.linalg.eigvalsh(gram).clamp_min(1e-7)
            eig_reg = torch.linalg.eigvalsh(gram + ridge * eye).clamp_min(1e-7)
            cond_raw = (eig_raw[..., -1] / eig_raw[..., 0]).mean().item()
            cond_reg = (eig_reg[..., -1] / eig_reg[..., 0]).mean().item()
            a_norm = A_grp.norm(dim=(-2, -1)).mean().item()
            b_norm = B_grp.norm(dim=(-2, -1)).mean().item()
            stats[head_key] = {
                "r_cur": float(r_cur),
                "a_norm": a_norm,
                "b_norm": b_norm,
                "gram_cond_raw": cond_raw,
                "gram_cond_reg": cond_reg,
            }
            for local_i, spec_idx in enumerate(indices):
                spec = writer.target_specs[spec_idx]
                out_layers[spec.name] = DynamicLayerState(
                    B=B_grp[:, local_i],
                    A=A_grp[:, local_i],
                    K_bank=K_grp[:, local_i],
                    V_raw=V_grp[:, local_i],
                )
    return DynamicMemoryState(layers=out_layers), stats


@torch.no_grad()
def _extract_episode_candidates(
    dcm: DCMModel,
    tokenizer: Any,
    chunks: Sequence[str],
    max_chunk_tokens: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Run single-chunk writes (prev_memory=None) to get exact raw candidates for every chunk."""
    writer = dcm.writer
    out: list[dict[str, Any]] = []
    for c_text in chunks:
        c_ids, c_mask = _tokenize_chunks([c_text], tokenizer, max_chunk_tokens, device)
        mem_c = dcm.write_memory(c_ids, c_mask, prev_memory=None)
        by_head: dict[str, dict[str, torch.Tensor]] = {}
        for head_key, _in_feat, _out_feat, indices in writer._group_specs:
            K_c = torch.stack(
                [mem_c.layers[writer.target_specs[i].name].K_bank.float() for i in indices], dim=1
            )
            V_c = torch.stack(
                [mem_c.layers[writer.target_specs[i].name].V_raw.float() for i in indices], dim=1
            )
            e_c = torch.stack(
                [mem_c.layers[writer.target_specs[i].name].cand_e.float() for i in indices], dim=1
            )
            ak_c = torch.stack(
                [mem_c.layers[writer.target_specs[i].name].cand_alpha_key.float() for i in indices], dim=1
            )
            by_head[head_key] = {"K": K_c, "V": V_c, "e": e_c, "alpha_key": ak_c}
        out.append({"text": c_text, "heads": by_head})
    return out


@torch.no_grad()
def _replay_kv_bank(
    dcm: DCMModel,
    cands: list[dict[str, Any]],
    r_v: int = 32,
    r_up: int = 8,
    mode: str = "learned",
    cap_mode: str = "fixed80",
    disable_erase: bool = False,
    oracle_replace: Optional[dict[str, Any]] = None,
    tokenizer: Any = None,
    max_chunk_tokens: int = 256,
) -> dict[str, Any]:
    """Replay kv_bank write sequence with full provenance tracking and policy overrides."""
    writer = dcm.writer
    n_chunks = len(cands)
    device = writer.base_queries.device

    def _cap_for_head(head_key: str, r_cur: int) -> Optional[float]:
        base_cap = float(writer.max_memory_norm) if writer.max_memory_norm is not None else 80.0
        base_r = 32 if "v_proj" in head_key else 8
        if cap_mode == "fixed80":
            return base_cap
        if cap_mode == "scaled":
            return base_cap * math.sqrt(max(1.0, float(r_cur) / float(base_r)))
        if cap_mode == "none":
            return -1.0
        raise ValueError(f"Unknown cap_mode={cap_mode}")

    if mode == "balanced_quota":
        state_by_head: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        prov_by_head: dict[str, torch.Tensor] = {}
        cap_by_head: dict[str, Optional[float]] = {}
        for head_key, _in_f, _out_f, _indices in writer._group_specs:
            r_target = r_v if "v_proj" in head_key else r_up
            per_c = max(1, r_target // n_chunks)
            beta = writer.diversity_beta_v if "v_proj" in head_key else writer.diversity_beta_up
            Ks, Vs, Ps = [], [], []
            for ci, c_obj in enumerate(cands):
                kc = c_obj["heads"][head_key]["K"]
                vc = c_obj["heads"][head_key]["V"]
                pc = writer._score_importance(head_key, kc, vc)
                idx = _greedy_select_indices(kc, pc, r_keep=per_c, beta=beta)
                prov_c = torch.full((1, kc.shape[1], kc.shape[2]), ci, device=device, dtype=torch.long)
                orig_c = torch.arange(kc.shape[2], device=device, dtype=torch.long).view(1, 1, -1).expand(1, kc.shape[1], -1)
                k_sel, v_sel, p_sel, _ = _gather_kv_prov(kc, vc, prov_c, orig_c, idx)
                Ks.append(k_sel)
                Vs.append(v_sel)
                Ps.append(p_sel)
            K_all = torch.cat(Ks, dim=2)
            V_all = torch.cat(Vs, dim=3)
            P_all = torch.cat(Ps, dim=2)
            state_by_head[head_key] = (K_all, V_all)
            prov_by_head[head_key] = P_all
            cap_by_head[head_key] = _cap_for_head(head_key, K_all.shape[2])
        mem_final, stats_final = _pack_group_state_to_memory(writer, state_by_head, cap_by_head)
        return {
            "mem_steps": [mem_final],
            "prov_steps": [prov_by_head],
            "stats_steps": [stats_final],
            "final_mem": mem_final,
            "final_prov": prov_by_head,
            "final_stats": stats_final,
        }

    if mode == "no_eviction":
        state_by_head = {}
        prov_by_head = {}
        cap_by_head = {}
        for head_key, _in_f, _out_f, _indices in writer._group_specs:
            Ks = [c["heads"][head_key]["K"] for c in cands]
            Vs = [c["heads"][head_key]["V"] for c in cands]
            Ps = [
                torch.full((1, c["heads"][head_key]["K"].shape[1], c["heads"][head_key]["K"].shape[2]), ci, device=device, dtype=torch.long)
                for ci, c in enumerate(cands)
            ]
            K_all = torch.cat(Ks, dim=2)
            V_all = torch.cat(Vs, dim=3)
            P_all = torch.cat(Ps, dim=2)
            state_by_head[head_key] = (K_all, V_all)
            prov_by_head[head_key] = P_all
            cap_by_head[head_key] = _cap_for_head(head_key, K_all.shape[2])
        mem_final, stats_final = _pack_group_state_to_memory(writer, state_by_head, cap_by_head)
        return {
            "mem_steps": [mem_final],
            "prov_steps": [prov_by_head],
            "stats_steps": [stats_final],
            "final_mem": mem_final,
            "final_prov": prov_by_head,
            "final_stats": stats_final,
        }

    # Sequential learned replay (supports learned, expanded rank, erase_off, oracle_hard_replace)
    cur_state: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    cur_prov: dict[str, torch.Tensor] = {}
    cur_orig: dict[str, torch.Tensor] = {}

    mem_steps: list[DynamicMemoryState] = []
    prov_steps: list[dict[str, torch.Tensor]] = []
    stats_steps: list[dict[str, dict[str, float]]] = []

    for ci, c_obj in enumerate(cands):
        cap_by_head = {}
        for head_key, _in_f, _out_f, _indices in writer._group_specs:
            r_target = r_v if "v_proj" in head_key else r_up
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

                # Oracle atomic hard replace hook when ci == new_chunk_idx
                if (
                    oracle_replace is not None
                    and ci == int(oracle_replace["new_chunk_idx"])
                    and tokenizer is not None
                ):
                    old_ci = int(oracle_replace["old_chunk_idx"])
                    old_c_obj = cands[old_ci]
                    ak_old_full = old_c_obj["heads"][head_key]["alpha_key"]  # (1, G, r_cand, T_old)
                    ak_new = c_obj["heads"][head_key]["alpha_key"]  # (1, G, r_cand, T_new)
                    m_old = _build_span_token_mask(
                        tokenizer,
                        old_c_obj["text"],
                        [oracle_replace["updated_entity"], oracle_replace["updated_old_span"]],
                        max_chunk_tokens,
                        ak_old_full.shape[-1],
                        device,
                    )
                    m_new = _build_span_token_mask(
                        tokenizer,
                        c_obj["text"],
                        [oracle_replace["updated_entity"], oracle_replace["updated_new_span"]],
                        max_chunk_tokens,
                        ak_new.shape[-1],
                        device,
                    )
                    w_old_full = (ak_old_full * m_old.view(1, 1, 1, -1)).sum(dim=-1)  # (1, G, r_cand)
                    w_new = (ak_new * m_new.view(1, 1, 1, -1)).sum(dim=-1)  # (1, G, r_cand)

                    # Map surviving old slots from old_ci to their span attention weight
                    w_old_surv = torch.gather(w_old_full, 2, orig_old.clamp(max=w_old_full.shape[-1] - 1))
                    w_old_surv = torch.where(prov_old == old_ci, w_old_surv, torch.full_like(w_old_surv, -1.0))

                    # Replace top-k_rep slots attending to (ent, old_span) with top-k_rep slots attending to (ent, new_span)
                    k_rep = 4 if "v_proj" in head_key else 2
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
                            # Atomic in-place replacement + protection from eviction
                            K_old_mod[0, g, old_top] = k_cand[0, g, new_top]
                            V_old_mod[0, g, :, old_top] = v_cand[0, g, :, new_top]
                            prov_old_mod[0, g, old_top] = ci
                            orig_old_mod[0, g, old_top] = new_top
                            p_old_adj[0, g, old_top] = 2.0  # protect replaced slots
                            p_new_adj[0, g, new_top] = -1.0  # avoid duplicating already placed slots

                    K_pool = torch.cat([K_old_mod, k_cand], dim=2)
                    V_pool = torch.cat([V_old_mod, v_cand], dim=3)
                    p_pool = torch.cat([p_old_adj, p_new_adj], dim=2)
                    prov_pool = torch.cat([prov_old_mod, prov_cand], dim=2)
                    orig_pool = torch.cat([orig_old_mod, orig_cand], dim=2)
                else:
                    if disable_erase:
                        p_old_adj = p_old
                        p_new_adj = p_new
                    else:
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
                        accept_gate = torch.sigmoid(8.0 * (p_match_new - p_old + 0.15))
                        eff_erase = c_old_max * accept_gate
                        p_old_adj = p_old * (1.0 - eff_erase)

                        c_new_max, best_i = e_mat.max(dim=-2)
                        p_old_matched = torch.gather(p_old, -1, best_i)
                        replace_boost = torch.sigmoid(12.0 * (c_new_max - 0.5)) * F.relu(
                            p_old_matched + 0.05 - p_new
                        )
                        p_new_adj = (p_new + replace_boost).clamp(max=1.0)

                    K_pool = torch.cat([K_old, k_cand], dim=2)
                    V_pool = torch.cat([V_old, v_cand], dim=3)
                    p_pool = torch.cat([p_old_adj, p_new_adj], dim=2)
                    prov_pool = torch.cat([prov_old, prov_cand], dim=2)
                    orig_pool = torch.cat([orig_old, orig_cand], dim=2)

                if K_pool.shape[2] <= r_target:
                    K_next, V_next, prov_next, orig_next = K_pool, V_pool, prov_pool, orig_pool
                else:
                    idx = _greedy_select_indices(K_pool, p_pool, r_keep=r_target, beta=beta)
                    K_next, V_next, prov_next, orig_next = _gather_kv_prov(
                        K_pool, V_pool, prov_pool, orig_pool, idx
                    )

            cur_state[head_key] = (K_next, V_next)
            cur_prov[head_key] = prov_next
            cur_orig[head_key] = orig_next
            cap_by_head[head_key] = _cap_for_head(head_key, K_next.shape[2])

        mem_t, stats_t = _pack_group_state_to_memory(writer, cur_state, cap_by_head)
        mem_steps.append(mem_t)
        prov_steps.append({hk: p.clone() for hk, p in cur_prov.items()})
        stats_steps.append(stats_t)

    return {
        "mem_steps": mem_steps,
        "prov_steps": prov_steps,
        "stats_steps": stats_steps,
        "final_mem": mem_steps[-1],
        "final_prov": prov_steps[-1],
        "final_stats": stats_steps[-1],
    }


def _isolate_source_chunk_memory(
    dcm: DCMModel,
    mem: DynamicMemoryState,
    prov_by_head: dict[str, torch.Tensor],
    source_chunk: int,
    rederive_a: bool,
) -> DynamicMemoryState:
    """Keep ONLY surviving slots from `source_chunk`, either masking existing A or re-deriving A."""
    writer = dcm.writer
    out_layers: dict[str, DynamicLayerState] = {}
    for head_key, _in_f, _out_f, indices in writer._group_specs:
        prov_grp = prov_by_head[head_key][0]  # (G, r)
        for local_i, spec_idx in enumerate(indices):
            spec = writer.target_specs[spec_idx]
            st = mem.layers[spec.name]
            mask = prov_grp[local_i] == source_chunk  # (r,)
            if not mask.any():
                continue
            if not rederive_a:
                # Mask existing whitened A and B directly (no re-whitening)
                A_sub = st.A[:, mask, :]
                B_sub = st.B[:, :, mask]
                out_layers[spec.name] = DynamicLayerState(B=B_sub, A=A_sub)
            else:
                # Re-derive whitened A and capped B using ONLY surviving K_bank & V_raw from source_chunk
                K_sub = st.K_bank[:, mask, :].float().unsqueeze(1)  # (1, 1, r_s, in_feat)
                V_sub = st.V_raw[:, :, mask].float().unsqueeze(1)  # (1, 1, out_feat, r_s)
                r_s = K_sub.shape[2]
                gram = torch.matmul(K_sub, K_sub.transpose(-1, -2))
                eye = torch.eye(r_s, device=K_sub.device, dtype=torch.float32).view(1, 1, r_s, r_s)
                ridge_logit = writer.key_ridge_logits[head_key].view(1, 1, 1, 1)
                if head_key in writer.layer_ridge_deltas:
                    ridge_logit = ridge_logit + writer.layer_ridge_deltas[head_key][:, local_i : local_i + 1]
                ridge = F.softplus(ridge_logit) + writer.key_ridge_floor
                scale = writer.key_log_scales[head_key].view(1, 1, 1, 1)
                if head_key in writer.layer_key_scale_deltas:
                    scale = scale + writer.layer_key_scale_deltas[head_key][:, local_i : local_i + 1]
                A_sub = (_safe_linalg_solve(gram + ridge * eye, K_sub) * torch.exp(scale))[:, 0]
                B_sub = V_sub[:, 0]
                if writer.max_memory_norm is not None:
                    cap = float(writer.max_memory_norm)
                    A_sub = A_sub * torch.clamp(cap / A_sub.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6), max=1.0)
                    B_sub = B_sub * torch.clamp(cap / B_sub.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6), max=1.0)
                out_layers[spec.name] = DynamicLayerState(B=B_sub, A=A_sub)
    return DynamicMemoryState(layers=out_layers)


@torch.no_grad()
def _measure_read_contribution(
    dcm: DCMModel,
    tokenizer: Any,
    qa: EpisodeQA,
    mem: DynamicMemoryState,
    prov_by_head: dict[str, torch.Tensor],
    num_written_chunks: int,
    device: torch.device,
    max_query_tokens: int = 224,
) -> dict[str, float]:
    """Measure R_{l,c}(q) = ||B_{l,c} A_{l,c} x_q||_2 / (sum_j ||B_{l,j} A_{l,j} x_q||_2 + eps)."""
    sys_default = EXTRACTIVE_SYSTEM_PROMPTS[0]
    p_str = format_chat_prompt(
        tokenizer,
        f"Question:\n{qa.question}",
        enable_thinking=False,
        system_prompt=qa.system_prompt or sys_default,
    )
    p_ids = tokenizer.encode(p_str, add_special_tokens=False)[-max_query_tokens:]
    in_ids = torch.tensor([p_ids], dtype=torch.long, device=device)
    in_mask = torch.ones_like(in_ids)

    writer = dcm.writer
    layer_to_prov: dict[str, torch.Tensor] = {}
    layer_to_kind: dict[str, str] = {}
    for head_key, _in_f, _out_f, indices in writer._group_specs:
        kind = "v_proj" if "v_proj" in head_key else "up_proj"
        prov_grp = prov_by_head[head_key][0]  # (G, r)
        for local_i, spec_idx in enumerate(indices):
            lname = writer.target_specs[spec_idx].name
            layer_to_prov[lname] = prov_grp[local_i]
            layer_to_kind[lname] = kind

    src_c = qa.source_chunk
    r_shares: dict[str, list[float]] = {"v_proj": [], "up_proj": []}
    cancel_ratios: dict[str, list[float]] = {"v_proj": [], "up_proj": []}
    src_cos_list: dict[str, list[float]] = {"v_proj": [], "up_proj": []}

    handles = []
    mem_bf16 = mem.to(device=device, dtype=torch.bfloat16)

    def _make_hook(lname: str, kind: str, prov_vec: torch.Tensor):
        def _pre_hook(module: DynamicLoRALinear, inputs: tuple[torch.Tensor, ...]) -> None:
            x = inputs[0]  # (1, T, in_feat)
            st = mem_bf16.layers.get(lname)
            if st is None or st.A is None or st.B is None:
                return
            x_last = x[0, -1].float()  # (in_feat,)
            A_f = st.A[0].float()  # (r, in_feat)
            B_f = st.B[0].float()  # (out_feat, r)
            h = torch.matmul(A_f, x_last)  # (r,)
            norms = []
            y_src = None
            y_tot = torch.zeros(B_f.shape[0], device=x.device, dtype=torch.float32)
            for j in range(num_written_chunks):
                mj = (prov_vec == j).float()
                if mj.sum().item() == 0.0:
                    norms.append(0.0)
                    continue
                yj = torch.matmul(B_f, h * mj)
                y_tot = y_tot + yj
                nj = float(yj.norm(p=2).item())
                norms.append(nj)
                if j == src_c:
                    y_src = yj
            denom = sum(norms) + 1e-8
            r_share = norms[src_c] / denom if src_c < len(norms) else 0.0
            tot_norm = float(y_tot.norm(p=2).item())
            cancel_ratio = tot_norm / denom
            r_shares[kind].append(r_share)
            cancel_ratios[kind].append(cancel_ratio)
            if y_src is not None and tot_norm > 1e-7 and norms[src_c] > 1e-7:
                cos_val = float(F.cosine_similarity(y_src.unsqueeze(0), y_tot.unsqueeze(0)).item())
                src_cos_list[kind].append(cos_val)
            else:
                src_cos_list[kind].append(0.0)
        return _pre_hook

    for mod in dcm.base_model.modules():
        if isinstance(mod, DynamicLoRALinear) and mod.module_name in layer_to_prov:
            handles.append(
                mod.register_forward_pre_hook(
                    _make_hook(mod.module_name, layer_to_kind[mod.module_name], layer_to_prov[mod.module_name])
                )
            )
    try:
        with dcm.manager.with_memory(mem_bf16, enable_static=False):
            _ = dcm.base_model(input_ids=in_ids, attention_mask=in_mask, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    def _mean(xs: list[float]) -> float:
        return sum(xs) / max(1, len(xs))

    return {
        "r_share_v": _mean(r_shares["v_proj"]),
        "r_share_up": _mean(r_shares["up_proj"]),
        "cancel_ratio_v": _mean(cancel_ratios["v_proj"]),
        "cancel_ratio_up": _mean(cancel_ratios["up_proj"]),
        "src_cos_total_v": _mean(src_cos_list["v_proj"]),
        "src_cos_total_up": _mean(src_cos_list["up_proj"]),
    }


# ---------------------------------------------------------------------------
# X-Ray 0: Real BF16 Persistent Round-Trip Verification
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_xray0_bf16(
    dcm: DCMModel,
    tokenizer: Any,
    suites: dict[str, Any],
    max_chunk_tokens: int,
    max_new_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("X-RAY 0: FP32 vs Strict BF16 Persistent Round-Trip Verification", flush=True)
    print("=" * 78, flush=True)

    def _write_seq_list(chunks_list: Sequence[Sequence[str]], strict_bf16: bool) -> list[DynamicMemoryState]:
        out: list[DynamicMemoryState] = []
        for chunks in chunks_list:
            mem: Optional[DynamicMemoryState] = None
            for c_text in chunks:
                c_ids, c_mask = _tokenize_chunks([c_text], tokenizer, max_chunk_tokens, device)
                mem = dcm.write_memory(c_ids, c_mask, prev_memory=mem)
                if strict_bf16:
                    mem = mem.strip_ephemeral().to(dtype=torch.bfloat16)
            assert mem is not None
            if strict_bf16:
                mem = dcm.writer.derive_memory_read_views(mem)
            out.append(mem)
        return out

    results: dict[str, Any] = {}
    # Measure exact tensor rounding diff on N=8 ep 0
    m_fp32_sample = _write_seq_list([suites["val_n8"][0].episode.chunks], strict_bf16=False)[0]
    m_bf16_sample = _write_seq_list([suites["val_n8"][0].episode.chunks], strict_bf16=True)[0]
    max_k_diff = max(
        (m_fp32_sample.layers[k].K_bank.float() - m_bf16_sample.layers[k].K_bank.float()).abs().max().item()
        for k in m_fp32_sample.layers
    )
    max_v_diff = max(
        (m_fp32_sample.layers[k].V_raw.float() - m_bf16_sample.layers[k].V_raw.float()).abs().max().item()
        for k in m_fp32_sample.layers
    )
    max_a_diff = max(
        (m_fp32_sample.layers[k].A.float() - m_bf16_sample.layers[k].A.float()).abs().max().item()
        for k in m_fp32_sample.layers
    )
    persist_mib = m_bf16_sample.strip_ephemeral().to(dtype=torch.bfloat16).persistent_memory_mib()
    results["persist_mib"] = persist_mib
    results["n8_ep0_max_k_diff"] = max_k_diff
    results["n8_ep0_max_v_diff"] = max_v_diff
    results["n8_ep0_max_a_diff"] = max_a_diff
    print(
        f"  Strict BF16 persist={persist_mib:.3f} MiB | N=8 ep0 max |dK|={max_k_diff:.5f}, |dV|={max_v_diff:.5f}, |dA|={max_a_diff:.5f}",
        flush=True,
    )

    for split_name, eps_raw in (
        ("n1", suites["val_n1"]),
        ("n2", suites["val_n2"]),
        ("n4", suites["val_n4"]),
        ("n8", suites["val_n8"]),
    ):
        chunks_list = [ep.chunks if hasattr(ep, "chunks") else ep.episode.chunks for ep in eps_raw]
        qas_per_ep = [ep.final_qas if hasattr(ep, "final_qas") else ep.episode.final_qas for ep in eps_raw]
        m_fp32 = _write_seq_list(chunks_list, strict_bf16=False)
        m_bf16 = _write_seq_list(chunks_list, strict_bf16=True)
        r_fp32 = _eval_qas_detailed(
            dcm, tokenizer, [(qa, m_fp32[i]) for i, qas in enumerate(qas_per_ep) for qa in qas], device, max_new_tokens=max_new_tokens
        )
        r_bf16 = _eval_qas_detailed(
            dcm, tokenizer, [(qa, m_bf16[i]) for i, qas in enumerate(qas_per_ep) for qa in qas], device, max_new_tokens=max_new_tokens
        )
        results[split_name] = {
            "fp32": {"f1": r_fp32["f1"], "em": r_fp32["em"], "nll": r_fp32["nll_all"]},
            "bf16": {"f1": r_bf16["f1"], "em": r_bf16["em"], "nll": r_bf16["nll_all"]},
            "delta_f1_pp": r_bf16["f1"] - r_fp32["f1"],
            "delta_nll": r_bf16["nll_all"] - r_fp32["nll_all"],
        }
        print(
            f"  {split_name.upper():<4} | FP32 F1={r_fp32['f1']:5.2f}% (NLL={r_fp32['nll_all']:.3f}) | "
            f"BF16 F1={r_bf16['f1']:5.2f}% (NLL={r_bf16['nll_all']:.3f}) | dF1={r_bf16['f1']-r_fp32['f1']:+5.2f}pp",
            flush=True,
        )

    # Update suite FP32 vs BF16
    upd_eps: list[Stage2Episode] = suites["val_update_n2"] + suites["val_update_n4"]
    for label, strict_bf16 in (("fp32", False), ("bf16", True)):
        m_end_list = _write_seq_list([s2.episode.chunks for s2 in upd_eps], strict_bf16=strict_bf16)
        r_new = _eval_qas_detailed(
            dcm, tokenizer, [(s2.update_spec["updated_qa"], m_end_list[i]) for i, s2 in enumerate(upd_eps)], device, max_new_tokens=max_new_tokens, eval_old_nll=True
        )
        r_unch = _eval_qas_detailed(
            dcm,
            tokenizer,
            [
                (qa, m_end_list[i])
                for i, s2 in enumerate(upd_eps)
                for qa in (s2.update_spec["same_entity_unchanged_qa"], s2.update_spec["other_entity_unchanged_qa"])
            ],
            device,
            max_new_tokens=max_new_tokens,
        )
        results.setdefault("update", {})[label] = {
            "new_f1": r_new["f1"],
            "new_em": r_new["em"],
            "stale_em": r_new["stale_em"],
            "unch_f1": r_unch["f1"],
            "unch_em": r_unch["em"],
        }
    uf, ub = results["update"]["fp32"], results["update"]["bf16"]
    print(
        f"  UPD  | FP32 New={uf['new_f1']:5.2f}% (Stale={uf['stale_em']:4.1f}%, Unch={uf['unch_f1']:5.2f}%) | "
        f"BF16 New={ub['new_f1']:5.2f}% (Stale={ub['stale_em']:4.1f}%, Unch={ub['unch_f1']:5.2f}%)",
        flush=True,
    )
    return results


# ---------------------------------------------------------------------------
# X-Ray 1: Slot Provenance & Selection / Capacity Oracle on N=8
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_xray1_provenance_and_capacity(
    dcm: DCMModel,
    tokenizer: Any,
    val_n8: list[Stage2Episode],
    max_chunk_tokens: int,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[dict[str, Any], list[list[dict[str, Any]]], list[dict[str, Any]]]:
    print("\n" + "=" * 78, flush=True)
    print("X-RAY 1: Slot Provenance (28x8) & Selection/Capacity Oracle on N=8", flush=True)
    print("=" * 78, flush=True)

    # Extract raw candidates for all 12 N=8 episodes once
    all_cands = [
        _extract_episode_candidates(dcm, tokenizer, s2.episode.chunks, max_chunk_tokens, device)
        for s2 in val_n8
    ]

    # Exact replay fidelity check against dcm.write_memory on ep 0
    mem_ref: Optional[DynamicMemoryState] = None
    for c_text in val_n8[0].episode.chunks:
        c_ids, c_mask = _tokenize_chunks([c_text], tokenizer, max_chunk_tokens, device)
        mem_ref = dcm.write_memory(c_ids, c_mask, prev_memory=mem_ref)
    assert mem_ref is not None
    replay0 = _replay_kv_bank(dcm, all_cands[0], r_v=32, r_up=8, mode="learned", cap_mode="fixed80")
    max_k_err = max(
        (mem_ref.layers[k].K_bank.float() - replay0["final_mem"].layers[k].K_bank.float()).abs().max().item()
        for k in mem_ref.layers
    )
    max_a_err = max(
        (mem_ref.layers[k].A.float() - replay0["final_mem"].layers[k].A.float()).abs().max().item()
        for k in mem_ref.layers
    )
    print(f"  [Fidelity Check] replay vs write_memory on N=8 ep0: max |dK|={max_k_err:.2e}, max |dA|={max_a_err:.2e}", flush=True)
    assert max_k_err < 1e-4 and max_a_err < 1e-3, f"Replay mismatch: dK={max_k_err}, dA={max_a_err}"

    # Replay learned baseline for all 12 episodes (also reused in X-Ray 2)
    learned_replays = [
        _replay_kv_bank(dcm, cands, r_v=32, r_up=8, mode="learned", cap_mode="fixed80")
        for cands in all_cands
    ]

    # Compute 28x8 provenance matrices H^V and H^Up
    writer = dcm.writer
    head_v = next(hk for hk, *_ in writer._group_specs if "v_proj" in hk)
    head_up = next(hk for hk, *_ in writer._group_specs if "up_proj" in hk)
    n_layers = learned_replays[0]["final_prov"][head_v].shape[1]
    n_eps = len(val_n8)

    H_v = torch.zeros((n_layers, 8), dtype=torch.float64)
    H_up = torch.zeros((n_layers, 8), dtype=torch.float64)
    zero_v = torch.zeros((n_layers, 8), dtype=torch.float64)
    zero_up = torch.zeros((n_layers, 8), dtype=torch.float64)
    layer_corr_v: list[float] = []
    layer_corr_up: list[float] = []

    for rep in learned_replays:
        pv = rep["final_prov"][head_v][0].cpu()  # (28, 32)
        pu = rep["final_prov"][head_up][0].cpu()  # (28, 8)
        ep_hv = torch.zeros((n_layers, 8), dtype=torch.float64)
        ep_hu = torch.zeros((n_layers, 8), dtype=torch.float64)
        for c in range(8):
            cnt_v = (pv == c).sum(dim=-1).double()
            cnt_u = (pu == c).sum(dim=-1).double()
            ep_hv[:, c] = cnt_v
            ep_hu[:, c] = cnt_u
            H_v[:, c] += cnt_v
            H_up[:, c] += cnt_u
            zero_v[:, c] += (cnt_v == 0).double()
            zero_up[:, c] += (cnt_u == 0).double()
        # Cross-layer correlation of chunk-allocation profiles (are all 28 layers duplicating?)
        for ep_h, corr_acc in ((ep_hv, layer_corr_v), (ep_hu, layer_corr_up)):
            centered = ep_h - ep_h.mean(dim=1, keepdim=True)
            normed = centered / centered.norm(dim=1, keepdim=True).clamp_min(1e-8)
            cmat = normed @ normed.T
            off_diag = cmat[~torch.eye(n_layers, dtype=torch.bool)]
            corr_acc.append(float(off_diag.mean().item()))

    H_v /= n_eps
    H_up /= n_eps
    zero_v = 100.0 * zero_v / n_eps
    zero_up = 100.0 * zero_up / n_eps

    print("  Mean surviving slots per chunk across 28 layers (N=8, learned V32+Up8):", flush=True)
    print("    Chunk  : " + "  ".join(f"  c{c}  " for c in range(8)), flush=True)
    print("    V (32) : " + "  ".join(f"{H_v[:, c].mean().item():5.2f}" for c in range(8)), flush=True)
    print("    Up (8) : " + "  ".join(f"{H_up[:, c].mean().item():5.2f}" for c in range(8)), flush=True)
    print("    V=0 %  : " + "  ".join(f"{zero_v[:, c].mean().item():4.1f}%" for c in range(8)), flush=True)
    print("    Up=0 % : " + "  ".join(f"{zero_up[:, c].mean().item():4.1f}%" for c in range(8)), flush=True)
    print(
        f"  Cross-layer chunk-profile mean cosine corr: V={sum(layer_corr_v)/n_eps:+.3f}, Up={sum(layer_corr_up)/n_eps:+.3f}",
        flush=True,
    )

    # Solo baseline on the exact 96 N=8 QAs
    solo_items: list[tuple[EpisodeQA, DynamicMemoryState]] = []
    for ei, s2 in enumerate(val_n8):
        for qa in s2.episode.final_qas:
            sc = qa.source_chunk
            st_by_h = {
                hk: (all_cands[ei][sc]["heads"][hk]["K"], all_cands[ei][sc]["heads"][hk]["V"])
                for hk, *_ in writer._group_specs
            }
            m_solo, _ = _pack_group_state_to_memory(writer, st_by_h, None)
            solo_items.append((qa, m_solo))
    solo_res = _eval_qas_detailed(dcm, tokenizer, solo_items, device, max_new_tokens=max_new_tokens)

    # Selection & Capacity Oracle matrix
    conditions = [
        ("learned_v32_up8_cap80", "learned", 32, 8, "fixed80"),
        ("balanced_v4_up1_cap80", "balanced_quota", 32, 8, "fixed80"),
        ("expand_v32_up16_cap80", "learned", 32, 16, "fixed80"),
        ("expand_v32_up16_capscale", "learned", 32, 16, "scaled"),
        ("expand_v64_up8_cap80", "learned", 64, 8, "fixed80"),
        ("expand_v64_up8_capscale", "learned", 64, 8, "scaled"),
        ("expand_v64_up16_cap80", "learned", 64, 16, "fixed80"),
        ("expand_v64_up16_capscale", "learned", 64, 16, "scaled"),
        ("no_evict_v256_up64_cap80", "no_eviction", 256, 64, "fixed80"),
        ("no_evict_v256_up64_capscale", "no_eviction", 256, 64, "scaled"),
        ("no_evict_v256_up64_nocap", "no_eviction", 256, 64, "none"),
    ]

    cond_results: dict[str, Any] = {
        "solo_chunk_ceiling": {
            "f1": solo_res["f1"],
            "em": solo_res["em"],
            "nll": solo_res["nll_all"],
            "tok0_top1": solo_res["tok0_top1"],
            "tok0_top5": solo_res["tok0_top5"],
        }
    }
    print(
        f"\n  {'Condition':<30} | {'F1':>6} | {'EM':>5} | {'Early':>6} | {'Rec':>6} | {'NLL':>6} | {'Top1':>5} | {'Top5':>5} | {'B_v':>5} | {'B_up':>5}",
        flush=True,
    )
    print("  " + "-" * 108, flush=True)
    print(
        f"  {'[Ceiling] Solo chunk (N=1)':<30} | {solo_res['f1']:5.2f}% | {solo_res['em']:4.1f}% | {'—':>6} | {'—':>6} | {solo_res['nll_all']:6.3f} | {solo_res['tok0_top1']:4.1f}% | {solo_res['tok0_top5']:4.1f}% | {'—':>5} | {'—':>5}",
        flush=True,
    )

    for cname, mode, rv, rup, cap_mode in conditions:
        if cname == "learned_v32_up8_cap80":
            reps = learned_replays
        else:
            reps = [
                _replay_kv_bank(dcm, cands, r_v=rv, r_up=rup, mode=mode, cap_mode=cap_mode)
                for cands in all_cands
            ]
        items = [
            (qa, reps[i]["final_mem"])
            for i, s2 in enumerate(val_n8)
            for qa in s2.episode.final_qas
        ]
        res = _eval_qas_detailed(dcm, tokenizer, items, device, max_new_tokens=max_new_tokens)
        rows = res["rows"]
        early_f1 = 100.0 * sum(r["f1"] for r in rows if r["source_chunk"] < 4) / max(1, sum(1 for r in rows if r["source_chunk"] < 4))
        recent_f1 = 100.0 * sum(r["f1"] for r in rows if r["source_chunk"] >= 4) / max(1, sum(1 for r in rows if r["source_chunk"] >= 4))
        bv_mean = sum(rep["final_stats"][head_v]["b_norm"] for rep in reps) / n_eps
        bu_mean = sum(rep["final_stats"][head_up]["b_norm"] for rep in reps) / n_eps
        av_mean = sum(rep["final_stats"][head_v]["a_norm"] for rep in reps) / n_eps
        au_mean = sum(rep["final_stats"][head_up]["a_norm"] for rep in reps) / n_eps
        cv_raw = sum(rep["final_stats"][head_v]["gram_cond_raw"] for rep in reps) / n_eps
        cu_raw = sum(rep["final_stats"][head_up]["gram_cond_raw"] for rep in reps) / n_eps
        cv_reg = sum(rep["final_stats"][head_v]["gram_cond_reg"] for rep in reps) / n_eps
        cu_reg = sum(rep["final_stats"][head_up]["gram_cond_reg"] for rep in reps) / n_eps

        cond_results[cname] = {
            "f1": res["f1"],
            "em": res["em"],
            "early_f1": early_f1,
            "recent_f1": recent_f1,
            "nll": res["nll_all"],
            "tok0_top1": res["tok0_top1"],
            "tok0_top5": res["tok0_top5"],
            "a_norm_v": av_mean,
            "a_norm_up": au_mean,
            "b_norm_v": bv_mean,
            "b_norm_up": bu_mean,
            "gram_cond_raw_v": cv_raw,
            "gram_cond_raw_up": cu_raw,
            "gram_cond_reg_v": cv_reg,
            "gram_cond_reg_up": cu_reg,
        }
        print(
            f"  {cname:<30} | {res['f1']:5.2f}% | {res['em']:4.1f}% | {early_f1:5.2f}% | {recent_f1:5.2f}% | "
            f"{res['nll_all']:6.3f} | {res['tok0_top1']:4.1f}% | {res['tok0_top5']:4.1f}% | {bv_mean:5.1f} | {bu_mean:5.1f}",
            flush=True,
        )

    xray1_out = {
        "fidelity_max_k_err": max_k_err,
        "fidelity_max_a_err": max_a_err,
        "H_V_28x8": H_v.tolist(),
        "H_Up_28x8": H_up.tolist(),
        "zero_pct_V_28x8": zero_v.tolist(),
        "zero_pct_Up_28x8": zero_up.tolist(),
        "mean_slots_per_chunk_V": [float(H_v[:, c].mean().item()) for c in range(8)],
        "mean_slots_per_chunk_Up": [float(H_up[:, c].mean().item()) for c in range(8)],
        "zero_layer_pct_per_chunk_V": [float(zero_v[:, c].mean().item()) for c in range(8)],
        "zero_layer_pct_per_chunk_Up": [float(zero_up[:, c].mean().item()) for c in range(8)],
        "cross_layer_corr_V": sum(layer_corr_v) / n_eps,
        "cross_layer_corr_Up": sum(layer_corr_up) / n_eps,
        "conditions": cond_results,
    }
    return xray1_out, all_cands, learned_replays


# ---------------------------------------------------------------------------
# X-Ray 2: M_1..M_8 Trajectory & M_8 Surviving-Slot Isolation
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_xray2_trajectory_and_isolation(
    dcm: DCMModel,
    tokenizer: Any,
    val_n8: list[Stage2Episode],
    all_cands: list[list[dict[str, Any]]],
    learned_replays: list[dict[str, Any]],
    max_new_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("X-RAY 2: Memory Trajectory M_1..M_8 & Surviving-Slot Isolation at M_8", flush=True)
    print("=" * 78, flush=True)

    writer = dcm.writer
    head_v = next(hk for hk, *_ in writer._group_specs if "v_proj" in hk)
    head_up = next(hk for hk, *_ in writer._group_specs if "up_proj" in hk)

    # 1. Trajectory across steps t=1..8 for every QA with source_chunk < t
    traj_items: list[tuple[EpisodeQA, DynamicMemoryState]] = []
    traj_meta: list[dict[str, Any]] = []
    for ei, s2 in enumerate(val_n8):
        rep = learned_replays[ei]
        for t_idx in range(8):  # step t = t_idx + 1
            mem_t = rep["mem_steps"][t_idx]
            prov_t = rep["prov_steps"][t_idx]
            stats_t = rep["stats_steps"][t_idx]
            for qa in s2.episode.final_qas:
                if qa.source_chunk <= t_idx:
                    sc = qa.source_chunk
                    surv_v = float((prov_t[head_v][0] == sc).sum(dim=-1).float().mean().item())
                    surv_up = float((prov_t[head_up][0] == sc).sum(dim=-1).float().mean().item())
                    alive_layers_v = float(((prov_t[head_v][0] == sc).sum(dim=-1) > 0).float().mean().item()) * 100.0
                    alive_layers_up = float(((prov_t[head_up][0] == sc).sum(dim=-1) > 0).float().mean().item()) * 100.0
                    rc = _measure_read_contribution(
                        dcm, tokenizer, qa, mem_t, prov_t, num_written_chunks=t_idx + 1, device=device
                    )
                    traj_items.append((qa, mem_t))
                    traj_meta.append(
                        {
                            "ep": ei,
                            "step": t_idx + 1,
                            "source_chunk": sc,
                            "age": t_idx - sc,
                            "surv_v": surv_v,
                            "surv_up": surv_up,
                            "alive_layers_v_pct": alive_layers_v,
                            "alive_layers_up_pct": alive_layers_up,
                            "gram_cond_raw_v": stats_t[head_v]["gram_cond_raw"],
                            "gram_cond_raw_up": stats_t[head_up]["gram_cond_raw"],
                            "gram_cond_reg_v": stats_t[head_v]["gram_cond_reg"],
                            "gram_cond_reg_up": stats_t[head_up]["gram_cond_reg"],
                            **rc,
                        }
                    )

    traj_res = _eval_qas_detailed(dcm, tokenizer, traj_items, device, max_new_tokens=max_new_tokens)
    for row, meta in zip(traj_res["rows"], traj_meta):
        meta.update(
            {
                "f1": row["f1"] * 100.0,
                "em": row["em"] * 100.0,
                "nll": row["nll_mean"],
                "tok0_top1": row["tok0_top1"] * 100.0,
                "tok0_top5": row["tok0_top5"] * 100.0,
            }
        )

    def _agg(ms: list[dict[str, Any]]) -> dict[str, float]:
        n = max(1, len(ms))
        keys = [
            "f1", "em", "nll", "tok0_top1", "tok0_top5",
            "surv_v", "surv_up", "alive_layers_v_pct", "alive_layers_up_pct",
            "gram_cond_reg_v", "gram_cond_reg_up",
            "r_share_v", "r_share_up", "cancel_ratio_v", "cancel_ratio_up",
            "src_cos_total_v", "src_cos_total_up",
        ]
        return {k: sum(m[k] for m in ms) / n for k in keys}

    # Summarize chunk 0's journey M_1..M_8 AND aggregate by step t=1..8 (all written chunks so far)
    c0_journey = {f"M{t}": _agg([m for m in traj_meta if m["source_chunk"] == 0 and m["step"] == t]) for t in range(1, 9)}
    by_step = {f"M{t}": _agg([m for m in traj_meta if m["step"] == t]) for t in range(1, 9)}
    by_age = {f"age_{a}": _agg([m for m in traj_meta if m["age"] == a]) for a in range(8)}

    print("  Chunk-0 Journey across M_1..M_8 (12 QAs from chunk 0):", flush=True)
    print(
        f"  {'Step':<4} | {'F1':>6} | {'Top1':>5} | {'Top5':>5} | {'NLL':>6} | {'SurvV':>5} | {'SurvU':>5} | {'R_v':>6} | {'R_up':>6} | {'CosV':>6} | {'CosU':>6} | {'CondV':>6}",
        flush=True,
    )
    print("  " + "-" * 96, flush=True)
    for t in range(1, 9):
        d = c0_journey[f"M{t}"]
        print(
            f"  M{t:<3} | {d['f1']:5.1f}% | {d['tok0_top1']:4.1f}% | {d['tok0_top5']:4.1f}% | {d['nll']:6.3f} | "
            f"{d['surv_v']:5.2f} | {d['surv_up']:5.2f} | {100*d['r_share_v']:5.1f}% | {100*d['r_share_up']:5.1f}% | "
            f"{d['src_cos_total_v']:+5.2f} | {d['src_cos_total_up']:+5.2f} | {d['gram_cond_reg_v']:6.2f}",
            flush=True,
        )

    print("\n  All-written-chunks average at step M_1..M_8:", flush=True)
    print(
        f"  {'Step':<4} | {'#QA':>4} | {'F1':>6} | {'Top1':>5} | {'Top5':>5} | {'NLL':>6} | {'SurvV':>5} | {'SurvU':>5} | {'R_v':>6} | {'R_up':>6} | {'CancV':>6} | {'CancU':>6}",
        flush=True,
    )
    print("  " + "-" * 96, flush=True)
    for t in range(1, 9):
        cnt = sum(1 for m in traj_meta if m["step"] == t)
        d = by_step[f"M{t}"]
        print(
            f"  M{t:<3} | {cnt:4d} | {d['f1']:5.1f}% | {d['tok0_top1']:4.1f}% | {d['tok0_top5']:4.1f}% | {d['nll']:6.3f} | "
            f"{d['surv_v']:5.2f} | {d['surv_up']:5.2f} | {100*d['r_share_v']:5.1f}% | {100*d['r_share_up']:5.1f}% | "
            f"{d['cancel_ratio_v']:6.3f} | {d['cancel_ratio_up']:6.3f}",
            flush=True,
        )

    # 2. CRITICAL ISOLATION TEST at M_8 (96 QAs):
    #    Solo(c) -> Isolated-Rederived(M_8, c) -> Isolated-Masked(M_8, c) -> Full(M_8)
    items_full_m8 = []
    items_iso_masked = []
    items_iso_rederived = []
    items_solo = []
    for ei, s2 in enumerate(val_n8):
        mem8 = learned_replays[ei]["final_mem"]
        prov8 = learned_replays[ei]["final_prov"]
        for qa in s2.episode.final_qas:
            sc = qa.source_chunk
            items_full_m8.append((qa, mem8))
            items_iso_masked.append((qa, _isolate_source_chunk_memory(dcm, mem8, prov8, sc, rederive_a=False)))
            items_iso_rederived.append((qa, _isolate_source_chunk_memory(dcm, mem8, prov8, sc, rederive_a=True)))
            st_solo = {
                hk: (all_cands[ei][sc]["heads"][hk]["K"], all_cands[ei][sc]["heads"][hk]["V"])
                for hk, *_ in writer._group_specs
            }
            m_solo, _ = _pack_group_state_to_memory(writer, st_solo, None)
            items_solo.append((qa, m_solo))

    r_solo = _eval_qas_detailed(dcm, tokenizer, items_solo, device, max_new_tokens=max_new_tokens)
    r_iso_red = _eval_qas_detailed(dcm, tokenizer, items_iso_rederived, device, max_new_tokens=max_new_tokens)
    r_iso_msk = _eval_qas_detailed(dcm, tokenizer, items_iso_masked, device, max_new_tokens=max_new_tokens)
    r_full = _eval_qas_detailed(dcm, tokenizer, items_full_m8, device, max_new_tokens=max_new_tokens)

    def _split_er(res_dict: dict[str, Any]) -> tuple[float, float]:
        rows = res_dict["rows"]
        e = 100.0 * sum(r["f1"] for r in rows if r["source_chunk"] < 4) / max(1, sum(1 for r in rows if r["source_chunk"] < 4))
        rc = 100.0 * sum(r["f1"] for r in rows if r["source_chunk"] >= 4) / max(1, sum(1 for r in rows if r["source_chunk"] >= 4))
        return e, rc

    print("\n  CRITICAL M_8 ISOLATION DECOMPOSITION (96 QAs):", flush=True)
    print(f"  {'Condition':<34} | {'F1':>6} | {'EM':>5} | {'Early':>6} | {'Rec':>6} | {'NLL':>6} | {'Top1':>5} | {'Top5':>5}", flush=True)
    print("  " + "-" * 90, flush=True)
    iso_summary: dict[str, Any] = {}
    for label, rd in (
        ("1. Solo chunk c (full 32V+8Up)", r_solo),
        ("2. M_8 Isolated (re-derived A)", r_iso_red),
        ("3. M_8 Isolated (masked M_8 A)", r_iso_msk),
        ("4. M_8 Full (all 8 chunks)", r_full),
    ):
        e_f1, r_f1 = _split_er(rd)
        iso_summary[label] = {
            "f1": rd["f1"],
            "em": rd["em"],
            "early_f1": e_f1,
            "recent_f1": r_f1,
            "nll": rd["nll_all"],
            "tok0_top1": rd["tok0_top1"],
            "tok0_top5": rd["tok0_top5"],
        }
        print(
            f"  {label:<34} | {rd['f1']:5.2f}% | {rd['em']:4.1f}% | {e_f1:5.2f}% | {r_f1:5.2f}% | "
            f"{rd['nll_all']:6.3f} | {rd['tok0_top1']:4.1f}% | {rd['tok0_top5']:4.1f}%",
            flush=True,
        )

    eviction_drop = r_solo["f1"] - r_iso_red["f1"]
    whitening_drop = r_iso_red["f1"] - r_iso_msk["f1"]
    interference_drop = r_iso_msk["f1"] - r_full["f1"]
    print(
        f"\n  => 3-Way Drop Decomposition (Solo {r_solo['f1']:.2f}% -> Full M_8 {r_full['f1']:.2f}% = -{r_solo['f1']-r_full['f1']:.2f}pp):\n"
        f"     [1] Eviction / Slot-Count Loss     (Solo - IsoRederived) = {eviction_drop:+6.2f} pp  (dNLL={r_iso_red['nll_all']-r_solo['nll_all']:+.3f})\n"
        f"     [2] Cross-Chunk Whitening Shift    (IsoRederived - IsoM) = {whitening_drop:+6.2f} pp  (dNLL={r_iso_msk['nll_all']-r_iso_red['nll_all']:+.3f})\n"
        f"     [3] Additive Read Interference     (IsoMasked - Full M8) = {interference_drop:+6.2f} pp  (dNLL={r_full['nll_all']-r_iso_msk['nll_all']:+.3f})",
        flush=True,
    )

    return {
        "c0_journey": c0_journey,
        "by_step": by_step,
        "by_age": by_age,
        "m8_isolation": iso_summary,
        "decomposition_pp": {
            "eviction_loss_pp": eviction_drop,
            "whitening_shift_pp": whitening_drop,
            "read_interference_pp": interference_drop,
            "total_drop_pp": r_solo["f1"] - r_full["f1"],
        },
        "decomposition_nll": {
            "eviction_dnll": r_iso_red["nll_all"] - r_solo["nll_all"],
            "whitening_dnll": r_iso_msk["nll_all"] - r_iso_red["nll_all"],
            "read_interference_dnll": r_full["nll_all"] - r_iso_msk["nll_all"],
        },
    }


# ---------------------------------------------------------------------------
# X-Ray 3: Update Mechanism & Phrasing Breakdown
# ---------------------------------------------------------------------------

def _extract_update_sentence(chunk_text: str) -> str:
    """Extract only the update sentence prefix before the SQuAD distractor paragraph."""
    # Update sentences end with the first period (before the SQuAD tail)
    idx = chunk_text.find(". ")
    if idx != -1:
        return chunk_text[: idx + 1]
    return chunk_text


def _build_phrasing_sentence(spec: dict[str, Any], variant: str) -> tuple[str, str, Optional[str]]:
    """Construct controlled phrasing variant for an update episode.

    Returns: (sentence, target_answer, distractor_old_answer)
    """
    ent = spec["updated_entity"]
    old_val = spec["updated_old_span"]
    new_val = spec["updated_new_span"]
    is_city = "city" in spec["updated_qa"].question.lower()

    if is_city:
        if variant == "clean_overwrite":
            return (f"Relocation update: {ent} currently works in {new_val}.", new_val, old_val)
        if variant == "explicit_correction":
            return (f"Relocation update: {ent} has moved from {old_val} to {new_val}.", new_val, old_val)
        if variant == "reversed_order":
            return (f"Roster revision: {ent} is now stationed in {new_val} instead of {old_val}.", new_val, old_val)
        if variant == "noop":
            return (f"Verification note: {ent} still works in {old_val}.", old_val, new_val)
    else:
        if variant == "clean_overwrite":
            return (f"Infrastructure update: {ent} currently maintains the {new_val} database.", new_val, old_val)
        if variant == "explicit_correction":
            return (f"Infrastructure update: {ent} migrated from {old_val} to {new_val} as the primary database.", new_val, old_val)
        if variant == "reversed_order":
            return (f"System change: {ent} now maintains {new_val} instead of {old_val}.", new_val, old_val)
        if variant == "noop":
            return (f"Verification note: {ent} still maintains the {old_val} database.", old_val, new_val)
    raise ValueError(f"Unknown variant: {variant}")


@torch.no_grad()
def run_xray3_update_breakdown(
    dcm: DCMModel,
    tokenizer: Any,
    suites: dict[str, Any],
    max_chunk_tokens: int,
    max_new_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("X-RAY 3: Update Mechanism & Phrasing Breakdown (40 Update Episodes)", flush=True)
    print("=" * 78, flush=True)

    upd_n2: list[Stage2Episode] = suites["val_update_n2"]
    upd_n4: list[Stage2Episode] = suites["val_update_n4"]
    upd_all: list[Stage2Episode] = upd_n2 + upd_n4
    extra_distractor_pool = [s2.episode.chunks[0] for s2 in suites["val_n8"]]

    # Pre-extract candidates for all 40 update episodes
    all_upd_cands = [
        _extract_episode_candidates(dcm, tokenizer, s2.episode.chunks, max_chunk_tokens, device)
        for s2 in upd_all
    ]

    def _eval_update_condition(
        label: str,
        mems: list[DynamicMemoryState],
        eps: list[Stage2Episode],
        qa_override: Optional[list[EpisodeQA]] = None,
        eval_unchanged: bool = True,
    ) -> dict[str, Any]:
        new_items = [
            (qa_override[i] if qa_override is not None else s2.update_spec["updated_qa"], mems[i])
            for i, s2 in enumerate(eps)
        ]
        r_new = _eval_qas_detailed(
            dcm, tokenizer, new_items, device, max_new_tokens=max_new_tokens, eval_old_nll=True
        )
        out = {
            "new_f1": r_new["f1"],
            "new_em": r_new["em"],
            "stale_em": r_new["stale_em"],
            "neither_em": r_new["neither_em"],
            "new_nll": r_new["nll_per_qa"],
            "old_nll": r_new.get("old_nll_per_qa", float("nan")),
            "new_beats_old_pct": r_new.get("new_beats_old_nll_pct", float("nan")),
            "tok0_top1": r_new["tok0_top1"],
            "tok0_top5": r_new["tok0_top5"],
        }
        if eval_unchanged:
            unch_items = [
                (qa, mems[i])
                for i, s2 in enumerate(eps)
                for qa in (s2.update_spec["same_entity_unchanged_qa"], s2.update_spec["other_entity_unchanged_qa"])
            ]
            r_unch = _eval_qas_detailed(dcm, tokenizer, unch_items, device, max_new_tokens=max_new_tokens)
            out["unch_f1"] = r_unch["f1"]
            out["unch_em"] = r_unch["em"]
        else:
            out["unch_f1"] = float("nan")
            out["unch_em"] = float("nan")

        unch_str = f"{out['unch_f1']:5.1f}%" if not math.isnan(out["unch_f1"]) else "    —"
        print(
            f"  {label:<34} | NewF1={out['new_f1']:5.1f}% | NewEM={out['new_em']:4.1f}% | Stale={out['stale_em']:4.1f}% | "
            f"Neith={out['neither_em']:4.1f}% | NLL(n/o)={out['new_nll']:.2f}/{out['old_nll']:.2f} ({out['new_beats_old_pct']:4.1f}%) | Unch={unch_str}",
            flush=True,
        )
        return out

    mech_results: dict[str, Any] = {}
    print("  [Part A] Mechanism Conditions (40 eps unless noted):", flush=True)

    # 1. C_new only (with original SQuAD distractor tail)
    mems_cnew_squad = []
    for i, s2 in enumerate(upd_all):
        ni = int(s2.update_spec["new_chunk_idx"])
        c_ids, c_mask = _tokenize_chunks([s2.episode.chunks[ni]], tokenizer, max_chunk_tokens, device)
        mems_cnew_squad.append(dcm.write_memory(c_ids, c_mask, prev_memory=None))
    mech_results["c_new_only_with_squad"] = _eval_update_condition(
        "C_new only (exact val chunk)", mems_cnew_squad, upd_all, eval_unchanged=False
    )

    # 2. C_new only (clean single update sentence, SQuAD tail removed)
    mems_cnew_sent = []
    for s2 in upd_all:
        ni = int(s2.update_spec["new_chunk_idx"])
        sent = _extract_update_sentence(s2.episode.chunks[ni])
        c_ids, c_mask = _tokenize_chunks([sent], tokenizer, max_chunk_tokens, device)
        mems_cnew_sent.append(dcm.write_memory(c_ids, c_mask, prev_memory=None))
    mech_results["c_new_only_clean_sent"] = _eval_update_condition(
        "C_new only (no SQuAD tail)", mems_cnew_sent, upd_all, eval_unchanged=False
    )

    # 3. Normal C_old -> ... -> C_new -> ... (All 40, plus N=2 and N=4 splits)
    mems_normal = [
        _replay_kv_bank(dcm, cands, r_v=32, r_up=8, mode="learned", cap_mode="fixed80")["final_mem"]
        for cands in all_upd_cands
    ]
    mech_results["normal_all40"] = _eval_update_condition("Normal (all 40: N2+N4)", mems_normal, upd_all)
    mech_results["normal_n2_24"] = _eval_update_condition("Normal (N=2 only, 24 eps)", mems_normal[: len(upd_n2)], upd_n2)
    mech_results["normal_n4_16"] = _eval_update_condition("Normal (N=4 only, 16 eps)", mems_normal[len(upd_n2) :], upd_n4)

    # 4. Erase off (eff_erase=0, replace_boost=0)
    mems_erase_off = [
        _replay_kv_bank(dcm, cands, r_v=32, r_up=8, mode="learned", cap_mode="fixed80", disable_erase=True)["final_mem"]
        for cands in all_upd_cands
    ]
    mech_results["erase_off_all40"] = _eval_update_condition("Erase OFF (all 40)", mems_erase_off, upd_all)

    # 5. Oracle span-matched atomic hard replace
    mems_oracle_rep = [
        _replay_kv_bank(
            dcm,
            all_upd_cands[i],
            r_v=32,
            r_up=8,
            mode="learned",
            cap_mode="fixed80",
            oracle_replace=s2.update_spec,
            tokenizer=tokenizer,
            max_chunk_tokens=max_chunk_tokens,
        )["final_mem"]
        for i, s2 in enumerate(upd_all)
    ]
    mech_results["oracle_hard_replace_all40"] = _eval_update_condition(
        "Oracle atomic hard replace (40)", mems_oracle_rep, upd_all
    )

    # 6. Post-update persistence: take N=2 (24 eps) and append 2 SQuAD distractors
    mems_n2_plus2 = []
    for i, s2 in enumerate(upd_n2):
        d1 = extra_distractor_pool[(2 * i) % len(extra_distractor_pool)]
        d2 = extra_distractor_pool[(2 * i + 1) % len(extra_distractor_pool)]
        cands_ext = _extract_episode_candidates(
            dcm, tokenizer, list(s2.episode.chunks) + [d1, d2], max_chunk_tokens, device
        )
        mems_n2_plus2.append(
            _replay_kv_bank(dcm, cands_ext, r_v=32, r_up=8, mode="learned", cap_mode="fixed80")["final_mem"]
        )
    mech_results["n2_plus_2distractors_24"] = _eval_update_condition(
        "C_old->C_new->2 Distractors (24)", mems_n2_plus2, upd_n2
    )

    delta_update_with_squad = mech_results["c_new_only_with_squad"]["new_f1"] - mech_results["normal_all40"]["new_f1"]
    delta_update_n2 = mech_results["c_new_only_with_squad"]["new_f1"] - mech_results["normal_n2_24"]["new_f1"]
    print(
        f"\n  => Delta_update = F1(C_new only) - F1(C_old->C_new): all40={delta_update_with_squad:+.2f}pp, N=2={delta_update_n2:+.2f}pp",
        flush=True,
    )

    # Part B: 4 Phrasing Variants (tested both C_new only [clean & +SQuAD] and C_old -> C_new on N=2 24 eps)
    print("\n  [Part B] 4 Phrasing Variants (on the 24 N=2 update episodes):", flush=True)
    phrasing_results: dict[str, Any] = {}
    for variant in ("clean_overwrite", "explicit_correction", "reversed_order", "noop"):
        mems_v_only_clean = []
        mems_v_only_squad = []
        mems_v_seq_squad = []
        mems_v_seq_clean = []
        qa_list: list[EpisodeQA] = []

        for s2 in upd_n2:
            spec = s2.update_spec
            old_chunk_full = s2.episode.chunks[0]
            new_chunk_orig = s2.episode.chunks[1]
            # Extract SQuAD tail of new_chunk_orig
            dot_i = new_chunk_orig.find(". ")
            squad_tail = new_chunk_orig[dot_i + 2 :] if dot_i != -1 else ""
            # Also extract clean old sentences (first 2 sentences before SQuAD tail)
            old_parts = old_chunk_full.split(". ")
            old_clean = ". ".join(old_parts[:2]) + "." if len(old_parts) >= 2 else old_chunk_full

            sent, target_ans, alt_old_ans = _build_phrasing_sentence(spec, variant)
            qa_orig = spec["updated_qa"]
            qa_list.append(
                EpisodeQA(
                    question=qa_orig.question,
                    answer=target_ans,
                    task_type=f"phrasing_{variant}",
                    source_chunk=1,
                    eval_chunk=2,
                    old_answer=alt_old_ans,
                    system_prompt=qa_orig.system_prompt,
                    use_qa_header=qa_orig.use_qa_header,
                )
            )

            # 1) C_new only (clean sentence)
            c_ids, c_mask = _tokenize_chunks([sent], tokenizer, max_chunk_tokens, device)
            mems_v_only_clean.append(dcm.write_memory(c_ids, c_mask, prev_memory=None))

            # 2) C_new only (sentence + SQuAD tail)
            c_ids2, c_mask2 = _tokenize_chunks([f"{sent} {squad_tail}".strip()], tokenizer, max_chunk_tokens, device)
            mems_v_only_squad.append(dcm.write_memory(c_ids2, c_mask2, prev_memory=None))

            # 3) C_old (full) -> C_new (sentence + SQuAD tail)
            c_ids_o, c_mask_o = _tokenize_chunks([old_chunk_full], tokenizer, max_chunk_tokens, device)
            m0 = dcm.write_memory(c_ids_o, c_mask_o, prev_memory=None)
            m1 = dcm.write_memory(c_ids2, c_mask2, prev_memory=m0)
            mems_v_seq_squad.append(m1)

            # 4) C_old (clean) -> C_new (clean)
            c_ids_oc, c_mask_oc = _tokenize_chunks([old_clean], tokenizer, max_chunk_tokens, device)
            m0c = dcm.write_memory(c_ids_oc, c_mask_oc, prev_memory=None)
            m1c = dcm.write_memory(c_ids, c_mask, prev_memory=m0c)
            mems_v_seq_clean.append(m1c)

        phrasing_results[variant] = {
            "c_new_only_clean": _eval_update_condition(
                f"{variant:<19} | Cnew(clean)", mems_v_only_clean, upd_n2, qa_override=qa_list, eval_unchanged=False
            ),
            "c_new_only_squad": _eval_update_condition(
                f"{variant:<19} | Cnew(+sq)", mems_v_only_squad, upd_n2, qa_override=qa_list, eval_unchanged=False
            ),
            "seq_clean": _eval_update_condition(
                f"{variant:<19} | Seq(clean)", mems_v_seq_clean, upd_n2, qa_override=qa_list, eval_unchanged=True
            ),
            "seq_squad": _eval_update_condition(
                f"{variant:<19} | Seq(+sq)", mems_v_seq_squad, upd_n2, qa_override=qa_list, eval_unchanged=True
            ),
        }

    return {
        "mechanism": mech_results,
        "delta_update_all40_pp": delta_update_with_squad,
        "delta_update_n2_pp": delta_update_n2,
        "phrasings": phrasing_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 X-Ray Diagnostic Suite (0..3)")
    parser.add_argument("--config", type=str, default="configs/phase4_s2_v32_up8_kvbank.yaml")
    parser.add_argument("--checkpoint", type=str, default="runs/phase4_s2_v32_up8_kvbank/best.pt")
    parser.add_argument("--output", type=str, default="runs/phase4_s2_v32_up8_kvbank/xray_stage2.json")
    parser.add_argument("--skip-xray0", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[X-Ray Stage 2] Loading {cfg.model.model_name} + {args.checkpoint} on {device}...", flush=True)

    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    extra = dcm.load_checkpoint(args.checkpoint, strict=True)
    dcm.eval()
    dcm.writer.selection_noise_active = False
    print(f"[X-Ray Stage 2] Loaded checkpoint (extra={extra})", flush=True)

    squad_val = SquadMultiChunkSource(split="val", seed=cfg.data.seed)
    suites = build_stage2_val_suites(squad_val, seed=cfg.data.seed)
    print(
        f"[X-Ray Stage 2] Suites ready: N1={len(suites['val_n1'])}, N2={len(suites['val_n2'])}, "
        f"N4={len(suites['val_n4'])}, N8={len(suites['val_n8'])}, Upd={len(suites['val_update_n2'])+len(suites['val_update_n4'])}",
        flush=True,
    )

    report: dict[str, Any] = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "checkpoint_extra": extra,
    }

    if not args.skip_xray0:
        report["xray0_bf16"] = run_xray0_bf16(
            dcm, tokenizer, suites, cfg.data.max_chunk_tokens, cfg.train.max_new_tokens, device
        )

    xray1_out, all_n8_cands, learned_n8_replays = run_xray1_provenance_and_capacity(
        dcm, tokenizer, suites["val_n8"], cfg.data.max_chunk_tokens, cfg.train.max_new_tokens, device
    )
    report["xray1_provenance_capacity"] = xray1_out

    report["xray2_trajectory_isolation"] = run_xray2_trajectory_and_isolation(
        dcm, tokenizer, suites["val_n8"], all_n8_cands, learned_n8_replays, cfg.train.max_new_tokens, device
    )

    report["xray3_update_breakdown"] = run_xray3_update_breakdown(
        dcm, tokenizer, suites, cfg.data.max_chunk_tokens, cfg.train.max_new_tokens, device
    )

    elapsed = time.time() - t0
    report["elapsed_sec"] = elapsed

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[X-Ray Stage 2] Completed in {elapsed:.1f}s -> saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
