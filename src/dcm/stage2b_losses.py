"""Stage 2B loss functions: per-QA weighted loss, stale margin, orth/center, FP erase, atomic replace, and L_thin."""

from __future__ import annotations

import random
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

from dcm.data.multi_chunk import EpisodeQA
from dcm.data.natural_episodes import EXTRACTIVE_SYSTEM_PROMPTS
from dcm.data.stage2_episodes import Stage2Episode
from dcm.data.synthetic import format_chat_prompt
from dcm.dynamic_lora import DynamicMemoryState


def _pad_seqs(seqs: list[list[int]], pad_val: int) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    ids = torch.full((bsz, max_len), pad_val, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        if s:
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
    return ids, mask


def _select_mem_by_ep(mem: DynamicMemoryState, ep_indices: Sequence[int], device: torch.device) -> DynamicMemoryState:
    from dcm.dynamic_lora import DynamicLayerState

    idx_t = torch.tensor(ep_indices, device=device, dtype=torch.long)
    return DynamicMemoryState(
        layers={
            name: DynamicLayerState(
                B=st.B.index_select(0, idx_t) if st.B is not None else None,
                A=st.A.index_select(0, idx_t) if st.A is not None else None,
            )
            for name, st in mem.layers.items()
        }
    )


def compute_weighted_qa_loss_s2b(
    dcm: Any,
    block: dict[str, Any],
    mem: DynamicMemoryState,
    lambda_kd: float,
    lambda_lm: float,
    kd_top_k: int,
    kd_temperature: float,
    qa_weight_map: dict[str, float],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Per-QA length-normalized weighted LM + KD loss (Astra Section 4.2)."""
    t_ids = block["teacher_input_ids"]
    t_mask = block["teacher_attention_mask"]
    t_labels = block["teacher_labels"]
    s_ids = block["student_input_ids"]
    s_mask = block["student_attention_mask"]
    s_labels = block["student_labels"]
    ep_indices = block["ep_indices"]
    task_types = block["task_types"]

    top_vals, top_idx, _ = dcm.forward_teacher_topk(
        t_ids, t_mask, t_labels, top_k=kd_top_k, chunk_batch_size=8
    )
    mem_qa = _select_mem_by_ep(mem, ep_indices, device)
    s_logits = dcm.forward_student(s_ids, s_mask, mem_qa, enable_static=False)

    s_shift = s_logits[:, :-1, :]
    l_shift = s_labels[:, 1:]
    vm = l_shift != -100
    if not bool(vm.any().item()):
        raise ValueError("QA block contains zero valid target tokens.")

    s_valid = s_shift[vm].float()
    targets = l_shift[vm]
    lm_per_tok = F.cross_entropy(s_valid, targets, reduction="none")

    has_kd = top_vals is not None and top_idx is not None and lambda_kd > 0.0
    if has_kd:
        temp = float(kd_temperature)
        t_top = top_vals.detach().float()
        s_top = torch.gather(s_valid, dim=-1, index=top_idx)
        kd_per_tok = (
            F.kl_div(
                F.log_softmax(s_top / temp, dim=-1),
                F.softmax(t_top / temp, dim=-1),
                reduction="none",
            ).sum(dim=-1)
            * (temp * temp)
        )
        t_top1_ids = top_idx[:, 0]
    else:
        kd_per_tok = torch.zeros_like(lm_per_tok)
        t_top1_ids = None

    # Average token loss per QA first, then take weighted mean across QAs
    row_counts = vm.sum(dim=1).tolist()
    lm_qa_terms: list[torch.Tensor] = []
    kd_qa_terms: list[torch.Tensor] = []
    qa_weights: list[float] = []
    kd_scales: list[float] = []
    offset = 0
    for row_i, cnt in enumerate(row_counts):
        if cnt <= 0:
            continue
        tt = task_types[row_i]
        w_qa = float(qa_weight_map.get(tt, 1.0))
        lm_qa = lm_per_tok[offset : offset + cnt].mean()
        kd_qa = kd_per_tok[offset : offset + cnt].mean()
        kd_scale = 1.0
        # If teacher disagrees with gold on a real update_new QA, down-weight KD to 0.25
        if tt == "update_new" and t_top1_ids is not None:
            if int(t_top1_ids[offset].item()) != int(targets[offset].item()):
                kd_scale = 0.25
        lm_qa_terms.append(lm_qa)
        kd_qa_terms.append(kd_qa)
        qa_weights.append(w_qa)
        kd_scales.append(kd_scale)
        offset += cnt

    w_t = torch.tensor(qa_weights, device=device, dtype=torch.float32)
    w_t = w_t / w_t.sum().clamp_min(1e-6)
    kd_s_t = torch.tensor(kd_scales, device=device, dtype=torch.float32)

    lm_loss = (torch.stack(lm_qa_terms) * w_t).sum()
    kd_loss = (torch.stack(kd_qa_terms) * w_t * kd_s_t).sum() if has_kd else s_valid.new_zeros(())
    total = float(lambda_kd) * kd_loss + float(lambda_lm) * lm_loss
    acc = (s_valid.argmax(dim=-1) == targets).float().mean().item()
    return total, {
        "kd_loss": float(kd_loss.detach().item()),
        "lm_loss": float(lm_loss.detach().item()),
        "token_acc": float(acc),
    }


def compute_stale_margin_loss(
    dcm: Any,
    tokenizer: Any,
    episodes: Sequence[Stage2Episode],
    mem: DynamicMemoryState,
    max_query_tokens: int,
    enable_thinking: bool,
    margin: float,
    device: torch.device,
) -> torch.Tensor:
    """L_stale = mean max(0, margin + NLL_new - NLL_old) on real update QAs only (same EOS rule)."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_default = EXTRACTIVE_SYSTEM_PROMPTS[0]

    new_seqs, new_lbls, old_seqs, old_lbls, ep_idxs = [], [], [], [], []
    for b_i, s2 in enumerate(episodes):
        spec = s2.update_spec
        if not spec or bool(spec.get("is_noop", False)):
            continue
        qa: EpisodeQA = spec["updated_qa"]
        if not qa.old_answer:
            continue
        new_ids = tokenizer.encode(qa.answer.strip(), add_special_tokens=False)
        old_ids = tokenizer.encode(qa.old_answer.strip(), add_special_tokens=False)
        if eos_id is not None:
            new_ids = new_ids + [eos_id]
            old_ids = old_ids + [eos_id]
        if not new_ids or not old_ids:
            continue
        p_str = format_chat_prompt(
            tokenizer,
            f"Question:\n{qa.question}",
            enable_thinking=enable_thinking,
            system_prompt=qa.system_prompt or sys_default,
        )
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        max_p = max(1, max_query_tokens - max(len(new_ids), len(old_ids)))
        p_ids = p_ids[-max_p:]
        new_seqs.append(p_ids + new_ids)
        new_lbls.append([-100] * len(p_ids) + new_ids)
        old_seqs.append(p_ids + old_ids)
        old_lbls.append([-100] * len(p_ids) + old_ids)
        ep_idxs.append(b_i)

    if not ep_idxs:
        return torch.zeros((), device=device, dtype=torch.float32)

    mem_sub = _select_mem_by_ep(mem, ep_idxs, device)

    def _per_row_nll(seqs: list[list[int]], lbls: list[list[int]]) -> torch.Tensor:
        ids, mask = _pad_seqs(seqs, pad_id)
        lab, _ = _pad_seqs(lbls, -100)
        logits = dcm.forward_student(ids.to(device), mask.to(device), mem_sub, enable_static=False)
        shift_l = logits[:, :-1, :].float()
        shift_t = lab[:, 1:].to(device)
        vm = shift_t != -100
        per_tok = F.cross_entropy(shift_l[vm], shift_t[vm], reduction="none")
        counts = vm.sum(dim=1).tolist()
        out = []
        off = 0
        for c in counts:
            out.append(per_tok[off : off + c].mean())
            off += c
        return torch.stack(out)

    l_new = _per_row_nll(new_seqs, new_lbls)
    l_old = _per_row_nll(old_seqs, old_lbls)
    return F.relu(float(margin) + l_new - l_old).mean()


def compute_orth_loss_s2b(
    mem: DynamicMemoryState,
    margin_v: float,
    margin_up: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Within-bank key orthogonality loss on final persistent K_bank slots."""
    zero = torch.zeros((), device=device, dtype=torch.float32)
    v_terms: list[torch.Tensor] = []
    up_terms: list[torch.Tensor] = []
    for lname, st in mem.layers.items():
        if st.K_bank is None:
            continue
        k = F.normalize(st.K_bank.float(), p=2, dim=-1, eps=1e-6)  # (B, R, D)
        r = k.shape[1]
        if r <= 1:
            continue
        gram = torch.matmul(k, k.transpose(-1, -2)).abs()
        eye = torch.eye(r, device=k.device, dtype=torch.bool).unsqueeze(0)
        is_v = "v_proj" in lname
        m = float(margin_v if is_v else margin_up)
        val = F.relu(gram.masked_fill(eye, 0.0) - m).square().mean()
        if is_v:
            v_terms.append(val)
        else:
            up_terms.append(val)
    lv = torch.stack(v_terms).mean() if v_terms else zero
    lu = torch.stack(up_terms).mean() if up_terms else zero
    return lv, lu


def compute_orth_and_center_loss(
    chunk_k_tildes: list[dict[str, torch.Tensor]],
    episodes: Sequence[Stage2Episode],
    margin_v: float,
    margin_up: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cross-chunk key orthogonality on known-unrelated chunk pairs + global centering loss."""
    zero = torch.zeros((), device=device, dtype=torch.float32)
    if not chunk_k_tildes:
        return zero, zero, zero

    layer_names = list(chunk_k_tildes[0].keys())
    n_chunks = len(chunk_k_tildes)
    bsz = len(episodes)

    # 1) Global centering loss over all (b, c, slot) together (never per-chunk)
    center_terms = []
    for lname in layer_names:
        all_k = torch.stack([chunk_k_tildes[c][lname] for c in range(n_chunks)], dim=1)  # (B, C, R, D)
        mu = all_k.mean(dim=(0, 1, 2))  # (D,)
        center_terms.append(mu.square().sum())
    l_center = torch.stack(center_terms).mean() if center_terms else zero

    # 2) Cross-chunk orthogonality on known-unrelated pairs (skip update old<->new pairs)
    if n_chunks < 2:
        return zero, zero, l_center

    orth_v_terms = []
    orth_up_terms = []
    for b_i, s2 in enumerate(episodes):
        excluded_pair: Optional[tuple[int, int]] = None
        if s2.update_spec is not None:
            a = int(s2.update_spec["old_chunk_idx"])
            b = int(s2.update_spec["new_chunk_idx"])
            excluded_pair = (min(a, b), max(a, b))
        pairs = [
            (c1, c2)
            for c1 in range(n_chunks)
            for c2 in range(c1 + 1, n_chunks)
            if excluded_pair is None or (c1, c2) != excluded_pair
        ]
        if not pairs:
            continue
        # Subsample up to 6 unrelated pairs per episode for constant compute at N=8
        if len(pairs) > 6:
            step = max(1, len(pairs) // 6)
            pairs = pairs[::step][:6]
        for lname in layer_names:
            is_v = "v_proj" in lname
            m = float(margin_v if is_v else margin_up)
            layer_pair_losses = []
            for c1, c2 in pairs:
                k1 = chunk_k_tildes[c1][lname][b_i]  # (R, D)
                k2 = chunk_k_tildes[c2][lname][b_i]  # (R, D)
                sim = torch.matmul(k1, k2.transpose(-1, -2)).abs()
                layer_pair_losses.append(F.relu(sim - m).square().mean())
            val = torch.stack(layer_pair_losses).mean()
            if is_v:
                orth_v_terms.append(val)
            else:
                orth_up_terms.append(val)

    l_orth_v = torch.stack(orth_v_terms).mean() if orth_v_terms else zero
    l_orth_up = torch.stack(orth_up_terms).mean() if orth_up_terms else zero
    return l_orth_v, l_orth_up, l_center


def compute_fp_erase_loss(
    step_sim_e_records: list[tuple[int, dict[str, torch.Tensor]]],
    episodes: Sequence[Stage2Episode],
    fp_neg_margin: float,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """L_fp = E_unrelated[ mean_i max(0, max_j s_ij - m_neg)^2 ] + unrelated max_sim diagnostic."""
    zero = torch.zeros((), device=device, dtype=torch.float32)
    terms: list[torch.Tensor] = []
    max_sims: list[float] = []

    for c_idx, sim_by_layer in step_sim_e_records:
        for b_i, s2 in enumerate(episodes):
            # Exclude the actual update/noop step where conflict match IS expected
            if s2.update_spec is not None and c_idx == int(s2.update_spec["new_chunk_idx"]):
                continue
            for sim_mat in sim_by_layer.values():
                s_b = sim_mat[b_i]  # (R_old, Q_new)
                row_max = s_b.max(dim=-1).values  # (R_old,)
                terms.append(F.relu(row_max - float(fp_neg_margin)).square().mean())
                max_sims.append(float(row_max.detach().mean().item()))

    if not terms:
        return zero, 0.0
    return torch.stack(terms).mean(), sum(max_sims) / max(1, len(max_sims))


def compute_replace_and_noop_loss(
    step_r_mat_records: list[tuple[int, dict[str, torch.Tensor]]],
    captured_cand_chunks: dict[tuple[int, int], tuple[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]],
    episodes: Sequence[Stage2Episode],
    tokenizer: Any,
    build_span_mask_fn: Any,
    max_chunk_tokens: int,
    k_rep_v: int,
    k_rep_up: int,
    device: torch.device,
    step_logit_records: Optional[list[tuple[int, dict[str, torch.Tensor]]]] = None,
    step_row_prov_records: Optional[list[tuple[int, dict[str, tuple[torch.Tensor, torch.Tensor]]]]] = None,
    use_logit_bce: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Supervised marginal cluster BCE for atomic replace on real updates + suppression loss on no-ops.

    When `use_logit_bce=True` and `step_logit_records` are supplied, uses FP32
    `F.binary_cross_entropy_with_logits` (bounded gradient <= 1.0, eliminating the 10^5
    probability-clamp spike) and aligns old rows via exact `slot_chunk_id`/`slot_orig_idx`
    provenance (working for arbitrary `old_ci`, not only `old_ci == new_ci - 1`).
    """
    zero = torch.zeros((), device=device, dtype=torch.float32)
    rep_terms: list[torch.Tensor] = []
    noop_terms: list[torch.Tensor] = []

    r_by_step = {c_idx: r_dict for c_idx, r_dict in step_r_mat_records}
    l_by_step = {c_idx: l_dict for c_idx, l_dict in (step_logit_records or ())}
    prov_by_step = {c_idx: p_dict for c_idx, p_dict in (step_row_prov_records or ())}

    for b_i, s2 in enumerate(episodes):
        spec = s2.update_spec
        if not spec:
            continue
        new_ci = int(spec["new_chunk_idx"])
        old_ci = int(spec["old_chunk_idx"])
        if new_ci not in r_by_step:
            continue
        r_dict = r_by_step[new_ci]
        l_dict = l_by_step.get(new_ci, {})
        p_dict = prov_by_step.get(new_ci, {})

        if bool(spec.get("is_noop", False)):
            if use_logit_bce and l_dict:
                for l_mat in l_dict.values():
                    col_l = l_mat[b_i].float().max(dim=-1).values
                    noop_terms.append(
                        F.binary_cross_entropy_with_logits(col_l, torch.zeros_like(col_l))
                    )
            else:
                for r_mat in r_dict.values():
                    noop_terms.append(r_mat[b_i].max(dim=-1).values.mean())
            continue

        old_key = (b_i, old_ci)
        new_key = (b_i, new_ci)
        if old_key not in captured_cand_chunks or new_key not in captured_cand_chunks:
            continue
        old_text, old_layers = captured_cand_chunks[old_key]
        new_text, new_layers = captured_cand_chunks[new_key]
        if not old_layers or not new_layers:
            continue

        pad_old = next(iter(old_layers.values()))[1].shape[-1]
        pad_new = next(iter(new_layers.values()))[1].shape[-1]
        m_old = build_span_mask_fn(
            tokenizer, old_text, [spec["updated_entity"], spec["updated_old_span"]], max_chunk_tokens, pad_old, device
        )
        # Never include old_span as positive new-span evidence (important for reversed_order!)
        m_new = build_span_mask_fn(
            tokenizer, new_text, [spec["updated_entity"], spec["updated_new_span"]], max_chunk_tokens, pad_new, device
        )
        if m_old.sum().item() <= 0.0 or m_new.sum().item() <= 0.0:
            continue

        for lname, r_mat in r_dict.items():
            if lname not in old_layers or lname not in new_layers:
                continue
            ak_new = new_layers[lname][1].detach()  # (Q_new, T_new)
            t_new_len = min(ak_new.shape[-1], m_new.shape[0])
            w_new = (ak_new[:, :t_new_len] * m_new[:t_new_len].unsqueeze(0)).sum(dim=-1)
            k_rep = min(k_rep_v if "v_proj" in lname else k_rep_up, w_new.shape[0])
            if w_new.max().item() <= 0.02:
                continue

            # Column marginal supervision: new slots attending to (ent, new_span) should match some old slot
            top_new_idx = torch.topk(w_new, k=k_rep).indices
            t_new = torch.zeros_like(w_new)
            t_new[top_new_idx] = (w_new[top_new_idx] > 0.02).float()
            if t_new.sum().item() <= 0.0:
                continue
            pos_mask = t_new > 0.5
            neg_mask = ~pos_mask

            if use_logit_bce and lname in l_dict:
                l_b = l_dict[lname][b_i].float()  # (R_old, Q_new)
                col_logit = l_b.max(dim=0).values
                pos_bce = F.binary_cross_entropy_with_logits(col_logit[pos_mask], torch.ones_like(col_logit[pos_mask]))
                neg_bce = (
                    F.binary_cross_entropy_with_logits(col_logit[neg_mask], torch.zeros_like(col_logit[neg_mask]))
                    if bool(neg_mask.any().item())
                    else zero
                )
                rep_terms.append(0.5 * (pos_bce + neg_bce))

                # Exact provenance-aligned row supervision for ANY old_ci!
                ak_old = old_layers[lname][1].detach()
                t_old_len = min(ak_old.shape[-1], m_old.shape[0])
                w_old_cand = (ak_old[:, :t_old_len] * m_old[:t_old_len].unsqueeze(0)).sum(dim=-1)
                if w_old_cand.max().item() > 0.02:
                    top_old_cand = torch.topk(w_old_cand, k=min(k_rep, w_old_cand.shape[0])).indices
                    t_old_cand = torch.zeros_like(w_old_cand)
                    t_old_cand[top_old_cand] = (w_old_cand[top_old_cand] > 0.02).float()
                    if lname in p_dict:
                        row_cid, row_oid = p_dict[lname]
                        rc_b = row_cid[b_i]
                        ro_b = row_oid[b_i].clamp(0, t_old_cand.shape[0] - 1)
                        t_row = torch.where(rc_b == old_ci, t_old_cand[ro_b], torch.zeros_like(rc_b, dtype=torch.float32))
                    elif old_ci == 0 and new_ci == 1 and l_b.shape[0] == t_old_cand.shape[0]:
                        t_row = t_old_cand
                    else:
                        t_row = None
                    if t_row is not None and bool((t_row > 0.5).any().item()):
                        row_logit = l_b.max(dim=1).values
                        op_m = t_row > 0.5
                        on_m = ~op_m
                        r_pos = F.binary_cross_entropy_with_logits(row_logit[op_m], torch.ones_like(row_logit[op_m]))
                        r_neg = (
                            F.binary_cross_entropy_with_logits(row_logit[on_m], torch.zeros_like(row_logit[on_m]))
                            if bool(on_m.any().item())
                            else zero
                        )
                        rep_terms.append(0.5 * (r_pos + r_neg))
            else:
                r_b = r_mat[b_i].clamp(1e-5, 1.0 - 1e-5)  # (R_old, Q_new)
                col_prob = r_b.max(dim=0).values  # (Q_new,)
                pos_bce = -torch.log(col_prob[pos_mask]).mean()
                neg_bce = -torch.log(1.0 - col_prob[neg_mask]).mean() if bool(neg_mask.any().item()) else zero
                rep_terms.append(0.5 * (pos_bce + neg_bce))

                # Legacy row supervision (preserved when use_logit_bce=False)
                if old_ci == new_ci - 1 and r_b.shape[0] == old_layers[lname][1].shape[0]:
                    ak_old = old_layers[lname][1].detach()
                    t_old_len = min(ak_old.shape[-1], m_old.shape[0])
                    w_old = (ak_old[:, :t_old_len] * m_old[:t_old_len].unsqueeze(0)).sum(dim=-1)
                    if w_old.max().item() > 0.02:
                        top_old_idx = torch.topk(w_old, k=min(k_rep, w_old.shape[0])).indices
                        t_old = torch.zeros_like(w_old)
                        t_old[top_old_idx] = (w_old[top_old_idx] > 0.02).float()
                        row_prob = r_b.max(dim=1).values
                        op_m = t_old > 0.5
                        on_m = ~op_m
                        r_pos = -torch.log(row_prob[op_m]).mean()
                        r_neg = -torch.log(1.0 - row_prob[on_m]).mean() if bool(on_m.any().item()) else zero
                        rep_terms.append(0.5 * (r_pos + r_neg))

    l_rep = torch.stack(rep_terms).mean() if rep_terms else zero
    l_noop = torch.stack(noop_terms).mean() if noop_terms else zero
    return l_rep, l_noop


def compute_match_loss_s2b(
    captured_cand_chunks: dict[tuple[int, int], tuple[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]],
    unrelated_e_protos: dict[str, list[torch.Tensor]],
    episodes: Sequence[Stage2Episode],
    tokenizer: Any,
    build_span_mask_fn: Any,
    pool_proto_fn: Any,
    max_chunk_tokens: int,
    device: torch.device,
    tau_match: float = 0.10,
) -> torch.Tensor:
    """Symmetric InfoNCE with hard negatives: same-entity diff-attr + other-entity + unrelated SQuAD."""
    losses: list[torch.Tensor] = []
    for b_i, s2 in enumerate(episodes):
        spec = s2.update_spec
        if not spec:
            continue
        old_key = (b_i, int(spec["old_chunk_idx"]))
        new_key = (b_i, int(spec["new_chunk_idx"]))
        if old_key not in captured_cand_chunks or new_key not in captured_cand_chunks:
            continue
        old_text, old_layers = captured_cand_chunks[old_key]
        new_text, new_layers = captured_cand_chunks[new_key]
        if not old_layers or not new_layers:
            continue

        pad_old = next(iter(old_layers.values()))[1].shape[-1]
        pad_new = next(iter(new_layers.values()))[1].shape[-1]
        m_old_upd = build_span_mask_fn(
            tokenizer, old_text, [spec["updated_entity"], spec["updated_old_span"]], max_chunk_tokens, pad_old, device
        )
        m_new_upd = build_span_mask_fn(
            tokenizer, new_text, [spec["updated_entity"], spec["updated_new_span"]], max_chunk_tokens, pad_new, device
        )
        same_ent_spans = spec.get("same_entity_unchanged_spans") or []
        other_ent_spans = spec.get("other_entity_spans") or spec.get("unchanged_spans") or []

        same_masks_old = [build_span_mask_fn(tokenizer, old_text, [sp], max_chunk_tokens, pad_old, device) for sp in same_ent_spans]
        other_masks_old = [build_span_mask_fn(tokenizer, old_text, [sp], max_chunk_tokens, pad_old, device) for sp in other_ent_spans]

        ep_layer_losses: list[torch.Tensor] = []
        for lname in old_layers.keys():
            e_old, ak_old = old_layers[lname]
            e_new, ak_new = new_layers[lname]
            p_old = pool_proto_fn(e_old, ak_old, m_old_upd)
            p_new = pool_proto_fn(e_new, ak_new, m_new_upd)
            if p_old is None or p_new is None:
                continue
            negs: list[torch.Tensor] = []
            for nm in same_masks_old:
                pn = pool_proto_fn(e_old, ak_old, nm)
                if pn is not None:
                    negs.append(pn)
            for nm in other_masks_old:
                pn = pool_proto_fn(e_old, ak_old, nm)
                if pn is not None:
                    negs.append(pn)
            # Add up to 2 unrelated SQuAD chunk prototypes from the batch
            unrel_list = unrelated_e_protos.get(lname, [])
            for up in unrel_list[:2]:
                negs.append(up)
            if not negs:
                continue
            neg_mat = torch.stack(negs, dim=0)
            l1 = F.cross_entropy(
                (torch.matmul(torch.cat([p_new.unsqueeze(0), neg_mat], dim=0), p_old) / tau_match).unsqueeze(0),
                torch.zeros(1, dtype=torch.long, device=device),
            )
            l2 = F.cross_entropy(
                (torch.matmul(torch.cat([p_old.unsqueeze(0), neg_mat], dim=0), p_new) / tau_match).unsqueeze(0),
                torch.zeros(1, dtype=torch.long, device=device),
            )
            ep_layer_losses.append(0.5 * (l1 + l2))
        if ep_layer_losses:
            losses.append(torch.stack(ep_layer_losses).mean())

    if not losses:
        return torch.zeros((), device=device, dtype=torch.float32)
    return torch.stack(losses).mean()


def compute_thin_memory_loss(
    dcm: Any,
    tokenizer: Any,
    episodes: Sequence[Stage2Episode],
    max_chunk_tokens: int,
    max_query_tokens: int,
    enable_thinking: bool,
    rng: random.Random,
    device: torch.device,
) -> torch.Tensor:
    """L_thin = CE(M_thin) + KL(sg(p_solo) || p_thin) under 4V+1Up (50%), 8V+2Up (30%), 16V+4Up (20%)."""
    # Collect candidate (chunk_text, qa) pairs from single chunks in this batch
    cand_pairs: list[tuple[str, EpisodeQA]] = []
    for s2 in episodes:
        for qa in s2.episode.final_qas:
            if 0 <= qa.source_chunk < len(s2.episode.chunks) and qa.task_type not in {"update_new", "update_noop"}:
                cand_pairs.append((s2.episode.chunks[qa.source_chunk], qa))
    if not cand_pairs:
        return torch.zeros((), device=device, dtype=torch.float32)

    # Pick 1 chunk (and up to 2 QAs from that chunk if available)
    c_text, picked_qa = rng.choice(cand_pairs)
    same_chunk_qas = [qa for txt, qa in cand_pairs if txt == c_text][:2]

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_default = EXTRACTIVE_SYSTEM_PROMPTS[0]

    c_ids_list = [tokenizer.encode(c_text, add_special_tokens=False)[:max_chunk_tokens] or [pad_id]]
    c_ids, c_mask = _pad_seqs(c_ids_list, pad_id)
    mem_solo = dcm.write_memory(c_ids.to(device), c_mask.to(device), prev_memory=None)

    # Sample thin budget without seeing the question: 50% 4V+1Up, 30% 8V+2Up, 20% 16V+4Up
    r = rng.random()
    if r < 0.50:
        r_v, r_up = 4, 1
    elif r < 0.80:
        r_v, r_up = 8, 2
    else:
        r_v, r_up = 16, 4

    mem_thin = dcm.writer.select_thin_memory(mem_solo, r_v=r_v, r_up=r_up)

    seqs, lbls = [], []
    for qa in same_chunk_qas:
        ans_ids = tokenizer.encode(qa.answer.strip(), add_special_tokens=False)
        if eos_id is not None:
            ans_ids = ans_ids + [eos_id]
        if not ans_ids:
            continue
        p_str = format_chat_prompt(
            tokenizer,
            f"Question:\n{qa.question}",
            enable_thinking=enable_thinking,
            system_prompt=qa.system_prompt or sys_default,
        )
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        p_ids = p_ids[-max(1, max_query_tokens - len(ans_ids)) :]
        seqs.append(p_ids + ans_ids)
        lbls.append([-100] * len(p_ids) + ans_ids)
    if not seqs:
        return torch.zeros((), device=device, dtype=torch.float32)

    q_ids, q_mask = _pad_seqs(seqs, pad_id)
    q_lab, _ = _pad_seqs(lbls, -100)
    q_ids_d, q_mask_d = q_ids.to(device), q_mask.to(device)
    vm = q_lab[:, 1:].to(device) != -100
    if not bool(vm.any().item()):
        return torch.zeros((), device=device, dtype=torch.float32)

    mem_solo_rep = mem_solo.repeat_interleave(len(seqs))
    mem_thin_rep = mem_thin.repeat_interleave(len(seqs))

    with torch.no_grad():
        solo_logits = dcm.forward_student(q_ids_d, q_mask_d, mem_solo_rep, enable_static=False)
        solo_valid = solo_logits[:, :-1, :][vm].float()
        top_vals, top_idx = torch.topk(solo_valid, k=min(64, solo_valid.shape[-1]), dim=-1)

    thin_logits = dcm.forward_student(q_ids_d, q_mask_d, mem_thin_rep, enable_static=False)
    thin_valid = thin_logits[:, :-1, :][vm].float()
    targets = q_lab[:, 1:].to(device)[vm]

    ce_loss = F.cross_entropy(thin_valid, targets)
    thin_top = torch.gather(thin_valid, dim=-1, index=top_idx)
    kl_loss = F.kl_div(
        F.log_softmax(thin_top, dim=-1),
        F.softmax(top_vals, dim=-1),
        reduction="batchmean",
    )
    return ce_loss + kl_loss
