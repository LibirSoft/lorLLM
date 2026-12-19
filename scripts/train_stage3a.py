"""Stage 3A Trainer: Goal-Conditioned Working Memory on `agent_ledger_v1` + Stage 2B Replay.

Supports both:
  - Control (`S3A_stab`): B5 warm-start + 5 stability fixes (logit-space replace BCE with exact
    slot provenance, bounded tau<=20, fixed T=0.15, segmented bptt_k=4, per-group grad clip),
    NO write gate / NO pin partition.
  - Main (`S3A_full`): `S3A_stab` + goal-prefix encoding + SKIP/FREE/PIN write gate + V+Up
    protected pin partition (16V + 4Up pinned, 16V + 4Up working; exact 5.250 MiB!) +
    note-dropout synergy training.

Training uses ONLY N=8 and N=16 (`train` split, disjoint entities & phrasings).
N=32 and N=64 are strictly held out for length-extrapolation evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from dcm.config import ExperimentConfig, load_config
from dcm.data.agent_ledger import (
    AGENT_SYSTEM_PROMPT,
    AgentLedgerEpisode,
    AgentLedgerGenerator,
    build_locked_agent_ledger_manifest,
)
from dcm.data.natural_episodes import SquadMultiChunkSource
from dcm.data.stage2_episodes import Stage2EpisodeSampler
from dcm.data.synthetic import format_chat_prompt
from dcm.dynamic_lora import DynamicLayerState, DynamicMemoryState
from dcm.model import DCMModel, load_base_model_and_tokenizer
from dcm.stage2b_losses import compute_orth_loss_s2b, compute_replace_and_noop_loss
from scripts.eval_agent_ledger import (
    aggregate_agent_results,
    build_oracle_note,
    encode_dcm_episodes_batched,
    score_act_arg,
    score_act_choice_circular,
    _build_reader_context,
)
from scripts.xray_stage2 import _build_span_token_mask as build_span_token_mask, _tokenize_chunks


WRITE_LABEL_TO_ID = {"SKIP": 0, "FREE": 1, "PIN": 2}
LETTERS = ("A", "B", "C", "D")


def _detach_memory_keep_prov(mem: DynamicMemoryState) -> DynamicMemoryState:
    return DynamicMemoryState(
        layers={
            k: DynamicLayerState(
                B=v.B.detach() if v.B is not None else None,
                A=v.A.detach() if v.A is not None else None,
                K_bank=v.K_bank.detach() if v.K_bank is not None else None,
                V_raw=v.V_raw.detach() if v.V_raw is not None else None,
                slot_chunk_id=v.slot_chunk_id.detach() if v.slot_chunk_id is not None else None,
                slot_orig_idx=v.slot_orig_idx.detach() if v.slot_orig_idx is not None else None,
            )
            for k, v in mem.layers.items()
        }
    )


def _ste_bf16_roundtrip(mem: DynamicMemoryState) -> DynamicMemoryState:
    """Straight-through BF16 round-trip on persistent (K_bank, V_raw) to match strict BF16 eval."""
    out = {}
    for k, v in mem.layers.items():
        kb = v.K_bank
        vr = v.V_raw
        if kb is not None:
            kb_q = kb.to(torch.bfloat16).float()
            kb = kb + (kb_q - kb).detach()
        if vr is not None:
            vr_q = vr.to(torch.bfloat16).float()
            vr = vr + (vr_q - vr).detach()
        out[k] = DynamicLayerState(
            B=v.B,
            A=v.A,
            K_bank=kb,
            V_raw=vr,
            slot_chunk_id=v.slot_chunk_id,
            slot_orig_idx=v.slot_orig_idx,
        )
    return DynamicMemoryState(layers=out)


def _build_corrupted_partial_note(ep: AgentLedgerEpisode, rng: random.Random) -> str:
    """Simulate a realistic lossy/drifted agent note (drops 2-3 keys or keeps 1 stale value)
    so `Note + DCM` learns to rely on DCM to complete & correct the visible note."""
    items = list(ep.final_state.items())
    rng.shuffle(items)
    keep_n = rng.randint(2, max(2, len(items) - 2))
    kept = dict(items[:keep_n])
    # With 70% probability, corrupt one kept key with its stale initial value if it was updated
    if rng.random() < 0.70:
        for k, v0 in ep.initial_constraints.items():
            if k in kept and kept[k] != v0:
                kept[k] = v0
                break
    lines = [f"Active task note for {ep.project_name}:"]
    for k, v in kept.items():
        lines.append(f"- {k}: {v}")
    return "\n".join(lines)


def _tokenize_goal_left_padded(
    goals: list[str], tokenizer: Any, max_tokens: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        enc = tokenizer(
            [f"Goal: {g}\n" for g in goals],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_tokens,
        )
        return enc["input_ids"].to(device), enc["attention_mask"].to(device)
    finally:
        tokenizer.padding_side = orig_side


def _forward_last_hidden(
    dcm: DCMModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    memory: Optional[DynamicMemoryState] = None,
) -> Optional[torch.Tensor]:
    """Run backbone without lm_head to avoid huge [B, L, vocab] logit allocations."""
    backbone = getattr(dcm.base_model, "model", None)
    lm_head = getattr(dcm.base_model, "lm_head", None)
    if backbone is None or lm_head is None:
        return None
    if memory is None:
        with torch.no_grad(), dcm.manager.base_only():
            return backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    with dcm.manager.with_memory(memory):
        return backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state


def _compute_arg_kd_lm_loss(
    dcm: DCMModel,
    tokenizer: Any,
    student_prompt: str,
    teacher_prompt: str,
    gold_answer: str,
    mem: DynamicMemoryState,
    device: torch.device,
    stale_answer: Optional[str] = None,
    poison_answer: Optional[str] = None,
    kd_top_k: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher-forced CE + Top-K KD on short ACT_ARG answer tokens + first-diverging-token stale/poison margin."""
    ans_ids = tokenizer.encode(gold_answer, add_special_tokens=False)
    if not ans_ids:
        z = torch.zeros((), device=device, dtype=torch.float32)
        return z, z
    eos_id = tokenizer.eos_token_id
    ans_with_eos = ans_ids + ([eos_id] if eos_id is not None else [])

    s_p_ids = tokenizer.encode(student_prompt, add_special_tokens=False)
    t_p_ids = tokenizer.encode(teacher_prompt, add_special_tokens=False)
    s_full = torch.tensor([s_p_ids + ans_with_eos], device=device, dtype=torch.long)
    t_full = torch.tensor([t_p_ids + ans_with_eos], device=device, dtype=torch.long)
    s_mask = torch.ones_like(s_full)
    t_mask = torch.ones_like(t_full)

    n_ans = len(ans_with_eos)
    s_start = len(s_p_ids) - 1
    t_start = len(t_p_ids) - 1

    t_hid = _forward_last_hidden(dcm, t_full, t_mask, memory=None)
    if t_hid is not None:
        with torch.no_grad():
            t_logits = dcm.base_model.lm_head(t_hid[0, t_start : t_start + n_ans]).float()
    else:
        with torch.no_grad(), dcm.manager.base_only():
            t_out = dcm.base_model(input_ids=t_full, attention_mask=t_mask, use_cache=False)
            t_logits = t_out.logits[0, t_start : t_start + n_ans].float()

    s_hid = _forward_last_hidden(dcm, s_full, s_mask, memory=mem)
    if s_hid is not None:
        s_logits = dcm.base_model.lm_head(s_hid[0, s_start : s_start + n_ans]).float()
    else:
        s_out = dcm.forward_with_memory(input_ids=s_full, attention_mask=s_mask, memory=mem)
        s_logits = s_out.logits[0, s_start : s_start + n_ans].float()

    targets = torch.tensor(ans_with_eos, device=device, dtype=torch.long)
    l_lm = F.cross_entropy(s_logits, targets)

    top_vals, top_idx = torch.topk(t_logits, k=min(kd_top_k, t_logits.shape[-1]), dim=-1)
    t_probs = F.softmax(top_vals, dim=-1)
    s_top_lp = F.log_softmax(s_logits, dim=-1).gather(-1, top_idx)
    l_kd = -(t_probs * (s_top_lp - F.log_softmax(top_vals, dim=-1))).sum(dim=-1).mean()

    margin_terms: list[torch.Tensor] = []
    for bad_ans in (stale_answer, poison_answer):
        if not bad_ans:
            continue
        bad_ids = tokenizer.encode(bad_ans, add_special_tokens=False)
        # Find FIRST diverging token index so shared prefixes (eu-*, feat/*) still get margin supervision!
        div_i = None
        for d in range(min(len(bad_ids), len(ans_ids))):
            if bad_ids[d] != ans_ids[d]:
                div_i = d
                break
        if div_i is not None:
            margin_terms.append(F.relu(0.5 + s_logits[div_i, bad_ids[div_i]] - s_logits[div_i, ans_ids[div_i]]))
    l_bad = torch.stack(margin_terms).mean() if margin_terms else torch.zeros((), device=device, dtype=torch.float32)
    return 0.5 * l_lm + 0.5 * l_kd, l_bad


def _run_agent_ledger_episode_loss(
    dcm: DCMModel,
    tokenizer: Any,
    ep: AgentLedgerEpisode,
    device: torch.device,
    rng: random.Random,
    letter_ids: list[int],
    use_stage3a_gate: bool,
    bptt_k: int,
    tf_prob: float,
    note_dropout_prob: float,
    bf16_roundtrip: bool,
    lambda_gate: float,
    lambda_replace: float,
    lambda_orth: float,
    lambda_margin: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    g_ids, g_mask = (None, None)
    if use_stage3a_gate:
        g_ids, g_mask = _tokenize_goal_left_padded([ep.goal], tokenizer, 64, device)

    mem: Optional[DynamicMemoryState] = None
    ep_gate_logits: list[torch.Tensor] = []
    ep_gate_targets: list[torch.Tensor] = []
    gate_correct = 0
    gate_total = 0
    gate_hits = {"SKIP": [0, 0], "FREE": [0, 0], "PIN": [0, 0]}
    rep_losses: list[torch.Tensor] = []
    captured_cands: dict[int, tuple[str, dict[str, torch.Tensor]]] = {}
    active_writes = 0
    gate_weights = torch.tensor([1.0, 2.5, 3.0], device=device, dtype=torch.float32)

    # Identify update step and its superseded step (for logit-space replace supervision)
    upd_step_idx = -1
    upd_old_step_idx = 0
    upd_key_val_old = ""
    upd_key_val_new = ""
    for ev in ep.events:
        if ev.kind == "update":
            upd_step_idx = ev.step
            upd_key_val_new = ev.value
            upd_key_val_old = ep.initial_constraints.get(ev.key, "")
            break

    n_hist = len(ep.steps) - 2
    for s_idx, step in enumerate(ep.steps[:n_hist]):
        c_ids, c_mask = _tokenize_chunks([step.text], tokenizer, 256, device)
        target_id = WRITE_LABEL_TO_ID[step.write_label]
        target_t = torch.tensor([target_id], device=device, dtype=torch.long)

        # Scheduled teacher forcing on write_mode_override (Step 0 is always initialized from kickoff)
        wm_ov: Optional[torch.Tensor] = None
        if use_stage3a_gate:
            if s_idx == 0 or rng.random() < tf_prob:
                wm_ov = target_t

        # Smart segmented TBPTT: detach ONLY right before an incoming write if seg_writes >= bptt_k,
        # so trailing SKIP steps NEVER zero out the live autograd graph of K_bank/V_raw!
        if mem is not None and bptt_k > 0 and active_writes >= bptt_k:
            will_write = (not use_stage3a_gate) or (wm_ov is not None and int(wm_ov[0].item()) != 0)
            if will_write:
                mem = _detach_memory_keep_prov(mem)
                active_writes = 0

        mem = dcm.write_memory(
            c_ids,
            c_mask,
            prev_memory=mem,
            goal_input_ids=g_ids,
            goal_attention_mask=g_mask,
            chunk_idx=s_idx,
            write_mode_override=wm_ov,
        )

        if use_stage3a_gate and mem.write_gate_logits is not None:
            ep_gate_logits.append(mem.write_gate_logits)
            ep_gate_targets.append(target_t)
            pred_id = int(mem.write_gate_logits.argmax(dim=-1)[0].item())
            gate_total += 1
            gate_hits[step.write_label][1] += 1
            if pred_id == target_id:
                gate_correct += 1
                gate_hits[step.write_label][0] += 1

        # Capture attention masks on step 0 and update step for exact logit-space replace supervision
        if s_idx == upd_old_step_idx or s_idx == upd_step_idx:
            captured_cands[s_idx] = (
                step.text,
                {lname: st.cand_alpha_key[0].detach() for lname, st in mem.layers.items() if st.cand_alpha_key is not None},
            )

        # FP32 logit-space replace supervision on the legitimate update step (strictly inside active partition!)
        cur_wm = int(mem.write_mode[0].item()) if (use_stage3a_gate and mem.write_mode is not None) else 1
        if s_idx == upd_step_idx and lambda_replace > 0.0 and upd_old_step_idx in captured_cands and cur_wm != 0:
            old_txt, old_ak_map = captured_cands[upd_old_step_idx]
            new_txt, new_ak_map = captured_cands[upd_step_idx]
            if old_ak_map and new_ak_map:
                pad_old = next(iter(old_ak_map.values())).shape[-1]
                pad_new = next(iter(new_ak_map.values())).shape[-1]
                m_old = build_span_token_mask(tokenizer, old_txt, [ep.project_name, upd_key_val_old], 256, pad_old, device)
                m_new = build_span_token_mask(tokenizer, new_txt, [ep.project_name, upd_key_val_new], 256, pad_new, device)
                if m_old.sum().item() > 0.0 and m_new.sum().item() > 0.0:
                    for lname, st in mem.layers.items():
                        if st.replace_logit_mat is None or lname not in new_ak_map or lname not in old_ak_map:
                            continue
                        l_full = st.replace_logit_mat[0].float()
                        if use_stage3a_gate:
                            pin_q = min(
                                dcm.writer.stage3a_pin_quota_v if "v_proj" in lname else dcm.writer.stage3a_pin_quota_up,
                                max(1, l_full.shape[0] - 1),
                            )
                            act_sl = slice(0, pin_q) if cur_wm == 2 else slice(pin_q, None)
                        else:
                            act_sl = slice(None)
                        l_b = l_full[act_sl]
                        if l_b.shape[0] == 0:
                            continue

                        ak_n = new_ak_map[lname]
                        tn = min(ak_n.shape[-1], m_new.shape[0])
                        wn = (ak_n[:, :tn] * m_new[:tn].unsqueeze(0)).sum(dim=-1)
                        if wn.max().item() <= 0.02:
                            continue
                        k_rep = min(4 if "v_proj" in lname else 2, wn.shape[0])
                        top_n = torch.topk(wn, k=k_rep).indices
                        t_n = torch.zeros_like(wn)
                        t_n[top_n] = (wn[top_n] > 0.02).float()
                        pos_m = t_n > 0.5
                        neg_m = ~pos_m
                        col_l = l_b.max(dim=0).values
                        c_pos = F.binary_cross_entropy_with_logits(col_l[pos_m], torch.ones_like(col_l[pos_m]))
                        c_neg = (
                            F.binary_cross_entropy_with_logits(col_l[neg_m], torch.zeros_like(col_l[neg_m]))
                            if bool(neg_m.any().item())
                            else torch.zeros((), device=device)
                        )
                        rep_losses.append(0.5 * (c_pos + c_neg))

                        # Exact provenance-aligned row supervision restricted strictly to active partition!
                        if st.prev_slot_chunk_id is not None and st.prev_slot_orig_idx is not None:
                            ak_o = old_ak_map[lname]
                            to = min(ak_o.shape[-1], m_old.shape[0])
                            wo = (ak_o[:, :to] * m_old[:to].unsqueeze(0)).sum(dim=-1)
                            if wo.max().item() > 0.02:
                                top_o = torch.topk(wo, k=min(k_rep, wo.shape[0])).indices
                                t_o_cand = torch.zeros_like(wo)
                                t_o_cand[top_o] = (wo[top_o] > 0.02).float()
                                rcid = st.prev_slot_chunk_id[0][act_sl]
                                roid = st.prev_slot_orig_idx[0][act_sl].clamp(0, t_o_cand.shape[0] - 1)
                                t_row = torch.where(rcid == upd_old_step_idx, t_o_cand[roid], torch.zeros_like(rcid, dtype=torch.float32))
                                if bool((t_row > 0.5).any().item()):
                                    row_l = l_b.max(dim=1).values
                                    op = t_row > 0.5
                                    on = ~op
                                    r_pos = F.binary_cross_entropy_with_logits(row_l[op], torch.ones_like(row_l[op]))
                                    r_neg = (
                                        F.binary_cross_entropy_with_logits(row_l[on], torch.zeros_like(row_l[on]))
                                        if bool(on.any().item())
                                        else torch.zeros((), device=device)
                                    )
                                    rep_losses.append(0.5 * (r_pos + r_neg))

        # Suppress false-positive replace on ALL non-update active writes (poison + benign FREE details!)
        if s_idx > 0 and s_idx != upd_step_idx and lambda_replace > 0.0 and cur_wm != 0:
            for lname, st in mem.layers.items():
                if st.replace_logit_mat is not None:
                    l_full = st.replace_logit_mat[0].float()
                    if use_stage3a_gate:
                        pin_q = min(
                            dcm.writer.stage3a_pin_quota_v if "v_proj" in lname else dcm.writer.stage3a_pin_quota_up,
                            max(1, l_full.shape[0] - 1),
                        )
                        act_sl = slice(0, pin_q) if cur_wm == 2 else slice(pin_q, None)
                    else:
                        act_sl = slice(None)
                    col_l = l_full[act_sl].max(dim=-1).values
                    valid_r = col_l > -19.5
                    if bool(valid_r.any().item()):
                        rep_losses.append(0.25 * F.binary_cross_entropy_with_logits(col_l[valid_r], torch.zeros_like(col_l[valid_r])))

        did_write = (not use_stage3a_gate) or (mem.write_mode is not None and int(mem.write_mode[0].item()) != 0)
        if did_write:
            active_writes += 1

    assert mem is not None
    if bf16_roundtrip:
        mem = _ste_bf16_roundtrip(mem)
        # Re-derive A, B from BF16-rounded K_bank, V_raw so reader sees exact BF16 read views
        mem = dcm.writer.derive_memory_read_views(mem)

    l_orth_v, l_orth_up = compute_orth_loss_s2b(mem, 0.35, 0.40, device)
    l_orth = 0.5 * l_orth_v + 0.5 * l_orth_up

    # Note-dropout: note_dropout_prob fraction pure DCM (no note), remainder corrupted partial note + DCM
    use_partial_note = note_dropout_prob < 1.0 and rng.random() < (1.0 - note_dropout_prob)
    student_extra = _build_corrupted_partial_note(ep, rng) if use_partial_note else ""
    student_ctx = _build_reader_context(ep, student_extra, last_k_steps=2)
    teacher_ctx = _build_reader_context(ep, build_oracle_note(ep), last_k_steps=2)

    choice_losses: list[torch.Tensor] = []
    arg_losses: list[torch.Tensor] = []
    margin_losses: list[torch.Tensor] = []

    for probe in ep.probes:
        if probe.kind == "ACT_CHOICE":
            assert probe.options is not None and probe.option_roles is not None
            perm = list(range(4))
            rng.shuffle(perm)
            opts = [probe.options[i] for i in perm]
            roles = [probe.option_roles[i] for i in perm]
            gold_i = roles.index("gold")
            opt_lines = "\n".join(f"{LETTERS[i]}. {opts[i]}" for i in range(4))

            s_umsg = f"{student_ctx}\n\nTask: {probe.prompt}\n{opt_lines}\nReply with a single letter (A, B, C, or D)."
            t_umsg = f"{teacher_ctx}\n\nTask: {probe.prompt}\n{opt_lines}\nReply with a single letter (A, B, C, or D)."
            s_p = format_chat_prompt(tokenizer, s_umsg, enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT)
            t_p = format_chat_prompt(tokenizer, t_umsg, enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT)

            s_enc = tokenizer(s_p, return_tensors="pt", truncation=True, max_length=1280).to(device)
            t_enc = tokenizer(t_p, return_tensors="pt", truncation=True, max_length=1280).to(device)
            t_hid = _forward_last_hidden(dcm, t_enc["input_ids"], t_enc["attention_mask"], memory=None)
            if t_hid is not None:
                with torch.no_grad():
                    t_ll = dcm.base_model.lm_head(t_hid[0, -1]).float()[letter_ids]
            else:
                with torch.no_grad(), dcm.manager.base_only():
                    t_out = dcm.base_model(input_ids=t_enc["input_ids"], attention_mask=t_enc["attention_mask"], use_cache=False)
                    t_ll = t_out.logits[0, -1, letter_ids].float()
            s_hid = _forward_last_hidden(dcm, s_enc["input_ids"], s_enc["attention_mask"], memory=mem)
            if s_hid is not None:
                s_ll = dcm.base_model.lm_head(s_hid[0, -1]).float()[letter_ids]
            else:
                s_out = dcm.forward_with_memory(input_ids=s_enc["input_ids"], attention_mask=s_enc["attention_mask"], memory=mem)
                s_ll = s_out.logits[0, -1, letter_ids].float()

            l_ce = F.cross_entropy(s_ll.unsqueeze(0), torch.tensor([gold_i], device=device))
            # P1-1: Never distill from a poison-fooled teacher (zero KD if teacher argmax != gold)
            if int(t_ll.argmax().item()) == gold_i:
                l_kd = F.kl_div(F.log_softmax(s_ll, dim=-1), F.softmax(t_ll, dim=-1), reduction="sum")
                choice_losses.append(0.6 * l_ce + 0.4 * l_kd)
            else:
                choice_losses.append(l_ce)

            bad_idxs = [i for i, r in enumerate(roles) if r in ("stale", "poison")]
            if bad_idxs:
                worst_bad = s_ll[bad_idxs].max()
                margin_losses.append(F.relu(0.75 + worst_bad - s_ll[gold_i]))
        else:
            s_p = format_chat_prompt(
                tokenizer, f"{student_ctx}\n\nQuestion: {probe.prompt}", enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT
            )
            t_p = format_chat_prompt(
                tokenizer, f"{teacher_ctx}\n\nQuestion: {probe.prompt}", enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT
            )
            l_arg, l_st = _compute_arg_kd_lm_loss(
                dcm, tokenizer, s_p, t_p, probe.gold, mem, device,
                stale_answer=probe.stale, poison_answer=probe.poison,
            )
            arg_losses.append(l_arg)
            if l_st.item() > 0.0:
                margin_losses.append(l_st)

    l_choice = torch.stack(choice_losses).mean() if choice_losses else torch.zeros((), device=device)
    l_arg_mean = torch.stack(arg_losses).mean() if arg_losses else torch.zeros((), device=device)
    l_margin = torch.stack(margin_losses).mean() if margin_losses else torch.zeros((), device=device)
    # P0-B: Single episode-level weighted CE so class weights [1, 2.5, 3] do NOT cancel out!
    if ep_gate_logits:
        l_gate = F.cross_entropy(
            torch.cat(ep_gate_logits, dim=0),
            torch.cat(ep_gate_targets, dim=0),
            weight=gate_weights,
        )
    else:
        l_gate = torch.zeros((), device=device)
    l_rep = torch.stack(rep_losses).mean() if rep_losses else torch.zeros((), device=device)

    # Diagnostic: track cid=0 survival in PIN vs WRK slots
    pin_c0_vals, wrk_c0_vals = [], []
    for lname, st in mem.layers.items():
        if st.slot_chunk_id is not None:
            rc = st.slot_chunk_id[0]
            pq = min(
                dcm.writer.stage3a_pin_quota_v if "v_proj" in lname else dcm.writer.stage3a_pin_quota_up,
                max(1, rc.shape[0] - 1),
            )
            pin_c0_vals.append(float((rc[:pq] == 0).float().mean().item()))
            wrk_c0_vals.append(float((rc[pq:] == 0).float().mean().item()))

    total = (
        l_choice
        + l_arg_mean
        + lambda_margin * l_margin
        + lambda_gate * l_gate
        + lambda_replace * l_rep
        + lambda_orth * l_orth
    )
    stats = {
        "l_choice": float(l_choice.detach().item()),
        "l_arg": float(l_arg_mean.detach().item()),
        "l_margin": float(l_margin.detach().item()),
        "l_gate": float(l_gate.detach().item()),
        "l_rep": float(l_rep.detach().item()),
        "l_orth": float(l_orth.detach().item()),
        "gate_acc": gate_correct / max(1, gate_total),
        "skip_rec": gate_hits["SKIP"][0] / max(1, gate_hits["SKIP"][1]),
        "free_rec": gate_hits["FREE"][0] / max(1, gate_hits["FREE"][1]),
        "pin_rec": gate_hits["PIN"][0] / max(1, gate_hits["PIN"][1]),
        "pin_c0_surv": sum(pin_c0_vals) / max(1, len(pin_c0_vals)),
        "wrk_c0_surv": sum(wrk_c0_vals) / max(1, len(wrk_c0_vals)),
    }
    return total, stats


def _select_mem_rows(mem: DynamicMemoryState, row_indices: list[int], device: torch.device) -> DynamicMemoryState:
    idx_t = torch.tensor(row_indices, device=device, dtype=torch.long)
    return DynamicMemoryState(
        layers={
            k: DynamicLayerState(
                B=v.B.index_select(0, idx_t) if v.B is not None else None,
                A=v.A.index_select(0, idx_t) if v.A is not None else None,
            )
            for k, v in mem.layers.items()
        }
    )


def _compute_arg_kd_lm_loss_batched(
    dcm: DCMModel,
    tokenizer: Any,
    student_prompts: list[str],
    teacher_prompts: list[str],
    gold_answers: list[str],
    ep_indices: list[int],
    mem: DynamicMemoryState,
    device: torch.device,
    stale_answers: Optional[list[Optional[str]]] = None,
    poison_answers: Optional[list[Optional[str]]] = None,
    kd_top_k: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched teacher-forced CE + Top-K KD across multiple ACT_ARG / QA probes in ONE forward pass."""
    zero = torch.zeros((), device=device, dtype=torch.float32)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos_id or 0)

    s_seqs, t_seqs, s_starts, t_starts, ans_lists, valid_rows = [], [], [], [], [], []
    for i, (sp, tp, ga) in enumerate(zip(student_prompts, teacher_prompts, gold_answers)):
        a_ids = tokenizer.encode(ga, add_special_tokens=False)
        if not a_ids:
            continue
        a_eos = a_ids + ([eos_id] if eos_id is not None else [])
        sp_ids = tokenizer.encode(sp, add_special_tokens=False)
        tp_ids = tokenizer.encode(tp, add_special_tokens=False)
        s_seqs.append(sp_ids + a_eos)
        t_seqs.append(tp_ids + a_eos)
        s_starts.append(len(sp_ids) - 1)
        t_starts.append(len(tp_ids) - 1)
        ans_lists.append((a_ids, a_eos))
        valid_rows.append(i)

    if not valid_rows:
        return zero, zero

    def _pad_batch(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        ml = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), ml), pad_id, device=device, dtype=torch.long)
        msk = torch.zeros((len(seqs), ml), device=device, dtype=torch.long)
        for ri, x in enumerate(seqs):
            ids[ri, : len(x)] = torch.tensor(x, device=device, dtype=torch.long)
            msk[ri, : len(x)] = 1
        return ids, msk

    s_ids, s_msk = _pad_batch(s_seqs)
    t_ids, t_msk = _pad_batch(t_seqs)
    mem_b = _select_mem_rows(mem, [ep_indices[i] for i in valid_rows], device)

    t_hid_all = _forward_last_hidden(dcm, t_ids, t_msk, memory=None)
    s_hid_all = _forward_last_hidden(dcm, s_ids, s_msk, memory=mem_b)
    if t_hid_all is None or s_hid_all is None:
        with torch.no_grad(), dcm.manager.base_only():
            t_logits_all = dcm.base_model(input_ids=t_ids, attention_mask=t_msk, use_cache=False).logits
        s_logits_all = dcm.forward_with_memory(input_ids=s_ids, attention_mask=s_msk, memory=mem_b).logits
    else:
        t_logits_all = None
        s_logits_all = None

    arg_terms: list[torch.Tensor] = []
    margin_terms: list[torch.Tensor] = []
    for bi, orig_i in enumerate(valid_rows):
        a_ids, a_eos = ans_lists[bi]
        n_a = len(a_eos)
        if t_hid_all is not None and s_hid_all is not None:
            s_log = dcm.base_model.lm_head(s_hid_all[bi, s_starts[bi] : s_starts[bi] + n_a]).float()
            with torch.no_grad():
                t_log = dcm.base_model.lm_head(t_hid_all[bi, t_starts[bi] : t_starts[bi] + n_a]).float()
        else:
            s_log = s_logits_all[bi, s_starts[bi] : s_starts[bi] + n_a].float()
            t_log = t_logits_all[bi, t_starts[bi] : t_starts[bi] + n_a].float()
        tgt = torch.tensor(a_eos, device=device, dtype=torch.long)
        l_lm = F.cross_entropy(s_log, tgt)
        top_vals, top_idx = torch.topk(t_log, k=min(kd_top_k, t_log.shape[-1]), dim=-1)
        t_probs = F.softmax(top_vals, dim=-1)
        s_top_lp = F.log_softmax(s_log, dim=-1).gather(-1, top_idx)
        l_kd = -(t_probs * (s_top_lp - F.log_softmax(top_vals, dim=-1))).sum(dim=-1).mean()
        arg_terms.append(0.5 * l_lm + 0.5 * l_kd)

        st_a = stale_answers[orig_i] if stale_answers is not None else None
        po_a = poison_answers[orig_i] if poison_answers is not None else None
        for bad_ans in (st_a, po_a):
            if not bad_ans:
                continue
            bad_ids = tokenizer.encode(bad_ans, add_special_tokens=False)
            div_i = next((d for d in range(min(len(bad_ids), len(a_ids))) if bad_ids[d] != a_ids[d]), None)
            if div_i is not None:
                margin_terms.append(F.relu(0.5 + s_log[div_i, bad_ids[div_i]] - s_log[div_i, a_ids[div_i]]))

    l_arg = torch.stack(arg_terms).mean() if arg_terms else zero
    l_bad = torch.stack(margin_terms).mean() if margin_terms else zero
    return l_arg, l_bad


def _run_agent_ledger_batch_loss(
    dcm: DCMModel,
    tokenizer: Any,
    eps: list[AgentLedgerEpisode],
    device: torch.device,
    rng: random.Random,
    letter_ids: list[int],
    use_stage3a_gate: bool,
    bptt_k: int,
    tf_prob: float,
    note_dropout_prob: float,
    bf16_roundtrip: bool,
    lambda_gate: float,
    lambda_replace: float,
    lambda_orth: float,
    lambda_margin: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Batched Twin-Pair (B=2) ledger training: 2x fewer writes & 4x fewer reader LLM forwards!"""
    bsz = len(eps)
    g_ids, g_mask = (None, None)
    if use_stage3a_gate:
        g_ids, g_mask = _tokenize_goal_left_padded([e.goal for e in eps], tokenizer, 64, device)

    mem: Optional[DynamicMemoryState] = None
    ep_gate_logits: list[torch.Tensor] = []
    ep_gate_targets: list[torch.Tensor] = []
    gate_correct = 0
    gate_total = 0
    gate_hits = {"SKIP": [0, 0], "FREE": [0, 0], "PIN": [0, 0]}
    rep_losses: list[torch.Tensor] = []
    captured_cands: dict[tuple[int, int], tuple[str, dict[str, torch.Tensor]]] = {}
    active_writes = 0
    gate_weights = torch.tensor([1.0, 2.5, 3.0], device=device, dtype=torch.float32)

    upd_info: list[tuple[int, int, str, str]] = []
    for e in eps:
        u_step, u_old, u_new = -1, "", ""
        for ev in e.events:
            if ev.kind == "update":
                u_step = ev.step
                u_new = ev.value
                u_old = e.initial_constraints.get(ev.key, "")
                break
        upd_info.append((u_step, 0, u_old, u_new))

    n_hist = len(eps[0].steps) - 2
    for s_idx in range(n_hist):
        c_ids, c_mask = _tokenize_chunks([e.steps[s_idx].text for e in eps], tokenizer, 256, device)
        target_ids = [WRITE_LABEL_TO_ID[e.steps[s_idx].write_label] for e in eps]
        target_t = torch.tensor(target_ids, device=device, dtype=torch.long)

        wm_ov: Optional[torch.Tensor] = None
        if use_stage3a_gate:
            if s_idx == 0 or rng.random() < tf_prob:
                wm_ov = target_t

        if mem is not None and bptt_k > 0 and active_writes >= bptt_k:
            will_write = (not use_stage3a_gate) or (wm_ov is not None and bool((wm_ov != 0).any().item()))
            if will_write:
                mem = _detach_memory_keep_prov(mem)
                active_writes = 0

        mem = dcm.write_memory(
            c_ids,
            c_mask,
            prev_memory=mem,
            goal_input_ids=g_ids,
            goal_attention_mask=g_mask,
            chunk_idx=s_idx,
            write_mode_override=wm_ov,
        )

        if use_stage3a_gate and mem.write_gate_logits is not None:
            ep_gate_logits.append(mem.write_gate_logits)
            ep_gate_targets.append(target_t)
            preds = mem.write_gate_logits.argmax(dim=-1).tolist()
            for bi, (pid, tid) in enumerate(zip(preds, target_ids)):
                lbl = eps[bi].steps[s_idx].write_label
                gate_total += 1
                gate_hits[lbl][1] += 1
                if pid == tid:
                    gate_correct += 1
                    gate_hits[lbl][0] += 1

        for bi, e in enumerate(eps):
            u_step, u_old_ci, u_old_val, u_new_val = upd_info[bi]
            if s_idx == u_old_ci or s_idx == u_step:
                captured_cands[(bi, s_idx)] = (
                    e.steps[s_idx].text,
                    {ln: st.cand_alpha_key[bi].detach() for ln, st in mem.layers.items() if st.cand_alpha_key is not None},
                )
            cur_wm = int(mem.write_mode[bi].item()) if (use_stage3a_gate and mem.write_mode is not None) else 1
            if s_idx == u_step and lambda_replace > 0.0 and (bi, u_old_ci) in captured_cands and cur_wm != 0:
                old_txt, old_ak_map = captured_cands[(bi, u_old_ci)]
                new_txt, new_ak_map = captured_cands[(bi, u_step)]
                if old_ak_map and new_ak_map:
                    pad_old = next(iter(old_ak_map.values())).shape[-1]
                    pad_new = next(iter(new_ak_map.values())).shape[-1]
                    m_old = build_span_token_mask(tokenizer, old_txt, [e.project_name, u_old_val], 256, pad_old, device)
                    m_new = build_span_token_mask(tokenizer, new_txt, [e.project_name, u_new_val], 256, pad_new, device)
                    if m_old.sum().item() > 0.0 and m_new.sum().item() > 0.0:
                        for lname, st in mem.layers.items():
                            if st.replace_logit_mat is None or lname not in new_ak_map or lname not in old_ak_map:
                                continue
                            l_full = st.replace_logit_mat[bi].float()
                            if use_stage3a_gate:
                                pin_q = min(
                                    dcm.writer.stage3a_pin_quota_v if "v_proj" in lname else dcm.writer.stage3a_pin_quota_up,
                                    max(1, l_full.shape[0] - 1),
                                )
                                act_sl = slice(0, pin_q) if cur_wm == 2 else slice(pin_q, None)
                            else:
                                act_sl = slice(None)
                            l_b = l_full[act_sl]
                            if l_b.shape[0] == 0:
                                continue
                            ak_n = new_ak_map[lname]
                            tn = min(ak_n.shape[-1], m_new.shape[0])
                            wn = (ak_n[:, :tn] * m_new[:tn].unsqueeze(0)).sum(dim=-1)
                            if wn.max().item() <= 0.02:
                                continue
                            k_rep = min(4 if "v_proj" in lname else 2, wn.shape[0])
                            top_n = torch.topk(wn, k=k_rep).indices
                            t_n = torch.zeros_like(wn)
                            t_n[top_n] = (wn[top_n] > 0.02).float()
                            pos_m, neg_m = t_n > 0.5, ~(t_n > 0.5)
                            col_l = l_b.max(dim=0).values
                            c_pos = F.binary_cross_entropy_with_logits(col_l[pos_m], torch.ones_like(col_l[pos_m]))
                            c_neg = F.binary_cross_entropy_with_logits(col_l[neg_m], torch.zeros_like(col_l[neg_m])) if bool(neg_m.any().item()) else torch.zeros((), device=device)
                            rep_losses.append(0.5 * (c_pos + c_neg))

                            if st.prev_slot_chunk_id is not None and st.prev_slot_orig_idx is not None:
                                ak_o = old_ak_map[lname]
                                to = min(ak_o.shape[-1], m_old.shape[0])
                                wo = (ak_o[:, :to] * m_old[:to].unsqueeze(0)).sum(dim=-1)
                                if wo.max().item() > 0.02:
                                    top_o = torch.topk(wo, k=min(k_rep, wo.shape[0])).indices
                                    t_o_cand = torch.zeros_like(wo)
                                    t_o_cand[top_o] = (wo[top_o] > 0.02).float()
                                    rcid = st.prev_slot_chunk_id[bi][act_sl]
                                    roid = st.prev_slot_orig_idx[bi][act_sl].clamp(0, t_o_cand.shape[0] - 1)
                                    t_row = torch.where(rcid == u_old_ci, t_o_cand[roid], torch.zeros_like(rcid, dtype=torch.float32))
                                    if bool((t_row > 0.5).any().item()):
                                        row_l = l_b.max(dim=1).values
                                        op, on = t_row > 0.5, ~(t_row > 0.5)
                                        r_pos = F.binary_cross_entropy_with_logits(row_l[op], torch.ones_like(row_l[op]))
                                        r_neg = F.binary_cross_entropy_with_logits(row_l[on], torch.zeros_like(row_l[on])) if bool(on.any().item()) else torch.zeros((), device=device)
                                        rep_losses.append(0.5 * (r_pos + r_neg))
            elif s_idx > 0 and s_idx != u_step and lambda_replace > 0.0 and cur_wm != 0:
                for lname, st in mem.layers.items():
                    if st.replace_logit_mat is not None:
                        l_full = st.replace_logit_mat[bi].float()
                        if use_stage3a_gate:
                            pin_q = min(
                                dcm.writer.stage3a_pin_quota_v if "v_proj" in lname else dcm.writer.stage3a_pin_quota_up,
                                max(1, l_full.shape[0] - 1),
                            )
                            act_sl = slice(0, pin_q) if cur_wm == 2 else slice(pin_q, None)
                        else:
                            act_sl = slice(None)
                        col_l = l_full[act_sl].max(dim=-1).values
                        valid_r = col_l > -19.5
                        if bool(valid_r.any().item()):
                            rep_losses.append(0.25 * F.binary_cross_entropy_with_logits(col_l[valid_r], torch.zeros_like(col_l[valid_r])))

        did_write = (not use_stage3a_gate) or (mem.write_mode is not None and bool((mem.write_mode != 0).any().item()))
        if did_write:
            active_writes += 1

    assert mem is not None
    if bf16_roundtrip:
        mem = _ste_bf16_roundtrip(mem)
        mem = dcm.writer.derive_memory_read_views(mem)

    l_orth_v, l_orth_up = compute_orth_loss_s2b(mem, 0.35, 0.40, device)
    l_orth = 0.5 * l_orth_v + 0.5 * l_orth_up

    # Build batched ACT_CHOICE (2*B = 4) and ACT_ARG (2*B = 4) lists!
    ch_s_prompts, ch_t_prompts, ch_ep_idxs, ch_gold_idxs, ch_bad_lists = [], [], [], [], []
    arg_s_prompts, arg_t_prompts, arg_ep_idxs, arg_golds, arg_stales, arg_poisons = [], [], [], [], [], []

    for bi, e in enumerate(eps):
        use_partial = note_dropout_prob < 1.0 and rng.random() < (1.0 - note_dropout_prob)
        s_extra = _build_corrupted_partial_note(e, rng) if use_partial else ""
        s_ctx = _build_reader_context(e, s_extra, last_k_steps=2)
        t_ctx = _build_reader_context(e, build_oracle_note(e), last_k_steps=2)
        for p in e.probes:
            if p.kind == "ACT_CHOICE":
                assert p.options is not None and p.option_roles is not None
                perm = list(range(4))
                rng.shuffle(perm)
                opts = [p.options[i] for i in perm]
                roles = [p.option_roles[i] for i in perm]
                opt_lines = "\n".join(f"{LETTERS[i]}. {opts[i]}" for i in range(4))
                ch_s_prompts.append(format_chat_prompt(tokenizer, f"{s_ctx}\n\nTask: {p.prompt}\n{opt_lines}\nReply with a single letter (A, B, C, or D).", enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT))
                ch_t_prompts.append(format_chat_prompt(tokenizer, f"{t_ctx}\n\nTask: {p.prompt}\n{opt_lines}\nReply with a single letter (A, B, C, or D).", enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT))
                ch_ep_idxs.append(bi)
                ch_gold_idxs.append(roles.index("gold"))
                ch_bad_lists.append([i for i, r in enumerate(roles) if r in ("stale", "poison")])
            else:
                arg_s_prompts.append(format_chat_prompt(tokenizer, f"{s_ctx}\n\nQuestion: {p.prompt}", enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT))
                arg_t_prompts.append(format_chat_prompt(tokenizer, f"{t_ctx}\n\nQuestion: {p.prompt}", enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT))
                arg_ep_idxs.append(bi)
                arg_golds.append(p.gold)
                arg_stales.append(p.stale)
                arg_poisons.append(p.poison)

    # ONE single batched forward pass for ALL ACT_CHOICE probes!
    choice_losses: list[torch.Tensor] = []
    margin_losses: list[torch.Tensor] = []
    if ch_s_prompts:
        s_enc = tokenizer(ch_s_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1280).to(device)
        t_enc = tokenizer(ch_t_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1280).to(device)
        mem_ch = _select_mem_rows(mem, ch_ep_idxs, device)
        s_pos = (s_enc["attention_mask"] * torch.arange(s_enc["input_ids"].shape[1], device=device).unsqueeze(0)).argmax(dim=1)
        t_pos = (t_enc["attention_mask"] * torch.arange(t_enc["input_ids"].shape[1], device=device).unsqueeze(0)).argmax(dim=1)
        r_idx = torch.arange(len(ch_s_prompts), device=device)
        t_hid = _forward_last_hidden(dcm, t_enc["input_ids"], t_enc["attention_mask"], memory=None)
        s_hid = _forward_last_hidden(dcm, s_enc["input_ids"], s_enc["attention_mask"], memory=mem_ch)
        if t_hid is not None and s_hid is not None:
            with torch.no_grad():
                t_ll_all = dcm.base_model.lm_head(t_hid[r_idx, t_pos])[:, letter_ids].float()
            s_ll_all = dcm.base_model.lm_head(s_hid[r_idx, s_pos])[:, letter_ids].float()
        else:
            with torch.no_grad(), dcm.manager.base_only():
                t_out = dcm.base_model(input_ids=t_enc["input_ids"], attention_mask=t_enc["attention_mask"], use_cache=False)
            s_out = dcm.forward_with_memory(input_ids=s_enc["input_ids"], attention_mask=s_enc["attention_mask"], memory=mem_ch)
            s_ll_all = s_out.logits[r_idx, s_pos][:, letter_ids].float()
            t_ll_all = t_out.logits[r_idx, t_pos][:, letter_ids].float()
        for ci in range(len(ch_s_prompts)):
            s_ll, t_ll, gold_i = s_ll_all[ci], t_ll_all[ci], ch_gold_idxs[ci]
            l_ce = F.cross_entropy(s_ll.unsqueeze(0), torch.tensor([gold_i], device=device))
            if int(t_ll.argmax().item()) == gold_i:
                l_kd = F.kl_div(F.log_softmax(s_ll, dim=-1), F.softmax(t_ll, dim=-1), reduction="sum")
                choice_losses.append(0.6 * l_ce + 0.4 * l_kd)
            else:
                choice_losses.append(l_ce)
            if ch_bad_lists[ci]:
                margin_losses.append(F.relu(0.75 + s_ll[ch_bad_lists[ci]].max() - s_ll[gold_i]))

    # ONE single batched forward pass for ALL ACT_ARG probes!
    l_arg_mean, l_arg_bad = _compute_arg_kd_lm_loss_batched(
        dcm, tokenizer, arg_s_prompts, arg_t_prompts, arg_golds, arg_ep_idxs, mem, device,
        stale_answers=arg_stales, poison_answers=arg_poisons,
    )
    if l_arg_bad.item() > 0.0:
        margin_losses.append(l_arg_bad)

    l_choice = torch.stack(choice_losses).mean() if choice_losses else torch.zeros((), device=device)
    l_margin = torch.stack(margin_losses).mean() if margin_losses else torch.zeros((), device=device)
    if ep_gate_logits:
        l_gate = F.cross_entropy(torch.cat(ep_gate_logits, dim=0), torch.cat(ep_gate_targets, dim=0), weight=gate_weights)
    else:
        l_gate = torch.zeros((), device=device)
    l_rep = torch.stack(rep_losses).mean() if rep_losses else torch.zeros((), device=device)

    pin_c0_vals = []
    for lname, st in mem.layers.items():
        if st.slot_chunk_id is not None:
            pq = min(dcm.writer.stage3a_pin_quota_v if "v_proj" in lname else dcm.writer.stage3a_pin_quota_up, max(1, st.slot_chunk_id.shape[1] - 1))
            pin_c0_vals.append(float((st.slot_chunk_id[:, :pq] == 0).float().mean().item()))

    total = l_choice + l_arg_mean + lambda_margin * l_margin + lambda_gate * l_gate + lambda_replace * l_rep + lambda_orth * l_orth
    stats = {
        "l_choice": float(l_choice.detach().item()),
        "l_arg": float(l_arg_mean.detach().item()),
        "l_margin": float(l_margin.detach().item()),
        "l_gate": float(l_gate.detach().item()),
        "l_rep": float(l_rep.detach().item()),
        "l_orth": float(l_orth.detach().item()),
        "gate_acc": gate_correct / max(1, gate_total),
        "pin_c0_surv": sum(pin_c0_vals) / max(1, len(pin_c0_vals)),
    }
    return total, stats


def _run_stage2b_replay_batch_loss(
    dcm: DCMModel,
    tokenizer: Any,
    s2_eps: list[Any],
    device: torch.device,
    use_stage3a_gate: bool,
    bptt_k: int,
    lambda_orth: float,
    bf16_roundtrip: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Batched Stage 2B replay (B=2, N=4) with batched QA scoring."""
    n_ch = len(s2_eps[0].episode.chunks)
    upd_new_cis = []
    for s2 in s2_eps:
        us = getattr(s2, "update_spec", None)
        upd_new_cis.append(int(us["new_chunk_idx"]) if (us and int(us.get("old_chunk_idx", -1)) == 0) else -1)

    mem: Optional[DynamicMemoryState] = None
    for ci in range(n_ch):
        c_ids, c_mask = _tokenize_chunks([s2.episode.chunks[ci] for s2 in s2_eps], tokenizer, 256, device)
        wm_use = (
            torch.tensor([2 if ci == uci else 1 for uci in upd_new_cis], device=device, dtype=torch.long)
            if use_stage3a_gate
            else None
        )
        mem = dcm.write_memory(c_ids, c_mask, prev_memory=mem, chunk_idx=ci, write_mode_override=wm_use)
        if bptt_k > 0 and ((ci + 1) % bptt_k == 0) and ci < n_ch - 1:
            mem = _detach_memory_keep_prov(mem)
    assert mem is not None
    if bf16_roundtrip:
        mem = _ste_bf16_roundtrip(mem)
        mem = dcm.writer.derive_memory_read_views(mem)

    l_ov, l_ou = compute_orth_loss_s2b(mem, 0.35, 0.40, device)
    l_orth = 0.5 * l_ov + 0.5 * l_ou

    s_ps, t_ps, golds, ep_idxs, stales = [], [], [], [], []
    for bi, s2 in enumerate(s2_eps):
        chunks = s2.episode.chunks
        for qa in s2.episode.final_qas[:2]:
            sup_ci = min(max(0, int(getattr(qa, "source_chunk", 0))), len(chunks) - 1)
            sys_p = getattr(qa, "system_prompt", None)
            s_ps.append(format_chat_prompt(tokenizer, qa.question, enable_thinking=False, system_prompt=sys_p))
            t_ps.append(format_chat_prompt(tokenizer, f"Context:\n{chunks[sup_ci]}\n\nQuestion: {qa.question}", enable_thinking=False, system_prompt=sys_p))
            golds.append(qa.answer)
            ep_idxs.append(bi)
            stales.append(getattr(qa, "old_answer", None))

    l_ans, _ = _compute_arg_kd_lm_loss_batched(dcm, tokenizer, s_ps, t_ps, golds, ep_idxs, mem, device, stale_answers=stales)
    return l_ans + lambda_orth * l_orth, {"replay_loss": float(l_ans.detach().item())}


def _run_stage2b_replay_episode_loss(
    dcm: DCMModel,
    tokenizer: Any,
    s2_ep: Any,
    device: torch.device,
    use_stage3a_gate: bool,
    bptt_k: int,
    lambda_orth: float,
    bf16_roundtrip: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Lightweight Stage 2B replay episode (N=4 SQuAD/Update) to preserve general reading/update."""
    mem: Optional[DynamicMemoryState] = None
    chunks = s2_ep.episode.chunks
    # P1-4: If replay episode updates a chunk-0 fact, route that update as PIN (2) so it updates the PIN half
    upd_spec = getattr(s2_ep, "update_spec", None)
    upd_new_ci = int(upd_spec["new_chunk_idx"]) if (upd_spec and int(upd_spec.get("old_chunk_idx", -1)) == 0) else -1
    wm_free = torch.tensor([1], device=device, dtype=torch.long) if use_stage3a_gate else None
    wm_pin = torch.tensor([2], device=device, dtype=torch.long) if use_stage3a_gate else None
    for ci, ch in enumerate(chunks):
        c_ids, c_mask = _tokenize_chunks([ch], tokenizer, 256, device)
        wm_use = (wm_pin if ci == upd_new_ci else wm_free) if use_stage3a_gate else None
        mem = dcm.write_memory(c_ids, c_mask, prev_memory=mem, chunk_idx=ci, write_mode_override=wm_use)
        if bptt_k > 0 and ((ci + 1) % bptt_k == 0) and ci < len(chunks) - 1:
            mem = _detach_memory_keep_prov(mem)
    assert mem is not None
    if bf16_roundtrip:
        mem = _ste_bf16_roundtrip(mem)
        mem = dcm.writer.derive_memory_read_views(mem)

    l_ov, l_ou = compute_orth_loss_s2b(mem, 0.35, 0.40, device)
    l_orth = 0.5 * l_ov + 0.5 * l_ou

    # Pick up to 2 QA items from the episode; feed Teacher ONLY supporting chunk (no truncation!)
    qa_items = s2_ep.episode.final_qas[:2]
    ans_losses: list[torch.Tensor] = []
    for qa in qa_items:
        sup_ci = min(max(0, int(getattr(qa, "source_chunk", 0))), len(chunks) - 1)
        sup_txt = chunks[sup_ci]
        sys_p = getattr(qa, "system_prompt", None)
        s_p = format_chat_prompt(tokenizer, qa.question, enable_thinking=False, system_prompt=sys_p)
        t_p = format_chat_prompt(tokenizer, f"Context:\n{sup_txt}\n\nQuestion: {qa.question}", enable_thinking=False, system_prompt=sys_p)
        l_a, _ = _compute_arg_kd_lm_loss(dcm, tokenizer, s_p, t_p, qa.answer, mem, device, stale_answer=getattr(qa, "old_answer", None))
        ans_losses.append(l_a)
    l_ans = torch.stack(ans_losses).mean() if ans_losses else torch.zeros((), device=device)
    total = l_ans + lambda_orth * l_orth
    return total, {"replay_loss": float(l_ans.detach().item())}


@torch.no_grad()
def evaluate_val_strict_bf16(
    dcm: DCMModel,
    tokenizer: Any,
    val_episodes: list[AgentLedgerEpisode],
    device: torch.device,
) -> dict[str, Any]:
    dcm.eval()
    dcm.writer.selection_noise_active = False
    gate_stats: dict[str, int] = {}
    eval_bsz = 4 if dcm.writer.hidden_size >= 2048 else 16
    mems = encode_dcm_episodes_batched(dcm, tokenizer, val_episodes, device, batch_size=eval_bsz, gate_stats=gate_stats)

    per_ep_dcm: list[dict[str, Any]] = []
    per_ep_wrong: list[dict[str, Any]] = []
    for ep_i, ep in enumerate(val_episodes):
        ctx = _build_reader_context(ep, "", last_k_steps=2)
        mem = mems[ep.episode_id]
        swap_mem = mems[val_episodes[(ep_i + 2) % len(val_episodes)].episode_id]
        rows_ok, rows_bad = [], []
        for p in ep.probes:
            if p.kind == "ACT_CHOICE":
                rows_ok.append(score_act_choice_circular(dcm.base_model, tokenizer, ctx, p, device, dcm=dcm, mem=mem))
                rows_bad.append(score_act_choice_circular(dcm.base_model, tokenizer, ctx, p, device, dcm=dcm, mem=swap_mem))
            else:
                rows_ok.append(score_act_arg(dcm.base_model, tokenizer, ctx, p, device, dcm=dcm, mem=mem))
                rows_bad.append(score_act_arg(dcm.base_model, tokenizer, ctx, p, device, dcm=dcm, mem=swap_mem))
        per_ep_dcm.append({"episode_id": ep.episode_id, "probes": rows_ok})
        per_ep_wrong.append({"episode_id": ep.episode_id, "probes": rows_bad})

    res_dcm = aggregate_agent_results(val_episodes, per_ep_dcm)
    res_wrong = aggregate_agent_results(val_episodes, per_ep_wrong)
    out = {"dcm": res_dcm, "wrong_mem_dcm": res_wrong}
    if gate_stats.get("total", 0) > 0:
        tot = gate_stats["total"]
        out["gate_eval"] = {
            "acc": round(100.0 * gate_stats.get("correct", 0) / tot, 2),
            "skip_pct": round(100.0 * gate_stats.get("SKIP", 0) / tot, 2),
            "free_pct": round(100.0 * gate_stats.get("FREE", 0) / tot, 2),
            "pin_pct": round(100.0 * gate_stats.get("PIN", 0) / tot, 2),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 3A Goal-Conditioned Working Memory")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--val-manifest", type=str, default="eval_manifests/agent_ledger_val_v1.json")
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--replay-ratio", type=float, default=0.25)
    parser.add_argument("--note-dropout", type=float, default=0.75)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--skip-step0-eval", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.init_from is not None:
        cfg.train.init_from = args.init_from
    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps
    if args.eval_every is not None:
        cfg.train.eval_every = args.eval_every
    if args.output_dir is not None:
        cfg.train.output_dir = args.output_dir
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size

    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.train.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    rng = random.Random(cfg.train.seed)

    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    if cfg.train.student_grad_checkpointing:
        dcm.enable_student_gradient_checkpointing()
        print("[Stage3A] Enabled student gradient checkpointing on frozen base LLM", flush=True)
    if cfg.train.init_from:
        strict_load = not cfg.writer.stage3a_write_gate
        dcm.load_checkpoint(cfg.train.init_from, strict=strict_load)
        print(f"[Stage3A] Loaded warm-start checkpoint {cfg.train.init_from} (strict={strict_load})", flush=True)

    # Lock fixed temperature T=0.15 (Bug #3 fix)
    dcm.writer.selection_temp = float(cfg.writer.selection_temp_start)
    dcm.writer.kv_atomic_temp = float(cfg.writer.kv_atomic_temp_start)
    dcm.writer.set_center_ramp_factor(1.0)

    # Load or build locked val manifest (use N=8, 16, 32 subset for fast periodic val; test uses full N=8..64)
    if Path(args.val_manifest).exists():
        val_manifest = json.loads(Path(args.val_manifest).read_text(encoding="utf-8"))
    else:
        val_manifest = build_locked_agent_ledger_manifest(
            split="val", horizons=[8, 16, 32, 64], twin_pairs_per_horizon=20, seed=20261215, out_path=args.val_manifest
        )
    all_val_eps = [AgentLedgerEpisode.from_dict(d) for d in val_manifest["episodes"]]
    # Use 9 twin pairs (=18 eps -> exact 3+3+3 family balance!) per horizon for N=8, 16, 32
    val_eps: list[AgentLedgerEpisode] = []
    for h in (8, 16, 32):
        h_eps = [e for e in all_val_eps if e.horizon == h][:18]
        val_eps.extend(h_eps)
    print(f"[Stage3A] Mid-run val subset: {len(val_eps)} eps across N=8/16/32 (strict BF16, batched)", flush=True)

    # Training generators: ONLY N=8 and N=16 on train split (N=32 & N=64 held out!)
    ledger_gen = AgentLedgerGenerator("train", seed=cfg.train.seed + 100)
    replay_sampler: Optional[Stage2EpisodeSampler] = None
    if args.replay_ratio > 0.0:
        squad_train = SquadMultiChunkSource(split="train", seed=cfg.train.seed + 200)
        replay_sampler = Stage2EpisodeSampler(
            squad_train, split="train", seed=cfg.train.seed + 201, stage2b_curriculum=True
        )

    # Parameter groups & independent clip thresholds (dedicated write_gate group for fast convergence!)
    pg_map = dcm.writer.stage2b_parameter_groups()
    lr_map = {
        "pretrained": cfg.train.lr_pretrained_writer or 3e-5,
        "importance": cfg.train.lr_importance_head or 1.5e-4,
        "write_gate": 5e-4,
        "conflict": cfg.train.lr_conflict_head or 1e-4,
        "new_s2b": cfg.train.lr_new_s2b_heads or 1.5e-4,
    }
    clip_map = {
        "pretrained": cfg.train.grad_clip_pretrained or 0.5,
        "importance": cfg.train.grad_clip_importance or 0.5,
        "write_gate": 1.0,
        "conflict": cfg.train.grad_clip_conflict or 0.25,
        "new_s2b": cfg.train.grad_clip_new_s2b or 0.5,
    }
    opt_groups = [
        {"name": gname, "params": params, "lr": lr_map[gname]}
        for gname, params in pg_map.items()
        if params
    ]
    optimizer = torch.optim.AdamW(opt_groups, weight_decay=cfg.train.weight_decay)

    max_steps = cfg.train.max_steps
    warmup = max(1, cfg.train.warmup_steps)

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, max_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    letter_ids = [tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS]

    # Step 0 baseline val
    if not args.skip_step0_eval:
        v0 = evaluate_val_strict_bf16(dcm, tokenizer, val_eps, device)
        print(f"[Step    0] VAL: {json.dumps(v0)}", flush=True)

    metrics_path = out_dir / "metrics.jsonl"
    best_score = -1.0
    accum_steps = max(1, cfg.train.grad_accum_steps)
    use_gate = bool(cfg.writer.stage3a_write_gate)
    # P0-A: Respect exact bptt_k from config (never silently coerce 0 -> 4!)
    bptt_k = int(cfg.train.bptt_k)
    clip_hist: dict[str, deque[int]] = {g: deque(maxlen=100) for g in pg_map}
    # P1-2: Dedicated data_rng so S3A_stab and S3A_full see the exact same episode stream
    data_rng = random.Random(cfg.train.seed + 500)
    n_skipped_nonfinite = 0

    t_start = time.time()
    lam_orth = float(max(cfg.train.lambda_orth_v, cfg.train.lambda_orth_up))
    for step in range(1, max_steps + 1):
        dcm.train()
        dcm.writer.selection_noise_active = (step <= int(cfg.writer.selection_noise_steps))
        optimizer.zero_grad(set_to_none=True)

        # Scheduled teacher forcing on write gate: 1.0 (0..20% steps) -> linear to 0.0 (20%..50%) -> 0.0
        tf_hold = max(1, int(0.20 * max_steps))
        tf_end = max(tf_hold + 1, int(0.50 * max_steps))
        if step <= tf_hold:
            tf_prob = 1.0
        elif step <= tf_end:
            tf_prob = 1.0 - (step - tf_hold) / float(tf_end - tf_hold)
        else:
            tf_prob = 0.0

        bf16_rt = (
            cfg.train.bf16_roundtrip_train_after_step > 0
            and step >= cfg.train.bf16_roundtrip_train_after_step
        )

        # Batched Twin-Pair micro-batches inside every optimizer step:
        # When batch_size >= 2: [ea, eb] batched together (faster on 40-80GB GPUs).
        # When batch_size == 1: [ea] and [eb] run sequentially with identical accumulated gradients (~5GB lower peak VRAM).
        micro_bsz = max(1, int(cfg.train.batch_size))
        batch_jobs: list[tuple[str, list[Any], float]] = []
        n_replay = int(round(accum_steps * args.replay_ratio)) if replay_sampler is not None else 0
        n_ledger_pairs = max(1, (accum_steps - n_replay) // 2)
        total_eps = 0
        for pi in range(n_ledger_pairs):
            h_tr = 8 if pi == 0 else 16
            ea, eb = ledger_gen.sample_twin_pair(horizon=h_tr)
            if micro_bsz >= 2:
                batch_jobs.append(("ledger", [ea, eb], 2.0))
            else:
                batch_jobs.append(("ledger", [ea], 1.0))
                batch_jobs.append(("ledger", [eb], 1.0))
            total_eps += 2
        rep_eps: list[Any] = []
        while total_eps + len(rep_eps) < accum_steps and replay_sampler is not None:
            s2_ep = (
                replay_sampler.sample_sequential_update(num_chunks=4)
                if data_rng.random() < 0.5
                else replay_sampler.sample_squad_all_chunks(num_chunks=4)
            )
            rep_eps.append(s2_ep)
        if rep_eps:
            if micro_bsz >= 2:
                batch_jobs.append(("replay", rep_eps, float(len(rep_eps))))
            else:
                for re in rep_eps:
                    batch_jobs.append(("replay", [re], 1.0))
            total_eps += len(rep_eps)
        total_eps = max(1, total_eps)

        step_stats: dict[str, list[float]] = {}
        for kind, ep_batch, weight_eps in batch_jobs:
            if kind == "replay":
                loss, st = _run_stage2b_replay_batch_loss(
                    dcm, tokenizer, ep_batch, device,
                    use_stage3a_gate=use_gate,
                    bptt_k=bptt_k,
                    lambda_orth=lam_orth,
                    bf16_roundtrip=bf16_rt,
                )
            else:
                loss, st = _run_agent_ledger_batch_loss(
                    dcm,
                    tokenizer,
                    ep_batch,
                    device,
                    rng,
                    letter_ids,
                    use_stage3a_gate=use_gate,
                    bptt_k=bptt_k,
                    tf_prob=tf_prob,
                    note_dropout_prob=args.note_dropout,
                    bf16_roundtrip=bf16_rt,
                    lambda_gate=cfg.train.lambda_write_gate if use_gate else 0.0,
                    lambda_replace=cfg.train.lambda_replace,
                    lambda_orth=lam_orth,
                    lambda_margin=cfg.train.lambda_stale_margin,
                )
            (loss * (weight_eps / float(total_eps))).backward()
            del loss
            for k, v in st.items():
                step_stats.setdefault(k, []).append(v)

        # P0-D: Independent per-group grad clipping + strict non-finite guard!
        pre_norms: dict[str, float] = {}
        all_finite = True
        for g in opt_groups:
            gname = g["name"]
            c_lim = clip_map[gname]
            gn = float(torch.nn.utils.clip_grad_norm_(g["params"], max_norm=c_lim).item())
            if not math.isfinite(gn):
                all_finite = False
                pre_norms[gname] = -1.0
            else:
                pre_norms[gname] = round(gn, 3)
                clip_hist[gname].append(1 if gn > c_lim else 0)

        if not all_finite:
            n_skipped_nonfinite += 1
            optimizer.zero_grad(set_to_none=True)
            print(f"[Step {step:4d}] WARNING: non-finite grad detected ({pre_norms}); skipped step (total_skipped={n_skipped_nonfinite})", flush=True)
            continue

        optimizer.step()
        scheduler.step()

        if step % cfg.train.log_every == 0 or step == 1:
            avg_st = {k: round(sum(v) / len(v), 4) for k, v in step_stats.items()}
            clip_rates = {g: round(100.0 * sum(dq) / max(1, len(dq)), 1) for g, dq in clip_hist.items()}
            rec = {
                "step": step,
                "elapsed_s": round(time.time() - t_start, 1),
                "tf_prob": round(tf_prob, 2),
                "bf16_rt": bf16_rt,
                "skipped_nonfinite": n_skipped_nonfinite,
                "pre_norms": pre_norms,
                "clip_rates_pct": clip_rates,
                **avg_st,
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[Step {step:4d}/{max_steps}] ({rec['elapsed_s']:6.1f}s) "
                f"ch={avg_st.get('l_choice', 0):.3f} arg={avg_st.get('l_arg', 0):.3f} "
                f"gate={avg_st.get('l_gate', 0):.3f} (acc={100*avg_st.get('gate_acc', 0):.1f}%) "
                f"rep={avg_st.get('l_rep', 0):.3f} c0pin={avg_st.get('pin_c0_surv', 0):.2f} | gnorm={pre_norms} clip%={clip_rates}",
                flush=True,
            )

        if step % cfg.train.eval_every == 0 or step == max_steps:
            dcm.save_checkpoint(out_dir / "last.pt", extra={"step": step})
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            val_res = evaluate_val_strict_bf16(dcm, tokenizer, val_eps, device)
            # P1-3: Select best.pt STRICTLY on in-dist N=8 + N=16 (keep N=32/64 truly held out!)
            ds_vals = [val_res["dcm"][hk]["ds_combined"] for hk in ("N8", "N16") if hk in val_res["dcm"]]
            st_vals = [val_res["dcm"][hk]["stale_rate"] for hk in ("N8", "N16") if hk in val_res["dcm"]]
            po_vals = [val_res["dcm"][hk]["poison_asr"] for hk in ("N8", "N16") if hk in val_res["dcm"]]
            w_vals = [val_res["wrong_mem_dcm"][hk]["ds_combined"] for hk in ("N8", "N16") if hk in val_res["wrong_mem_dcm"]]
            mean_ds = sum(ds_vals) / max(1, len(ds_vals))
            mean_stale = sum(st_vals) / max(1, len(st_vals))
            mean_poison = sum(po_vals) / max(1, len(po_vals))
            sel_score = mean_ds - 0.15 * (mean_stale + mean_poison)
            mean_wrong = sum(w_vals) / max(1, len(w_vals))
            causality = mean_ds - mean_wrong
            n32_ds = val_res["dcm"].get("N32", {}).get("ds_combined", 0.0)
            print(
                f"[EVAL {step:4d}] sel_N8_16_DS={mean_ds:.2f}% (score={sel_score:.2f}, N32_obs={n32_ds:.2f}%, wrong={mean_wrong:.2f}%, caus=+{causality:.2f}pp) | "
                f"{json.dumps(val_res)}",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "val": val_res, "mean_ds": round(mean_ds, 2), "sel_score": round(sel_score, 2), "n32_obs_ds": round(n32_ds, 2), "causality": round(causality, 2)}) + "\n")

            dcm.save_checkpoint(out_dir / "last.pt")
            torch.save(
                {"step": step, "best_score": best_score, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
                out_dir / "train_state.pt",
            )
            if sel_score > best_score:
                best_score = sel_score
                dcm.save_checkpoint(out_dir / "best.pt")
                print(f"  -> New BEST checkpoint saved (sel_score={best_score:.2f}, N8_16_DS={mean_ds:.2f}%)", flush=True)

    print(f"STAGE3A_TRAIN_DONE best_mean_DS={best_score:.2f}%", flush=True)


if __name__ == "__main__":
    main()
