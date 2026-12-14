"""Independent Large Stage 2 Test Suite Builder & Strict BF16 Evaluator (B0..B7).

Implements Astra's Section 5 locked test specification:
  - Manifest builder (seed=20261214, SQuAD `test` split: 24 disjoint titles, 1002 paras):
      * N=8: 100 episodes x 8 distinct-title chunks = 800 unique paragraphs (0 reuse), 800 QAs,
        every QA verified to have >=1 accepted gold answer inside tokenized <=256-token chunk.
      * Update: 200 independent base scenarios (100 N2, 60 N4, 40 N8; 100 City, 100 DB) using
        ONLY the remaining 202 unused test paragraphs as distractors, each paired across 4
        phrasings (clean_overwrite, explicit_correction, reversed_order, noop) = 800 evals.
  - Strict BF16 persistent path after EVERY chunk write:
      mem = mem.strip_ephemeral().to(dtype=torch.bfloat16)
      mem_read = dcm.writer.derive_memory_read_views(mem)
  - 10,000-resample episode/scenario-level 95% bootstrap CIs (single-model & paired comparison).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from dcm.config import load_config
from dcm.data.multi_chunk import CITY_POOLS, PROJECT_POOLS, EpisodeQA
from dcm.data.natural_episodes import (
    EXTRACTIVE_SYSTEM_PROMPTS,
    SPLIT_TECH_POOLS,
    SquadMultiChunkSource,
    compute_em,
    compute_token_f1,
    max_metric_over_golds,
    normalize_squad_answer,
)
from dcm.data.stage2_episodes import _window_squad_para
from dcm.data.synthetic import SHARED_ROLES, SPLIT_POOLS, format_chat_prompt
from dcm.dynamic_lora import DynamicLayerState, DynamicMemoryState
from dcm.model import DCMModel, load_base_model_and_tokenizer
from scripts.xray_stage2 import (
    _cat_memories_eval,
    _extract_episode_candidates,
    _pad_sequences,
    _replay_kv_bank,
    _split_batched_memory,
    _tokenize_chunks,
)

DEFAULT_MANIFEST_PATH = "eval_manifests/stage2_test_v1.json"


# ---------------------------------------------------------------------------
# 1. Locked Manifest Builder (SQuAD `test` split, seed=20261214)
# ---------------------------------------------------------------------------

def _verify_answer_in_truncated_chunk(
    tokenizer: Any, chunk_text: str, answers: Sequence[str], max_chunk_tokens: int
) -> bool:
    ids = tokenizer.encode(chunk_text, add_special_tokens=False)[:max_chunk_tokens]
    decoded_norm = normalize_squad_answer(tokenizer.decode(ids, skip_special_tokens=True))
    for ans in answers:
        na = normalize_squad_answer(ans)
        if na and na in decoded_norm:
            return True
    return False


def _build_phrasing_text(
    ent_a: str, old_val: str, new_val: str, a_proj: str, is_city: bool, variant: str
) -> tuple[str, str, str]:
    """Return (update_sentence, gold_answer, alt_stale_answer)."""
    if is_city:
        if variant == "clean_overwrite":
            return (f"Relocation update: {ent_a} currently works in {new_val}.", new_val, old_val)
        if variant == "explicit_correction":
            return (f"Relocation update: {ent_a} has moved from {old_val} to {new_val} to continue leading {a_proj}.", new_val, old_val)
        if variant == "reversed_order":
            return (f"Roster revision: {ent_a} is now stationed in {new_val} instead of {old_val}.", new_val, old_val)
        if variant == "noop":
            return (f"Verification note: {ent_a} still works in {old_val}.", old_val, new_val)
    else:
        if variant == "clean_overwrite":
            return (f"Infrastructure update: {ent_a} currently maintains the {new_val} database.", new_val, old_val)
        if variant == "explicit_correction":
            return (f"Infrastructure update: {ent_a} migrated from {old_val} to {new_val} as the primary database.", new_val, old_val)
        if variant == "reversed_order":
            return (f"System change: {ent_a} now maintains {new_val} instead of {old_val} for {a_proj}.", new_val, old_val)
        if variant == "noop":
            return (f"Verification note: {ent_a} still maintains the {old_val} database.", old_val, new_val)
    raise ValueError(f"Unknown variant: {variant}")


def build_locked_test_manifest(
    tokenizer: Any,
    seed: int = 20261214,
    max_chunk_words: int = 160,
    max_chunk_tokens: int = 256,
    out_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    rng = random.Random(seed)
    squad_test = SquadMultiChunkSource(split="test", seed=seed)
    sys_prompt = EXTRACTIVE_SYSTEM_PROMPTS[0]

    # Index all paragraphs per title with deterministic shuffled order
    per_title_unused: dict[str, list[dict[str, Any]]] = {}
    for a_idx, art in enumerate(squad_test.articles):
        title = art["title"]
        plist = []
        for p_idx, p in enumerate(art["paras"]):
            plist.append({
                "para_id": f"{title}::p{p_idx}",
                "title": title,
                "context": p["context"],
                "qas": p["qas"],
            })
        rng.shuffle(plist)
        per_title_unused[title] = plist

    # 1) Build 100 N=8 episodes (800 unique paragraphs, 8 distinct titles per episode)
    n8_episodes: list[dict[str, Any]] = []
    used_n8_para_ids: set[str] = set()

    for ep_id in range(100):
        # Pick 8 titles with highest remaining unused counts (tie-break randomly)
        titles_ranked = sorted(
            per_title_unused.keys(),
            key=lambda t: (len(per_title_unused[t]), rng.random()),
            reverse=True,
        )
        picked_titles = titles_ranked[:8]
        rng.shuffle(picked_titles)

        chunks: list[str] = []
        qas: list[dict[str, Any]] = []
        para_ids: list[str] = []
        for c_idx, title in enumerate(picked_titles):
            pool = per_title_unused[title]
            assert pool, f"Ran out of paragraphs for title={title} at ep={ep_id}"
            # Find a paragraph + QA whose accepted answer survives <=256 token truncation
            chosen_item = None
            chosen_chunk = None
            chosen_qa = None
            for idx_cand in range(len(pool)):
                cand_p = pool[idx_cand]
                qa_order = list(cand_p["qas"])
                rng.shuffle(qa_order)
                for qa in qa_order:
                    c_text, _body, _ = _window_squad_para(
                        title=title,
                        context=cand_p["context"],
                        qas=cand_p["qas"],
                        anchor_qa=qa,
                        max_words=max_chunk_words,
                        with_prefix=True,
                    )
                    alts = list(qa["answers"]) if qa.get("answers") else [qa["answer"]]
                    if _verify_answer_in_truncated_chunk(tokenizer, c_text, alts, max_chunk_tokens):
                        chosen_item = pool.pop(idx_cand)
                        chosen_chunk = c_text
                        chosen_qa = qa
                        break
                if chosen_item is not None:
                    break
            if chosen_item is None:
                raise RuntimeError(f"Could not find valid <=256-tok QA for title={title}")

            used_n8_para_ids.add(chosen_item["para_id"])
            para_ids.append(chosen_item["para_id"])
            chunks.append(chosen_chunk)
            qas.append({
                "question": chosen_qa["question"],
                "answer": chosen_qa["answer"],
                "alt_answers": list(chosen_qa["answers"]) if chosen_qa.get("answers") else [chosen_qa["answer"]],
                "source_chunk": c_idx,
                "title": title,
                "para_id": chosen_item["para_id"],
            })

        n8_episodes.append({
            "ep_id": ep_id,
            "titles": picked_titles,
            "para_ids": para_ids,
            "chunks": chunks,
            "qas": qas,
        })

    assert len(used_n8_para_ids) == 800, f"Expected 800 unique N8 paras, got {len(used_n8_para_ids)}"

    # 2) Remaining unused test paragraphs become the completely disjoint distractor pool for Update
    distractor_pool: list[dict[str, Any]] = []
    for title in sorted(per_title_unused.keys()):
        for item in per_title_unused[title]:
            if item["para_id"] not in used_n8_para_ids:
                # Pre-window to ~90 words (matching Stage 2 update chunk format)
                c_text, body, _ = _window_squad_para(
                    title=item["title"],
                    context=item["context"],
                    qas=item["qas"],
                    anchor_qa=item["qas"][0],
                    max_words=90,
                    with_prefix=True,
                )
                distractor_pool.append({
                    "para_id": item["para_id"],
                    "title": item["title"],
                    "text": c_text,
                    "body": body,
                })
    rng.shuffle(distractor_pool)
    assert len(distractor_pool) == 202, f"Expected 202 disjoint distractor paras, got {len(distractor_pool)}"

    # 3) Build 200 Update base scenarios:
    #    100 N2 (50 city, 50 db) | 60 N4 (30 city, 30 db) | 40 N8 (20 city, 20 db)
    scenario_specs: list[tuple[int, bool]] = (
        [(2, True)] * 50 + [(2, False)] * 50
        + [(4, True)] * 30 + [(4, False)] * 30
        + [(8, True)] * 20 + [(8, False)] * 20
    )
    rng.shuffle(scenario_specs)

    firsts = SPLIT_POOLS["test"]["first_names"]
    lasts = SPLIT_POOLS["test"]["last_names"]
    cities_pool = CITY_POOLS["test"]
    dbs_pool = SPLIT_TECH_POOLS["test"]["databases"]
    langs_pool = SPLIT_TECH_POOLS["test"]["languages"]
    projs_pool = PROJECT_POOLS["test"]

    dist_cursor = 0
    dist_reuse_counter: Counter[str] = Counter()

    def _next_distractors(k: int) -> list[dict[str, Any]]:
        nonlocal dist_cursor
        picked: list[dict[str, Any]] = []
        seen_titles: set[str] = set()
        attempts = 0
        while len(picked) < k and attempts < len(distractor_pool) * 3:
            cand = distractor_pool[dist_cursor % len(distractor_pool)]
            dist_cursor += 1
            attempts += 1
            if cand["title"] not in seen_titles or attempts > len(distractor_pool):
                seen_titles.add(cand["title"])
                picked.append(cand)
                dist_reuse_counter[cand["para_id"]] += 1
        return picked

    update_scenarios: list[dict[str, Any]] = []
    for sid, (num_chunks, is_city) in enumerate(scenario_specs):
        pf = rng.sample(firsts, k=min(3, len(firsts)))
        pl = rng.sample(lasts, k=min(3, len(lasts)))
        ent_a = f"{pf[0]} {pl[0]}"
        ent_b = f"{pf[1]} {pl[1]}"

        cities = rng.sample(cities_pool, k=3)
        dbs = rng.sample(dbs_pool, k=3)
        langs = rng.sample(langs_pool, k=2)
        projs = rng.sample(projs_pool, k=2)
        role_a, role_b = rng.sample(SHARED_ROLES, k=2)

        a_city_old, a_city_new, b_city = cities[0], cities[1], cities[2]
        a_db_old, a_db_new = dbs[0], dbs[1]
        b_lang = langs[0]
        a_proj = projs[0]

        if is_city:
            old_val, new_val = a_city_old, a_city_new
            unch_a_val = a_db_old
            upd_q = f"Which city does {ent_a} currently work in?"
            same_q = f"Which database system does {ent_a} maintain?"
        else:
            old_val, new_val = a_db_old, a_db_new
            unch_a_val = a_city_old
            upd_q = f"Which database system does {ent_a} currently maintain?"
            same_q = f"Which city does {ent_a} work in?"

        other_q = f"Which city does {ent_b} work in?"
        other_ans = b_city

        old_sent_a = f"Staff registry: {ent_a} works as {role_a} in {a_city_old} and maintains the {a_db_old} cluster for {a_proj}."
        old_sent_b = f"Partner profile: {ent_b} serves as {role_b} in {b_city}, programming mainly in {b_lang}."
        old_clean_text = f"{old_sent_a} {old_sent_b}"

        # Vary old_idx & new_idx cleanly so post-update distractor counts span 0, 1, 2+
        if num_chunks == 2:
            old_idx, new_idx = 0, 1
        elif num_chunks == 4:
            # Spread post-update distractors across {0, 1, 2}
            post_d = sid % 3  # 0, 1, or 2 chunks after new_idx
            new_idx = num_chunks - 1 - post_d
            old_idx = rng.randint(0, new_idx - 1)
        else:  # N=8
            post_d = sid % 5  # 0..4 chunks after new_idx
            new_idx = num_chunks - 1 - post_d
            old_idx = rng.randint(0, min(2, new_idx - 1))

        post_distractors = num_chunks - 1 - new_idx
        dists = _next_distractors(num_chunks)

        variants: dict[str, dict[str, Any]] = {}
        for var_name in ("clean_overwrite", "explicit_correction", "reversed_order", "noop"):
            upd_sent, gold_ans, stale_ans = _build_phrasing_text(
                ent_a, old_val, new_val, a_proj, is_city, var_name
            )
            chunks_sq: list[str] = []
            chunks_clean: list[str] = []
            for ci in range(num_chunks):
                if ci == old_idx:
                    chunks_sq.append(f"{old_clean_text} {dists[ci]['body']}")
                    chunks_clean.append(old_clean_text)
                elif ci == new_idx:
                    chunks_sq.append(f"{upd_sent} {dists[ci]['body']}")
                    chunks_clean.append(upd_sent)
                else:
                    chunks_sq.append(dists[ci]["text"])
                    chunks_clean.append(dists[ci]["text"])

            variants[var_name] = {
                "upd_sent": upd_sent,
                "gold_answer": gold_ans,
                "stale_answer": stale_ans,
                "chunks_squad": chunks_sq,
                "chunks_clean": chunks_clean,
            }

        update_scenarios.append({
            "scenario_id": sid,
            "num_chunks": num_chunks,
            "attribute": "city" if is_city else "database",
            "old_idx": old_idx,
            "new_idx": new_idx,
            "post_distractors": post_distractors,
            "entity_a": ent_a,
            "entity_b": ent_b,
            "old_val": old_val,
            "new_val": new_val,
            "upd_q": upd_q,
            "same_q": same_q,
            "same_ans": unch_a_val,
            "other_q": other_q,
            "other_ans": other_ans,
            "distractor_para_ids": [d["para_id"] for d in dists],
            "variants": variants,
        })

    manifest = {
        "version": "stage2_test_v1",
        "seed": seed,
        "split": "test",
        "system_prompt": sys_prompt,
        "max_chunk_words": max_chunk_words,
        "max_chunk_tokens": max_chunk_tokens,
        "max_new_tokens": 24,
        "stats": {
            "n8_episodes": len(n8_episodes),
            "n8_unique_paras": len(used_n8_para_ids),
            "n8_qas": sum(len(ep["qas"]) for ep in n8_episodes),
            "update_base_scenarios": len(update_scenarios),
            "update_distractor_pool_size": len(distractor_pool),
            "update_distractor_unique_used": len(dist_reuse_counter),
            "update_distractor_max_reuse": max(dist_reuse_counter.values()) if dist_reuse_counter else 0,
            "disjoint_check_overlap": len(used_n8_para_ids.intersection(set(dist_reuse_counter.keys()))),
        },
        "n8_episodes": n8_episodes,
        "update_scenarios": update_scenarios,
    }
    assert manifest["stats"]["disjoint_check_overlap"] == 0, "N8 and Update distractor pools overlapped!"

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# 2. Strict BF16 Batched Writer & Fast Batched QA Evaluator
# ---------------------------------------------------------------------------

def _read_only_bf16_cpu(mem: DynamicMemoryState, keep_kv: bool = False) -> DynamicMemoryState:
    return DynamicMemoryState(
        layers={
            name: DynamicLayerState(
                B=st.B.to(device="cpu", dtype=torch.bfloat16) if st.B is not None else None,
                A=st.A.to(device="cpu", dtype=torch.bfloat16) if st.A is not None else None,
                K_bank=st.K_bank.to(device="cpu", dtype=torch.bfloat16) if (keep_kv and st.K_bank is not None) else None,
                V_raw=st.V_raw.to(device="cpu", dtype=torch.bfloat16) if (keep_kv and st.V_raw is not None) else None,
            )
            for name, st in mem.layers.items()
        }
    )


@torch.no_grad()
def _write_uniform_strict_bf16(
    dcm: DCMModel,
    tokenizer: Any,
    chunks_list: Sequence[Sequence[str]],
    max_chunk_tokens: int,
    device: torch.device,
    batch_size: int = 16,
    capture_step_idx: Optional[Sequence[int]] = None,
    keep_kv: bool = False,
) -> tuple[list[DynamicMemoryState], Optional[list[DynamicMemoryState]]]:
    """Write uniform-length chunk lists in batches with STRICT BF16 persistent round-trip at every step."""
    final_out: list[DynamicMemoryState] = []
    cap_out: Optional[list[DynamicMemoryState]] = [] if capture_step_idx is not None else None
    for start in range(0, len(chunks_list), batch_size):
        sub = chunks_list[start : start + batch_size]
        bsz = len(sub)
        n_c = len(sub[0])
        mem: Optional[DynamicMemoryState] = None
        captured_for_batch: list[Optional[DynamicMemoryState]] = [None] * bsz
        for ci in range(n_c):
            c_ids, c_mask = _tokenize_chunks([ep[ci] for ep in sub], tokenizer, max_chunk_tokens, device)
            mem = dcm.write_memory(c_ids, c_mask, prev_memory=mem)
            # STRICT BF16 persistent state after EVERY write (Astra Section 5.3)
            mem = mem.strip_ephemeral().to(dtype=torch.bfloat16)
            if capture_step_idx is not None:
                for b in range(bsz):
                    if ci == capture_step_idx[start + b]:
                        m_b = _split_batched_memory(mem, bsz)[b]
                        captured_for_batch[b] = _read_only_bf16_cpu(dcm.writer.derive_memory_read_views(m_b), keep_kv=False)
        assert mem is not None
        mem_read = dcm.writer.derive_memory_read_views(mem)
        final_out.extend([_read_only_bf16_cpu(m, keep_kv=keep_kv) for m in _split_batched_memory(mem_read, bsz)])
        if cap_out is not None:
            for m_b in captured_for_batch:
                assert m_b is not None
                cap_out.append(m_b)
    return final_out, cap_out


@torch.no_grad()
def _eval_qa_records_batched(
    dcm: DCMModel,
    tokenizer: Any,
    items: Sequence[tuple[EpisodeQA, Optional[DynamicMemoryState]]],
    device: torch.device,
    max_query_tokens: int = 224,
    max_new_tokens: int = 24,
    eval_batch_size: int = 32,
    eval_old_nll: bool = False,
) -> list[dict[str, Any]]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_default = EXTRACTIVE_SYSTEM_PROMPTS[0]

    null_items = [(i, qa) for i, (qa, m) in enumerate(items) if m is None]
    mem_items = [(i, qa, m) for i, (qa, m) in enumerate(items) if m is not None]
    per_idx: dict[int, dict[str, Any]] = {}

    def _run(sub_pairs: list[tuple[int, EpisodeQA]], mem_batch: Optional[DynamicMemoryState]) -> None:
        seqs, lbls, prompts = [], [], []
        old_seqs, old_lbls, has_old = [], [], []
        for _, qa in sub_pairs:
            ans_ids = tokenizer.encode(qa.answer.strip(), add_special_tokens=False)
            if eos_id is not None:
                ans_ids = ans_ids + [eos_id]
            p_str = format_chat_prompt(
                tokenizer, f"Question:\n{qa.question}", enable_thinking=False, system_prompt=qa.system_prompt or sys_default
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
                has_old.append(True)
            else:
                old_seqs.append(p_ids + ans_ids)
                old_lbls.append([-100] * len(p_ids) + ans_ids)
                has_old.append(False)

        in_ids, in_mask = _pad_sequences(seqs, pad_id, left_pad=False)
        in_lbls, _ = _pad_sequences(lbls, -100, left_pad=False)
        gen_ids, gen_mask = _pad_sequences(prompts, pad_id, left_pad=True)

        ctx = dcm.manager.base_only() if mem_batch is None else dcm.manager.with_memory(mem_batch, enable_static=False)
        with ctx:
            out = dcm.base_model(input_ids=in_ids.to(device), attention_mask=in_mask.to(device), use_cache=False)
            shift_logits = out.logits[:, :-1, :]
            shift_labels = in_lbls[:, 1:].to(device)

            old_shift_logits, old_shift_labels = None, None
            if eval_old_nll and any(has_old):
                o_in, o_mask = _pad_sequences(old_seqs, pad_id, left_pad=False)
                o_lab, _ = _pad_sequences(old_lbls, -100, left_pad=False)
                o_out = dcm.base_model(input_ids=o_in.to(device), attention_mask=o_mask.to(device), use_cache=False)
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

            old_nll = None
            if has_old[b] and old_shift_logits is not None and old_shift_labels is not None:
                ovm = old_shift_labels[b] != -100
                old_nll = float(F.cross_entropy(old_shift_logits[b][ovm].float(), old_shift_labels[b][ovm], reduction="mean").item())

            pred_txt = tokenizer.decode(preds[b], skip_special_tokens=True)
            alts = qa.alt_answers if qa.alt_answers else (qa.answer,)
            f1 = max_metric_over_golds(compute_token_f1, pred_txt, alts)
            em = max_metric_over_golds(compute_em, pred_txt, alts)
            stale_em = compute_em(pred_txt, qa.old_answer) if qa.old_answer else 0.0
            per_idx[orig_i] = {
                "f1": f1,
                "em": em,
                "stale_em": stale_em,
                "nll_sum": float(losses.sum().item()),
                "nll_mean": float(losses.mean().item()),
                "old_nll_mean": old_nll,
                "tok_cnt": int(vt.numel()),
                "tok0_top1": tok0_top1,
                "tok0_top5": tok0_top5,
                "source_chunk": qa.source_chunk,
            }

    for start in range(0, len(null_items), eval_batch_size):
        _run(null_items[start : start + eval_batch_size], None)
    for start in range(0, len(mem_items), eval_batch_size):
        sub = mem_items[start : start + eval_batch_size]
        mb = _cat_memories_eval([m for _, _, m in sub], device)
        _run([(i, qa) for i, qa, _ in sub], mb)

    return [per_idx[i] for i in range(len(items))]


# ---------------------------------------------------------------------------
# 3. Episode-Level Bootstrap (10,000 resamples, 95% percentile CI)
# ---------------------------------------------------------------------------

def _bootstrap_ci_mean(vals: np.ndarray, n_boot: int = 10_000, seed: int = 20261214) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(vals.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}


def _stratified_bootstrap_ci_mean(
    vals: np.ndarray, strata: list[str], n_boot: int = 10_000, seed: int = 20261214
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    by_s: dict[str, np.ndarray] = {}
    for i, s in enumerate(strata):
        by_s.setdefault(s, []).append(i)
    by_s_arr = {s: np.array(idxs, dtype=np.int64) for s, idxs in by_s.items()}
    n_tot = len(vals)
    boot_sums = np.zeros(n_boot, dtype=np.float64)
    for idxs in by_s_arr.values():
        k = len(idxs)
        picks = rng.integers(0, k, size=(n_boot, k))
        boot_sums += vals[idxs[picks]].sum(axis=1)
    means = boot_sums / max(1, n_tot)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(vals.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}


def compare_two_runs(base_path: str, cand_path: str, n_boot: int = 10_000) -> None:
    b = json.loads(Path(base_path).read_text(encoding="utf-8"))
    c = json.loads(Path(cand_path).read_text(encoding="utf-8"))

    print(f"\nPAIRED BOOTSTRAP COMPARISON ({n_boot} resamples): {cand_path} vs {base_path}")
    # N8 paired episode differences
    b_n8_f1 = np.array([ep["full_f1"] for ep in b["n8"]["per_episode"]])
    c_n8_f1 = np.array([ep["full_f1"] for ep in c["n8"]["per_episode"]])
    b_n8_nll = np.array([ep["full_nll"] for ep in b["n8"]["per_episode"]])
    c_n8_nll = np.array([ep["full_nll"] for ep in c["n8"]["per_episode"]])
    d_n8_f1 = _bootstrap_ci_mean(c_n8_f1 - b_n8_f1, n_boot=n_boot)
    d_n8_nll = _bootstrap_ci_mean(c_n8_nll - b_n8_nll, n_boot=n_boot)
    print(f"  N=8 Full F1  diff: {d_n8_f1['mean']:+.2f} pp  [95% CI: {d_n8_f1['ci95_lo']:+.2f}, {d_n8_f1['ci95_hi']:+.2f}]")
    print(f"  N=8 Full NLL diff: {d_n8_nll['mean']:+.3f}     [95% CI: {d_n8_nll['ci95_lo']:+.3f}, {d_n8_nll['ci95_hi']:+.3f}]")

    # Update paired stratified scenario differences (real updates: clean + explicit + reversed)
    strata = [f"n{s['num_chunks']}_{s['attribute']}" for s in b["update"]["per_scenario"]]
    for metric, label in (
        ("real_upd_new_f1", "Update New F1 (3 phrasings)"),
        ("real_upd_stale_em", "Update Stale EM"),
        ("real_upd_unch_f1", "Update Unchanged F1"),
        ("noop_f1", "No-op Keep-Old F1"),
    ):
        bv = np.array([s[metric] for s in b["update"]["per_scenario"]])
        cv = np.array([s[metric] for s in c["update"]["per_scenario"]])
        diff = _stratified_bootstrap_ci_mean(cv - bv, strata, n_boot=n_boot)
        print(f"  {label:<28} diff: {diff['mean']:+.2f} pp  [95% CI: {diff['ci95_lo']:+.2f}, {diff['ci95_hi']:+.2f}]")


# ---------------------------------------------------------------------------
# 4. Main Strict BF16 Evaluation Runner
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_manifest_strict_bf16(
    dcm: DCMModel,
    tokenizer: Any,
    manifest: dict[str, Any],
    device: torch.device,
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    t0 = time.time()
    sys_p = manifest["system_prompt"]
    max_chunk_tokens = int(manifest["max_chunk_tokens"])
    max_new_tokens = int(manifest["max_new_tokens"])
    writer = dcm.writer
    head_v = next(hk for hk, *_ in writer._group_specs if "v_proj" in hk)
    head_up = next(hk for hk, *_ in writer._group_specs if "up_proj" in hk)

    # =======================================================================
    # PART 1: N=8 Independent Test Suite (100 episodes / 800 unique paras / 800 QAs)
    # =======================================================================
    n8_eps = manifest["n8_episodes"]
    print(f"\n[Test Eval] Running N=8 ({len(n8_eps)} eps, 800 QAs) in STRICT BF16...", flush=True)

    # Write all 100 N=8 episodes in strict BF16 (keep_kv=True for geometry stats)
    n8_mems, _ = _write_uniform_strict_bf16(
        dcm, tokenizer, [ep["chunks"] for ep in n8_eps], max_chunk_tokens, device, batch_size=16, keep_kv=True
    )
    persist_mib = n8_mems[0].strip_ephemeral().to(dtype=torch.bfloat16).persistent_memory_mib()

    # Write all 800 Solo single-chunk memories in strict BF16 (read-only BF16)
    solo_chunks = [[ep["chunks"][qa["source_chunk"]]] for ep in n8_eps for qa in ep["qas"]]
    solo_mems, _ = _write_uniform_strict_bf16(
        dcm, tokenizer, solo_chunks, max_chunk_tokens, device, batch_size=32, keep_kv=False
    )

    n8_qas_flat = [
        EpisodeQA(
            question=qa["question"],
            answer=qa["answer"],
            task_type=f"squad_c{int(qa['source_chunk'])}",
            alt_answers=tuple(qa["alt_answers"]),
            source_chunk=int(qa["source_chunk"]),
            eval_chunk=8,
            system_prompt=sys_p,
            use_qa_header=True,
        )
        for ep in n8_eps
        for qa in ep["qas"]
    ]

    rows_empty = _eval_qa_records_batched(
        dcm, tokenizer, [(qa, None) for qa in n8_qas_flat], device, max_new_tokens=max_new_tokens, eval_batch_size=eval_batch_size
    )
    rows_solo = _eval_qa_records_batched(
        dcm, tokenizer, [(qa, solo_mems[i]) for i, qa in enumerate(n8_qas_flat)], device, max_new_tokens=max_new_tokens, eval_batch_size=eval_batch_size
    )
    rows_full = _eval_qa_records_batched(
        dcm, tokenizer, [(qa, n8_mems[i // 8]) for i, qa in enumerate(n8_qas_flat)], device, max_new_tokens=max_new_tokens, eval_batch_size=eval_batch_size
    )

    # Effective rank & cond_reg across all 100 N=8 BF16 memories
    cond_reg_v, cond_reg_up, eff_rank_v, eff_rank_up = [], [], [], []
    for m in n8_mems:
        for head_key, _inf, _outf, indices in writer._group_specs:
            K_grp = torch.stack([m.layers[writer.target_specs[i].name].K_bank.to(device=device, dtype=torch.float32) for i in indices], dim=1)
            r_cur = K_grp.shape[2]
            gram = torch.matmul(K_grp, K_grp.transpose(-1, -2))
            eye = torch.eye(r_cur, device=device, dtype=torch.float32).view(1, 1, r_cur, r_cur)
            ridge_logit = writer.key_ridge_logits[head_key].view(1, 1, 1, 1)
            if head_key in writer.layer_ridge_deltas:
                ridge_logit = ridge_logit + writer.layer_ridge_deltas[head_key]
            ridge = F.softplus(ridge_logit) + writer.key_ridge_floor
            eig_raw = torch.linalg.eigvalsh(gram).clamp_min(1e-9)
            p_eig = eig_raw / eig_raw.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            erank = torch.exp(-(p_eig * p_eig.clamp_min(1e-12).log()).sum(dim=-1)).mean().item()
            eig_reg = torch.linalg.eigvalsh(gram + ridge * eye).clamp_min(1e-9)
            creg = (eig_reg[..., -1] / eig_reg[..., 0]).mean().item()
            if "v_proj" in head_key:
                cond_reg_v.append(creg); eff_rank_v.append(erank)
            else:
                cond_reg_up.append(creg); eff_rank_up.append(erank)

    # Per-episode aggregation for paired bootstrap
    per_ep_n8: list[dict[str, Any]] = []
    pos_f1 = [[] for _ in range(8)]
    for ei in range(len(n8_eps)):
        s, e = ei * 8, (ei + 1) * 8
        rf = rows_full[s:e]
        rs = rows_solo[s:e]
        re = rows_empty[s:e]
        for k in range(8):
            pos_f1[k].append(rf[k]["f1"] * 100.0)
        ep_f_tok = sum(r["tok_cnt"] for r in rf)
        per_ep_n8.append({
            "ep_id": ei,
            "full_f1": 100.0 * sum(r["f1"] for r in rf) / 8.0,
            "full_em": 100.0 * sum(r["em"] for r in rf) / 8.0,
            "full_nll": sum(r["nll_sum"] for r in rf) / max(1, ep_f_tok),
            "full_top1": 100.0 * sum(r["tok0_top1"] for r in rf) / 8.0,
            "full_top5": 100.0 * sum(r["tok0_top5"] for r in rf) / 8.0,
            "early_f1": 100.0 * sum(r["f1"] for r in rf[:4]) / 4.0,
            "recent_f1": 100.0 * sum(r["f1"] for r in rf[4:]) / 4.0,
            "solo_f1": 100.0 * sum(r["f1"] for r in rs) / 8.0,
            "empty_f1": 100.0 * sum(r["f1"] for r in re) / 8.0,
        })

    f1_full_arr = np.array([ep["full_f1"] for ep in per_ep_n8])
    f1_solo_arr = np.array([ep["solo_f1"] for ep in per_ep_n8])
    f1_emp_arr = np.array([ep["empty_f1"] for ep in per_ep_n8])
    nll_full_arr = np.array([ep["full_nll"] for ep in per_ep_n8])
    early_arr = np.array([ep["early_f1"] for ep in per_ep_n8])
    recent_arr = np.array([ep["recent_f1"] for ep in per_ep_n8])

    ci_n8_f1 = _bootstrap_ci_mean(f1_full_arr)
    ci_n8_nll = _bootstrap_ci_mean(nll_full_arr)
    ci_n8_solo = _bootstrap_ci_mean(f1_solo_arr)
    ci_n8_early = _bootstrap_ci_mean(early_arr)
    ci_n8_recent = _bootstrap_ci_mean(recent_arr)

    full_tok_nll = sum(r["nll_sum"] for r in rows_full) / max(1, sum(r["tok_cnt"] for r in rows_full))
    solo_tok_nll = sum(r["nll_sum"] for r in rows_solo) / max(1, sum(r["tok_cnt"] for r in rows_solo))
    retention_pct = 100.0 * (ci_n8_f1["mean"] - float(f1_emp_arr.mean())) / max(1e-3, ci_n8_solo["mean"] - float(f1_emp_arr.mean()))

    print(
        f"  [N=8 Test 100 eps / 800 QAs | Strict BF16 {persist_mib:.3f} MiB]\n"
        f"    Empty F1 = {f1_emp_arr.mean():5.2f}% | Solo F1 = {ci_n8_solo['mean']:5.2f}% (NLL={solo_tok_nll:.3f})\n"
        f"    Full  F1 = {ci_n8_f1['mean']:5.2f}% [95% CI: {ci_n8_f1['ci95_lo']:.2f}, {ci_n8_f1['ci95_hi']:.2f}] | "
        f"EM = {100.0*sum(r['em'] for r in rows_full)/800:5.2f}% | Ret = {retention_pct:5.1f}%\n"
        f"    Full NLL = {full_tok_nll:.3f} [ep-CI: {ci_n8_nll['ci95_lo']:.3f}, {ci_n8_nll['ci95_hi']:.3f}] | "
        f"Top1 = {100.0*sum(r['tok0_top1'] for r in rows_full)/800:5.2f}% | Top5 = {100.0*sum(r['tok0_top5'] for r in rows_full)/800:5.2f}%\n"
        f"    Early    = {ci_n8_early['mean']:5.2f}% | Recent = {ci_n8_recent['mean']:5.2f}% (E-R = {ci_n8_early['mean']-ci_n8_recent['mean']:+.2f}pp)\n"
        f"    By pos   : " + "  ".join(f"c{k}={sum(pos_f1[k])/100:4.1f}%" for k in range(8)) + "\n"
        f"    Geometry : cond_reg V={sum(cond_reg_v)/len(cond_reg_v):.1f} Up={sum(cond_reg_up)/len(cond_reg_up):.1f} | "
        f"eff_rank V={sum(eff_rank_v)/len(eff_rank_v):.2f}/32 Up={sum(eff_rank_up)/len(eff_rank_up):.2f}/8",
        flush=True,
    )

    del n8_mems, solo_mems

    # =======================================================================
    # PART 2: Update Independent Test Suite (200 base scenarios x 4 phrasings = 800 evals)
    # =======================================================================
    upd_scenarios = manifest["update_scenarios"]
    print(f"\n[Test Eval] Running Update ({len(upd_scenarios)} scenarios x 4 phrasings = 800 seq evals) in STRICT BF16...", flush=True)

    # Group scenarios by num_chunks for fast uniform batched writing
    var_names = ("clean_overwrite", "explicit_correction", "reversed_order", "noop")
    pre_unch_rows_by_sid: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}

    # 2a) Pre-update baseline (write chunks[0..old_idx] once per scenario, streaming by length)
    by_pre_len: dict[int, list[dict[str, Any]]] = {}
    for sc in upd_scenarios:
        by_pre_len.setdefault(sc["old_idx"] + 1, []).append(sc)
    for plen, sc_list in sorted(by_pre_len.items()):
        mems_pre, _ = _write_uniform_strict_bf16(
            dcm, tokenizer, [sc["variants"]["clean_overwrite"]["chunks_squad"][:plen] for sc in sc_list],
            max_chunk_tokens, device, batch_size=16, keep_kv=False,
        )
        pre_qa_items: list[tuple[EpisodeQA, DynamicMemoryState]] = []
        for sc, m_pre in zip(sc_list, mems_pre):
            pre_qa_items.append((EpisodeQA(question=sc["same_q"], answer=sc["same_ans"], task_type="update_same_entity_unchanged", source_chunk=sc["old_idx"], eval_chunk=sc["old_idx"] + 1, system_prompt=sys_p, use_qa_header=True), m_pre))
            pre_qa_items.append((EpisodeQA(question=sc["other_q"], answer=sc["other_ans"], task_type="update_other_entity_unchanged", source_chunk=sc["old_idx"], eval_chunk=sc["old_idx"] + 1, system_prompt=sys_p, use_qa_header=True), m_pre))
        pre_rows_flat = _eval_qa_records_batched(dcm, tokenizer, pre_qa_items, device, max_new_tokens=max_new_tokens, eval_batch_size=eval_batch_size)
        for idx_s, sc in enumerate(sc_list):
            pre_unch_rows_by_sid[sc["scenario_id"]] = (pre_rows_flat[2 * idx_s], pre_rows_flat[2 * idx_s + 1])
        del mems_pre, pre_qa_items

    # 2b) Full sequential (+SQuAD), Seq (clean), and C_new only (+SQuAD) — streamed in chunks of 64 to keep RAM < 0.5 GB
    seq_sq_results: dict[tuple[int, str], dict[str, Any]] = {}
    seq_cl_results: dict[tuple[int, str], dict[str, Any]] = {}
    cnew_sq_results: dict[tuple[int, str], dict[str, Any]] = {}

    for mode_key, target_dict in (
        ("seq_squad", seq_sq_results),
        ("seq_clean", seq_cl_results),
        ("cnew_squad", cnew_sq_results),
    ):
        t_pass = time.time()
        print(f"    -> Update pass: {mode_key} (800 evals)...", flush=True)
        eval_unch = mode_key == "seq_squad"
        by_len: dict[int, list[tuple[dict[str, Any], str]]] = {}
        for sc in upd_scenarios:
            for vn in var_names:
                L = 1 if mode_key == "cnew_squad" else int(sc["num_chunks"])
                by_len.setdefault(L, []).append((sc, vn))

        for L, pair_list in sorted(by_len.items()):
            stream_chunk = 64
            for s_i in range(0, len(pair_list), stream_chunk):
                sub_pairs = pair_list[s_i : s_i + stream_chunk]
                if mode_key == "cnew_squad":
                    chunks_batch = [[sc["variants"][vn]["chunks_squad"][sc["new_idx"]]] for sc, vn in sub_pairs]
                elif mode_key == "seq_clean":
                    chunks_batch = [sc["variants"][vn]["chunks_clean"] for sc, vn in sub_pairs]
                else:
                    chunks_batch = [sc["variants"][vn]["chunks_squad"] for sc, vn in sub_pairs]

                mems_end, _ = _write_uniform_strict_bf16(
                    dcm, tokenizer, chunks_batch, max_chunk_tokens, device, batch_size=32 if L <= 2 else 16, keep_kv=False
                )
                new_qa_items: list[tuple[EpisodeQA, DynamicMemoryState]] = []
                unch_qa_items: list[tuple[EpisodeQA, DynamicMemoryState]] = []
                for (sc, vn), m_end in zip(sub_pairs, mems_end):
                    vobj = sc["variants"][vn]
                    new_qa_items.append((
                        EpisodeQA(
                            question=sc["upd_q"],
                            answer=vobj["gold_answer"],
                            task_type=f"update_{vn}",
                            old_answer=vobj["stale_answer"],
                            source_chunk=sc["new_idx"],
                            eval_chunk=sc["num_chunks"],
                            system_prompt=sys_p,
                            use_qa_header=True,
                        ),
                        m_end,
                    ))
                    if eval_unch:
                        unch_qa_items.append((EpisodeQA(question=sc["same_q"], answer=sc["same_ans"], task_type="update_same_entity_unchanged", source_chunk=sc["old_idx"], eval_chunk=sc["num_chunks"], system_prompt=sys_p, use_qa_header=True), m_end))
                        unch_qa_items.append((EpisodeQA(question=sc["other_q"], answer=sc["other_ans"], task_type="update_other_entity_unchanged", source_chunk=sc["old_idx"], eval_chunk=sc["num_chunks"], system_prompt=sys_p, use_qa_header=True), m_end))

                new_rows = _eval_qa_records_batched(
                    dcm, tokenizer, new_qa_items, device, max_new_tokens=max_new_tokens, eval_batch_size=eval_batch_size, eval_old_nll=True
                )
                unch_rows = (
                    _eval_qa_records_batched(dcm, tokenizer, unch_qa_items, device, max_new_tokens=max_new_tokens, eval_batch_size=eval_batch_size)
                    if eval_unch
                    else []
                )
                for idx_p, (sc, vn) in enumerate(sub_pairs):
                    rn = new_rows[idx_p]
                    entry = {
                        "f1": rn["f1"] * 100.0,
                        "em": rn["em"] * 100.0,
                        "stale_em": rn["stale_em"] * 100.0,
                        "neither_em": 100.0 if (rn["em"] < 1.0 and rn["stale_em"] < 1.0) else 0.0,
                        "new_nll": rn["nll_mean"],
                        "old_nll": rn["old_nll_mean"],
                        "new_beats_old": 100.0 if (rn["old_nll_mean"] is not None and rn["nll_mean"] < rn["old_nll_mean"]) else 0.0,
                    }
                    if eval_unch:
                        rsame = unch_rows[2 * idx_p]
                        rother = unch_rows[2 * idx_p + 1]
                        entry["same_unch_f1"] = rsame["f1"] * 100.0
                        entry["same_unch_em"] = rsame["em"] * 100.0
                        entry["other_unch_f1"] = rother["f1"] * 100.0
                        entry["other_unch_em"] = rother["em"] * 100.0
                        entry["unch_f1"] = 0.5 * (entry["same_unch_f1"] + entry["other_unch_f1"])
                        entry["unch_em"] = 0.5 * (entry["same_unch_em"] + entry["other_unch_em"])
                    target_dict[(sc["scenario_id"], vn)] = entry
                del mems_end, new_qa_items, unch_qa_items
        print(f"       done {mode_key} in {time.time()-t_pass:.1f}s", flush=True)

    # Per-scenario aggregated metrics for stratified bootstrap
    real_vars = ("clean_overwrite", "explicit_correction", "reversed_order")
    per_scenario: list[dict[str, Any]] = []
    strata: list[str] = []
    collat_correct_before = 0
    collat_wrong_after = 0

    for sc in upd_scenarios:
        sid = sc["scenario_id"]
        strata.append(f"n{sc['num_chunks']}_{sc['attribute']}")
        pre_same, pre_other = pre_unch_rows_by_sid[sid]
        for vn in real_vars:
            sq_e = seq_sq_results[(sid, vn)]
            if pre_same["em"] >= 1.0:
                collat_correct_before += 1
                if sq_e["same_unch_em"] < 100.0:
                    collat_wrong_after += 1
            if pre_other["em"] >= 1.0:
                collat_correct_before += 1
                if sq_e["other_unch_em"] < 100.0:
                    collat_wrong_after += 1

        per_scenario.append({
            "scenario_id": sid,
            "num_chunks": sc["num_chunks"],
            "attribute": sc["attribute"],
            "post_distractors": sc["post_distractors"],
            "real_upd_new_f1": sum(seq_sq_results[(sid, v)]["f1"] for v in real_vars) / 3.0,
            "real_upd_new_em": sum(seq_sq_results[(sid, v)]["em"] for v in real_vars) / 3.0,
            "real_upd_stale_em": sum(seq_sq_results[(sid, v)]["stale_em"] for v in real_vars) / 3.0,
            "real_upd_neither_em": sum(seq_sq_results[(sid, v)]["neither_em"] for v in real_vars) / 3.0,
            "real_upd_unch_f1": sum(seq_sq_results[(sid, v)]["unch_f1"] for v in real_vars) / 3.0,
            "real_upd_same_unch_f1": sum(seq_sq_results[(sid, v)]["same_unch_f1"] for v in real_vars) / 3.0,
            "real_upd_other_unch_f1": sum(seq_sq_results[(sid, v)]["other_unch_f1"] for v in real_vars) / 3.0,
            "real_upd_clean_f1": sum(seq_cl_results[(sid, v)]["f1"] for v in real_vars) / 3.0,
            "real_upd_cnew_f1": sum(cnew_sq_results[(sid, v)]["f1"] for v in real_vars) / 3.0,
            "noop_f1": seq_sq_results[(sid, "noop")]["f1"],
            "noop_em": seq_sq_results[(sid, "noop")]["em"],
            "by_variant_seq_squad": {v: seq_sq_results[(sid, v)] for v in var_names},
        })

    ci_upd_new = _stratified_bootstrap_ci_mean(np.array([s["real_upd_new_f1"] for s in per_scenario]), strata)
    ci_upd_stale = _stratified_bootstrap_ci_mean(np.array([s["real_upd_stale_em"] for s in per_scenario]), strata)
    ci_upd_unch = _stratified_bootstrap_ci_mean(np.array([s["real_upd_unch_f1"] for s in per_scenario]), strata)
    ci_noop = _stratified_bootstrap_ci_mean(np.array([s["noop_f1"] for s in per_scenario]), strata)
    collateral_pct = 100.0 * collat_wrong_after / max(1, collat_correct_before)

    by_variant_summary: dict[str, Any] = {}
    for vn in var_names:
        sq_list = [seq_sq_results[(sc["scenario_id"], vn)] for sc in upd_scenarios]
        cl_list = [seq_cl_results[(sc["scenario_id"], vn)] for sc in upd_scenarios]
        cn_list = [cnew_sq_results[(sc["scenario_id"], vn)] for sc in upd_scenarios]
        n_v = len(sq_list)
        by_variant_summary[vn] = {
            "seq_squad_f1": sum(x["f1"] for x in sq_list) / n_v,
            "seq_squad_em": sum(x["em"] for x in sq_list) / n_v,
            "seq_squad_stale_em": sum(x["stale_em"] for x in sq_list) / n_v,
            "seq_squad_neither_em": sum(x["neither_em"] for x in sq_list) / n_v,
            "seq_squad_unch_f1": sum(x["unch_f1"] for x in sq_list) / n_v,
            "seq_squad_nll_diff": sum((x["new_nll"] - x["old_nll"]) for x in sq_list) / n_v,
            "seq_squad_new_beats_old_pct": sum(x["new_beats_old"] for x in sq_list) / n_v,
            "seq_clean_f1": sum(x["f1"] for x in cl_list) / n_v,
            "cnew_squad_f1": sum(x["f1"] for x in cn_list) / n_v,
        }

    by_n_summary: dict[str, Any] = {}
    for n_val in (2, 4, 8):
        sub = [s for s in per_scenario if s["num_chunks"] == n_val]
        by_n_summary[f"n{n_val}"] = {
            "count": len(sub),
            "new_f1": sum(s["real_upd_new_f1"] for s in sub) / len(sub),
            "new_em": sum(s["real_upd_new_em"] for s in sub) / len(sub),
            "stale_em": sum(s["real_upd_stale_em"] for s in sub) / len(sub),
            "unch_f1": sum(s["real_upd_unch_f1"] for s in sub) / len(sub),
            "noop_f1": sum(s["noop_f1"] for s in sub) / len(sub),
        }

    by_post_dist: dict[str, Any] = {}
    for pd in sorted({s["post_distractors"] for s in per_scenario}):
        sub = [s for s in per_scenario if s["post_distractors"] == pd]
        by_post_dist[f"post_{pd}"] = {
            "count": len(sub),
            "new_f1": sum(s["real_upd_new_f1"] for s in sub) / len(sub),
            "unch_f1": sum(s["real_upd_unch_f1"] for s in sub) / len(sub),
        }

    print(
        f"  [Update Test 200 scenarios x 3 real phrasings = 600 evals + 200 noop | Strict BF16]\n"
        f"    Real Update New F1 = {ci_upd_new['mean']:5.2f}% [95% CI: {ci_upd_new['ci95_lo']:.2f}, {ci_upd_new['ci95_hi']:.2f}]\n"
        f"    Real Update Stale  = {ci_upd_stale['mean']:5.2f}% [95% CI: {ci_upd_stale['ci95_lo']:.2f}, {ci_upd_stale['ci95_hi']:.2f}]\n"
        f"    Unchanged F1       = {ci_upd_unch['mean']:5.2f}% [95% CI: {ci_upd_unch['ci95_lo']:.2f}, {ci_upd_unch['ci95_hi']:.2f}] | Collateral = {collateral_pct:5.1f}% ({collat_wrong_after}/{collat_correct_before})\n"
        f"    No-op Keep-Old F1  = {ci_noop['mean']:5.2f}% [95% CI: {ci_noop['ci95_lo']:.2f}, {ci_noop['ci95_hi']:.2f}]\n"
        f"    By length  : N2={by_n_summary['n2']['new_f1']:5.2f}% (Unch {by_n_summary['n2']['unch_f1']:5.2f}%) | "
        f"N4={by_n_summary['n4']['new_f1']:5.2f}% (Unch {by_n_summary['n4']['unch_f1']:5.2f}%) | "
        f"N8={by_n_summary['n8']['new_f1']:5.2f}% (Unch {by_n_summary['n8']['unch_f1']:5.2f}%)",
        flush=True,
    )
    print(f"    {'Phrasing (200 sc)':<20} | {'Seq(+sq)':>8} | {'EM':>5} | {'Stale':>5} | {'Unch':>6} | {'Seq(cln)':>8} | {'Cnew(+sq)':>9} | {'N<O%':>5}", flush=True)
    for vn in var_names:
        v = by_variant_summary[vn]
        print(
            f"    {vn:<20} | {v['seq_squad_f1']:7.2f}% | {v['seq_squad_em']:4.1f}% | {v['seq_squad_stale_em']:4.1f}% | "
            f"{v['seq_squad_unch_f1']:5.2f}% | {v['seq_clean_f1']:7.2f}% | {v['cnew_squad_f1']:8.2f}% | {v['seq_squad_new_beats_old_pct']:4.1f}%",
            flush=True,
        )

    return {
        "manifest_version": manifest["version"],
        "strict_bf16": True,
        "persistent_mib": persist_mib,
        "elapsed_sec": time.time() - t0,
        "n8": {
            "empty_f1": float(f1_emp_arr.mean()),
            "solo_f1": ci_n8_solo,
            "solo_tok_nll": solo_tok_nll,
            "full_f1": ci_n8_f1,
            "full_em": 100.0 * sum(r["em"] for r in rows_full) / 800.0,
            "full_tok_nll": full_tok_nll,
            "full_ep_nll": ci_n8_nll,
            "tok0_top1": 100.0 * sum(r["tok0_top1"] for r in rows_full) / 800.0,
            "tok0_top5": 100.0 * sum(r["tok0_top5"] for r in rows_full) / 800.0,
            "retention_pct": retention_pct,
            "early_f1": ci_n8_early,
            "recent_f1": ci_n8_recent,
            "by_pos_f1": [sum(pos_f1[k]) / 100.0 for k in range(8)],
            "cond_reg_v": sum(cond_reg_v) / len(cond_reg_v),
            "cond_reg_up": sum(cond_reg_up) / len(cond_reg_up),
            "eff_rank_v": sum(eff_rank_v) / len(eff_rank_v),
            "eff_rank_up": sum(eff_rank_up) / len(eff_rank_up),
            "per_episode": per_ep_n8,
        },
        "update": {
            "real_upd_new_f1": ci_upd_new,
            "real_upd_stale_em": ci_upd_stale,
            "real_upd_unch_f1": ci_upd_unch,
            "collateral_pct": collateral_pct,
            "collateral_counts": {"wrong_after": collat_wrong_after, "correct_before": collat_correct_before},
            "noop_f1": ci_noop,
            "by_variant": by_variant_summary,
            "by_length": by_n_summary,
            "by_post_distractors": by_post_dist,
            "per_scenario": per_scenario,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build locked Stage 2 test manifest and run strict BF16 eval.")
    parser.add_argument("--config", type=str, default="configs/phase4_s2_v32_up8_kvbank.yaml")
    parser.add_argument("--checkpoint", type=str, default="runs/phase4_s2_v32_up8_kvbank/best.pt")
    parser.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--rebuild-manifest", action="store_true")
    parser.add_argument("--output", type=str, default="runs/phase4_s2_v32_up8_kvbank/test_eval_B0_bf16.json")
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "CAND_JSON"), default=None)
    args = parser.parse_args()

    if args.compare:
        compare_two_runs(args.compare[0], args.compare[1])
        return

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2 Test] Loading {cfg.model.model_name} + {args.checkpoint} on {device}...", flush=True)
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    extra = dcm.load_checkpoint(args.checkpoint, strict=True)
    dcm.eval()
    dcm.writer.selection_noise_active = False

    manifest_path = Path(args.manifest)
    if args.rebuild_manifest or not manifest_path.exists():
        print(f"[Stage 2 Test] Building locked test manifest -> {manifest_path}", flush=True)
        manifest = build_locked_test_manifest(
            tokenizer,
            seed=20261214,
            max_chunk_words=cfg.data.max_chunk_words,
            max_chunk_tokens=cfg.data.max_chunk_tokens,
            out_path=manifest_path,
        )
        print(f"[Stage 2 Test] Manifest built: {manifest['stats']}", flush=True)
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[Stage 2 Test] Loaded locked manifest {manifest_path}: {manifest['stats']}", flush=True)

    result = evaluate_manifest_strict_bf16(
        dcm, tokenizer, manifest, device, eval_batch_size=args.eval_batch_size
    )
    result["config"] = args.config
    result["checkpoint"] = args.checkpoint
    result["checkpoint_step"] = extra.get("step")

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n[Stage 2 Test] Finished in {result['elapsed_sec']:.1f}s -> saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
