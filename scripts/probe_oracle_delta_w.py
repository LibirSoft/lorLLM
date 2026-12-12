"""30-minute Oracle DeltaW Gate Test on unseen SQuAD val & Counterfactual probes.

Tests whether frozen Qwen3-0.6B can genuinely read arbitrary unseen SQuAD QA answers
and counterfactual span-swap updates from a tiny fixed-size rank-8/16 DeltaW
(2.625-5.25 MiB = 24-48 raw KV tokens) optimized strictly from the paragraph text
alone (ZERO exposure to ground-truth SQuAD evaluation questions).

Arms:
  Baselines (N=1, 24 unseen val paras): Teacher (Full Context), Empty (No Memory)
  Arm 1: Oracle-NTP (N=1, r=16, v_proj+up_proj, 5.25 MiB)
  Arm 2: Oracle-Distill (N=1, r=16, v_proj+up_proj, 5.25 MiB) + 16 unseen CF probes
  Arm 3: Oracle-Distill (N=1, r=8,  v_proj+up_proj, 2.625 MiB)
  Arm 4: Oracle-Distill (N=1, r=16, v_proj+down_proj, 5.25 MiB)
  Arm 5: Oracle-Distill-N4 (6 groups x 4 disjoint paras packed into ONE r=16 DeltaW)
         using the stronger MLP target between Arm 2 and Arm 4, plus baselines
         (Teacher, Empty, Equal-Byte 48-token Sliding Window).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from dcm.config import LoRAConfig, ModelConfig
from dcm.data.multi_chunk import EpisodeQA, MultiChunkEpisode
from dcm.data.natural_episodes import (
    EXTRACTIVE_SYSTEM_PROMPTS,
    SquadMultiChunkSource,
    compute_em,
    compute_token_f1,
    max_metric_over_golds,
    normalize_squad_answer,
)
from dcm.data.synthetic import format_chat_prompt
from dcm.dynamic_lora import (
    DynamicLayerState,
    DynamicLoRAManager,
    DynamicMemoryState,
    TargetModuleSpec,
    inject_dynamic_lora,
)
from dcm.model import load_base_model_and_tokenizer


# Bytes per BF16 KV token on Qwen3-0.6B (28 layers x 2 (K,V) x 8 KV heads x 128 dim x 2 bytes)
KV_BYTES_PER_TOKEN = 112 * 1024

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_NUMBER_YEAR_RE = re.compile(
    r"\b\d+(?:[.,:/-]\d+)*(?:\s?(?:%|million|billion|thousand|km|miles|years|BCE|CE|AD|BC))?\b"
)
_QUOTED_RE = re.compile(r'"([^"]{2,40})"')
_CAP_PHRASE_RE = re.compile(r"\b[A-Z][a-zA-Z0-9'-]+(?:\s+[A-Z][a-zA-Z0-9'-]+){0,3}\b")
_LONG_WORD_RE = re.compile(r"\b[a-zA-Z]{7,}\b")
_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "they", "were", "have",
    "which", "their", "would", "there", "about", "could", "other", "after", "first",
    "between", "because", "however", "during", "through", "another", "although",
    "several", "without", "within", "against", "including", "following", "example",
    "generally", "usually", "sometimes", "became", "already", "though",
}

_QA_BLOCK_RE = re.compile(
    r"(?:^|\n)\s*(?:\d+[\.\)]\s*)?(?:Q|Question)\s*:\s*(.+?)\s*\n\s*(?:A|Answer)\s*:\s*(.+?)(?=\n\s*(?:\d+[\.\)]\s*)?(?:Q|Question)\s*:|\Z)",
    flags=re.IGNORECASE | re.DOTALL,
)
_QA_INLINE_RE = re.compile(
    r"(?:Q|Question)\s*:\s*(.+?)\s*(?:\||;|\t)\s*(?:A|Answer)\s*:\s*(.+)",
    flags=re.IGNORECASE,
)


@dataclass
class PrecomputedProbe:
    family: str  # "self_qa" | "cloze" | "cont"
    question: str
    answer: str
    student_ids: list[int]
    student_labels: list[int]
    top_vals: torch.Tensor  # [N_tok, K] bfloat16 on CPU
    top_idx: torch.Tensor   # [N_tok, K] int32 on CPU
    targets: torch.Tensor   # [N_tok] int64 on CPU


# ---------------------------------------------------------------------------
# Episode & CF Construction
# ---------------------------------------------------------------------------

def deduplicate_episode_qas(ep: MultiChunkEpisode) -> MultiChunkEpisode:
    seen: set[str] = set()
    deduped: list[EpisodeQA] = []
    for qa in ep.final_qas:
        key = qa.question.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(qa)
    return MultiChunkEpisode(
        chunks=list(ep.chunks),
        intermediate_qas=[],
        final_qas=deduped,
        source=ep.source,
        pure_distractor_chunks=ep.pure_distractor_chunks,
    )


def build_unique_squad_episodes(
    squad_src: SquadMultiChunkSource,
    num_paragraphs: int,
    max_qas_per_para: int,
    seed: int,
    offset: int = 19_000,
) -> list[MultiChunkEpisode]:
    rng = random.Random(seed + offset)
    episodes: list[MultiChunkEpisode] = []
    seen: set[str] = set()
    attempts = 0
    while len(episodes) < num_paragraphs and attempts < num_paragraphs * 30:
        attempts += 1
        ep = squad_src.sample_episode(
            num_chunks=1,
            rng=rng,
            deterministic_prompt=True,
            max_qas_per_target=max_qas_per_para,
        )
        ep = deduplicate_episode_qas(ep)
        key = ep.chunks[0]
        if key in seen or not ep.final_qas:
            continue
        seen.add(key)
        episodes.append(ep)
    if len(episodes) < num_paragraphs:
        raise RuntimeError(
            f"Only built {len(episodes)}/{num_paragraphs} unique SQuAD episodes."
        )
    return episodes


def build_val_cf_probes(
    episodes: list[MultiChunkEpisode], seed: int, max_probes: int = 16
) -> list[dict[str, Any]]:
    cf_rng = random.Random(seed + 37_000)
    unique_items: list[tuple[int, EpisodeQA]] = []
    all_cands: list[tuple[int, str]] = []
    for ep_idx, ep in enumerate(episodes):
        seen_q: set[str] = set()
        chunk = ep.chunks[0]
        body = chunk.split(": ", 1)[1] if ": " in chunk else chunk
        for qa in ep.final_qas:
            q_key = qa.question.strip()
            if q_key in seen_q:
                continue
            seen_q.add(q_key)
            ans = qa.answer.strip()
            if len(ans) < 2 or not normalize_squad_answer(ans):
                continue
            pat_str = (
                (r"(?<!\w)" if ans[0].isalnum() else "")
                + re.escape(ans)
                + (r"(?!\w)" if ans[-1].isalnum() else "")
            )
            if not re.search(pat_str, body, flags=re.IGNORECASE):
                continue
            unique_items.append((ep_idx, qa))
            all_cands.append((ep_idx, ans))

    cf_rng.shuffle(unique_items)
    probes: list[dict[str, Any]] = []
    for ep_idx, qa in unique_items:
        if len(probes) >= max_probes:
            break
        gold_orig = qa.answer.strip()
        norm_orig = normalize_squad_answer(gold_orig)
        orig_chunk = episodes[ep_idx].chunks[0]
        norm_chunk = normalize_squad_answer(orig_chunk)
        has_dig = any(c.isdigit() for c in gold_orig)

        same_type = [
            c
            for c in all_cands
            if c[0] != ep_idx and (any(ch.isdigit() for ch in c[1]) == has_dig)
        ]
        other = [c for c in all_cands if c[0] != ep_idx]
        cf_rng.shuffle(same_type)
        cf_rng.shuffle(other)

        chosen_cf = None
        for _, cand in same_type + other:
            norm_c = normalize_squad_answer(cand)
            if norm_c != norm_orig and norm_c not in norm_chunk:
                chosen_cf = cand
                break
        if chosen_cf is None:
            continue

        pat_str = (
            (r"(?<!\w)" if gold_orig[0].isalnum() else "")
            + re.escape(gold_orig)
            + (r"(?!\w)" if gold_orig[-1].isalnum() else "")
        )
        cf_chunk = re.sub(pat_str, lambda _: chosen_cf, orig_chunk, flags=re.IGNORECASE)
        if cf_chunk == orig_chunk or norm_orig in normalize_squad_answer(cf_chunk):
            continue
        probes.append(
            {
                "qa": qa,
                "cf_chunk": cf_chunk,
                "gold_orig": gold_orig,
                "gold_cf": chosen_cf,
            }
        )
    if len(probes) < max_probes:
        raise RuntimeError(f"Only built {len(probes)}/{max_probes} clean CF probes.")
    return probes


def build_n4_groups(
    n1_episodes: list[MultiChunkEpisode], num_groups: int
) -> list[MultiChunkEpisode]:
    """Pack groups of 4 disjoint N=1 episodes into N=4 MultiChunkEpisodes."""
    needed = num_groups * 4
    if len(n1_episodes) < needed:
        raise ValueError(f"Need {needed} N=1 episodes for {num_groups} N=4 groups.")

    pool = list(n1_episodes[:needed])
    # Greedy reorder so no 4-chunk group repeats an article title if avoidable
    ordered: list[MultiChunkEpisode] = []
    remaining = list(pool)
    for _ in range(num_groups):
        group_eps: list[MultiChunkEpisode] = []
        used_titles: set[str] = set()
        for _slot in range(4):
            chosen_idx = 0
            for idx, cand in enumerate(remaining):
                title = cand.chunks[0].split(":", 1)[0].strip()
                if title not in used_titles:
                    chosen_idx = idx
                    break
            chosen = remaining.pop(chosen_idx)
            used_titles.add(chosen.chunks[0].split(":", 1)[0].strip())
            group_eps.append(chosen)
        ordered.extend(group_eps)

    groups: list[MultiChunkEpisode] = []
    for g in range(num_groups):
        sub = ordered[g * 4 : (g + 1) * 4]
        chunks = [ep.chunks[0] for ep in sub]
        final_qas: list[EpisodeQA] = []
        for c_idx, ep in enumerate(sub):
            for qa in ep.final_qas:
                final_qas.append(
                    EpisodeQA(
                        question=qa.question,
                        answer=qa.answer,
                        task_type=f"chunk{c_idx}",
                        source_chunk=c_idx,
                        eval_chunk=4,
                        old_answer=qa.old_answer,
                        system_prompt=qa.system_prompt,
                        use_qa_header=qa.use_qa_header,
                        alt_answers=qa.alt_answers,
                        gold_span=qa.gold_span,
                    )
                )
        groups.append(
            MultiChunkEpisode(
                chunks=chunks,
                intermediate_qas=[],
                final_qas=final_qas,
                source="squad_n4",
            )
        )
    return groups


# ---------------------------------------------------------------------------
# DeltaW Initialization & Exact Byte Accounting
# ---------------------------------------------------------------------------

def init_oracle_delta_w(
    specs: list[TargetModuleSpec],
    active_suffixes: set[str],
    rank: int,
    device: torch.device,
) -> tuple[DynamicMemoryState, list[nn.Parameter], dict[str, float]]:
    layers: dict[str, DynamicLayerState] = {}
    params: list[nn.Parameter] = []
    total_elems = 0
    for sp in specs:
        if sp.suffix not in active_suffixes:
            continue
        A = nn.Parameter(
            torch.empty(1, rank, sp.in_features, device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(A.view(rank, sp.in_features), a=math.sqrt(5))
        B = nn.Parameter(
            torch.zeros(1, sp.out_features, rank, device=device, dtype=torch.float32)
        )
        layers[sp.name] = DynamicLayerState(B=B, A=A)
        params.extend([A, B])
        total_elems += A.numel() + B.numel()

    if not layers:
        raise ValueError(f"No specs matched active_suffixes={active_suffixes!r}")

    bf16_bytes = total_elems * 2
    mib = bf16_bytes / (1024.0 * 1024.0)
    equiv_kv_tokens = bf16_bytes / float(KV_BYTES_PER_TOKEN)
    info = {
        "num_modules": float(len(layers)),
        "total_params": float(total_elems),
        "bf16_mib": float(mib),
        "equiv_kv_tokens": float(equiv_kv_tokens),
    }
    return DynamicMemoryState(layers=layers), params, info


# ---------------------------------------------------------------------------
# Paragraph-Only Probe Generator (ZERO access to real SQuAD eval QAs)
# ---------------------------------------------------------------------------

def parse_self_qa_pairs(text: str) -> list[tuple[str, str]]:
    """Parse Teacher-generated Q:/A: blocks robustly."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    pairs: list[tuple[str, str]] = []
    for m in _QA_BLOCK_RE.finditer(cleaned):
        q = re.sub(r"\s+", " ", m.group(1)).strip(" -*\t\"'")
        a = re.sub(r"\s+", " ", m.group(2).splitlines()[0]).strip(" -*\t\"'")
        if q and a:
            pairs.append((q, a))
    if not pairs:
        for line in cleaned.splitlines():
            m = _QA_INLINE_RE.search(line)
            if m:
                q = re.sub(r"\s+", " ", m.group(1)).strip(" -*\t\"'")
                a = re.sub(r"\s+", " ", m.group(2)).strip(" -*\t\"'")
                if q and a:
                    pairs.append((q, a))

    deduped: list[tuple[str, str]] = []
    seen_q: set[str] = set()
    for q, a in pairs:
        if len(q.split()) < 3 or len(a.split()) > 25 or len(a) < 1:
            continue
        q_norm = q.lower()
        if q_norm in seen_q:
            continue
        seen_q.add(q_norm)
        deduped.append((q, a))
    return deduped


def build_span_cloze_probes(
    title: str, body: str, max_probes: int = 8
) -> list[tuple[str, str]]:
    """Extract salient non-stopword spans across sentences for masked-span cloze."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(body) if len(s.strip().split()) >= 6]
    per_sent_cands: list[tuple[str, list[str]]] = []
    for sent in sentences:
        cands: list[str] = []
        for m in _QUOTED_RE.finditer(sent):
            cands.append(m.group(1).strip())
        for m in _NUMBER_YEAR_RE.finditer(sent):
            cands.append(m.group(0).strip())
        for m in _CAP_PHRASE_RE.finditer(sent):
            if m.start() > 0:
                cands.append(m.group(0).strip())
        for m in _LONG_WORD_RE.finditer(sent):
            w = m.group(0).strip()
            if w.lower() not in _STOPWORDS:
                cands.append(w)

        filtered: list[str] = []
        seen_local: set[str] = set()
        for c in cands:
            c_clean = c.strip(".,;:!?\"'()")
            if len(c_clean) < 2 or c_clean.lower() in _STOPWORDS:
                continue
            if title and c_clean.lower() == title.lower():
                continue
            if c_clean.lower() not in seen_local:
                seen_local.add(c_clean.lower())
                filtered.append(c_clean)
        if filtered:
            per_sent_cands.append((sent, filtered))

    probes: list[tuple[str, str]] = []
    used_spans: set[str] = set()
    round_idx = 0
    while len(probes) < max_probes and per_sent_cands:
        progressed = False
        for sent, cands in per_sent_cands:
            if len(probes) >= max_probes:
                break
            if round_idx >= len(cands):
                continue
            progressed = True
            span = cands[round_idx]
            if span.lower() in used_spans:
                continue
            pat = (
                (r"(?<!\w)" if span[0].isalnum() else "")
                + re.escape(span)
                + (r"(?!\w)" if span[-1].isalnum() else "")
            )
            masked, n_sub = re.subn(pat, "[____]", sent, count=1)
            if n_sub != 1:
                continue
            used_spans.add(span.lower())
            if title:
                q = (
                    f'Regarding {title}, fill in the exact missing phrase in: '
                    f'"{masked}". Reply with only the missing phrase.'
                )
            else:
                q = (
                    f'Fill in the exact missing phrase in: "{masked}". '
                    f'Reply with only the missing phrase.'
                )
            probes.append((q, span))
        if not progressed:
            break
        round_idx += 1
    return probes


def build_continuation_probes(
    title: str, body: str, max_probes: int = 6
) -> list[tuple[str, str]]:
    """Build sentence prefix->suffix continuation probes from long sentences."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(body) if len(s.strip().split()) >= 10]
    probes: list[tuple[str, str]] = []
    for sent in sentences:
        if len(probes) >= max_probes:
            break
        words = sent.split()
        split_idx = max(4, min(len(words) - 4, int(round(len(words) * 0.42))))
        prefix = " ".join(words[:split_idx])
        suffix_words = words[split_idx : split_idx + 24]
        if len(suffix_words) < 3:
            continue
        suffix = " ".join(suffix_words)
        if title:
            q_prefix = f"Regarding {title}, continue this text:\n{prefix}"
        else:
            q_prefix = f"Continue this text:\n{prefix}"
        probes.append((q_prefix, suffix))
    return probes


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


@torch.no_grad()
def generate_paragraph_probes(
    base_model: nn.Module,
    manager: DynamicLoRAManager,
    tokenizer: Any,
    chunk_texts: list[str],
    device: torch.device,
    rng: random.Random,
    top_k: int = 64,
    max_teacher_tokens: int = 1024,
    max_student_tokens: int = 224,
) -> tuple[list[PrecomputedProbe], dict[str, int], list[tuple[str, str]]]:
    """Generate paragraph-only probes (Self-QA, Cloze, Continuation) and precompute Teacher top-k."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    full_ctx = "\n".join(chunk_texts)
    multi_chunk = len(chunk_texts) > 1
    sys_qa = EXTRACTIVE_SYSTEM_PROMPTS[0]

    # 1. Batched Teacher Self-QA generation across chunk_texts (2 prompts per chunk)
    prompts_1: list[list[int]] = []
    prompts_2: list[list[int]] = []
    for p in chunk_texts:
        u1 = (
            "Read the passage carefully and write 5 concise factual question-and-answer pairs "
            "about specific names, dates, numbers, places, or events.\n"
            "Format each pair strictly on two lines:\n"
            "Q: <question>\nA: <short answer>\n\nPassage:\n" + p
        )
        u2 = (
            "Read the passage and write 5 more short factual question-and-answer pairs "
            "covering different details.\n"
            "Format:\nQ: <question>\nA: <short answer>\n\nPassage:\n" + p
        )
        prompts_1.append(
            tokenizer.encode(
                format_chat_prompt(tokenizer, u1, enable_thinking=False),
                add_special_tokens=False,
            )
        )
        prompts_2.append(
            tokenizer.encode(
                format_chat_prompt(tokenizer, u2, enable_thinking=False),
                add_special_tokens=False,
            )
        )

    p1_ids, p1_mask = _pad_sequences(prompts_1, pad_id, left_pad=True)
    p2_ids, p2_mask = _pad_sequences(prompts_2, pad_id, left_pad=True)

    with manager.base_only():
        g1 = base_model.generate(
            input_ids=p1_ids.to(device),
            attention_mask=p1_mask.to(device),
            max_new_tokens=220,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )
        g2 = base_model.generate(
            input_ids=p2_ids.to(device),
            attention_mask=p2_mask.to(device),
            max_new_tokens=220,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            use_cache=True,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )

    raw_items: list[dict[str, str]] = []
    counts = {"self_qa": 0, "cloze": 0, "cont": 0}
    sample_self_qas: list[tuple[str, str]] = []

    for c_idx, p in enumerate(chunk_texts):
        title, body = p.split(": ", 1) if ": " in p else ("", p)
        txt1 = tokenizer.decode(g1[c_idx, p1_ids.shape[1] :], skip_special_tokens=True)
        txt2 = tokenizer.decode(g2[c_idx, p2_ids.shape[1] :], skip_special_tokens=True)
        qa_pairs = parse_self_qa_pairs(txt1 + "\n" + txt2)
        seen_local_q: set[str] = set()
        deduped_qas: list[tuple[str, str]] = []
        for q, a in qa_pairs:
            if q.lower() in seen_local_q:
                continue
            seen_local_q.add(q.lower())
            if multi_chunk and title and title.lower() not in q.lower():
                q_fmt = f"Regarding {title}, {q}"
            else:
                q_fmt = q
            deduped_qas.append((q_fmt, a))
            if len(deduped_qas) >= 8:
                break

        for q, a in deduped_qas:
            raw_items.append({"family": "self_qa", "q": q, "a": a})
            counts["self_qa"] += 1
            if len(sample_self_qas) < 2:
                sample_self_qas.append((q, a))

        for q, a in build_span_cloze_probes(title, body, max_probes=8):
            raw_items.append({"family": "cloze", "q": q, "a": a})
            counts["cloze"] += 1

        for q, a in build_continuation_probes(title, body, max_probes=6):
            raw_items.append({"family": "cont", "q": q, "a": a})
            counts["cont"] += 1

    if not raw_items:
        raise RuntimeError("Paragraph probe generator produced zero probes.")

    # 2. Build aligned Teacher & Student sequences and extract Teacher top-k logits
    prepared_seqs: list[dict[str, Any]] = []
    for item in raw_items:
        fam = item["family"]
        q = item["q"]
        a = item["a"].strip()
        ans_ids = tokenizer.encode(a, add_special_tokens=False)
        if eos_id is not None:
            ans_ids = ans_ids + [eos_id]
        if not ans_ids:
            continue

        if fam in {"self_qa", "cloze"}:
            t_user = f"Context:\n{full_ctx}\n\nQuestion:\n{q}"
            s_user = f"Question:\n{q}"
            t_prompt_str = format_chat_prompt(
                tokenizer, t_user, enable_thinking=False, system_prompt=sys_qa
            )
            s_prompt_str = format_chat_prompt(
                tokenizer, s_user, enable_thinking=False, system_prompt=sys_qa
            )
        else:
            t_user = f"Context:\n{full_ctx}\n\n{q}"
            s_user = q
            t_prompt_str = format_chat_prompt(tokenizer, t_user, enable_thinking=False)
            s_prompt_str = format_chat_prompt(tokenizer, s_user, enable_thinking=False)

        t_p_ids = tokenizer.encode(t_prompt_str, add_special_tokens=False)
        s_p_ids = tokenizer.encode(s_prompt_str, add_special_tokens=False)
        max_tp = max(1, max_teacher_tokens - len(ans_ids))
        max_sp = max(1, max_student_tokens - len(ans_ids))
        if len(t_p_ids) > max_tp:
            t_p_ids = t_p_ids[-max_tp:]
        if len(s_p_ids) > max_sp:
            s_p_ids = s_p_ids[-max_sp:]

        prepared_seqs.append(
            {
                "family": fam,
                "question": q,
                "answer": a,
                "teacher_ids": t_p_ids + ans_ids,
                "teacher_labels": [-100] * len(t_p_ids) + ans_ids,
                "student_ids": s_p_ids + ans_ids,
                "student_labels": [-100] * len(s_p_ids) + ans_ids,
            }
        )

    precomputed: list[PrecomputedProbe] = []
    bs = 8
    with manager.base_only():
        for start in range(0, len(prepared_seqs), bs):
            chunk = prepared_seqs[start : start + bs]
            t_ids, t_mask = _pad_sequences([x["teacher_ids"] for x in chunk], pad_id, left_pad=False)
            t_lbls, _ = _pad_sequences([x["teacher_labels"] for x in chunk], -100, left_pad=False)
            out = base_model(
                input_ids=t_ids.to(device),
                attention_mask=t_mask.to(device),
                use_cache=False,
            )
            shift_logits = out.logits[:, :-1, :]
            shift_labels = t_lbls[:, 1:].to(device)
            for i, x in enumerate(chunk):
                vm = shift_labels[i] != -100
                valid_logits = shift_logits[i][vm].to(torch.bfloat16)
                t_targets = shift_labels[i][vm].cpu()
                s_targets = torch.tensor(
                    [tok for tok in x["student_labels"] if tok != -100], dtype=torch.long
                )
                if not torch.equal(t_targets, s_targets):
                    raise RuntimeError("Teacher/Student target token mismatch in probe generation.")
                k_eff = min(top_k, valid_logits.shape[-1])
                vals, idx = torch.topk(valid_logits.float(), k=k_eff, dim=-1)
                precomputed.append(
                    PrecomputedProbe(
                        family=x["family"],
                        question=x["question"],
                        answer=x["answer"],
                        student_ids=x["student_ids"],
                        student_labels=x["student_labels"],
                        top_vals=vals.to(torch.bfloat16).cpu(),
                        top_idx=idx.to(torch.int32).cpu(),
                        targets=t_targets,
                    )
                )
    rng.shuffle(precomputed)
    return precomputed, counts, sample_self_qas


# ---------------------------------------------------------------------------
# Oracle Optimizers (NTP & Self-Distillation)
# ---------------------------------------------------------------------------

def _detach_memory_to_cpu_bf16(mem: DynamicMemoryState) -> DynamicMemoryState:
    return DynamicMemoryState(
        layers={
            name: DynamicLayerState(
                B=st.B.detach().to(device="cpu", dtype=torch.bfloat16),
                A=st.A.detach().to(device="cpu", dtype=torch.bfloat16)
                if st.A is not None
                else None,
            )
            for name, st in mem.layers.items()
        }
    )


def optimize_oracle_ntp(
    base_model: nn.Module,
    manager: DynamicLoRAManager,
    specs: list[TargetModuleSpec],
    active_suffixes: set[str],
    rank: int,
    tokenizer: Any,
    chunk_texts: list[str],
    device: torch.device,
    steps: int = 100,
    lr: float = 5e-4,
) -> tuple[DynamicMemoryState, float, int]:
    """Optimize DeltaW solely via next-token prediction on the raw passage."""
    mem, params, _ = init_oracle_delta_w(specs, active_suffixes, rank, device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    seqs: list[list[int]] = []
    lbls: list[list[int]] = []
    for p in chunk_texts:
        toks = tokenizer.encode(p, add_special_tokens=False)
        if eos_id is not None:
            toks = toks + [eos_id]
        prefix_mask = min(4, max(0, len(toks) - 1))
        seqs.append(toks)
        lbls.append([-100] * prefix_mask + toks[prefix_mask:])

    input_ids, attn_mask = _pad_sequences(seqs, pad_id, left_pad=False)
    labels, _ = _pad_sequences(lbls, -100, left_pad=False)
    input_ids = input_ids.to(device)
    attn_mask = attn_mask.to(device)
    shift_labels = labels[:, 1:].to(device)
    valid_mask = shift_labels != -100
    target_ids = shift_labels[valid_mask]

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warmup = min(10, max(1, steps // 10))
    min_ratio = 0.1

    def lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, steps - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    ema_loss = 10.0
    final_loss = 10.0
    used_steps = 0

    base_model.eval()
    with manager.with_memory(mem, enable_static=False):
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            out = base_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            shift_logits = out.logits[:, :-1, :]
            valid_logits = shift_logits[valid_mask].float()
            loss = F.cross_entropy(valid_logits, target_ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()

            cur = float(loss.detach().item())
            ema_loss = cur if step == 0 else 0.85 * ema_loss + 0.15 * cur
            final_loss = cur
            used_steps = step + 1
            if step >= 25 and ema_loss < 0.15:
                break

    return _detach_memory_to_cpu_bf16(mem), final_loss, used_steps


def optimize_oracle_distill(
    base_model: nn.Module,
    manager: DynamicLoRAManager,
    specs: list[TargetModuleSpec],
    active_suffixes: set[str],
    rank: int,
    probes: list[PrecomputedProbe],
    pad_id: int,
    device: torch.device,
    steps: int = 150,
    lr: float = 1.5e-3,
    batch_size: int = 8,
    lambda_kd: float = 1.0,
    lambda_lm: float = 0.25,
) -> tuple[DynamicMemoryState, float, int]:
    """Optimize DeltaW using Teacher top-k KD + LM loss on paragraph-only probes."""
    mem, params, _ = init_oracle_delta_w(specs, active_suffixes, rank, device)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warmup = min(10, max(1, steps // 10))
    min_ratio = 0.1

    def lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, steps - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    n_probes = len(probes)
    eff_bs = min(batch_size, n_probes)

    ema_loss = 10.0
    final_loss = 10.0
    used_steps = 0

    base_model.eval()
    cursor = 0
    with manager.with_memory(mem, enable_static=False):
        for step in range(steps):
            batch_probes: list[PrecomputedProbe] = []
            for _ in range(eff_bs):
                batch_probes.append(probes[cursor % n_probes])
                cursor += 1

            s_ids, s_mask = _pad_sequences(
                [p.student_ids for p in batch_probes], pad_id, left_pad=False
            )
            s_lbls, _ = _pad_sequences(
                [p.student_labels for p in batch_probes], -100, left_pad=False
            )
            t_vals = torch.cat([p.top_vals for p in batch_probes], dim=0).to(device).float()
            t_idx = torch.cat([p.top_idx for p in batch_probes], dim=0).to(device=device, dtype=torch.long)
            t_targets = torch.cat([p.targets for p in batch_probes], dim=0).to(device)

            s_ids = s_ids.to(device)
            s_mask = s_mask.to(device)
            shift_labels = s_lbls[:, 1:].to(device)
            valid_mask = shift_labels != -100
            target_ids = shift_labels[valid_mask]
            if not torch.equal(target_ids, t_targets):
                raise RuntimeError("Batch target alignment mismatch during Oracle distillation.")

            optimizer.zero_grad(set_to_none=True)
            out = base_model(input_ids=s_ids, attention_mask=s_mask, use_cache=False)
            s_valid = out.logits[:, :-1, :][valid_mask].float()

            lm_loss = F.cross_entropy(s_valid, target_ids)
            s_top = torch.gather(s_valid, dim=-1, index=t_idx)
            kd_loss = F.kl_div(
                F.log_softmax(s_top, dim=-1),
                F.softmax(t_vals, dim=-1),
                reduction="batchmean",
            )
            loss = lambda_kd * kd_loss + lambda_lm * lm_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()

            cur = float(loss.detach().item())
            ema_loss = cur if step == 0 else 0.85 * ema_loss + 0.15 * cur
            final_loss = cur
            used_steps = step + 1
            if step >= 40 and ema_loss < 0.12:
                break

    return _detach_memory_to_cpu_bf16(mem), final_loss, used_steps


# ---------------------------------------------------------------------------
# Held-Out SQuAD Evaluation (Zero OOM, exact tok0/all/top1/F1/EM + SW + CF)
# ---------------------------------------------------------------------------

def _move_memory_to_device(
    mem: Optional[DynamicMemoryState], device: torch.device
) -> Optional[DynamicMemoryState]:
    if mem is None:
        return None
    return mem.to(device=device, dtype=torch.bfloat16)


@torch.no_grad()
def evaluate_qa_list_with_memory(
    base_model: nn.Module,
    manager: DynamicLoRAManager,
    tokenizer: Any,
    items: Sequence[tuple[Optional[str], EpisodeQA]],
    memory: Optional[DynamicMemoryState],
    device: torch.device,
    max_ctx_tokens: int = 1280,
    max_query_tokens: int = 224,
    max_new_tokens: int = 24,
    eval_batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate a list of (optional_context_str, EpisodeQA) with given memory (None => Empty/Teacher/SW)."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_qa = EXTRACTIVE_SYSTEM_PROMPTS[0]

    mem_dev = _move_memory_to_device(memory, device)
    ctx_mgr = manager.base_only() if mem_dev is None else manager.with_memory(mem_dev, enable_static=False)

    all_nll_sum = 0.0
    all_tok_count = 0
    tok0_nll_sum = 0.0
    tok0_hit_sum = 0.0
    f1_sum = 0.0
    em_sum = 0.0
    qa_count = 0
    per_qa_records: list[dict[str, Any]] = []

    with ctx_mgr:
        for start in range(0, len(items), eval_batch_size):
            batch = items[start : start + eval_batch_size]
            seqs: list[list[int]] = []
            lbls: list[list[int]] = []
            prompts: list[list[int]] = []

            for ctx_str, qa in batch:
                ans_ids = tokenizer.encode(qa.answer.strip(), add_special_tokens=False)
                if eos_id is not None:
                    ans_ids = ans_ids + [eos_id]
                if ctx_str is not None:
                    user = f"Context:\n{ctx_str}\n\nQuestion:\n{qa.question}"
                    max_p = max(1, max_ctx_tokens - len(ans_ids))
                else:
                    user = f"Question:\n{qa.question}"
                    max_p = max(1, max_query_tokens - len(ans_ids))
                p_str = format_chat_prompt(
                    tokenizer,
                    user,
                    enable_thinking=False,
                    system_prompt=qa.system_prompt or sys_qa,
                )
                p_ids = tokenizer.encode(p_str, add_special_tokens=False)
                if len(p_ids) > max_p:
                    p_ids = p_ids[-max_p:]
                seqs.append(p_ids + ans_ids)
                lbls.append([-100] * len(p_ids) + ans_ids)
                prompts.append(p_ids)

            in_ids, in_mask = _pad_sequences(seqs, pad_id, left_pad=False)
            in_lbls, _ = _pad_sequences(lbls, -100, left_pad=False)
            gen_ids, gen_mask = _pad_sequences(prompts, pad_id, left_pad=True)

            out = base_model(
                input_ids=in_ids.to(device),
                attention_mask=in_mask.to(device),
                use_cache=False,
            )
            shift_logits = out.logits[:, :-1, :]
            shift_labels = in_lbls[:, 1:].to(device)
            for b, (_ctx, qa) in enumerate(batch):
                vm = shift_labels[b] != -100
                vl = shift_logits[b][vm].float()
                vt = shift_labels[b][vm]
                losses = F.cross_entropy(vl, vt, reduction="none")
                all_nll_sum += float(losses.sum().item())
                all_tok_count += int(vt.numel())
                tok0_nll_sum += float(losses[0].item())
                tok0_hit_sum += float((vl[0].argmax(dim=-1) == vt[0]).item())

            gen_out = base_model.generate(
                input_ids=gen_ids.to(device),
                attention_mask=gen_mask.to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )
            preds = gen_out[:, gen_ids.shape[1] :]
            for b, (_ctx, qa) in enumerate(batch):
                pred_txt = tokenizer.decode(preds[b], skip_special_tokens=True)
                alts = qa.alt_answers if qa.alt_answers else (qa.answer,)
                f1 = max_metric_over_golds(compute_token_f1, pred_txt, alts)
                em = max_metric_over_golds(compute_em, pred_txt, alts)
                f1_sum += f1
                em_sum += em
                qa_count += 1
                per_qa_records.append(
                    {
                        "source_chunk": qa.source_chunk,
                        "f1": f1,
                        "em": em,
                        "pred": pred_txt,
                        "gold": qa.answer,
                        "question": qa.question,
                    }
                )

    return {
        "nll_all": all_nll_sum / max(1, all_tok_count),
        "nll_tok0": tok0_nll_sum / max(1, qa_count),
        "tok0_top1": 100.0 * tok0_hit_sum / max(1, qa_count),
        "f1": 100.0 * f1_sum / max(1, qa_count),
        "em": 100.0 * em_sum / max(1, qa_count),
        "qa_count": qa_count,
        "all_nll_sum": all_nll_sum,
        "all_tok_count": all_tok_count,
        "tok0_nll_sum": tok0_nll_sum,
        "tok0_hit_sum": tok0_hit_sum,
        "f1_sum": f1_sum,
        "em_sum": em_sum,
        "records": per_qa_records,
    }


def _aggregate_stats(stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    all_nll_sum = sum(s["all_nll_sum"] for s in stats_list)
    all_tok_count = sum(s["all_tok_count"] for s in stats_list)
    tok0_nll_sum = sum(s["tok0_nll_sum"] for s in stats_list)
    tok0_hit_sum = sum(s["tok0_hit_sum"] for s in stats_list)
    f1_sum = sum(s["f1_sum"] for s in stats_list)
    em_sum = sum(s["em_sum"] for s in stats_list)
    qa_count = sum(s["qa_count"] for s in stats_list)
    records = [r for s in stats_list for r in s["records"]]
    return {
        "nll_all": all_nll_sum / max(1, all_tok_count),
        "nll_tok0": tok0_nll_sum / max(1, qa_count),
        "tok0_top1": 100.0 * tok0_hit_sum / max(1, qa_count),
        "f1": 100.0 * f1_sum / max(1, qa_count),
        "em": 100.0 * em_sum / max(1, qa_count),
        "qa_count": qa_count,
        "records": records,
    }


def evaluate_arm_over_episodes(
    base_model: nn.Module,
    manager: DynamicLoRAManager,
    tokenizer: Any,
    episodes: list[MultiChunkEpisode],
    memories: list[DynamicMemoryState],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate Oracle (mem[i]) and Swapped (mem[(i+1)%M]) over all held-out QAs."""
    n_eps = len(episodes)
    oracle_stats: list[dict[str, Any]] = []
    swapped_stats: list[dict[str, Any]] = []
    for i, ep in enumerate(episodes):
        items = [(None, qa) for qa in ep.final_qas]
        oracle_stats.append(
            evaluate_qa_list_with_memory(base_model, manager, tokenizer, items, memories[i], device)
        )
        swapped_stats.append(
            evaluate_qa_list_with_memory(
                base_model, manager, tokenizer, items, memories[(i + 1) % n_eps], device
            )
        )
    ora = _aggregate_stats(oracle_stats)
    swp = _aggregate_stats(swapped_stats)
    return {
        "oracle": {k: v for k, v in ora.items() if k != "records"},
        "swapped": {k: v for k, v in swp.items() if k != "records"},
        "delta_f1_pp": ora["f1"] - swp["f1"],
        "tok0_ratio": ora["tok0_top1"] / max(0.01, swp["tok0_top1"]),
        "oracle_records": ora["records"],
    }


@torch.no_grad()
def score_single_qa_target_nll(
    base_model: nn.Module,
    manager: DynamicLoRAManager,
    tokenizer: Any,
    qa: EpisodeQA,
    target_answer: str,
    memory: Optional[DynamicMemoryState],
    device: torch.device,
) -> tuple[float, float]:
    """Return (nll_all, nll_tok0) for a single target answer string under memory (or Empty)."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_qa = EXTRACTIVE_SYSTEM_PROMPTS[0]

    ans_ids = tokenizer.encode(target_answer.strip(), add_special_tokens=False)
    if eos_id is not None:
        ans_ids = ans_ids + [eos_id]
    p_str = format_chat_prompt(
        tokenizer,
        f"Question:\n{qa.question}",
        enable_thinking=False,
        system_prompt=qa.system_prompt or sys_qa,
    )
    p_ids = tokenizer.encode(p_str, add_special_tokens=False)
    seq = torch.tensor([p_ids + ans_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(seq)
    lbls = torch.tensor([[-100] * len(p_ids) + ans_ids], dtype=torch.long, device=device)

    mem_dev = _move_memory_to_device(memory, device)
    ctx_mgr = manager.base_only() if mem_dev is None else manager.with_memory(mem_dev, enable_static=False)
    with ctx_mgr:
        out = base_model(input_ids=seq, attention_mask=mask, use_cache=False)
    vm = lbls[0, 1:] != -100
    vl = out.logits[0, :-1, :][vm].float()
    vt = lbls[0, 1:][vm]
    losses = F.cross_entropy(vl, vt, reduction="none")
    return float(losses.mean().item()), float(losses[0].item())


def print_arm_row(name: str, info: dict[str, float], res: dict[str, Any]) -> None:
    ora = res["oracle"]
    swp = res["swapped"]
    print(
        f"[{name}] {info['bf16_mib']:.3f} MiB ({info['equiv_kv_tokens']:.1f} KV tok) | "
        f"Oracle F1={ora['f1']:.1f}% EM={ora['em']:.1f}% all={ora['nll_all']:.3f} tok0={ora['nll_tok0']:.3f} top1={ora['tok0_top1']:.1f}% | "
        f"Swp F1={swp['f1']:.1f}% all={swp['nll_all']:.3f} | "
        f"Delta F1={res['delta_f1_pp']:+.1f}pp | top1_ratio={res['tok0_ratio']:.2f}x",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="30-min Oracle DeltaW Gate Test")
    parser.add_argument("--num-paragraphs", type=int, default=24)
    parser.add_argument("--num-cf", type=int, default=16)
    parser.add_argument("--n4-groups", type=int, default=6)
    parser.add_argument("--ntp-steps", type=int, default=100)
    parser.add_argument("--distill-steps", type=int, default=150)
    parser.add_argument("--n4-steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="runs/oracle_delta_w_results.json")
    args = parser.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Oracle] Device={device} | seed={args.seed}", flush=True)

    base_model, tokenizer = load_base_model_and_tokenizer(
        ModelConfig(model_name="Qwen/Qwen3-0.6B", dtype="bfloat16", enable_thinking=False),
        device,
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    manager, specs = inject_dynamic_lora(
        base_model,
        LoRAConfig(
            target_modules=["self_attn.v_proj", "mlp.up_proj", "mlp.down_proj"],
            static_rank=0,
            static_alpha=0.0,
            dynamic_rank=16,
            dynamic_alpha=32.0,
            dynamic_mode="dynamic_ab",
        ),
    )

    # Byte-cost assertions before spending GPU time
    _, _, info_vu16 = init_oracle_delta_w(specs, {"self_attn.v_proj", "mlp.up_proj"}, 16, device)
    _, _, info_vu8 = init_oracle_delta_w(specs, {"self_attn.v_proj", "mlp.up_proj"}, 8, device)
    _, _, info_vd16 = init_oracle_delta_w(specs, {"self_attn.v_proj", "mlp.down_proj"}, 16, device)
    assert abs(info_vu16["bf16_mib"] - 5.25) < 1e-6, info_vu16
    assert abs(info_vu16["equiv_kv_tokens"] - 48.0) < 1e-6, info_vu16
    assert abs(info_vu8["bf16_mib"] - 2.625) < 1e-6, info_vu8
    assert abs(info_vu8["equiv_kv_tokens"] - 24.0) < 1e-6, info_vu8
    assert abs(info_vd16["bf16_mib"] - 5.25) < 1e-6, info_vd16
    print("[Oracle] Byte-cost assertions PASSED (r=16 -> 5.25 MiB = 48 KV tok; r=8 -> 2.625 MiB = 24 KV tok).", flush=True)

    # 1. Load unseen SQuAD val episodes
    squad_val = SquadMultiChunkSource(split="val", seed=args.seed, max_chunk_words=160)
    n1_episodes = build_unique_squad_episodes(
        squad_val, num_paragraphs=args.num_paragraphs, max_qas_per_para=4, seed=args.seed, offset=19_000
    )
    cf_pool = build_unique_squad_episodes(
        squad_val, num_paragraphs=48, max_qas_per_para=4, seed=args.seed, offset=31_000
    )
    cf_probes = build_val_cf_probes(cf_pool, seed=args.seed, max_probes=args.num_cf)
    n4_groups = build_n4_groups(n1_episodes, num_groups=args.n4_groups)
    total_n1_qas = sum(len(ep.final_qas) for ep in n1_episodes)
    total_n4_qas = sum(len(ep.final_qas) for ep in n4_groups)
    print(
        f"[Oracle] Loaded {len(n1_episodes)} N=1 paras ({total_n1_qas} held-out QAs), "
        f"{len(cf_probes)} CF probes, {len(n4_groups)} N=4 groups ({total_n4_qas} QAs).",
        flush=True,
    )

    # 2. Baselines on N=1 (Teacher & Empty)
    teacher_items_n1 = [(ep.chunks[0], qa) for ep in n1_episodes for qa in ep.final_qas]
    empty_items_n1 = [(None, qa) for ep in n1_episodes for qa in ep.final_qas]
    teacher_n1 = evaluate_qa_list_with_memory(base_model, manager, tokenizer, teacher_items_n1, None, device)
    empty_n1 = evaluate_qa_list_with_memory(base_model, manager, tokenizer, empty_items_n1, None, device)
    print(
        f"[N=1 Baselines] Teacher: F1={teacher_n1['f1']:.1f}% EM={teacher_n1['em']:.1f}% "
        f"all={teacher_n1['nll_all']:.3f} tok0={teacher_n1['nll_tok0']:.3f} top1={teacher_n1['tok0_top1']:.1f}% | "
        f"Empty: F1={empty_n1['f1']:.1f}% EM={empty_n1['em']:.1f}% "
        f"all={empty_n1['nll_all']:.3f} tok0={empty_n1['nll_tok0']:.3f} top1={empty_n1['tok0_top1']:.1f}%",
        flush=True,
    )

    results: dict[str, Any] = {
        "config": vars(args),
        "baselines_n1": {
            "teacher": {k: v for k, v in teacher_n1.items() if k != "records"},
            "empty": {k: v for k, v in empty_n1.items() if k != "records"},
        },
        "arms": {},
    }

    # 3. Arm 1: Oracle-NTP (N=1, r=16, v_proj+up_proj)
    t_arm = time.time()
    ntp_mems: list[DynamicMemoryState] = []
    ntp_losses: list[float] = []
    for idx, ep in enumerate(n1_episodes):
        mem, loss_val, used = optimize_oracle_ntp(
            base_model, manager, specs, {"self_attn.v_proj", "mlp.up_proj"}, 16,
            tokenizer, ep.chunks, device, steps=args.ntp_steps, lr=5e-4,
        )
        ntp_mems.append(mem)
        ntp_losses.append(loss_val)
        if idx == 0:
            print(f"[Arm 1 NTP] para 0 finished in {used} steps, loss={loss_val:.4f}", flush=True)
    arm1_res = evaluate_arm_over_episodes(base_model, manager, tokenizer, n1_episodes, ntp_mems, device)
    arm1_res["mean_train_loss"] = sum(ntp_losses) / len(ntp_losses)
    arm1_res["elapsed_s"] = time.time() - t_arm
    arm1_res["memory"] = info_vu16
    results["arms"]["arm1_ntp_vu_r16"] = {k: v for k, v in arm1_res.items() if k != "oracle_records"}
    print_arm_row("Arm 1: Oracle-NTP (v+up, r=16)", info_vu16, arm1_res)
    del ntp_mems

    # 4. Generate Paragraph-Only Probes ONCE for all 24 N=1 paragraphs (NEVER sees ep.final_qas!)
    t_probe = time.time()
    n1_probes: list[list[PrecomputedProbe]] = []
    probe_counts_total = {"self_qa": 0, "cloze": 0, "cont": 0}
    for idx, ep in enumerate(n1_episodes):
        probes, cnts, samples = generate_paragraph_probes(
            base_model, manager, tokenizer, ep.chunks, device, rng, top_k=64
        )
        n1_probes.append(probes)
        for k, v in cnts.items():
            probe_counts_total[k] += v
        if idx == 0:
            print(f"[Probes] para 0 counts={cnts} | sample Self-QAs={samples}", flush=True)
    n_eps = len(n1_episodes)
    print(
        f"[Probes] Mean per N=1 para in {time.time() - t_probe:.1f}s: "
        f"Self-QA={probe_counts_total['self_qa']/n_eps:.1f}, "
        f"Cloze={probe_counts_total['cloze']/n_eps:.1f}, "
        f"Cont={probe_counts_total['cont']/n_eps:.1f}",
        flush=True,
    )
    results["probe_means_n1"] = {k: v / n_eps for k, v in probe_counts_total.items()}

    # Helper to run Distill Arm on N=1
    def run_distill_n1_arm(
        arm_key: str,
        label: str,
        active_suffixes: set[str],
        rank: int,
        info: dict[str, float],
    ) -> dict[str, Any]:
        t_s = time.time()
        mems: list[DynamicMemoryState] = []
        losses: list[float] = []
        for idx in range(n_eps):
            mem, loss_val, used = optimize_oracle_distill(
                base_model, manager, specs, active_suffixes, rank, n1_probes[idx],
                pad_id, device, steps=args.distill_steps, lr=1.5e-3,
            )
            mems.append(mem)
            losses.append(loss_val)
            if idx == 0:
                print(f"[{label}] para 0 finished in {used} steps, loss={loss_val:.4f}", flush=True)
        res = evaluate_arm_over_episodes(base_model, manager, tokenizer, n1_episodes, mems, device)
        res["mean_train_loss"] = sum(losses) / len(losses)
        res["elapsed_s"] = time.time() - t_s
        res["memory"] = info
        results["arms"][arm_key] = {k: v for k, v in res.items() if k != "oracle_records"}
        print_arm_row(label, info, res)
        return res

    # 5. Arm 2, Arm 3, Arm 4
    arm2_res = run_distill_n1_arm(
        "arm2_distill_vu_r16", "Arm 2: Oracle-Distill (v+up, r=16)",
        {"self_attn.v_proj", "mlp.up_proj"}, 16, info_vu16,
    )
    run_distill_n1_arm(
        "arm3_distill_vu_r8", "Arm 3: Oracle-Distill (v+up, r=8)",
        {"self_attn.v_proj", "mlp.up_proj"}, 8, info_vu8,
    )
    arm4_res = run_distill_n1_arm(
        "arm4_distill_vd_r16", "Arm 4: Oracle-Distill (v+down, r=16)",
        {"self_attn.v_proj", "mlp.down_proj"}, 16, info_vd16,
    )

    # 6. Counterfactual (CF) Span-Swap Probe on Arm 2 architecture (16 unseen val CF probes)
    t_cf = time.time()
    cf_empty_orig_nlls: list[float] = []
    cf_empty_cf_nlls: list[float] = []
    cf_ora_orig_nlls: list[float] = []
    cf_ora_cf_nlls: list[float] = []
    cf_ora_orig_tok0: list[float] = []
    cf_ora_cf_tok0: list[float] = []
    cf_f1_new = 0.0
    cf_f1_old = 0.0

    for idx, probe in enumerate(cf_probes):
        qa: EpisodeQA = probe["qa"]
        e_orig, _ = score_single_qa_target_nll(base_model, manager, tokenizer, qa, probe["gold_orig"], None, device)
        e_cf, _ = score_single_qa_target_nll(base_model, manager, tokenizer, qa, probe["gold_cf"], None, device)
        cf_empty_orig_nlls.append(e_orig)
        cf_empty_cf_nlls.append(e_cf)

        p_list, _, _ = generate_paragraph_probes(
            base_model, manager, tokenizer, [probe["cf_chunk"]], device, rng, top_k=64
        )
        mem_cf, _, _ = optimize_oracle_distill(
            base_model, manager, specs, {"self_attn.v_proj", "mlp.up_proj"}, 16,
            p_list, pad_id, device, steps=args.distill_steps, lr=1.5e-3,
        )
        o_orig_all, o_orig_t0 = score_single_qa_target_nll(
            base_model, manager, tokenizer, qa, probe["gold_orig"], mem_cf, device
        )
        o_cf_all, o_cf_t0 = score_single_qa_target_nll(
            base_model, manager, tokenizer, qa, probe["gold_cf"], mem_cf, device
        )
        cf_ora_orig_nlls.append(o_orig_all)
        cf_ora_cf_nlls.append(o_cf_all)
        cf_ora_orig_tok0.append(o_orig_t0)
        cf_ora_cf_tok0.append(o_cf_t0)

        eval_cf = evaluate_qa_list_with_memory(base_model, manager, tokenizer, [(None, qa)], mem_cf, device)
        pred_txt = eval_cf["records"][0]["pred"]
        cf_f1_new += compute_token_f1(pred_txt, probe["gold_cf"])
        cf_f1_old += compute_token_f1(pred_txt, probe["gold_orig"])

    n_cf = len(cf_probes)
    p_new_gt_old_all = 100.0 * sum(1 for a, b in zip(cf_ora_cf_nlls, cf_ora_orig_nlls) if a < b) / n_cf
    p_new_gt_old_tok0 = 100.0 * sum(1 for a, b in zip(cf_ora_cf_tok0, cf_ora_orig_tok0) if a < b) / n_cf
    cf_summary = {
        "n_probes": n_cf,
        "empty_orig_nll": sum(cf_empty_orig_nlls) / n_cf,
        "empty_cf_nll": sum(cf_empty_cf_nlls) / n_cf,
        "oracle_orig_nll": sum(cf_ora_orig_nlls) / n_cf,
        "oracle_cf_nll": sum(cf_ora_cf_nlls) / n_cf,
        "p_new_gt_old_all": p_new_gt_old_all,
        "p_new_gt_old_tok0": p_new_gt_old_tok0,
        "f1_cf": 100.0 * cf_f1_new / n_cf,
        "f1_orig": 100.0 * cf_f1_old / n_cf,
        "elapsed_s": time.time() - t_cf,
    }
    results["cf_arm2"] = cf_summary
    print(
        f"[Arm 2 Unseen CF ({n_cf} probes)] Empty_orig={cf_summary['empty_orig_nll']:.3f} "
        f"Empty_cf={cf_summary['empty_cf_nll']:.3f} | "
        f"Oracle_cf={cf_summary['oracle_cf_nll']:.3f} Oracle_orig={cf_summary['oracle_orig_nll']:.3f} | "
        f"P(new>old) all={p_new_gt_old_all:.1f}% tok0={p_new_gt_old_tok0:.1f}% | "
        f"F1_cf={cf_summary['f1_cf']:.1f}% F1_orig={cf_summary['f1_orig']:.1f}%",
        flush=True,
    )

    # 7. Arm 5: Oracle-Distill-N4 (pack 4 paragraphs into ONE r=16 DeltaW)
    use_down = arm4_res["oracle"]["f1"] > arm2_res["oracle"]["f1"]
    n4_suffixes = {"self_attn.v_proj", "mlp.down_proj"} if use_down else {"self_attn.v_proj", "mlp.up_proj"}
    n4_info = info_vd16 if use_down else info_vu16
    n4_target_label = "v+down" if use_down else "v+up"

    teacher_items_n4: list[tuple[Optional[str], EpisodeQA]] = []
    empty_items_n4: list[tuple[Optional[str], EpisodeQA]] = []
    sw48_items_n4: list[tuple[Optional[str], EpisodeQA]] = []
    for ep in n4_groups:
        full_ctx = "\n".join(ep.chunks)
        full_toks = tokenizer.encode(full_ctx, add_special_tokens=False)
        sw48_ctx = tokenizer.decode(full_toks[-48:], skip_special_tokens=True)
        for qa in ep.final_qas:
            teacher_items_n4.append((full_ctx, qa))
            empty_items_n4.append((None, qa))
            sw48_items_n4.append((sw48_ctx, qa))

    teacher_n4 = evaluate_qa_list_with_memory(base_model, manager, tokenizer, teacher_items_n4, None, device)
    empty_n4 = evaluate_qa_list_with_memory(base_model, manager, tokenizer, empty_items_n4, None, device)
    sw48_n4 = evaluate_qa_list_with_memory(base_model, manager, tokenizer, sw48_items_n4, None, device)
    print(
        f"[N=4 Baselines] Teacher: F1={teacher_n4['f1']:.1f}% all={teacher_n4['nll_all']:.3f} | "
        f"EqByte-48tok-SW: F1={sw48_n4['f1']:.1f}% all={sw48_n4['nll_all']:.3f} | "
        f"Empty: F1={empty_n4['f1']:.1f}% all={empty_n4['nll_all']:.3f}",
        flush=True,
    )

    t_n4 = time.time()
    n4_mems: list[DynamicMemoryState] = []
    n4_losses: list[float] = []
    for g_idx, ep in enumerate(n4_groups):
        g_probes, g_cnts, _ = generate_paragraph_probes(
            base_model, manager, tokenizer, ep.chunks, device, rng, top_k=64, max_teacher_tokens=1408
        )
        mem_g, loss_g, used_g = optimize_oracle_distill(
            base_model, manager, specs, n4_suffixes, 16, g_probes, pad_id, device,
            steps=args.n4_steps, lr=1.5e-3,
        )
        n4_mems.append(mem_g)
        n4_losses.append(loss_g)
        print(
            f"[Arm 5 N=4] group {g_idx}: probes={len(g_probes)} {g_cnts}, "
            f"steps={used_g}, train_loss={loss_g:.4f}",
            flush=True,
        )

    arm5_res = evaluate_arm_over_episodes(base_model, manager, tokenizer, n4_groups, n4_mems, device)
    arm5_res["mean_train_loss"] = sum(n4_losses) / len(n4_losses)
    arm5_res["elapsed_s"] = time.time() - t_n4
    arm5_res["target"] = n4_target_label
    arm5_res["memory"] = n4_info

    # Chunk-position F1 breakdown for N=4
    by_chunk: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
    for rec in arm5_res["oracle_records"]:
        by_chunk.setdefault(int(rec["source_chunk"]), []).append(float(rec["f1"]))
    chunk_f1 = {str(c): (100.0 * sum(vals) / len(vals) if vals else 0.0) for c, vals in sorted(by_chunk.items())}
    arm5_res["chunk_f1"] = chunk_f1

    results["baselines_n4"] = {
        "teacher": {k: v for k, v in teacher_n4.items() if k != "records"},
        "empty": {k: v for k, v in empty_n4.items() if k != "records"},
        "eq_byte_48tok_sw": {k: v for k, v in sw48_n4.items() if k != "records"},
    }
    results["arms"]["arm5_distill_n4_r16"] = {k: v for k, v in arm5_res.items() if k != "oracle_records"}
    print_arm_row(f"Arm 5: Oracle-Distill-N4 ({n4_target_label}, r=16)", n4_info, arm5_res)
    print(f"[Arm 5 N=4 Chunk F1] {chunk_f1}", flush=True)

    # 8. Final Verdict Summary
    best_n1_key = max(
        ("arm1_ntp_vu_r16", "arm2_distill_vu_r16", "arm3_distill_vu_r8", "arm4_distill_vd_r16"),
        key=lambda k: results["arms"][k]["delta_f1_pp"],
    )
    best_n1_delta = results["arms"][best_n1_key]["delta_f1_pp"]
    n1_pass = best_n1_delta >= 15.0
    n4_delta = arm5_res["delta_f1_pp"]
    n4_beats_sw = arm5_res["oracle"]["f1"] > sw48_n4["f1"] + 5.0
    verdict = {
        "best_n1_arm": best_n1_key,
        "best_n1_delta_f1_pp": best_n1_delta,
        "n1_gate_pass_ge_15pp": n1_pass,
        "n4_delta_f1_pp": n4_delta,
        "n4_oracle_f1": arm5_res["oracle"]["f1"],
        "n4_eqbyte_sw_f1": sw48_n4["f1"],
        "n4_beats_eqbyte_sw": n4_beats_sw,
        "total_elapsed_s": time.time() - t0,
    }
    results["verdict"] = verdict

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== ORACLE DELTA_W GATE VERDICT ===", flush=True)
    print(
        f"Best N=1 Arm: {best_n1_key} | Oracle-Swapped F1 = {best_n1_delta:+.1f} pp "
        f"-> GATE (>= +15pp): {'PASS' if n1_pass else 'FAIL'}",
        flush=True,
    )
    print(
        f"N=4 Packed r=16 ({n4_target_label}, 5.25 MiB): Oracle F1={arm5_res['oracle']['f1']:.1f}% | "
        f"Swp={arm5_res['swapped']['f1']:.1f}% ({n4_delta:+.1f} pp) | "
        f"EqByte-48tok-SW={sw48_n4['f1']:.1f}% | Teacher={teacher_n4['f1']:.1f}%",
        flush=True,
    )
    print(f"Saved results to {out_path} (total {verdict['total_elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
