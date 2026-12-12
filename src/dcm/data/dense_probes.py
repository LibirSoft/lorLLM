"""Dense paragraph probes (Span-Cloze, Continuation), CF span-swap, and val builders."""

from __future__ import annotations

import random
import re
from typing import Any, Optional

from dcm.data.multi_chunk import EpisodeQA, MultiChunkEpisode
from dcm.data.natural_episodes import (
    EXTRACTIVE_SYSTEM_PROMPTS,
    SquadMultiChunkSource,
    normalize_squad_answer,
    window_paragraph_around_span,
)
from dcm.data.synthetic import SPLIT_POOLS, _build_easy_chunk_group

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
        q_prefix = (
            f"Regarding {title}, continue this text:\n{prefix}"
            if title
            else f"Continue this text:\n{prefix}"
        )
        probes.append((q_prefix, suffix))
    return probes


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
    episodes: list[MultiChunkEpisode], seed: int, max_probes: int = 32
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


class OnlineSquadDenseSampler:
    """Epoch-shuffled SQuAD train sampler with online CF span-swap + Cloze + Continuation."""

    def __init__(
        self,
        squad_train: SquadMultiChunkSource,
        max_chunk_words: int = 160,
        cf_swap_prob: float = 0.5,
        probes_per_para: int = 6,
        seed: int = 42,
    ) -> None:
        self.max_chunk_words = max_chunk_words
        self.cf_swap_prob = float(cf_swap_prob)
        self.probes_per_para = int(probes_per_para)
        self.rng = random.Random(seed + 11_000)

        self.paras: list[tuple[str, dict[str, Any]]] = []
        self.digit_cands: list[tuple[str, str]] = []
        self.text_cands: list[tuple[str, str]] = []
        seen_ans: set[tuple[str, str]] = set()

        for art in squad_train.articles:
            title = art["title"]
            for para in art["paras"]:
                if not para["qas"]:
                    continue
                self.paras.append((title, para))
                for qa in para["qas"]:
                    ans = str(qa["answer"]).strip()
                    if len(ans) < 2 or len(ans.split()) > 6 or not normalize_squad_answer(ans):
                        continue
                    key = (title, ans.lower())
                    if key in seen_ans:
                        continue
                    seen_ans.add(key)
                    if any(ch.isdigit() for ch in ans):
                        self.digit_cands.append((title, ans))
                    else:
                        self.text_cands.append((title, ans))

        self._order = list(range(len(self.paras)))
        self.rng.shuffle(self._order)
        self._cursor = 0

    def _next_para(self) -> tuple[str, dict[str, Any]]:
        if self._cursor >= len(self._order):
            self.rng.shuffle(self._order)
            self._cursor = 0
        item = self.paras[self._order[self._cursor]]
        self._cursor += 1
        return item

    def _pick_cf_replacement(
        self, title: str, orig_ans: str, norm_chunk: str
    ) -> Optional[str]:
        norm_orig = normalize_squad_answer(orig_ans)
        pool = self.digit_cands if any(ch.isdigit() for ch in orig_ans) else self.text_cands
        if not pool:
            pool = self.text_cands or self.digit_cands
        for _ in range(25):
            cand_title, cand_ans = self.rng.choice(pool)
            if cand_title == title:
                continue
            norm_c = normalize_squad_answer(cand_ans)
            if norm_c and norm_c != norm_orig and norm_c not in norm_chunk:
                return cand_ans
        return None

    def sample_episode(self) -> tuple[MultiChunkEpisode, bool]:
        for _ in range(16):
            ep, did_cf = self._sample_once()
            if ep is not None:
                return ep, did_cf
        raise RuntimeError("Failed to build a non-empty dense SQuAD training episode.")

    def _sample_once(self) -> tuple[Optional[MultiChunkEpisode], bool]:
        title, para = self._next_para()
        qas = list(para["qas"])
        self.rng.shuffle(qas)
        anchor_qas = qas[:4]
        char_spans = [
            (qa["answer_start"], qa["answer_start"] + len(qa["answer"]))
            for qa in anchor_qas
        ]
        chunk_text = window_paragraph_around_span(
            para["context"],
            target_char_spans=char_spans,
            max_words=self.max_chunk_words,
            prefix=f"{title}: ",
        )
        norm_chunk = normalize_squad_answer(chunk_text)
        sys_prompt = EXTRACTIVE_SYSTEM_PROMPTS[0]

        in_window: list[dict[str, Any]] = []
        seen_q: set[str] = set()
        for qa in qas:
            q_str = str(qa["question"]).strip()
            a_str = str(qa["answer"]).strip()
            if not q_str or q_str in seen_q:
                continue
            norm_a = normalize_squad_answer(a_str)
            if norm_a and norm_a in norm_chunk:
                seen_q.add(q_str)
                in_window.append({"question": q_str, "answer": a_str})

        did_cf = False
        priority_qas: list[EpisodeQA] = []
        regular_qas: list[EpisodeQA] = []

        if self.rng.random() < self.cf_swap_prob and in_window:
            body = chunk_text.split(": ", 1)[1] if ": " in chunk_text else chunk_text
            swapped_norms: dict[str, str] = {}
            cur_chunk = chunk_text
            num_to_swap = min(2, len(in_window)) if len(in_window) >= 3 else 1
            for qa in in_window:
                if len(swapped_norms) >= num_to_swap:
                    break
                orig_ans = qa["answer"]
                norm_orig = normalize_squad_answer(orig_ans)
                if len(orig_ans) < 2 or norm_orig in swapped_norms:
                    continue
                pat_str = (
                    (r"(?<!\w)" if orig_ans[0].isalnum() else "")
                    + re.escape(orig_ans)
                    + (r"(?!\w)" if orig_ans[-1].isalnum() else "")
                )
                cur_body = cur_chunk.split(": ", 1)[1] if ": " in cur_chunk else cur_chunk
                if not re.search(pat_str, cur_body, flags=re.IGNORECASE):
                    continue
                repl = self._pick_cf_replacement(title, orig_ans, normalize_squad_answer(cur_chunk))
                if repl is None:
                    continue
                new_body, n_sub = re.subn(pat_str, lambda _: repl, cur_body, flags=re.IGNORECASE)
                if n_sub < 1:
                    continue
                new_chunk = f"{title}: {new_body}" if ": " in cur_chunk else new_body
                if normalize_squad_answer(orig_ans) in normalize_squad_answer(new_chunk):
                    continue
                cur_chunk = new_chunk
                swapped_norms[norm_orig] = repl

            if swapped_norms:
                chunk_text = cur_chunk
                norm_after = normalize_squad_answer(chunk_text)
                did_cf = True
                for qa in in_window:
                    norm_a = normalize_squad_answer(qa["answer"])
                    if norm_a in swapped_norms:
                        new_ans = swapped_norms[norm_a]
                        priority_qas.append(
                            EpisodeQA(
                                question=qa["question"],
                                answer=new_ans,
                                task_type="squad_cf",
                                source_chunk=0,
                                eval_chunk=1,
                                old_answer=qa["answer"],
                                system_prompt=sys_prompt,
                                use_qa_header=True,
                            )
                        )
                    elif norm_a in norm_after:
                        regular_qas.append(
                            EpisodeQA(
                                question=qa["question"],
                                answer=qa["answer"],
                                task_type="squad_solo",
                                source_chunk=0,
                                eval_chunk=1,
                                system_prompt=sys_prompt,
                                use_qa_header=True,
                            )
                        )

        if not did_cf:
            for qa in in_window:
                regular_qas.append(
                    EpisodeQA(
                        question=qa["question"],
                        answer=qa["answer"],
                        task_type="squad_solo",
                        source_chunk=0,
                        eval_chunk=1,
                        system_prompt=sys_prompt,
                        use_qa_header=True,
                    )
                )

        real_pool = priority_qas + regular_qas
        selected_real = real_pool[:3]
        overflow_real = real_pool[3:]

        body_final = chunk_text.split(": ", 1)[1] if ": " in chunk_text else chunk_text
        cloze_all = [
            EpisodeQA(
                question=q,
                answer=a,
                task_type="cloze",
                source_chunk=0,
                eval_chunk=1,
                system_prompt=sys_prompt,
                use_qa_header=True,
            )
            for q, a in build_span_cloze_probes(title, body_final, max_probes=6)
        ]
        cont_all = [
            EpisodeQA(
                question=q,
                answer=a,
                task_type="cont",
                source_chunk=0,
                eval_chunk=1,
                system_prompt=None,
                use_qa_header=False,
            )
            for q, a in build_continuation_probes(title, body_final, max_probes=4)
        ]

        probes: list[EpisodeQA] = []
        probes.extend(selected_real)
        probes.extend(cloze_all[:2])
        probes.extend(cont_all[:1])

        extras = cloze_all[2:] + cont_all[1:] + overflow_real
        for ex in extras:
            if len(probes) >= self.probes_per_para:
                break
            probes.append(ex)

        # Fallback if a short paragraph yields < probes_per_para total probes
        if not probes and not real_pool:
            return None, False
        while len(probes) < self.probes_per_para:
            src = probes if probes else real_pool
            probes.append(src[len(probes) % len(src)])
        probes = probes[: self.probes_per_para]

        ep = MultiChunkEpisode(
            chunks=[chunk_text],
            intermediate_qas=[],
            final_qas=probes,
            source="squad_dense",
        )
        return ep, did_cf


def sample_synthetic_n1_episode(
    split: str,
    rng: random.Random,
    probes_per_para: int = 6,
    facts_per_chunk: int = 4,
    distractor_count: int = 2,
) -> MultiChunkEpisode:
    """Sample a split-disjoint single-chunk synthetic KV copy episode."""
    if split not in SPLIT_POOLS:
        raise ValueError(f"Unknown split {split!r}")
    grp = _build_easy_chunk_group(
        rng=rng,
        pool=SPLIT_POOLS[split],
        facts_per_chunk=facts_per_chunk,
        questions_per_chunk=probes_per_para,
        distractor_count=distractor_count,
    )
    sys_prompt = EXTRACTIVE_SYSTEM_PROMPTS[0]
    qas = [
        EpisodeQA(
            question=q,
            answer=a,
            task_type=t_type,
            source_chunk=0,
            eval_chunk=1,
            system_prompt=sys_prompt,
            use_qa_header=True,
        )
        for q, a, t_type in grp.qas
    ]
    return MultiChunkEpisode(
        chunks=[grp.chunk_text],
        intermediate_qas=[],
        final_qas=qas,
        source=f"synth_{split}",
    )
