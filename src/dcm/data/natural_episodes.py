"""Phase 3 natural-language episode builders (SQuAD, HotpotQA, Dialogue/Prose) and QA metrics.

Pure-Python at import time (HuggingFace ``datasets`` is imported lazily) so all
procedural generation, windowing, split-disjointness, and scoring logic can be unit
tested offline without GPU or network access.
"""

from __future__ import annotations

from collections import Counter
import random
import re
import string
from typing import Any, Callable, Optional, Sequence

from dcm.data.multi_chunk import CITY_POOLS, PROJECT_POOLS, EpisodeQA, MultiChunkEpisode
from dcm.data.synthetic import SHARED_ROLES, SPLIT_POOLS

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

EXTRACTIVE_SYSTEM_PROMPTS: tuple[str, ...] = (
    "Answer concisely with only the exact entity, date, number, or short phrase.",
    "Respond directly with only the exact answer span and no extra words.",
    "Give the briefest exact answer possible based on what you remember.",
    "Reply with only the short factual answer (name, date, number, or phrase).",
    "Output solely the direct factual answer without full-sentence explanation.",
    "Provide just the concise target phrase or value from memory.",
    "State only the exact answer span asked for, keeping it as short as possible.",
    "Return only the factual entity, number, or short phrase that answers the question.",
)

_LANGUAGES: tuple[str, ...] = (
    "Rust", "Go", "Elixir", "Zig", "Kotlin", "Scala", "OCaml", "Haskell",
    "Swift", "Julia", "Clojure", "Nim", "TypeScript", "Erlang",
)

_DATABASES: tuple[str, ...] = (
    "PostgreSQL", "DuckDB", "ClickHouse", "SQLite", "Redis", "Cassandra",
    "MongoDB", "CockroachDB", "ScyllaDB", "Neo4j", "TiDB", "FoundationDB",
)

_PROJECT_KINDS: tuple[str, ...] = (
    "compiler", "query engine", "scheduler", "packet router", "storage engine",
    "telemetry pipeline", "search index", "profiler", "build tool", "cache proxy",
)

_HOBBIES: tuple[str, ...] = (
    "bouldering", "cellos", "astronomy", "sailing", "archery", "woodworking",
    "trail running", "pottery", "origami", "fencing", "chess", "cycling",
)

_CHITCHAT_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "Hey, how is your week going so far?",
        "Pretty steady! Just catching up on errands and making coffee before the afternoon.",
    ),
    (
        "Did you notice the weather cooled down a bit today?",
        "Yes, a nice breeze came through this morning. Much nicer than yesterday's heat.",
    ),
    (
        "Got it, thanks for letting me know. Anything else on your mind right now?",
        "Nothing urgent at the moment—just taking a quick breather between tasks.",
    ),
    (
        "I am grabbing a quick tea before we keep going.",
        "Sounds good, take your time. Let me know whenever you are ready to continue.",
    ),
    (
        "Funny how fast the week flies when you stay busy.",
        "True, it already feels like Friday afternoon even though there is still plenty left.",
    ),
    (
        "Can you hold that thought for a second while I check my calendar?",
        "Of course, no rush at all. Ready whenever you want to pick back up.",
    ),
    (
        "The soundtrack playing in the lobby is surprisingly relaxing today.",
        "Agreed, ambient piano makes it much easier to focus during a long afternoon.",
    ),
    (
        "Just checking in—still here and following along.",
        "Great, I am right here as well whenever you want to move on.",
    ),
)


def normalize_squad_answer(text: str) -> str:
    """Lowercase, remove punctuation and English articles, and collapse whitespace."""
    lowered = text.lower()
    no_punc = "".join(ch for ch in lowered if ch not in string.punctuation)
    no_articles = _ARTICLES_RE.sub(" ", no_punc)
    return " ".join(no_articles.split())


def compute_token_f1(pred: str, gold: str) -> float:
    """Compute standard bag-of-words token F1 over SQuAD-normalized tokens."""
    pred_toks = normalize_squad_answer(pred).split()
    gold_toks = normalize_squad_answer(gold).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return (2.0 * precision * recall) / (precision + recall)


def compute_em(pred: str, gold: str) -> float:
    """Exact match (1.0 or 0.0) under SQuAD normalization."""
    return 1.0 if normalize_squad_answer(pred) == normalize_squad_answer(gold) else 0.0


def max_metric_over_golds(
    metric_fn: Callable[[str, str], float], pred: str, golds: Sequence[str]
) -> float:
    """Maximum score across valid gold surface forms."""
    if not golds:
        return 0.0
    return max(metric_fn(pred, g) for g in golds)


def answer_contains_gold(pred: str, gold_span: str) -> bool:
    """True when normalized gold_span appears as a contiguous token slice in pred."""
    gold_toks = normalize_squad_answer(gold_span).split()
    pred_toks = normalize_squad_answer(pred).split()
    if not gold_toks:
        return False
    n = len(gold_toks)
    if len(pred_toks) < n:
        return False
    return any(pred_toks[i : i + n] == gold_toks for i in range(len(pred_toks) - n + 1))


def window_paragraph_around_span(
    text: str,
    target_char_spans: Sequence[tuple[int, int]] = (),
    target_sent_indices: Sequence[int] = (),
    max_words: int = 160,
    prefix: str = "",
) -> str:
    """Window a paragraph around target spans/sentences on sentence boundaries to <= max_words."""
    clean = " ".join(text.strip().split())
    if not clean:
        return prefix.strip()

    # Track character offsets per sentence so SQuAD answer_start offsets map cleanly.
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for part in _SENTENCE_SPLIT_RE.split(clean):
        part = part.strip()
        if not part:
            continue
        idx = clean.find(part, pos)
        if idx < 0:
            idx = pos
        end = idx + len(part)
        spans.append((idx, end, part))
        pos = end
    if not spans:
        spans = [(0, len(clean), clean)]

    target_idxs: set[int] = {
        i for i in target_sent_indices if 0 <= i < len(spans)
    }
    for s_char, e_char in target_char_spans:
        for i, (st, en, _) in enumerate(spans):
            if max(st, s_char) < min(en, e_char) or (st <= s_char < en):
                target_idxs.add(i)
    if not target_idxs:
        target_idxs.add(0)

    lo = min(target_idxs)
    hi = max(target_idxs)
    prefix_words = len(prefix.split()) if prefix else 0
    budget = max(24, max_words - prefix_words)

    def _word_count(a: int, b: int) -> int:
        return sum(len(spans[k][2].split()) for k in range(a, b + 1))

    # If anchor span [lo..hi] already exceeds budget, keep only the earliest/first target sentences
    # that still cover target_idxs when possible.
    cur_words = _word_count(lo, hi)
    if cur_words <= budget:
        while lo > 0 or hi < len(spans) - 1:
            grew = False
            if lo > 0 and cur_words + len(spans[lo - 1][2].split()) <= budget:
                lo -= 1
                cur_words += len(spans[lo][2].split())
                grew = True
            if hi < len(spans) - 1 and cur_words + len(spans[hi + 1][2].split()) <= budget:
                hi += 1
                cur_words += len(spans[hi][2].split())
                grew = True
            if not grew:
                break

    window_body = " ".join(spans[k][2] for k in range(lo, hi + 1))
    # Hard safety guard if a single target sentence exceeds budget without dropping target spans.
    if len(window_body.split()) > budget and target_char_spans:
        s0, e0 = target_char_spans[0]
        words_with_offsets = [
            (m.start(), m.end(), m.group(0)) for m in re.finditer(r"\S+", clean)
        ]
        if words_with_offsets:
            center_idx = 0
            for wi, (ws, we, _) in enumerate(words_with_offsets):
                if ws <= s0 < we or max(ws, s0) < min(we, e0):
                    center_idx = wi
                    break
            half = budget // 2
            w_lo = max(0, center_idx - half)
            w_hi = min(len(words_with_offsets), w_lo + budget)
            w_lo = max(0, w_hi - budget)
            window_body = " ".join(w[2] for w in words_with_offsets[w_lo:w_hi])
    elif len(window_body.split()) > budget and not target_char_spans:
        window_body = " ".join(window_body.split()[:budget])

    return f"{prefix}{window_body}".strip()


def _squad_task_name(chunk_idx: int, num_chunks: int) -> str:
    if chunk_idx == 0:
        return "squad_early"
    if chunk_idx == num_chunks - 1:
        return "squad_recent"
    return "squad_mid"


class SquadMultiChunkSource:
    """Splits SQuAD v1.1 into multi-chunk episodic retention episodes with disjoint val/test titles."""

    def __init__(
        self,
        split: str = "train",
        seed: int = 42,
        max_chunk_words: int = 160,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split {split!r}")
        from datasets import load_dataset

        hf_split = "train" if split == "train" else "validation"
        try:
            ds = load_dataset("rajpurkar/squad", split=hf_split)
        except Exception:
            ds = load_dataset("squad", split=hf_split)

        by_title_para: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for row in ds:
            title = str(row["title"]).replace("_", " ").strip()
            ctx = str(row["context"]).strip()
            ans_dict = row.get("answers") or {}
            texts = [str(t).strip() for t in (ans_dict.get("text") or []) if str(t).strip()]
            starts = [int(s) for s in (ans_dict.get("answer_start") or [])]
            if not ctx or not texts:
                continue
            by_title_para.setdefault(title, {}).setdefault(ctx, []).append(
                {
                    "question": str(row["question"]).strip(),
                    "answers": tuple(dict.fromkeys(texts)),
                    "answer": texts[0],
                    "answer_start": starts[0] if starts else max(0, ctx.find(texts[0])),
                }
            )

        all_titles = sorted(by_title_para.keys())
        if split == "val":
            selected_titles = [t for i, t in enumerate(all_titles) if i % 2 == 0]
        elif split == "test":
            selected_titles = [t for i, t in enumerate(all_titles) if i % 2 == 1]
        else:
            selected_titles = all_titles

        self.max_chunk_words = max_chunk_words
        self.rng = random.Random(seed + {"train": 101, "val": 202, "test": 303}[split])
        self.articles: list[dict[str, Any]] = []
        for title in selected_titles:
            paras = [
                {"title": title, "context": ctx, "qas": qas}
                for ctx, qas in by_title_para[title].items()
                if qas
            ]
            if paras:
                self.articles.append({"title": title, "paras": paras})
        self.multi_qa_article_idxs: list[int] = [
            i
            for i, art in enumerate(self.articles)
            if any(len(p["qas"]) >= 2 for p in art["paras"])
        ]
        if len(self.articles) < 10:
            raise RuntimeError(f"Insufficient SQuAD articles loaded for split={split}")

    def sample_episode(
        self,
        num_chunks: int = 4,
        rng: Optional[random.Random] = None,
        deterministic_prompt: bool = False,
        intermediate_eval_chunk: int = 2,
    ) -> MultiChunkEpisode:
        r = rng or self.rng
        n_targets = 2 if num_chunks >= 3 else 1
        candidate_pool = (
            self.multi_qa_article_idxs
            if len(self.multi_qa_article_idxs) >= n_targets
            else list(range(len(self.articles)))
        )
        target_art_idxs = r.sample(candidate_pool, k=n_targets)
        used_titles = {self.articles[i]["title"] for i in target_art_idxs}

        target_positions = sorted(r.sample(range(num_chunks), k=n_targets))
        chunks: list[str] = [""] * num_chunks
        target_records: list[tuple[int, dict[str, Any], list[dict[str, Any]]]] = []

        for pos, art_idx in zip(target_positions, target_art_idxs):
            art = self.articles[art_idx]
            rich_paras = [p for p in art["paras"] if len(p["qas"]) >= 2]
            para = r.choice(rich_paras if rich_paras else art["paras"])
            qas = list(para["qas"])
            r.shuffle(qas)
            chosen_qas = qas[:2] if len(qas) >= 2 else [qas[0], qas[0]]
            char_spans = [
                (qa["answer_start"], qa["answer_start"] + len(qa["answer"]))
                for qa in chosen_qas
            ]
            chunk_text = window_paragraph_around_span(
                para["context"],
                target_char_spans=char_spans,
                max_words=self.max_chunk_words,
                prefix=f"{art['title']}: ",
            )
            chunks[pos] = chunk_text
            target_records.append((pos, para, chosen_qas))

        # Fill remaining positions with distractor paragraphs from distinct articles (never pure distractors).
        dist_needed = num_chunks - n_targets
        dist_art_pool = [
            i for i, a in enumerate(self.articles) if a["title"] not in used_titles
        ]
        dist_idxs = r.sample(dist_art_pool, k=min(dist_needed, len(dist_art_pool)))
        dist_iter = iter(dist_idxs)
        for c_idx in range(num_chunks):
            if chunks[c_idx]:
                continue
            d_art = self.articles[next(dist_iter)]
            d_para = r.choice(d_art["paras"])
            chunks[c_idx] = window_paragraph_around_span(
                d_para["context"],
                max_words=self.max_chunk_words,
                prefix=f"{d_art['title']}: ",
            )

        sys_prompt = (
            EXTRACTIVE_SYSTEM_PROMPTS[0]
            if deterministic_prompt
            else r.choice(EXTRACTIVE_SYSTEM_PROMPTS)
        )
        final_qas: list[EpisodeQA] = []
        inter_qas: list[EpisodeQA] = []
        for pos, _, chosen_qas in target_records:
            task = _squad_task_name(pos, num_chunks)
            for qa in chosen_qas:
                final_qas.append(
                    EpisodeQA(
                        question=qa["question"],
                        answer=qa["answer"],
                        task_type=task,
                        source_chunk=pos,
                        eval_chunk=num_chunks,
                        system_prompt=sys_prompt,
                        use_qa_header=False,
                        alt_answers=qa["answers"],
                        gold_span=qa["answer"],
                    )
                )
            if pos < intermediate_eval_chunk and not inter_qas:
                qa0 = chosen_qas[0]
                inter_qas.append(
                    EpisodeQA(
                        question=qa0["question"],
                        answer=qa0["answer"],
                        task_type=task,
                        source_chunk=pos,
                        eval_chunk=intermediate_eval_chunk,
                        system_prompt=sys_prompt,
                        use_qa_header=False,
                        alt_answers=qa0["answers"],
                        gold_span=qa0["answer"],
                    )
                )

        return MultiChunkEpisode(
            chunks=chunks,
            intermediate_qas=inter_qas,
            final_qas=final_qas,
            source="squad",
            pure_distractor_chunks=(),
        )

    def build_eval_episodes(
        self,
        num_episodes: int,
        num_chunks: int = 4,
        seed: int = 42,
        intermediate_eval_chunk: int = 2,
    ) -> list[MultiChunkEpisode]:
        eval_rng = random.Random(seed + 11_000 + num_chunks * 100)
        return [
            self.sample_episode(
                num_chunks=num_chunks,
                rng=eval_rng,
                deterministic_prompt=True,
                intermediate_eval_chunk=intermediate_eval_chunk,
            )
            for _ in range(num_episodes)
        ]


class HotpotQAMultiChunkSource:
    """Multi-chunk 2-hop Wikipedia QA from HotpotQA (distractor), placing 2 gold paragraphs apart."""

    def __init__(
        self,
        split: str = "train",
        seed: int = 42,
        max_chunk_words: int = 160,
        yesno_prob: float = 0.08,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split {split!r}")
        from datasets import load_dataset

        hf_split = "train" if split == "train" else "validation"
        try:
            ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=hf_split)
        except Exception:
            ds = load_dataset("hotpot_qa", "distractor", split=hf_split)

        self.max_chunk_words = max_chunk_words
        self.yesno_prob = yesno_prob
        self.rng = random.Random(seed + {"train": 404, "val": 505, "test": 606}[split])
        self.span_items: list[dict[str, Any]] = []
        self.yesno_items: list[dict[str, Any]] = []
        self.extra_paras: list[tuple[str, list[str]]] = []

        for idx, row in enumerate(ds):
            if split == "val" and (idx % 2 != 0):
                continue
            if split == "test" and (idx % 2 != 1):
                continue
            ans = str(row["answer"]).strip()
            ctx = row["context"]
            sf = row["supporting_facts"]
            titles = list(ctx["title"])
            sents_list = list(ctx["sentences"])
            sf_titles = list(sf["title"])
            sf_sent_ids = list(sf["sent_id"])

            para_map = {t: s for t, s in zip(titles, sents_list)}
            sf_by_title: dict[str, list[int]] = {}
            for st_title, sid in zip(sf_titles, sf_sent_ids):
                if st_title in para_map:
                    sf_by_title.setdefault(st_title, []).append(int(sid))

            gold_titles = list(dict.fromkeys(t for t in sf_titles if t in para_map))
            if len(gold_titles) < 2:
                continue
            item = {
                "question": str(row["question"]).strip(),
                "answer": ans,
                "gold_titles": gold_titles[:2],
                "sf_by_title": sf_by_title,
                "para_map": para_map,
                "distractor_titles": [t for t in titles if t not in set(gold_titles[:2])],
            }
            if ans.lower() in {"yes", "no"}:
                self.yesno_items.append(item)
            else:
                self.span_items.append(item)
            for t in item["distractor_titles"][:2]:
                self.extra_paras.append((t, para_map[t]))

        if not self.span_items:
            raise RuntimeError(f"No HotpotQA span items found for split={split}")

    def sample_episode(
        self,
        num_chunks: int = 4,
        rng: Optional[random.Random] = None,
        deterministic_prompt: bool = False,
    ) -> MultiChunkEpisode:
        r = rng or self.rng
        use_yn = bool(self.yesno_items) and (r.random() < self.yesno_prob)
        item = r.choice(self.yesno_items if use_yn else self.span_items)

        gold_titles = item["gold_titles"]
        chunks: list[str] = [""] * num_chunks
        gold_positions = sorted(r.sample(range(num_chunks), k=min(2, num_chunks)))
        if len(gold_positions) == 2 and r.random() < 0.5:
            gold_positions = [gold_positions[1], gold_positions[0]]

        for pos, title in zip(gold_positions, gold_titles):
            sents = item["para_map"][title]
            full_text = " ".join(s.strip() for s in sents if s.strip())
            sent_ids = item["sf_by_title"].get(title, [0])
            chunks[pos] = window_paragraph_around_span(
                full_text,
                target_sent_indices=sent_ids,
                max_words=self.max_chunk_words,
                prefix=f"{title}: ",
            )

        dist_cands = [
            (t, item["para_map"][t]) for t in item["distractor_titles"]
        ]
        r.shuffle(dist_cands)
        d_idx = 0
        for c_idx in range(num_chunks):
            if chunks[c_idx]:
                continue
            if d_idx < len(dist_cands):
                dt, dsents = dist_cands[d_idx]
                d_idx += 1
            else:
                dt, dsents = r.choice(self.extra_paras)
            full_d = " ".join(s.strip() for s in dsents if s.strip())
            chunks[c_idx] = window_paragraph_around_span(
                full_d,
                max_words=self.max_chunk_words,
                prefix=f"{dt}: ",
            )

        sys_prompt = (
            EXTRACTIVE_SYSTEM_PROMPTS[0]
            if deterministic_prompt
            else r.choice(EXTRACTIVE_SYSTEM_PROMPTS)
        )
        qa = EpisodeQA(
            question=item["question"],
            answer=item["answer"],
            task_type="hotpot_2hop",
            source_chunk=min(gold_positions),
            eval_chunk=num_chunks,
            system_prompt=sys_prompt,
            use_qa_header=False,
            alt_answers=(item["answer"],),
            gold_span=item["answer"],
        )
        return MultiChunkEpisode(
            chunks=chunks,
            intermediate_qas=[],
            final_qas=[qa],
            source="hotpot",
            pure_distractor_chunks=(),
        )

    def build_eval_episodes(
        self,
        num_episodes: int,
        num_chunks: int = 4,
        seed: int = 42,
    ) -> list[MultiChunkEpisode]:
        eval_rng = random.Random(seed + 22_000 + num_chunks * 100)
        return [
            self.sample_episode(
                num_chunks=num_chunks,
                rng=eval_rng,
                deterministic_prompt=True,
            )
            for _ in range(num_episodes)
        ]


def _pick_answer_style(
    rng: random.Random, short_val: str, full_sentence: str
) -> tuple[str, tuple[str, ...]]:
    """50% crisp direct reply, 50% natural 1-sentence reply; accept both forms in alt_answers."""
    if rng.random() < 0.5:
        return short_val, (short_val, full_sentence)
    return full_sentence, (full_sentence, short_val)


def generate_natural_dialogue_episode(
    split: str,
    num_chunks: int = 4,
    rng: Optional[random.Random] = None,
    seed: int = 42,
    intermediate_eval_chunk: int = 2,
) -> MultiChunkEpisode:
    """Zero-leakage natural dialogue + 3rd-person prose episode with additive & selective-update turns."""
    if split not in SPLIT_POOLS:
        raise ValueError(f"Unknown split {split!r}")
    if num_chunks < 3:
        raise ValueError(f"num_chunks must be >= 3 for natural dialogue episodes, got {num_chunks}")

    r = rng or random.Random(seed)
    first_pool = SPLIT_POOLS[split]["first_names"]
    last_pool = SPLIT_POOLS[split]["last_names"]
    city_pool = CITY_POOLS[split]
    proj_pool = PROJECT_POOLS[split]

    num_people = 4
    sampled_firsts = r.sample(first_pool, k=num_people)
    sampled_lasts = r.sample(last_pool, k=num_people)
    names = [f"{fn} {ln}" for fn, ln in zip(sampled_firsts, sampled_lasts)]

    cities = r.sample(city_pool, k=5)
    projects = r.sample(proj_pool, k=4)
    langs = r.sample(_LANGUAGES, k=4)
    dbs = r.sample(_DATABASES, k=4)
    kinds = r.choices(_PROJECT_KINDS, k=4)
    roles = r.choices(SHARED_ROLES, k=4)
    hobbies = r.sample(_HOBBIES, k=4)

    # Entity A (names[0]):
    # - Chunk 0: lives in city_a_old, works as role_a, hobby_a
    # - Chunk mid_a (1 .. num_chunks-2): SAME entity A builds proj_a in lang_a using db_a_old (additive!)
    # - Chunk t_upd (max(2, num_chunks // 2) .. num_chunks - 1): updates either city OR db (not both!)
    a_name = names[0]
    a_city_old, a_city_new = cities[0], cities[4]
    a_role = roles[0]
    a_hobby = hobbies[0]
    a_proj = projects[0]
    a_lang = langs[0]
    a_kind = kinds[0]
    a_db_old, a_db_new = dbs[0], dbs[3]

    b_name, b_city, b_proj, b_lang, b_role, b_hobby = (
        names[1], cities[1], projects[1], langs[1], roles[1], hobbies[1]
    )
    c_name, c_city, c_proj, c_lang, c_db = (
        names[2], cities[2], projects[2], langs[2], dbs[1]
    )
    d_name, d_city, d_proj, d_role = names[3], cities[3], projects[3], roles[2]

    is_dialogue_ep = r.random() < 0.65
    chunks: list[str] = [""] * num_chunks

    def _turn(user_msg: str, asst_msg: str, prose_msg: str) -> str:
        if is_dialogue_ep:
            return f"User: {user_msg}\nAssistant: {asst_msg}"
        return prose_msg

    # 1. Chunk 0 (Early): Introduce Entity A's residence/role + Entity B's early fact.
    c0_a = r.choice([
        _turn(
            f"Quick update on the team: {a_name} moved to {a_city_old} last month and joined as {a_role}.",
            f"Got it—I will remember that {a_name} lives in {a_city_old} and works as {a_role}.",
            f"{a_name} moved to {a_city_old} last month to take on the role of {a_role}. Outside work, {a_name} enjoys {a_hobby}.",
        ),
        _turn(
            f"Have I told you where {a_name} is based now? They settled in {a_city_old} and spend weekends doing {a_hobby}.",
            f"Nice! I have noted that {a_name} is based in {a_city_old} and enjoys {a_hobby}.",
            f"Notes from onboarding: {a_name} is based in {a_city_old}, serves as {a_role}, and spends weekends {a_hobby}.",
        ),
    ])
    c0_b = r.choice([
        _turn(
            f"Also, {b_name} just started a {kinds[1]} written in {b_lang} named {b_proj}.",
            f"Sounds interesting! {b_name} is building {b_proj} in {b_lang}.",
            f"Meanwhile, {b_name} began working on {b_proj}, a {kinds[1]} written in {b_lang}, from the {b_city} office.",
        ),
        _turn(
            f"By the way, {b_name} works out of {b_city} and has been mentoring folks on {b_lang}.",
            f"Noted—{b_name} is in {b_city} and focuses on {b_lang}.",
            f"Team directory note: {b_name} operates out of {b_city} as {b_role} and leads project {b_proj}.",
        ),
    ])
    chunks[0] = f"{c0_a}\n{c0_b}"

    # 2. Choose positions for Entity A's additive mid fact, Entity C, Entity A's update, recent Entity D, and optional pure chitchat.
    t_mid_a = 1 if num_chunks <= 4 else r.randint(1, num_chunks - 3)
    t_upd = r.randint(max(2, num_chunks // 2), num_chunks - 1)
    if t_upd == t_mid_a:
        t_upd = min(num_chunks - 1, t_mid_a + 1)

    chunks[t_mid_a] = _turn(
        f"Here is something new about {a_name}: they are building a {a_lang} {a_kind} called {a_proj}, backed by {a_db_old}.",
        f"Good to know! {a_name}'s {a_lang} {a_kind} {a_proj} uses {a_db_old} for storage.",
        f"Project log: {a_name} started building a {a_lang} {a_kind} called {a_proj} backed by {a_db_old}.",
    )

    update_kind = r.choice(["city", "db"])
    if update_kind == "city":
        upd_block = _turn(
            f"Big change for {a_name}: they just relocated from {a_city_old} to {a_city_new} for the summer.",
            f"Thanks for the heads-up—I have updated {a_name}'s current city to {a_city_new}.",
            f"Relocation update: {a_name} recently moved away from {a_city_old} and now lives in {a_city_new}.",
        )
    else:
        upd_block = _turn(
            f"Architecture update on {a_proj}: {a_name} switched {a_proj}'s database off {a_db_old} onto {a_db_new}.",
            f"Noted—{a_name}'s project {a_proj} now runs on {a_db_new} instead of {a_db_old}.",
            f"Engineering update: {a_name} migrated {a_proj} away from {a_db_old} to run on {a_db_new}.",
        )
    chunks[t_upd] = upd_block if not chunks[t_upd] else f"{chunks[t_upd]}\n{upd_block}"

    # Recent entity in final chunk (if t_upd != num_chunks - 1, or appended cleanly).
    rec_pos = num_chunks - 1
    d_block = _turn(
        f"Before we wrap up, {d_name} joined as {d_role} in {d_city} to oversee project {d_proj}.",
        f"Welcome to {d_name}! They are {d_role} in {d_city} overseeing {d_proj}.",
        f"Recent announcement: {d_name} took over project {d_proj} as {d_role} stationed in {d_city}.",
    )
    chunks[rec_pos] = d_block if not chunks[rec_pos] else f"{chunks[rec_pos]}\n{d_block}"

    # Fill any remaining empty middle chunks with Entity C + at most one pure-chitchat distractor chunk.
    empty_indices = [i for i, txt in enumerate(chunks) if not txt]
    pure_distractor_chunks: tuple[int, ...] = ()
    c_pos = t_mid_a
    if empty_indices:
        c_pos = empty_indices[0]
        chunks[c_pos] = _turn(
            f"Also wanted to mention {c_name}: they live in {c_city} and maintain {c_proj} in {c_lang} with {c_db}.",
            f"Got it—{c_name} is in {c_city} maintaining {c_proj} ({c_lang} / {c_db}).",
            f"Mid-quarter update: {c_name} is based in {c_city} and maintains {c_proj}, written in {c_lang} on top of {c_db}.",
        )
        remaining_empty = empty_indices[1:]
        if remaining_empty and num_chunks >= 4:
            dist_pos = remaining_empty[0]
            u_chat, a_chat = r.choice(_CHITCHAT_PAIRS)
            chunks[dist_pos] = f"User: {u_chat}\nAssistant: {a_chat}"
            pure_distractor_chunks = (dist_pos,)
            remaining_empty = remaining_empty[1:]
        # Any additional chunks in N=7/8 hold neutral cross-team commentary.
        for extra_idx in remaining_empty:
            ex_proj = r.choice(projects)
            ex_city = r.choice(cities)
            chunks[extra_idx] = _turn(
                f"We also scheduled a review sync in {ex_city} next week for {ex_proj}.",
                f"Sounds organized—a review sync in {ex_city} for {ex_proj} next week.",
                f"Scheduling note: the milestone review for {ex_proj} will be hosted out of {ex_city} next Tuesday.",
            )

    # 3. Build 4 diverse paraphrased QAs testing:
    # (1) early un-updated fact of Entity A or B (verifies zero collateral erasure)
    # (2) mid additive fact (either A's mid project/lang or C's city/proj)
    # (3) recent fact of Entity D
    # (4) updated fact of Entity A with old_answer tracked for stale leak!
    final_qas: list[EpisodeQA] = []

    if update_kind == "city":
        # Entity A's database & language were NOT updated!
        early_q = r.choice([
            f"What city is {b_name} associated with, or what project did {b_name} start?",
            f"Which language does {b_name} focus on in this session?",
            f"What hobby does {a_name} spend weekends doing?",
        ])
        if "hobby" in early_q:
            e_short, e_full = a_hobby, f"{a_name} enjoys {a_hobby} on weekends."
        elif "language" in early_q:
            e_short, e_full = b_lang, f"{b_name} focuses on {b_lang}."
        else:
            early_q = f"What is the name of the project {b_name} works on?"
            e_short, e_full = b_proj, f"{b_name} works on {b_proj}."
        e_ans, e_alts = _pick_answer_style(r, e_short, e_full)
        final_qas.append(
            EpisodeQA(
                question=early_q,
                answer=e_ans,
                task_type="dialogue_early",
                source_chunk=0,
                eval_chunk=num_chunks,
                use_qa_header=False,
                alt_answers=e_alts,
                gold_span=e_short,
            )
        )

        upd_q = r.choice([
            f"Where does {a_name} currently live?",
            f"Which city did {a_name} move to?",
            f"Where is {a_name} based right now after relocating?",
        ])
        u_ans, u_alts = _pick_answer_style(r, a_city_new, f"{a_name} currently lives in {a_city_new}.")
        final_qas.append(
            EpisodeQA(
                question=upd_q,
                answer=u_ans,
                task_type="dialogue_update",
                source_chunk=t_upd,
                eval_chunk=num_chunks,
                old_answer=a_city_old,
                use_qa_header=False,
                alt_answers=u_alts,
                gold_span=a_city_new,
            )
        )
    else:
        # Entity A's city (a_city_old) from Chunk 0 was NOT updated when proj_a switched DB!
        early_q = r.choice([
            f"Where does {a_name} live?",
            f"Which city did {a_name} move to?",
            f"In which city is {a_name} based?",
        ])
        e_ans, e_alts = _pick_answer_style(r, a_city_old, f"{a_name} lives in {a_city_old}.")
        final_qas.append(
            EpisodeQA(
                question=early_q,
                answer=e_ans,
                task_type="dialogue_early",
                source_chunk=0,
                eval_chunk=num_chunks,
                use_qa_header=False,
                alt_answers=e_alts,
                gold_span=a_city_old,
            )
        )

        upd_q = r.choice([
            f"Which database does {a_name}'s project {a_proj} currently use?",
            f"What storage backend did {a_name} switch {a_proj} onto?",
            f"What database powers {a_proj} now?",
        ])
        u_ans, u_alts = _pick_answer_style(
            r, a_db_new, f"{a_proj} currently runs on {a_db_new}."
        )
        final_qas.append(
            EpisodeQA(
                question=upd_q,
                answer=u_ans,
                task_type="dialogue_update",
                source_chunk=t_upd,
                eval_chunk=num_chunks,
                old_answer=a_db_old,
                use_qa_header=False,
                alt_answers=u_alts,
                gold_span=a_db_new,
            )
        )

    # Mid QA: ask about Entity A's additive mid project or Entity C.
    if empty_indices and r.random() < 0.5:
        mid_q = r.choice([
            f"Which city is {c_name} based in?",
            f"What project does {c_name} maintain?",
        ])
        if "city" in mid_q:
            m_short, m_full, m_src = c_city, f"{c_name} is based in {c_city}.", c_pos
        else:
            m_short, m_full, m_src = c_proj, f"{c_name} maintains {c_proj}.", c_pos
    else:
        mid_q = r.choice([
            f"What is the name of the {a_lang} {a_kind} that {a_name} is building?",
            f"Which programming language is {a_name} using to build {a_proj}?",
        ])
        if "language" in mid_q:
            m_short, m_full, m_src = a_lang, f"{a_name} is building {a_proj} in {a_lang}.", t_mid_a
        else:
            m_short, m_full, m_src = a_proj, f"{a_name} is building a {a_lang} {a_kind} called {a_proj}.", t_mid_a
    m_ans, m_alts = _pick_answer_style(r, m_short, m_full)
    final_qas.append(
        EpisodeQA(
            question=mid_q,
            answer=m_ans,
            task_type="dialogue_mid",
            source_chunk=m_src,
            eval_chunk=num_chunks,
            use_qa_header=False,
            alt_answers=m_alts,
            gold_span=m_short,
        )
    )

    # Recent QA: Entity D.
    rec_q = r.choice([
        f"Which project does {d_name} oversee?",
        f"In which city is {d_name} stationed?",
    ])
    if "city" in rec_q:
        r_short, r_full = d_city, f"{d_name} is stationed in {d_city}."
    else:
        r_short, r_full = d_proj, f"{d_name} oversees {d_proj}."
    r_ans, r_alts = _pick_answer_style(r, r_short, r_full)
    final_qas.append(
        EpisodeQA(
            question=rec_q,
            answer=r_ans,
            task_type="dialogue_recent",
            source_chunk=rec_pos,
            eval_chunk=num_chunks,
            use_qa_header=False,
            alt_answers=r_alts,
            gold_span=r_short,
        )
    )

    inter_qas: list[EpisodeQA] = []
    if intermediate_eval_chunk >= 1:
        inter_ans, inter_alts = _pick_answer_style(r, b_proj, f"{b_name} is building {b_proj}.")
        inter_qas.append(
            EpisodeQA(
                question=f"What project is {b_name} working on?",
                answer=inter_ans,
                task_type="dialogue_early",
                source_chunk=0,
                eval_chunk=min(intermediate_eval_chunk, num_chunks - 1),
                use_qa_header=False,
                alt_answers=inter_alts,
                gold_span=b_proj,
            )
        )

    return MultiChunkEpisode(
        chunks=chunks,
        intermediate_qas=inter_qas,
        final_qas=final_qas,
        source="dialogue",
        pure_distractor_chunks=pure_distractor_chunks,
    )


def generate_natural_dialogue_episodes(
    split: str,
    num_episodes: int,
    num_chunks: int = 4,
    seed: int = 42,
    intermediate_eval_chunk: int = 2,
) -> list[MultiChunkEpisode]:
    """Deterministic batch generator for natural dialogue / narrative episodes."""
    split_offset = {"train": 30_000, "val": 130_000, "test": 230_000}[split]
    rng = random.Random(seed + split_offset + num_chunks * 1000)
    return [
        generate_natural_dialogue_episode(
            split=split,
            num_chunks=num_chunks,
            rng=rng,
            intermediate_eval_chunk=intermediate_eval_chunk,
        )
        for _ in range(num_episodes)
    ]
