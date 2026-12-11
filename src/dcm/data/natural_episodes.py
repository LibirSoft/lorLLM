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

# Strictly split-disjoint tech/topic/reason vocabularies across train, val, and test so
# dialogue evaluation measures true episodic recall rather than closed-codebook memorization.
SPLIT_TECH_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "train": {
        "languages": (
            "Rust", "Go", "Elixir", "Zig", "Kotlin", "Scala", "OCaml", "Haskell",
            "Swift", "Julia", "Clojure", "Nim",
        ),
        "databases": (
            "PostgreSQL", "DuckDB", "ClickHouse", "SQLite", "Redis", "Cassandra",
            "MongoDB", "CockroachDB", "ScyllaDB", "Neo4j", "TiDB", "FoundationDB",
        ),
        "project_kinds": (
            "compiler", "query engine", "scheduler", "packet router", "storage engine",
            "telemetry pipeline", "search index", "profiler", "build tool", "cache proxy",
        ),
        "hobbies": (
            "bouldering", "cellos", "astronomy", "sailing", "archery", "woodworking",
            "trail running", "pottery", "origami", "fencing", "chess", "cycling",
        ),
        "project_topics": (
            "distributed consensus verification",
            "low-latency audio streaming",
            "satellite orbit simulation",
            "incremental bytecode caching",
            "automated invoice reconciliation",
            "multi-region DNS failover",
            "real-time fraud scoring",
            "lossless medical imaging compression",
            "differential backup pruning",
            "hardware thermal throttling telemetry",
            "zero-downtime schema migration",
            "adaptive congestion control",
            "concurrent lock contention profiling",
            "offline map tile rendering",
            "predictive battery degradation alerts",
            "automated contract clause extraction",
        ),
        "migration_reasons": (
            "stricter audit logging requirements",
            "unexpected seasonal traffic spikes",
            "rising cloud egress costs",
            "faster analytical rollup queries",
            "simpler cross-datacenter replication",
            "scheduled legacy hardware retirement",
            "tighter read latency budgets",
            "native full-text search support",
            "improved snapshot backup speeds",
            "reduced memory fragmentation overhead",
            "cleaner multi-tenant isolation rules",
            "upcoming regulatory compliance deadlines",
            "better ARM64 server compatibility",
            "frequent replication lag incidents",
            "automated schema validation checks",
            "lower cold-start recovery times",
        ),
    },
    "val": {
        "languages": (
            "Erlang", "Gleam", "Odin", "FSharp", "Dafny", "Idris", "Crystal", "Chapel",
        ),
        "databases": (
            "SurrealDB", "QuestDB", "TigerBeetle", "SingleStore", "Dolt", "YugabyteDB",
            "RocksDB", "Turso",
        ),
        "project_kinds": (
            "mesh gateway", "stream processor", "trace collector", "package mirror",
            "task orchestrator", "log compactor", "tensor runtime", "policy evaluator",
        ),
        "hobbies": (
            "kayaking", "watercolor painting", "beekeeping", "glider flying",
            "ceramics", "botanical sketching", "squash", "mountaineering",
        ),
        "project_topics": (
            "supply chain emissions forecasting",
            "high-frequency sensor calibration",
            "encrypted peer file synchronization",
            "multilingual subtitle timing alignment",
            "solar microgrid load balancing",
            "coastal erosion radar tracking",
            "automated accessibility contrast auditing",
            "cross-border customs tariff classification",
            "railway signaling fault prediction",
            "autonomous drone battery swapping",
            "clinical trial eligibility matching",
            "acoustic leak detection in pipelines",
        ),
        "migration_reasons": (
            "strict European data residency mandates",
            "unplanned winter capacity surges",
            "heavy write-amplification bottlenecks",
            "fragmented disaster recovery runbooks",
            "vendor support contract expiration",
            "excessive nighttime compaction pauses",
            "new column-level encryption policies",
            "tighter mobile sync timeouts",
            "unpredictable tail query latencies",
            "urgent third-party deprecation notices",
            "rising per-seat licensing fees",
            "high failure rates during failover drills",
        ),
    },
    "test": {
        "languages": (
            "TypeScript", "Racket", "Carbon", "Vala", "Fortran", "Prolog", "Pony", "Roc",
        ),
        "databases": (
            "TimescaleDB", "LMDB", "MariaDB", "Vitess", "Citus", "InfluxDB",
            "Firebird", "Milvus",
        ),
        "project_kinds": (
            "vector catalog", "edge proxy", "event broker", "rate limiter",
            "artifact vault", "schema registry", "diffing daemon", "sandbox runner",
        ),
        "hobbies": (
            "rowing", "calligraphy", "glassblowing", "birdwatching",
            "table tennis", "astrophotography", "bookbinding", "scuba diving",
        ),
        "project_topics": (
            "maritime container route optimization",
            "automated glacier thickness mapping",
            "synthetic voice watermark detection",
            "hospital bed turnover scheduling",
            "real-time sign language captioning",
            "urban heat island sensor fusion",
            "lossy point-cloud streaming",
            "zero-knowledge credential verification",
            "precision vineyard irrigation control",
            "power transformer anomaly forecasting",
            "historic newspaper layout segmentation",
            "subsea fiber outage localization",
        ),
        "migration_reasons": (
            "mandatory quarterly failover certification",
            "growing archival storage footprint",
            "strict sub-millisecond SLA targets",
            "frequent schema lock contention",
            "end-of-life security patch cutoffs",
            "multi-cloud vendor portability goals",
            "soaring cross-zone bandwidth charges",
            "heavy batch ETL contention windows",
            "unbalanced shard hotspot traffic",
            "simplified point-in-time recovery",
            "audit trail immutability requirements",
            "severe memory spikes during peak hours",
        ),
    },
}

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


def compute_dialogue_fact_score(
    pred: str, gold_span: str, old_answer: Optional[str] = None
) -> float:
    """Score conversational predictions strictly on factual gold_span (immune to echo F1 inflation)."""
    if (
        old_answer
        and answer_contains_gold(pred, old_answer)
        and not answer_contains_gold(pred, gold_span)
    ):
        return 0.0
    if answer_contains_gold(pred, gold_span):
        pred_len = len(normalize_squad_answer(pred).split())
        gold_len = len(normalize_squad_answer(gold_span).split())
        if pred_len <= gold_len + 12:
            return 1.0
        return compute_token_f1(pred, gold_span)
    return compute_token_f1(pred, gold_span)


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
    if num_chunks <= 1:
        return "squad_solo"
    if chunk_idx == 0:
        return "squad_early"
    if chunk_idx == num_chunks - 1:
        return "squad_recent"
    return "squad_mid"


class SquadMultiChunkSource:
    """Splits SQuAD v1.1 into dense solo/multi-chunk episodes with disjoint val/test titles."""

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
            raw_texts = ans_dict.get("text") or []
            raw_starts = ans_dict.get("answer_start") or []
            valid_pairs: list[tuple[str, Optional[int]]] = []
            for idx_t, t in enumerate(raw_texts):
                t_clean = str(t).strip()
                if not normalize_squad_answer(t_clean):
                    continue
                s_val = int(raw_starts[idx_t]) if idx_t < len(raw_starts) else None
                valid_pairs.append((t_clean, s_val))
            if not ctx or not valid_pairs:
                continue
            texts = [t for t, _ in valid_pairs]
            first_ans, first_start = valid_pairs[0]
            by_title_para.setdefault(title, {}).setdefault(ctx, []).append(
                {
                    "question": str(row["question"]).strip(),
                    "answers": tuple(dict.fromkeys(texts)),
                    "answer": first_ans,
                    "answer_start": (
                        first_start
                        if first_start is not None
                        else max(0, ctx.find(first_ans))
                    ),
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
        self.dense_qa_article_idxs: list[int] = [
            i
            for i, art in enumerate(self.articles)
            if any(len(p["qas"]) >= 3 for p in art["paras"])
        ]
        if len(self.articles) < 10:
            raise RuntimeError(f"Insufficient SQuAD articles loaded for split={split}")

    def sample_episode(
        self,
        num_chunks: int = 4,
        rng: Optional[random.Random] = None,
        deterministic_prompt: bool = False,
        intermediate_eval_chunk: int = 2,
        max_qas_per_target: int = 2,
    ) -> MultiChunkEpisode:
        r = rng or self.rng
        n_targets = 2 if num_chunks >= 2 else 1
        per_target = (
            max(1, max_qas_per_target)
            if n_targets == 1
            else max(2, (max_qas_per_target + 1) // 2 if max_qas_per_target > 2 else 2)
        )
        preferred = self.dense_qa_article_idxs if per_target >= 3 else self.multi_qa_article_idxs
        candidate_pool = (
            preferred
            if len(preferred) >= n_targets
            else (
                self.multi_qa_article_idxs
                if len(self.multi_qa_article_idxs) >= n_targets
                else list(range(len(self.articles)))
            )
        )
        target_art_idxs = r.sample(candidate_pool, k=n_targets)
        used_titles = {self.articles[i]["title"] for i in target_art_idxs}

        target_positions = sorted(r.sample(range(num_chunks), k=n_targets))
        chunks: list[str] = [""] * num_chunks
        target_records: list[tuple[int, dict[str, Any], list[dict[str, Any]]]] = []

        for pos, art_idx in zip(target_positions, target_art_idxs):
            art = self.articles[art_idx]
            dense_paras = [p for p in art["paras"] if len(p["qas"]) >= per_target]
            rich_paras = [p for p in art["paras"] if len(p["qas"]) >= 2]
            para = r.choice(dense_paras or rich_paras or art["paras"])
            qas = list(para["qas"])
            r.shuffle(qas)
            chosen_qas = list(qas[:per_target])
            while len(chosen_qas) < per_target:
                chosen_qas.append(qas[len(chosen_qas) % len(qas)])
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
            norm_chunk = normalize_squad_answer(chunk_text)
            in_window = [
                qa
                for qa in chosen_qas
                if normalize_squad_answer(qa["answer"])
                and normalize_squad_answer(qa["answer"]) in norm_chunk
            ]
            if in_window:
                chosen_qas = list(in_window)
                while len(chosen_qas) < per_target:
                    chosen_qas.append(in_window[len(chosen_qas) % len(in_window)])
            chunks[pos] = chunk_text
            target_records.append((pos, para, chosen_qas))

        dist_needed = num_chunks - n_targets
        if dist_needed > 0:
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
            if num_chunks >= 2 and pos < intermediate_eval_chunk and not inter_qas:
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
        max_qas_per_target: int = 2,
    ) -> list[MultiChunkEpisode]:
        eval_rng = random.Random(seed + 11_000 + num_chunks * 100)
        return [
            self.sample_episode(
                num_chunks=num_chunks,
                rng=eval_rng,
                deterministic_prompt=True,
                intermediate_eval_chunk=intermediate_eval_chunk,
                max_qas_per_target=max_qas_per_target,
            )
            for _ in range(num_episodes)
        ]


class HotpotQAMultiChunkSource:
    """Multi-chunk 2-hop Wikipedia QA from HotpotQA (distractor), supporting 1-2 items/episode."""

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

    def _pick_item(self, r: random.Random) -> dict[str, Any]:
        use_yn = bool(self.yesno_items) and (r.random() < self.yesno_prob)
        return r.choice(self.yesno_items if use_yn else self.span_items)

    def sample_episode(
        self,
        num_chunks: int = 4,
        rng: Optional[random.Random] = None,
        deterministic_prompt: bool = False,
        items_per_episode: int = 1,
    ) -> MultiChunkEpisode:
        r = rng or self.rng
        target_items_count = 2 if (items_per_episode >= 2 and num_chunks >= 4) else 1
        items: list[dict[str, Any]] = [self._pick_item(r)]
        used_gold_titles = set(items[0]["gold_titles"])

        if target_items_count == 2:
            for _ in range(16):
                cand = self._pick_item(r)
                if not (set(cand["gold_titles"]) & used_gold_titles):
                    items.append(cand)
                    used_gold_titles.update(cand["gold_titles"])
                    break

        gold_entries: list[tuple[dict[str, Any], str]] = []
        dist_pool: list[tuple[str, list[str]]] = []
        for it in items:
            for gt in it["gold_titles"]:
                gold_entries.append((it, gt))
            for dt in it["distractor_titles"]:
                if dt not in used_gold_titles:
                    dist_pool.append((dt, it["para_map"][dt]))

        k_gold = min(len(gold_entries), num_chunks)
        gold_positions = r.sample(range(num_chunks), k=k_gold)
        chunks: list[str] = [""] * num_chunks
        item_first_pos: dict[int, int] = {}

        for slot_i, (pos, (it, title)) in enumerate(zip(gold_positions, gold_entries[:k_gold])):
            sents = it["para_map"][title]
            full_text = " ".join(s.strip() for s in sents if s.strip())
            sent_ids = it["sf_by_title"].get(title, [0])
            chunks[pos] = window_paragraph_around_span(
                full_text,
                target_sent_indices=sent_ids,
                max_words=self.max_chunk_words,
                prefix=f"{title}: ",
            )
            item_idx = 0 if slot_i < 2 else 1
            if item_idx not in item_first_pos:
                item_first_pos[item_idx] = pos
            else:
                item_first_pos[item_idx] = min(item_first_pos[item_idx], pos)

        r.shuffle(dist_pool)
        d_idx = 0
        for c_idx in range(num_chunks):
            if chunks[c_idx]:
                continue
            if d_idx < len(dist_pool):
                dt, dsents = dist_pool[d_idx]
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
        final_qas = [
            EpisodeQA(
                question=it["question"],
                answer=it["answer"],
                task_type="hotpot_2hop",
                source_chunk=item_first_pos.get(idx, 0),
                eval_chunk=num_chunks,
                system_prompt=sys_prompt,
                use_qa_header=False,
                alt_answers=(it["answer"],),
                gold_span=it["answer"],
            )
            for idx, it in enumerate(items)
        ]
        return MultiChunkEpisode(
            chunks=chunks,
            intermediate_qas=[],
            final_qas=final_qas,
            source="hotpot",
            pure_distractor_chunks=(),
        )

    def build_eval_episodes(
        self,
        num_episodes: int,
        num_chunks: int = 4,
        seed: int = 42,
        items_per_episode: int = 1,
    ) -> list[MultiChunkEpisode]:
        eval_rng = random.Random(seed + 22_000 + num_chunks * 100)
        return [
            self.sample_episode(
                num_chunks=num_chunks,
                rng=eval_rng,
                deterministic_prompt=True,
                items_per_episode=items_per_episode,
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
    """Zero-leakage natural dialogue + prose episode with split-disjoint pools, 1st-person chat & common-noun bridges."""
    if split not in SPLIT_POOLS:
        raise ValueError(f"Unknown split {split!r}")
    if num_chunks < 2:
        raise ValueError(f"num_chunks must be >= 2 for natural dialogue episodes, got {num_chunks}")

    r = rng or random.Random(seed)
    first_pool = SPLIT_POOLS[split]["first_names"]
    last_pool = SPLIT_POOLS[split]["last_names"]
    city_pool = CITY_POOLS[split]
    proj_pool = PROJECT_POOLS[split]
    tech = SPLIT_TECH_POOLS[split]

    num_people = 4
    sampled_firsts = r.sample(first_pool, k=num_people)
    sampled_lasts = r.sample(last_pool, k=num_people)
    names = [f"{fn} {ln}" for fn, ln in zip(sampled_firsts, sampled_lasts)]

    cities = r.sample(city_pool, k=5)
    projects = r.sample(proj_pool, k=4)
    langs = r.sample(tech["languages"], k=4)
    dbs = r.sample(tech["databases"], k=4)
    kinds = r.sample(tech["project_kinds"], k=4)
    roles = r.sample(SHARED_ROLES, k=4)
    hobbies = r.sample(tech["hobbies"], k=4)
    topics = r.sample(tech["project_topics"], k=4)
    reasons = r.sample(tech["migration_reasons"], k=2)

    a_name = names[0]
    a_city_old, a_city_new = cities[0], cities[4]
    a_role = roles[0]
    a_hobby = hobbies[0]
    a_proj = projects[0]
    a_lang = langs[0]
    a_kind = kinds[0]
    a_topic = topics[0]
    a_reason = reasons[0]
    a_db_old, a_db_new = dbs[0], dbs[3]

    b_name, b_city, b_proj, b_lang, b_role, b_kind, b_topic = (
        names[1], cities[1], projects[1], langs[1], roles[1], kinds[1], topics[1]
    )
    c_name, c_city, c_proj, c_lang, c_db, c_role = (
        names[2], cities[2], projects[2], langs[2], dbs[1], roles[2]
    )
    d_name, d_city, d_proj, d_role, d_topic = (
        names[3], cities[3], projects[3], roles[3], topics[2]
    )

    mode_roll = r.random()
    is_first_person = mode_roll < 0.25
    is_dialogue_ep = mode_roll < 0.65  # 25% 1st-person chat + 40% 3rd-person chat + 35% prose
    chunks: list[str] = [""] * num_chunks

    def _turn(user_msg: str, asst_msg: str, prose_msg: str) -> str:
        if is_dialogue_ep:
            return f"User: {user_msg}\nAssistant: {asst_msg}"
        return prose_msg

    # 1. Chunk 0 (Early): Introduce Entity A + Entity B.
    if is_first_person:
        c0_a = r.choice([
            f"User: Hi! I am {a_name}. I recently moved to {a_city_old} and joined as {a_role}.\n"
            f"Assistant: Nice to meet you, {a_name}! I will keep in mind that you are based in {a_city_old} as {a_role}.",
            f"User: Quick intro—my name is {a_name}, I live in {a_city_old}, and on weekends I spend time on {a_hobby}.\n"
            f"Assistant: Great to meet you, {a_name}! Noted that you live in {a_city_old} and enjoy {a_hobby}.",
        ])
    else:
        c0_a = r.choice([
            _turn(
                f"Quick update on the team: {a_name} moved to {a_city_old} last month as {a_role}, focusing on {a_topic}.",
                f"Got it—I will remember that {a_name} ({a_role}) lives in {a_city_old} and focuses on {a_topic}.",
                f"{a_name} moved to {a_city_old} last month to serve as {a_role}, leading work on {a_topic} and enjoying {a_hobby} outside work.",
            ),
            _turn(
                f"Have I told you where the {a_role} is based? {a_name} settled in {a_city_old} and researches {a_topic}.",
                f"Nice! Noted that {a_name} ({a_role}) is based in {a_city_old} focusing on {a_topic}.",
                f"Onboarding summary: {a_name} works as {a_role} in {a_city_old}, concentrating on {a_topic} and enjoying {a_hobby}.",
            ),
        ])

    c0_b = r.choice([
        _turn(
            f"Also, {b_name} just started a {b_kind} called {b_proj} in {b_lang} for {b_topic}.",
            f"Sounds interesting! {b_name} is building {b_proj} ({b_kind} in {b_lang}) for {b_topic}.",
            f"Meanwhile, {b_name} ({b_role}) launched {b_proj}, a {b_kind} written in {b_lang} targeting {b_topic}, out of {b_city}.",
        ),
        _turn(
            f"By the way, {b_name} works out of {b_city} as {b_role} and started {b_proj} in {b_lang}.",
            f"Noted—{b_name} is the {b_role} in {b_city} working on {b_proj} in {b_lang}.",
            f"Directory note: {b_name} operates out of {b_city} as {b_role} and leads the {b_kind} {b_proj} in {b_lang}.",
        ),
    ])
    chunks[0] = f"{c0_a}\n{c0_b}"

    # 2. Positions for additive mid fact, update, recent fact, and optional chitchat.
    if num_chunks == 2:
        t_mid_a = 0
        t_upd = 1
        update_kind = "city"  # Ensures initial city was written strictly before Chunk 1 update!
    else:
        t_mid_a = 1 if num_chunks <= 4 else r.randint(1, num_chunks - 3)
        t_upd = r.randint(max(t_mid_a + 1, num_chunks // 2), num_chunks - 1)
        update_kind = r.choice(["city", "db"])

    if is_first_person:
        mid_block = (
            f"User: Lately I started building a {a_lang} {a_kind} called {a_proj} using {a_db_old} for {a_topic}.\n"
            f"Assistant: Sounds ambitious! Your {a_kind} {a_proj} uses {a_db_old} and focuses on {a_topic}."
        )
    else:
        mid_block = _turn(
            f"Update on {a_name}: they are building a {a_lang} {a_kind} called {a_proj}, backed by {a_db_old}.",
            f"Good to know! The {a_kind} {a_proj} ({a_lang}) uses {a_db_old} for storage.",
            f"Project log: {a_name} began developing a {a_lang} {a_kind} named {a_proj} backed by {a_db_old}.",
        )
    chunks[t_mid_a] = mid_block if not chunks[t_mid_a] else f"{chunks[t_mid_a]}\n{mid_block}"

    if update_kind == "city":
        if is_first_person:
            upd_block = (
                f"User: By the way, I just relocated from {a_city_old} to {a_city_new} because of {a_reason}.\n"
                f"Assistant: Got it! I updated your current city to {a_city_new} (due to {a_reason})."
            )
        else:
            upd_block = _turn(
                f"Change for {a_name}: they relocated from {a_city_old} to {a_city_new} because of {a_reason}.",
                f"Thanks for the heads-up—I have updated {a_name}'s city to {a_city_new}.",
                f"Relocation notice: due to {a_reason}, {a_name} left {a_city_old} and now lives in {a_city_new}.",
            )
    else:
        if is_first_person:
            upd_block = (
                f"User: Architecture update—I switched {a_proj} off {a_db_old} onto {a_db_new} due to {a_reason}.\n"
                f"Assistant: Noted—{a_proj} now runs on {a_db_new} because of {a_reason}."
            )
        else:
            upd_block = _turn(
                f"Architecture change on {a_proj}: {a_name} moved the {a_kind} from {a_db_old} to {a_db_new} due to {a_reason}.",
                f"Noted—the {a_kind} {a_proj} now runs on {a_db_new} instead of {a_db_old}.",
                f"Engineering update: driven by {a_reason}, {a_name} migrated the {a_kind} {a_proj} off {a_db_old} onto {a_db_new}.",
            )
    chunks[t_upd] = upd_block if not chunks[t_upd] else f"{chunks[t_upd]}\n{upd_block}"

    rec_pos = num_chunks - 1
    d_block = _turn(
        f"Before we wrap up, {d_name} joined as {d_role} in {d_city} to oversee {d_proj} on {d_topic}.",
        f"Welcome to {d_name} ({d_role} in {d_city}) leading {d_proj} for {d_topic}.",
        f"Recent announcement: {d_name} assumed the {d_role} seat in {d_city}, overseeing {d_proj} on {d_topic}.",
    )
    chunks[rec_pos] = d_block if not chunks[rec_pos] else f"{chunks[rec_pos]}\n{d_block}"

    empty_indices = [i for i, txt in enumerate(chunks) if not txt]
    pure_distractor_chunks: tuple[int, ...] = ()
    c_pos = t_mid_a
    if empty_indices:
        c_pos = empty_indices[0]
        chunks[c_pos] = _turn(
            f"Also wanted to mention {c_name}: the {c_role} is based in {c_city} maintaining {c_proj} in {c_lang}.",
            f"Got it—{c_name} ({c_role}) is in {c_city} maintaining {c_proj} in {c_lang}.",
            f"Mid-quarter update: {c_name} works as {c_role} in {c_city} maintaining {c_proj} in {c_lang} with {c_db}.",
        )
        remaining_empty = empty_indices[1:]
        if remaining_empty and num_chunks >= 4:
            dist_pos = remaining_empty[0]
            u_chat, a_chat = r.choice(_CHITCHAT_PAIRS)
            chunks[dist_pos] = f"User: {u_chat}\nAssistant: {a_chat}"
            pure_distractor_chunks = (dist_pos,)
            remaining_empty = remaining_empty[1:]
        for extra_idx in remaining_empty:
            ex_proj = r.choice(projects)
            ex_city = r.choice(cities)
            chunks[extra_idx] = _turn(
                f"We also scheduled a review sync in {ex_city} next week for {ex_proj}.",
                f"Sounds organized—a review sync in {ex_city} for {ex_proj} next week.",
                f"Scheduling note: the milestone review for {ex_proj} will be hosted out of {ex_city} next Tuesday.",
            )

    # 3. Build 4 QAs mixing proper-noun, 1st-person, and ~30% proper-noun-free / multi-word topic QAs.
    final_qas: list[EpisodeQA] = []

    if is_first_person:
        e_choice = r.choice(["name", "proj_topic"])
        if e_choice == "name":
            early_q = r.choice(["What is my name?", "Do you remember my full name?"])
            e_short, e_full = a_name, f"Your name is {a_name}."
        else:
            early_q = r.choice([
                f"What specific topic is the {b_kind} focused on?",
                f"What is {b_name}'s {b_kind} built for?",
            ])
            e_short, e_full = b_topic, f"It focuses on {b_topic}."
    elif update_kind == "city":
        early_q = r.choice([
            f"What topic does the {a_role} focus on?",
            f"Which language powers the {b_kind}?",
            f"What project is the {b_role} leading?",
        ])
        if a_role in early_q:
            e_short, e_full = a_topic, f"The {a_role} focuses on {a_topic}."
        elif b_kind in early_q:
            e_short, e_full = b_lang, f"The {b_kind} uses {b_lang}."
        else:
            e_short, e_full = b_proj, f"The {b_role} leads {b_proj}."
    else:
        early_q = r.choice([
            f"Where does {a_name} live?",
            f"In which city is the {a_role} based?",
            f"What topic does {a_name} focus on?",
        ])
        if "topic" in early_q:
            e_short, e_full = a_topic, f"{a_name} focuses on {a_topic}."
        else:
            e_short, e_full = a_city_old, f"{a_name} is based in {a_city_old}."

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

    if update_kind == "city":
        if is_first_person:
            upd_q = r.choice([
                "Where do I live now?",
                "What city did I move to?",
                "Where am I based right now after relocating?",
            ])
            u_short, u_full = a_city_new, f"You currently live in {a_city_new}."
        else:
            upd_q = r.choice([
                f"Where does {a_name} currently live?",
                f"Which city did the {a_role} move to?",
                f"Where is {a_name} based right now after relocating?",
            ])
            u_short, u_full = a_city_new, f"{a_name} currently lives in {a_city_new}."
        u_old = a_city_old
    else:
        upd_q = r.choice([
            f"Which database powers the {a_kind} now?",
            f"What storage backend did {a_name} switch {a_proj} onto?",
            f"What database does {a_proj} currently run on?",
        ])
        u_short, u_full = a_db_new, f"{a_proj} now runs on {a_db_new}."
        u_old = a_db_old

    u_ans, u_alts = _pick_answer_style(r, u_short, u_full)
    final_qas.append(
        EpisodeQA(
            question=upd_q,
            answer=u_ans,
            task_type="dialogue_update",
            source_chunk=t_upd,
            eval_chunk=num_chunks,
            old_answer=u_old,
            use_qa_header=False,
            alt_answers=u_alts,
            gold_span=u_short,
        )
    )

    if r.random() < 0.30:
        mid_q = r.choice([
            f"Why did the {a_role} make the recent change?",
            f"What motivated the recent update for {a_proj}?" if update_kind == "db" else f"Why did {a_name} relocate recently?",
        ])
        m_short, m_full, m_src = a_reason, f"It happened because of {a_reason}.", t_upd
    elif empty_indices and r.random() < 0.55:
        mid_q = r.choice([
            f"In which city is the {c_role} stationed?",
            f"What project does {c_name} maintain?",
        ])
        if "city" in mid_q:
            m_short, m_full, m_src = c_city, f"The {c_role} is in {c_city}.", c_pos
        else:
            m_short, m_full, m_src = c_proj, f"{c_name} maintains {c_proj}.", c_pos
    else:
        mid_q = r.choice([
            f"What is the name of the {a_lang} {a_kind}?",
            f"Which programming language is used to build {a_proj}?",
        ])
        if "language" in mid_q:
            m_short, m_full, m_src = a_lang, f"{a_proj} is built in {a_lang}.", t_mid_a
        else:
            m_short, m_full, m_src = a_proj, f"The {a_lang} {a_kind} is called {a_proj}.", t_mid_a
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

    rec_q = r.choice([
        f"Which topic does the {d_role}'s project cover?",
        f"Which city is the {d_role} stationed in?",
        f"Which project does {d_name} oversee?",
    ])
    if "topic" in rec_q:
        r_short, r_full = d_topic, f"{d_proj} covers {d_topic}."
    elif "city" in rec_q:
        r_short, r_full = d_city, f"The {d_role} is stationed in {d_city}."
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
    if intermediate_eval_chunk >= 1 and num_chunks >= 2:
        inter_ans, inter_alts = _pick_answer_style(r, b_proj, f"{b_name} is working on {b_proj}.")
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
