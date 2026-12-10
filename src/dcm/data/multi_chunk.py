"""Multi-chunk recurrent memory episodes with synthetic and real-text (WikiText) mixing.

Pure-Python episode generation has no PyTorch dependency so all split-disjointness
and structural invariants can be unit tested locally without a GPU environment.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import random
import re
from typing import Any, Iterator, Optional, Sequence

from dcm.data.synthetic import (
    SHARED_ROLES,
    SPLIT_POOLS,
    _make_distractors,
    _rand_code,
    _rand_pin,
    format_chat_prompt,
)

try:
    import torch
    from torch.utils.data import Dataset, IterableDataset
except ImportError:  # pragma: no cover - allows pure-Python unit tests without torch
    torch = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[misc,assignment]
    IterableDataset = object  # type: ignore[misc,assignment]


# Strictly disjoint project codename pools across train, val, and test splits.
_PROJECT_POOLS: dict[str, list[str]] = {
    "train": list(SPLIT_POOLS["train"]["projects"])
    + [
        "Argon", "Basalt", "Cinder", "Dune", "Echo", "Forge", "Glacier", "Helix",
        "Indigo", "Juniper", "Krypton", "Lumen", "Monolith", "Nova", "Obelisk",
        "Pinnacle", "Quarry", "Radiant", "Sentinel", "Torrent", "Umbra", "Vanguard",
        "Warden", "Xenon", "Yonder", "Zenith", "Ambergris", "Brimstone", "Caldera",
        "Daybreak", "Equinoxx", "Frostbite", "Gossamer", "Halcyon", "Ironclad",
        "Keystone", "Lodestar", "Meridian", "Northstar", "Overland",
    ],
    "val": [
        "Quartz", "Ripple", "Summit", "Tundra", "Vertex", "Zephyr", "Nimbus", "Prism",
        "Cobaltum", "Alabaster", "Boreal", "Calypso", "Dolomite", "Estuary", "Falconry",
        "Galleon", "Hearth", "Ivorygate", "Jasper", "Kestrelis",
    ],
    "test": [
        "Aegis", "Borealis", "Cascade", "Dynamo", "Equinox", "Horizon", "Orion", "Vortex",
        "Aquila", "Bramble", "Caravel", "Driftwood", "Echelon", "Fjord", "Gauntlet",
        "Helios", "Isotope", "Kestrelia", "Labyrinth", "Maelstrom",
    ],
}

# Strictly disjoint open-vocabulary city pools:
# - val/test hold 40 completely unseen real global cities each.
# - train holds 1,500+ diverse real + procedural multi-token place names so
#   val_mlps cannot memorize a closed prototype codebook.
_VAL_CITIES: list[str] = [
    "Istanbul", "Ankara", "Izmir", "Antalya", "Tokyo", "Osaka", "Seoul", "Busan",
    "Cairo", "Nairobi", "Lagos", "Rabat", "Toronto", "Vancouver", "Bogota", "Lima",
    "Santiago", "Quito", "Munich", "Stuttgart", "Hamburg", "Bremen", "Rotterdam",
    "Eindhoven", "Naples", "Turin", "Palermo", "Seville", "Bilbao", "Malaga",
    "Gdansk", "Wroclaw", "Gothenburg", "Uppsala", "Tampere", "Vilnius",
    "Bratislava", "Kosice", "Varna", "Split",
]

_TEST_CITIES: list[str] = [
    "Bursa", "Konya", "Trabzon", "Gaziantep", "Kyoto", "Sapporo", "Fukuoka", "Incheon",
    "Alexandria", "Mombasa", "Accra", "Casablanca", "Montreal", "Calgary", "Medellin",
    "Cusco", "Valparaiso", "Guayaquil", "Cologne", "Dresden", "Hannover", "Dortmund",
    "Utrecht", "Haarlem", "Bologna", "Verona", "Genoa", "Valencia", "Granada",
    "Cordoba", "Krakow", "Poznan", "Malmo", "Lund", "Oulu", "Tallinn", "Riga",
    "Brno", "Plovdiv", "Zadar",
]


def _build_train_cities() -> list[str]:
    held_out = set(_VAL_CITIES) | set(_TEST_CITIES)
    cities_path = Path(__file__).with_name("world_cities_train.txt")
    if not cities_path.is_file():
        raise FileNotFoundError(f"Missing real train city list: {cities_path}")
    cities: list[str] = []
    seen: set[str] = set()
    for raw_line in cities_path.read_text(encoding="utf-8").splitlines():
        candidate = raw_line.strip()
        if not candidate or candidate in seen:
            continue
        if candidate in held_out:
            raise ValueError(f"Train city {candidate!r} overlaps held-out val/test cities.")
        cities.append(candidate)
        seen.add(candidate)
    if len(cities) < 1500:
        raise ValueError(f"Expected >= 1500 unique real train cities, got {len(cities)}")
    return cities


_CITY_POOLS: dict[str, list[str]] = {
    "train": _build_train_cities(),
    "val": list(_VAL_CITIES),
    "test": list(_TEST_CITIES),
}

CITY_POOLS = _CITY_POOLS
PROJECT_POOLS = _PROJECT_POOLS


@dataclass(frozen=True)
class EpisodeQA:
    """Single QA probe inside a multi-chunk episode."""

    question: str
    answer: str
    task_type: str  # "early_recall" | "mid_recall" | "recent_recall" | "cross_chunk_update" | "cross_chunk_multihop" | "real_cloze" | "real_continuation" | ...
    source_chunk: int
    eval_chunk: int  # 1-based chunk step at which the query is asked (2..N)
    old_answer: Optional[str] = None
    system_prompt: Optional[str] = None
    use_qa_header: bool = True
    alt_answers: tuple[str, ...] = ()
    gold_span: Optional[str] = None


@dataclass(frozen=True)
class MultiChunkEpisode:
    """One N-chunk session episode paired with intermediate and final QA probes."""

    chunks: list[str]
    intermediate_qas: list[EpisodeQA]
    final_qas: list[EpisodeQA]
    source: str = "synthetic"
    pure_distractor_chunks: tuple[int, ...] = ()


def _kv_sentence(
    rng: random.Random,
    name: str,
    city: str,
    role: str,
    code: str,
    pin: str,
) -> list[str]:
    """Mix compound and atomic fact phrasings to avoid single-prefix overfitting."""
    if rng.random() < 0.5:
        return [
            f"Record: {name} works as {role} in {city}, uses access code {code}, and has security PIN {pin}."
        ]
    return [
        f"Personnel profile: {name} serves as {role} stationed in {city}.",
        f"Credential log: {name}'s access code is {code} with security PIN {pin}.",
    ]


def _make_kv_qa(
    name: str,
    city: str,
    code: str,
    pin: str,
    kind: str,
    task_type: str,
    source_chunk: int,
    eval_chunk: int,
) -> EpisodeQA:
    if kind == "pin":
        return EpisodeQA(
            question=f"What is {name}'s security PIN? Reply with only the exact value.",
            answer=pin,
            task_type=task_type,
            source_chunk=source_chunk,
            eval_chunk=eval_chunk,
        )
    if kind == "code":
        return EpisodeQA(
            question=f"What is {name}'s access code? Reply with only the exact value.",
            answer=code,
            task_type=task_type,
            source_chunk=source_chunk,
            eval_chunk=eval_chunk,
        )
    return EpisodeQA(
        question=f"Which city does {name} work in? Reply with only the city name.",
        answer=city,
        task_type=task_type,
        source_chunk=source_chunk,
        eval_chunk=eval_chunk,
    )


def _pick_attr_kind(
    rng: random.Random, city_attr_prob: Optional[float] = None
) -> str:
    if city_attr_prob is None:
        return rng.choice(["pin", "code", "city"])
    if rng.random() < float(city_attr_prob):
        return "city"
    return rng.choice(["pin", "code"])


def generate_multi_chunk_episode(
    split: str,
    num_chunks: int = 4,
    rng: Optional[random.Random] = None,
    seed: int = 42,
    intermediate_eval_chunk: int = 2,
    distractors_per_chunk: int = 2,
    benchmark_version: str = "v2",
    extra_mid_qa: bool = False,
    extra_hop_qa: bool = False,
    city_attr_prob: Optional[float] = None,
) -> MultiChunkEpisode:
    """Generate one split-disjoint N-chunk episode exercising retention, updates, and multi-hop."""
    if split not in SPLIT_POOLS:
        raise ValueError(f"Unknown split {split!r}")
    if num_chunks < 2:
        raise ValueError(f"num_chunks must be >= 2, got {num_chunks}")
    if benchmark_version not in {"v2", "v3"}:
        raise ValueError(f"Unknown benchmark_version {benchmark_version!r}")

    if rng is None:
        rng = random.Random(seed)

    name_pool = SPLIT_POOLS[split]["names"]
    proj_pool = _PROJECT_POOLS[split]
    city_pool = _CITY_POOLS[split]

    # Allocate entities across early, middle, update, recent, and 2-3 competing projects.
    num_projects = 2 if num_chunks == 2 else 3
    num_people = 5 + max(0, num_chunks - 2) + num_projects
    if benchmark_version == "v3":
        # Guarantee zero shared first names OR last names within an episode.
        first_pool = SPLIT_POOLS[split]["first_names"]
        last_pool = SPLIT_POOLS[split]["last_names"]
        k_ppl = min(num_people, len(first_pool), len(last_pool))
        sampled_firsts = rng.sample(first_pool, k=k_ppl)
        sampled_lasts = rng.sample(last_pool, k=k_ppl)
        names = [f"{fn} {ln}" for fn, ln in zip(sampled_firsts, sampled_lasts)]
    else:
        names = rng.sample(name_pool, k=min(num_people, len(name_pool)))
    projects = rng.sample(proj_pool, k=min(num_projects, len(proj_pool)))
    cities = rng.sample(city_pool, k=min(num_people + 3, len(city_pool)))
    roles = rng.choices(SHARED_ROLES, k=num_people + 3)

    chunk_sentences: list[list[str]] = [[] for _ in range(num_chunks)]

    # 1. Updated entity E in Chunk 0 (with BOTH an updated attr X and un-updated attr Y).
    upd_name = names[0]
    upd_city_init, upd_city_new = cities[0], cities[-1]
    upd_role = roles[0]
    upd_code_init = _rand_code(rng)
    upd_code_new = _rand_code(rng)
    while upd_code_new == upd_code_init:
        upd_code_new = _rand_code(rng)
    upd_pin = _rand_pin(rng)
    chunk_sentences[0].extend(
        _kv_sentence(rng, upd_name, upd_city_init, upd_role, upd_code_init, upd_pin)
    )

    # 2. Additional early person in Chunk 0 for intermediate/early recall diversity.
    early_name = names[1]
    early_city, early_role = cities[1], roles[1]
    early_code, early_pin = _rand_code(rng), _rand_pin(rng)
    chunk_sentences[0].extend(
        _kv_sentence(rng, early_name, early_city, early_role, early_code, early_pin)
    )

    # 3. Choose update target chunk t_upd and optional competing 2nd update in v3.
    t_upd = max(1, min(num_chunks - 1, rng.randint(max(1, num_chunks // 2), num_chunks - 1)))
    update_field = rng.choice(["code", "city"])
    uncued_upd_q = benchmark_version == "v3" and rng.random() < 0.5
    if update_field == "code":
        chunk_sentences[t_upd].append(
            f"Update notice: {upd_name}'s access code was revoked and replaced with {upd_code_new}."
        )
        if uncued_upd_q:
            upd_q_text = f"What is {upd_name}'s access code? Reply with only the exact value."
        else:
            upd_q_text = f"What is {upd_name}'s current updated access code? Reply with only the exact code."
        upd_final_qa = EpisodeQA(
            question=upd_q_text,
            answer=upd_code_new,
            old_answer=upd_code_init,
            task_type="cross_chunk_update",
            source_chunk=t_upd,
            eval_chunk=num_chunks,
        )
        # Contrastive co-query on un-updated attribute of the SAME entity E!
        co_kind = rng.choice(["pin", "city"])
        early_final_qa = _make_kv_qa(
            upd_name,
            upd_city_init,
            upd_code_init,
            upd_pin,
            kind=co_kind,
            task_type="early_recall",
            source_chunk=0,
            eval_chunk=num_chunks,
        )
    else:
        chunk_sentences[t_upd].append(
            f"Transfer notice: {upd_name} relocated from {upd_city_init} to {upd_city_new}."
        )
        if uncued_upd_q:
            upd_q_text = f"Which city is {upd_name}'s workplace in? Reply with only the city name."
        else:
            upd_q_text = f"Which city is {upd_name} currently located in after the transfer? Reply with only the city name."
        upd_final_qa = EpisodeQA(
            question=upd_q_text,
            answer=upd_city_new,
            old_answer=upd_city_init,
            task_type="cross_chunk_update",
            source_chunk=t_upd,
            eval_chunk=num_chunks,
        )
        co_kind = rng.choice(["pin", "code"])
        early_final_qa = _make_kv_qa(
            upd_name,
            upd_city_init,
            upd_code_init,
            upd_pin,
            kind=co_kind,
            task_type="early_recall",
            source_chunk=0,
            eval_chunk=num_chunks,
        )

    # In v3, add a competing 2nd entity update in >=70% of >=3-chunk episodes to prevent 1-update template shortcut.
    competing_upd_field: Optional[str] = None
    t_upd2 = -1
    if benchmark_version == "v3" and num_chunks >= 3 and rng.random() < 0.7:
        t_upd2 = max(1, min(num_chunks - 1, rng.randint(max(1, num_chunks // 2), num_chunks - 1)))
        competing_upd_field = rng.choice(["code", "city"])
        if competing_upd_field == "code":
            comp_code_new = _rand_code(rng)
            while comp_code_new == early_code or comp_code_new == upd_code_new:
                comp_code_new = _rand_code(rng)
            chunk_sentences[t_upd2].append(
                f"Update notice: {early_name}'s access code was revoked and replaced with {comp_code_new}."
            )
        else:
            comp_city_new = cities[-2]
            if comp_city_new == early_city:
                comp_city_new = cities[-3]
            chunk_sentences[t_upd2].append(
                f"Transfer notice: {early_name} relocated from {early_city} to {comp_city_new}."
            )

    # 4. Recent person in final chunk N-1.
    rec_idx = 2
    rec_name, rec_city, rec_role = names[rec_idx], cities[rec_idx], roles[rec_idx]
    rec_code, rec_pin = _rand_code(rng), _rand_pin(rng)
    chunk_sentences[num_chunks - 1].extend(
        _kv_sentence(rng, rec_name, rec_city, rec_role, rec_code, rec_pin)
    )
    rec_kind = _pick_attr_kind(rng, city_attr_prob)
    recent_final_qa = _make_kv_qa(
        rec_name,
        rec_city,
        rec_code,
        rec_pin,
        kind=rec_kind,
        task_type="recent_recall",
        source_chunk=num_chunks - 1,
        eval_chunk=num_chunks,
    )

    # 5. Competing multi-hop projects split across early -> later chunks!
    hop_people = names[3 : 3 + num_projects]
    hop_keys: list[str] = []
    split_early_end = max(0, num_chunks // 2 - 1)
    for p_idx, (h_name, proj) in enumerate(zip(hop_people, projects)):
        m_key = _rand_code(rng)
        hop_keys.append(m_key)
        assign_c = p_idx % (split_early_end + 1)
        vault_min = min(num_chunks - 1, max(1, num_chunks // 2))
        vault_c = vault_min + (p_idx % max(1, num_chunks - vault_min))
        chunk_sentences[assign_c].append(f"Assignment: {h_name} leads Project {proj}.")
        chunk_sentences[vault_c].append(f"Vault entry: Project {proj} uses master key {m_key}.")

    target_hop_idx = rng.randrange(len(hop_people))
    hop_final_qa = EpisodeQA(
        question=(
            f"What is the master key for the project led by {hop_people[target_hop_idx]}? "
            f"Reply with only the exact key."
        ),
        answer=hop_keys[target_hop_idx],
        task_type="cross_chunk_multihop",
        source_chunk=0,
        eval_chunk=num_chunks,
    )
    extra_hop_final_qa: Optional[EpisodeQA] = None
    if extra_hop_qa and len(hop_people) >= 2:
        other_hop_indices = [
            i for i in range(len(hop_people)) if i != target_hop_idx
        ]
        target_hop_idx_2 = rng.choice(other_hop_indices)
        extra_hop_final_qa = EpisodeQA(
            question=(
                f"What is the master key for the project led by {hop_people[target_hop_idx_2]}? "
                f"Reply with only the exact key."
            ),
            answer=hop_keys[target_hop_idx_2],
            task_type="cross_chunk_multihop",
            source_chunk=0,
            eval_chunk=num_chunks,
        )

    # 6. Intermediate chunks (1..N-2) + optional pure-distractor chunk for salience training.
    mid_records: list[tuple[int, str, str, str, str]] = []
    pure_distractor_chunk: Optional[int] = None
    if num_chunks >= 4 and rng.random() < 0.5:
        candidates_empty = [
            c
            for c in range(1, num_chunks - 1)
            if c != t_upd and len(chunk_sentences[c]) == 0
        ]
        if candidates_empty:
            pure_distractor_chunk = rng.choice(candidates_empty)

    cursor = 3 + num_projects
    for c_idx in range(1, num_chunks - 1):
        if c_idx == pure_distractor_chunk:
            chunk_sentences[c_idx].extend(_make_distractors(rng, distractors_per_chunk + 2))
            continue
        if cursor < len(names) and cursor < len(cities):
            m_name = names[cursor]
            m_city = cities[cursor]
            m_role = roles[cursor % len(roles)]
            m_code = _rand_code(rng)
            m_pin = _rand_pin(rng)
            cursor += 1
            chunk_sentences[c_idx].extend(
                _kv_sentence(rng, m_name, m_city, m_role, m_code, m_pin)
            )
            mid_records.append((c_idx, m_name, m_city, m_code, m_pin))

    # Add distractors and shuffle sentence order within each chunk.
    chunks: list[str] = []
    for c_idx, sents in enumerate(chunk_sentences):
        if c_idx != pure_distractor_chunk:
            sents = list(sents) + _make_distractors(rng, distractors_per_chunk)
        rng.shuffle(sents)
        chunks.append(" ".join(sents))

    # Intermediate QAs evaluated at intermediate_eval_chunk (e.g. M_1..M_{N-1}).
    intermediate_qas: list[EpisodeQA] = []
    min_inter_req = 1 if benchmark_version == "v3" else 2
    if num_chunks > intermediate_eval_chunk and intermediate_eval_chunk >= min_inter_req:
        early_candidates = ["pin", "code", "city"]
        if competing_upd_field is not None and 0 <= t_upd2 < intermediate_eval_chunk:
            early_candidates = [k for k in early_candidates if k != competing_upd_field]
        early_q_kind = rng.choice(early_candidates)
        intermediate_qas.append(
            _make_kv_qa(
                early_name,
                early_city,
                early_code,
                early_pin,
                kind=early_q_kind,
                task_type="early_recall",
                source_chunk=0,
                eval_chunk=intermediate_eval_chunk,
            )
        )
        upd_inter_answer_code = upd_code_new if t_upd < intermediate_eval_chunk else upd_code_init
        upd_inter_answer_city = upd_city_new if t_upd < intermediate_eval_chunk else upd_city_init
        intermediate_qas.append(
            _make_kv_qa(
                upd_name,
                upd_inter_answer_city,
                upd_inter_answer_code,
                upd_pin,
                kind="code" if update_field == "code" else "city",
                task_type="recent_recall" if t_upd < intermediate_eval_chunk else "early_recall",
                source_chunk=t_upd if t_upd < intermediate_eval_chunk else 0,
                eval_chunk=intermediate_eval_chunk,
            )
        )
        if extra_mid_qa:
            mid_before = [r for r in mid_records if r[0] < intermediate_eval_chunk]
            if mid_before:
                m_c, m_name, m_city, m_code, m_pin = rng.choice(mid_before)
                m_kind = _pick_attr_kind(rng, city_attr_prob)
                intermediate_qas.append(
                    _make_kv_qa(
                        m_name,
                        m_city,
                        m_code,
                        m_pin,
                        kind=m_kind,
                        task_type="mid_recall",
                        source_chunk=m_c,
                        eval_chunk=intermediate_eval_chunk,
                    )
                )

    final_qas = [early_final_qa, recent_final_qa, upd_final_qa, hop_final_qa]
    if extra_hop_final_qa is not None:
        final_qas.append(extra_hop_final_qa)
    if mid_records:
        first_idx = rng.randrange(len(mid_records))
        m_c, m_name, m_city, m_code, m_pin = mid_records[first_idx]
        first_kind = _pick_attr_kind(rng, city_attr_prob)
        final_qas.append(
            _make_kv_qa(
                m_name,
                m_city,
                m_code,
                m_pin,
                kind=first_kind,
                task_type="mid_recall",
                source_chunk=m_c,
                eval_chunk=num_chunks,
            )
        )
        if extra_mid_qa:
            if len(mid_records) >= 2:
                other_indices = [i for i in range(len(mid_records)) if i != first_idx]
                second_idx = rng.choice(other_indices)
                m2_c, m2_name, m2_city, m2_code, m2_pin = mid_records[second_idx]
                second_kind = _pick_attr_kind(rng, city_attr_prob)
            else:
                m2_c, m2_name, m2_city, m2_code, m2_pin = mid_records[first_idx]
                second_kind = rng.choice(
                    [k for k in ("pin", "code", "city") if k != first_kind]
                )
            final_qas.append(
                _make_kv_qa(
                    m2_name,
                    m2_city,
                    m2_code,
                    m2_pin,
                    kind=second_kind,
                    task_type="mid_recall",
                    source_chunk=m2_c,
                    eval_chunk=num_chunks,
                )
            )

    return MultiChunkEpisode(
        chunks=chunks,
        intermediate_qas=intermediate_qas,
        final_qas=final_qas,
        source="synthetic",
        pure_distractor_chunks=(pure_distractor_chunk,)
        if pure_distractor_chunk is not None
        else (),
    )


def generate_multi_chunk_episodes(
    split: str,
    num_episodes: int,
    num_chunks: int = 4,
    seed: int = 42,
    intermediate_eval_chunk: int = 2,
    distractors_per_chunk: int = 2,
    benchmark_version: str = "v2",
) -> list[MultiChunkEpisode]:
    """Generate deterministic list of MultiChunkEpisode instances."""
    split_offset = {"train": 0, "val": 100_000, "test": 200_000}[split]
    rng = random.Random(seed + split_offset + num_chunks * 1000)
    return [
        generate_multi_chunk_episode(
            split=split,
            num_chunks=num_chunks,
            rng=rng,
            intermediate_eval_chunk=intermediate_eval_chunk,
            distractors_per_chunk=distractors_per_chunk,
            benchmark_version=benchmark_version,
        )
        for _ in range(num_episodes)
    ]


_SPAN_RE = re.compile(r"\b([A-Z][a-zA-Z]{2,20}(?: [A-Z][a-zA-Z]{2,20}){0,2}|\d{3,8})\b")
_STOP_CAPS = {
    "The", "This", "That", "These", "Those", "When", "Where", "While", "After",
    "Before", "During", "Although", "Because", "Since", "However", "Moreover",
    "In", "On", "At", "By", "For", "From", "With", "And", "But",
}


class WikiTextMultiChunkSource:
    """Lightweight deterministic real-text episode source backed by wikitext-103-raw-v1."""

    def __init__(self, split: str = "train", seed: int = 42) -> None:
        from datasets import load_dataset

        hf_split = "train" if split == "train" else "validation"
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=hf_split)
        self.articles: list[list[str]] = []
        buf: list[str] = []
        for row in ds:
            line = row["text"].strip()
            if line.startswith("= ") and not line.startswith("= ="):
                if len(" ".join(buf).split()) >= 900:
                    self.articles.append(buf)
                buf = []
                continue
            if line and not line.startswith("="):
                buf.append(line)
        if len(" ".join(buf).split()) >= 900:
            self.articles.append(buf)
        if not self.articles:
            raise RuntimeError("No sufficiently long articles found in wikitext-103-raw-v1.")
        self.rng = random.Random(seed + 777)

    def sample_episode(
        self, num_chunks: int, words_per_chunk: int = 150
    ) -> Optional[MultiChunkEpisode]:
        for _ in range(16):
            art = self.rng.choice(self.articles)
            words = " ".join(art).split()
            needed = (num_chunks + 1) * words_per_chunk
            if len(words) < needed:
                continue
            start = self.rng.randint(0, len(words) - needed)
            chunks = [
                " ".join(words[start + i * words_per_chunk : start + (i + 1) * words_per_chunk])
                for i in range(num_chunks)
            ]
            tail_words = words[
                start + num_chunks * words_per_chunk : start + (num_chunks + 1) * words_per_chunk
            ]

            final_qas: list[EpisodeQA] = []
            # 1) Extractive span cloze over earlier chunks (exact QA template).
            for c_idx in (0, max(0, num_chunks - 2)):
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunks[c_idx]) if 40 <= len(s) <= 220]
                self.rng.shuffle(sents)
                picked = None
                for sent in sents:
                    matches = [
                        m.group(1)
                        for m in _SPAN_RE.finditer(sent)
                        if m.group(1) not in _STOP_CAPS and 3 <= len(m.group(1)) <= 24
                    ]
                    if matches:
                        span = self.rng.choice(matches)
                        masked = sent.replace(span, "___", 1)
                        picked = (masked, span)
                        break
                if picked is not None:
                    masked, span = picked
                    final_qas.append(
                        EpisodeQA(
                            question=(
                                f'Fill in the exact missing span ("___") from the earlier context: '
                                f'"{masked}". Reply with only the missing text.'
                            ),
                            answer=span,
                            task_type="real_cloze",
                            source_chunk=c_idx,
                            eval_chunk=num_chunks,
                        )
                    )

            # 2) Multi-chunk continuation probe.
            if len(tail_words) >= 34:
                prefix = " ".join(tail_words[:14])
                target = " ".join(tail_words[14:32])
                final_qas.append(
                    EpisodeQA(
                        question=(
                            f"Continue the text immediately after this excerpt, matching the style and facts:\n{prefix}"
                        ),
                        answer=target,
                        task_type="real_continuation",
                        source_chunk=max(0, num_chunks - 1),
                        eval_chunk=num_chunks,
                    )
                )

            if final_qas:
                return MultiChunkEpisode(
                    chunks=chunks,
                    intermediate_qas=[],
                    final_qas=final_qas[:2],
                    source="wikitext",
                )
        return None


def sample_multi_chunk_batch(
    split: str,
    batch_size: int,
    num_chunks: int,
    rng: random.Random,
    real_source: Optional[WikiTextMultiChunkSource] = None,
    real_text_ratio: float = 0.0,
    intermediate_eval_chunk: int = 2,
    distractors_per_chunk: int = 2,
    benchmark_version: str = "v2",
    extra_mid_qa: bool = False,
    extra_hop_qa: bool = False,
    city_attr_prob: Optional[float] = None,
) -> list[MultiChunkEpisode]:
    """Sample a homogeneous-N batch of synthetic (and optionally WikiText) episodes."""
    episodes: list[MultiChunkEpisode] = []
    use_real = real_source is not None and real_text_ratio > 0.0 and rng.random() < real_text_ratio
    if use_real and real_source is not None:
        for _ in range(batch_size):
            ep = real_source.sample_episode(num_chunks=num_chunks)
            if ep is not None:
                episodes.append(ep)
            else:
                episodes.append(
                    generate_multi_chunk_episode(
                        split=split,
                        num_chunks=num_chunks,
                        rng=rng,
                        intermediate_eval_chunk=intermediate_eval_chunk,
                        distractors_per_chunk=distractors_per_chunk,
                        benchmark_version=benchmark_version,
                        extra_mid_qa=extra_mid_qa,
                        extra_hop_qa=extra_hop_qa,
                        city_attr_prob=city_attr_prob,
                    )
                )
        return episodes

    for _ in range(batch_size):
        episodes.append(
            generate_multi_chunk_episode(
                split=split,
                num_chunks=num_chunks,
                rng=rng,
                intermediate_eval_chunk=intermediate_eval_chunk,
                distractors_per_chunk=distractors_per_chunk,
                benchmark_version=benchmark_version,
                extra_mid_qa=extra_mid_qa,
                extra_hop_qa=extra_hop_qa,
                city_attr_prob=city_attr_prob,
            )
        )
    return episodes


def apply_raw_query_header(
    ep: MultiChunkEpisode, raw_query_ratio: float, rng: random.Random
) -> MultiChunkEpisode:
    """Randomly toggle use_qa_header=False on EpisodeQAs according to raw_query_ratio."""
    if raw_query_ratio <= 0.0:
        return ep
    inter = [
        replace(qa, use_qa_header=(rng.random() >= raw_query_ratio))
        for qa in ep.intermediate_qas
    ]
    final = [
        replace(qa, use_qa_header=(rng.random() >= raw_query_ratio))
        for qa in ep.final_qas
    ]
    return replace(ep, intermediate_qas=inter, final_qas=final)


class DCMMultiChunkCollator:
    """Collates batches of N-chunk MultiChunkEpisode items for Phase 2 training & eval."""

    def __init__(
        self,
        tokenizer: Any,
        max_chunk_tokens: int = 256,
        max_query_tokens: int = 192,
        max_teacher_tokens: int = 2048,
        enable_thinking: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_chunk_tokens = max_chunk_tokens
        self.max_query_tokens = max_query_tokens
        self.max_teacher_tokens = max_teacher_tokens
        self.enable_thinking = enable_thinking
        self.pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        self.eos_id = tokenizer.eos_token_id

    def _pad_batch(
        self, sequences: list[list[int]], pad_value: int, left_pad: bool = False
    ):
        if torch is None:
            raise RuntimeError("PyTorch is required to use DCMMultiChunkCollator.")
        max_len = max(len(seq) for seq in sequences)
        bsz = len(sequences)
        tensor = torch.full((bsz, max_len), pad_value, dtype=torch.long)
        mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, seq in enumerate(sequences):
            if not seq:
                continue
            if left_pad:
                tensor[i, max_len - len(seq) :] = torch.tensor(seq, dtype=torch.long)
                mask[i, max_len - len(seq) :] = 1
            else:
                tensor[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mask[i, : len(seq)] = 1
        return tensor, mask

    def _encode_qa_block(
        self, items: Sequence[tuple[str, str, EpisodeQA]]
    ) -> dict[str, Any]:
        t_seqs: list[list[int]] = []
        t_lbls: list[list[int]] = []
        t_prompts: list[list[int]] = []
        s_seqs: list[list[int]] = []
        s_lbls: list[list[int]] = []
        s_prompts: list[list[int]] = []
        golds: list[str] = []
        old_answers: list[Optional[str]] = []
        alt_answers_list: list[tuple[str, ...]] = []
        gold_spans_list: list[Optional[str]] = []
        task_types: list[str] = []
        source_chunks: list[int] = []

        for full_ctx, last_ctx, qa in items:
            ans_ids = self.tokenizer.encode(qa.answer, add_special_tokens=False)
            if self.eos_id is not None:
                ans_ids = ans_ids + [self.eos_id]

            if qa.use_qa_header:
                t_user = f"Context:\n{full_ctx}\n\nQuestion:\n{qa.question}"
                s_user = f"Question:\n{qa.question}"
            else:
                if full_ctx.lstrip().startswith("User:"):
                    t_user = f"Conversation:\n{full_ctx}\n\nUser: {qa.question}"
                else:
                    t_user = f"Context:\n{full_ctx}\n\n{qa.question}"
                s_user = qa.question

            t_prompt_str = format_chat_prompt(
                self.tokenizer,
                t_user,
                enable_thinking=self.enable_thinking,
                system_prompt=qa.system_prompt,
            )
            t_p_ids = self.tokenizer.encode(t_prompt_str, add_special_tokens=False)
            max_tp = max(1, self.max_teacher_tokens - len(ans_ids))
            if len(t_p_ids) > max_tp:
                t_p_ids = t_p_ids[-max_tp:]
            t_seqs.append(t_p_ids + ans_ids)
            t_lbls.append([-100] * len(t_p_ids) + ans_ids)
            t_prompts.append(t_p_ids)

            s_prompt_str = format_chat_prompt(
                self.tokenizer,
                s_user,
                enable_thinking=self.enable_thinking,
                system_prompt=qa.system_prompt,
            )
            s_p_ids = self.tokenizer.encode(s_prompt_str, add_special_tokens=False)
            max_sp = max(1, self.max_query_tokens - len(ans_ids))
            if len(s_p_ids) > max_sp:
                s_p_ids = s_p_ids[-max_sp:]
            s_seqs.append(s_p_ids + ans_ids)
            s_lbls.append([-100] * len(s_p_ids) + ans_ids)
            s_prompts.append(s_p_ids)

            golds.append(qa.answer)
            old_answers.append(qa.old_answer)
            alt_answers_list.append(qa.alt_answers if qa.alt_answers else (qa.answer,))
            gold_spans_list.append(qa.gold_span if qa.gold_span is not None else qa.answer)
            task_types.append(qa.task_type)
            source_chunks.append(qa.source_chunk)

        teacher_ids, teacher_mask = self._pad_batch(t_seqs, self.pad_id, left_pad=False)
        teacher_labels, _ = self._pad_batch(t_lbls, -100, left_pad=False)
        student_ids, student_mask = self._pad_batch(s_seqs, self.pad_id, left_pad=False)
        student_labels, _ = self._pad_batch(s_lbls, -100, left_pad=False)
        t_gen_ids, t_gen_mask = self._pad_batch(t_prompts, self.pad_id, left_pad=True)
        s_gen_ids, s_gen_mask = self._pad_batch(s_prompts, self.pad_id, left_pad=True)

        # Sliding-window (last chunk only) generation prompts for eval baselines.
        sw_prompts: list[list[int]] = []
        for _, last_ctx, qa in items:
            if qa.use_qa_header:
                sw_user = f"Context:\n{last_ctx}\n\nQuestion:\n{qa.question}"
            elif last_ctx.lstrip().startswith("User:"):
                sw_user = f"Conversation:\n{last_ctx}\n\nUser: {qa.question}"
            else:
                sw_user = f"Context:\n{last_ctx}\n\n{qa.question}"
            sw_str = format_chat_prompt(
                self.tokenizer,
                sw_user,
                enable_thinking=self.enable_thinking,
                system_prompt=qa.system_prompt,
            )
            sw_p_ids = self.tokenizer.encode(sw_str, add_special_tokens=False)
            if len(sw_p_ids) > self.max_chunk_tokens + self.max_query_tokens:
                sw_p_ids = sw_p_ids[-(self.max_chunk_tokens + self.max_query_tokens) :]
            sw_prompts.append(sw_p_ids)
        sw_gen_ids, sw_gen_mask = self._pad_batch(sw_prompts, self.pad_id, left_pad=True)

        return {
            "teacher_input_ids": teacher_ids,
            "teacher_attention_mask": teacher_mask,
            "teacher_labels": teacher_labels,
            "student_input_ids": student_ids,
            "student_attention_mask": student_mask,
            "student_labels": student_labels,
            "teacher_gen_input_ids": t_gen_ids,
            "teacher_gen_attention_mask": t_gen_mask,
            "student_gen_input_ids": s_gen_ids,
            "student_gen_attention_mask": s_gen_mask,
            "sliding_gen_input_ids": sw_gen_ids,
            "sliding_gen_attention_mask": sw_gen_mask,
            "answer_texts": golds,
            "old_answers": old_answers,
            "alt_answers": alt_answers_list,
            "gold_spans": gold_spans_list,
            "task_types": task_types,
            "source_chunks": source_chunks,
        }

    def __call__(self, batch: Sequence[MultiChunkEpisode]) -> dict[str, Any]:
        if torch is None:
            raise RuntimeError("PyTorch is required to use DCMMultiChunkCollator.")
        if not batch:
            raise ValueError("Empty batch passed to DCMMultiChunkCollator.")

        num_chunks = len(batch[0].chunks)
        for ep in batch:
            if len(ep.chunks) != num_chunks:
                raise ValueError(
                    f"All episodes in a batch must have num_chunks={num_chunks}, got {len(ep.chunks)}"
                )

        chunk_input_ids_list: list[torch.Tensor] = []
        chunk_attention_mask_list: list[torch.Tensor] = []
        is_pure_distractor_list: list[torch.Tensor] = []
        for t in range(num_chunks):
            seqs = []
            for ep in batch:
                c_ids = self.tokenizer.encode(ep.chunks[t], add_special_tokens=False)
                if len(c_ids) > self.max_chunk_tokens:
                    c_ids = c_ids[: self.max_chunk_tokens]
                seqs.append(c_ids)
            c_tensor, c_mask = self._pad_batch(seqs, self.pad_id, left_pad=False)
            chunk_input_ids_list.append(c_tensor)
            chunk_attention_mask_list.append(c_mask)
            is_pure_distractor_list.append(
                torch.tensor(
                    [t in ep.pure_distractor_chunks for ep in batch], dtype=torch.bool
                )
            )

        # Pad per-episode QA counts to uniform counts if needed (slice first min count).
        min_final_q = min(len(ep.final_qas) for ep in batch)
        final_items: list[tuple[str, str, EpisodeQA]] = []
        for ep in batch:
            full_ctx = "\n".join(ep.chunks)
            last_ctx = ep.chunks[-1]
            for qa in ep.final_qas[:min_final_q]:
                final_items.append((full_ctx, last_ctx, qa))
        final_block = self._encode_qa_block(final_items)

        min_inter_q = min(len(ep.intermediate_qas) for ep in batch)
        inter_block: Optional[dict[str, Any]] = None
        if min_inter_q > 0:
            inter_step = batch[0].intermediate_qas[0].eval_chunk
            inter_items: list[tuple[str, str, EpisodeQA]] = []
            for ep in batch:
                ctx_inter = "\n".join(ep.chunks[:inter_step])
                last_inter = ep.chunks[inter_step - 1]
                for qa in ep.intermediate_qas[:min_inter_q]:
                    inter_items.append((ctx_inter, last_inter, qa))
            inter_block = self._encode_qa_block(inter_items)

        return {
            "num_chunks": num_chunks,
            "chunk_input_ids": chunk_input_ids_list,
            "chunk_attention_mask": chunk_attention_mask_list,
            "is_pure_distractor": is_pure_distractor_list,
            "final_q_per_ep": min_final_q,
            "final": final_block,
            "inter_q_per_ep": min_inter_q,
            "inter": inter_block,
        }
