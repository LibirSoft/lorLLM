"""Zero-leakage synthetic memory dataset (easy curriculum, key-value, fact-update, multi-hop).

Pure-Python generation utilities have no PyTorch dependency so they can be
tested and inspected without a GPU environment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
import re
from typing import Any, Iterator, Optional, Sequence

try:
    import torch
    from torch.utils.data import Dataset, IterableDataset
except ImportError:  # pragma: no cover - allows pure-Python unit tests without torch
    torch = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[misc,assignment]
    IterableDataset = object  # type: ignore[misc,assignment]


# Strictly disjoint entity/project pools across train, val, and test splits
# so Static LoRA cannot memorize entity->value mappings during training.
_RAW_SPLIT_COMPONENTS: dict[str, dict[str, list[str]]] = {
    "train": {
        "first_names": [
            "Ayla", "Bora", "Cem", "Derya", "Emre", "Funda", "Gokhan", "Hande",
            "Ilker", "Jale", "Kaan", "Lale", "Mert", "Nazan", "Ozan", "Pinar",
            "Riza", "Selin", "Tarik", "Umut", "Volkan", "Yeliz", "Zeki", "Asli",
            "Baris", "Canan", "Deniz", "Ece", "Ferhat", "Gizem", "Hakan", "Irem",
            "Koray", "Melis", "Nihat", "Ozge", "Sinan", "Tuba", "Ugur", "Yasemin",
        ],
        "last_names": [
            "Demir", "Kaya", "Yilmaz", "Arslan", "Sahin", "Celik", "Aydin", "Koc",
            "Ozturk", "Yildiz", "Ozkan", "Aksoy", "Erdogan", "Kurt", "Tekin", "Polat",
            "Korkmaz", "Cetin", "Dogan", "Kilic", "Aslan", "Yildirim", "Kaplan", "Tas",
            "Gunes", "Acar", "Bulut", "Karahan", "Ucar", "Sari", "Aktas", "Balci",
            "Coskun", "Duman", "Eren", "Guler", "Karasu", "Mutlu", "Soylu", "Yalcin",
        ],
        "projects": [
            "Atlas", "Beacon", "Cobalt", "Delta", "Ember", "Falcon", "Granite",
            "Harbor", "Ion", "Javelin", "Kestrel", "Lantern", "Mirage", "Nebula",
            "Onyx", "Pulse", "Quiver", "Solaris", "Titan", "Vector",
        ],
    },
    "val": {
        "first_names": [
            "Clara", "Henrik", "Mateo", "Nadia", "Oscar", "Priya", "Rafael", "Sonia",
            "Tomasz", "Vera", "Arthur", "Bianca", "Cedric", "Freya", "Gideon",
            "Alistair", "Beatrix", "Callum", "Delia", "Edmund", "Fiona", "Graham",
            "Helena", "Ivor", "Josephine", "Kasper", "Lydia", "Malcolm", "Noemi",
            "Oliver", "Penelope", "Quentin", "Rosalind", "Sebastian", "Tatiana",
            "Ulrich", "Valerie", "Walter", "Xenia", "Yannick", "Zara", "Bram",
            "Camille", "Dominic", "Estelle",
        ],
        "last_names": [
            "Novak", "Lind", "Silva", "Vance", "Lindqvist", "Nair", "Costa", "Patel",
            "Zielinski", "Ivanova", "Mercer", "Keller", "Bauer", "Almeida", "Vogel",
            "Abbott", "Beckett", "Carver", "Dalton", "Ellis", "Fletcher", "Garner",
            "Halvorsen", "Ingram", "Jensen", "Kowalik", "Lombardi", "Madden",
            "Nyman", "Ortega", "Pellegrini", "Quinn", "Richter", "Sandoval",
            "Thornton", "Urbanski", "Valdez", "Whitaker", "Xu", "Yates",
            "Zamora", "Barton", "Conrad", "Duval", "Eckhart",
        ],
        "projects": [
            "Quartz", "Ripple", "Summit", "Tundra", "Vertex", "Zephyr", "Nimbus", "Prism",
        ],
    },
    "test": {
        "first_names": [
            "Elena", "Kenji", "Lucas", "Maya", "Nikolai", "Amara", "David", "Sofia",
            "Hugo", "Leila", "Darius", "Ingrid", "Julian", "Klara", "Stefan",
            "Adrian", "Brigitte", "Caleb", "Daphne", "Elias", "Farah", "Gabriel",
            "Hannah", "Isaac", "Juno", "Kieran", "Linnea", "Marcus", "Naomi",
            "Owen", "Paloma", "Roman", "Sabine", "Theo", "Una", "Victor", "Wren",
            "Xavier", "Yara", "Zane", "Anton", "Chiara", "Declan", "Esme", "Felix",
        ],
        "last_names": [
            "Rostova", "Sato", "Moreau", "Lin", "Petrov", "Okafor", "Kim", "Rossi",
            "Weber", "Haddad", "Solis", "Bergman", "Takahashi", "Kowalski", "Morales",
            "Alvarez", "Bennett", "Castillo", "Decker", "Esposito", "Fischer",
            "Gallagher", "Hernandez", "Ito", "Johansson", "Klein", "Laurent",
            "Mendoza", "Nakamura", "Olsen", "Park", "Quintero", "Reeves", "Santos",
            "Tremblay", "Ueno", "Vargas", "Walsh", "Yamamoto", "Zimmer",
            "Ackerman", "Blanchard", "Cabrera", "Doyle", "Eriksson",
        ],
        "projects": [
            "Aegis", "Borealis", "Cascade", "Dynamo", "Equinox", "Horizon", "Orion", "Vortex",
        ],
    },
}


def _build_split_pools() -> dict[str, dict[str, list[str]]]:
    pools: dict[str, dict[str, list[str]]] = {}
    for split, comp in _RAW_SPLIT_COMPONENTS.items():
        names = [f"{fn} {ln}" for fn in comp["first_names"] for ln in comp["last_names"]]
        pools[split] = {
            "first_names": list(comp["first_names"]),
            "last_names": list(comp["last_names"]),
            "names": names,
            "projects": list(comp["projects"]),
        }
    return pools


SPLIT_POOLS: dict[str, dict[str, list[str]]] = _build_split_pools()


# Shared unbiased value pools (identical across train/val/test so Static LoRA
# never learns to suppress unseen validation/test answer tokens).
SHARED_CITIES: list[str] = [
    "Zurich", "Vienna", "Prague", "Lisbon", "Dublin", "Oslo", "Kyoto", "Montreal",
    "Helsinki", "Valencia", "Graz", "Bergen", "Lyon", "Porto", "Basel", "Geneva",
    "Bilbao", "Ghent", "Malmo", "Turku", "Aarhus", "Tallinn", "Riga", "Vilnius",
    "Krakow", "Brno", "Ljubljana", "Zagreb", "Plovdiv", "Thessaloniki", "Naples",
    "Bologna", "Verona", "Padua", "Seville", "Granada", "Coimbra", "Utrecht",
    "Leiden", "Delft", "Antwerp", "Bruges", "Bern", "Lausanne", "Innsbruck",
    "Salzburg", "Dresden", "Leipzig",
]

SHARED_ITEMS: list[str] = [
    "compass", "lantern", "notebook", "satchel", "keycard", "tablet", "scanner",
    "thermos", "stopwatch", "flashlight", "toolkit", "headset", "camera", "radio",
    "ledger", "folder", "clipboard", "stylus", "charger", "adapter", "microscope",
    "barometer", "chronometer", "blueprint", "envelope", "briefcase", "caliper",
    "wrench", "multimeter", "magnifier", "whistle", "canteen", "lockbox", "keychain",
    "passport", "harddrive", "tripod", "beacon", "compass", "monocle",
]
# Deduplicate while preserving order
SHARED_ITEMS = list(dict.fromkeys(SHARED_ITEMS))

SHARED_COLORS: list[str] = [
    "amber", "cobalt", "crimson", "emerald", "indigo", "ivory", "jade", "maroon",
    "ochre", "olive", "pearl", "quartz", "saffron", "scarlet", "silver", "slate",
    "teal", "topaz", "umber", "violet",
]

SHARED_ROLES: list[str] = [
    "Systems Lead", "Security Architect", "ML Engineer", "Data Analyst",
    "Release Manager", "Network Engineer", "Storage Lead", "QA Director",
    "Platform Lead", "Cryptography Lead", "Compiler Lead", "Infra Lead",
    "Kernel Architect", "Runtime Lead", "Verification Lead", "Fleet Lead",
]

_DISTRACTOR_TEMPLATES: list[str] = [
    "Routine maintenance for corridor {n} was logged at 0{h}:30 without incidents.",
    "The weekly inventory check confirmed {n} spare power cables in storage bay {b}.",
    "Airflow sensors in wing {b} reported steady temperature at {t} degrees Celsius.",
    "Badge reader firmware on gate {n} passed the automated checksum verification.",
    "Backup generator test number {n} completed cleanly with normal fuel pressure.",
    "Shift handover notes for sector {b} were archived in the local operations binder.",
    "Cooling loop pressure remained stable during inspection round {n}.",
    "Courier delivery manifest #{n}04 was signed and filed at the front desk.",
    "Fire suppression valves in zone {b} were inspected on Tuesday afternoon.",
    "Acoustic dampening panels along hallway {n} passed standard safety checks.",
]


@dataclass(frozen=True)
class SyntheticExample:
    """Single-shot memory compression sample."""

    chunk_text: str
    question: str
    answer: str
    task_type: str  # "key_value" | "fact_update" | "multi_hop"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SyntheticChunkGroup:
    """One context chunk paired with multiple (question, answer, task_type) queries."""

    chunk_text: str
    qas: list[tuple[str, str, str]]


def normalize_answer(text: str) -> str:
    """Normalize generated or gold answer text for exact-match comparison."""
    cleaned = text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    cleaned = cleaned.splitlines()[0].strip() if cleaned else ""
    cleaned = cleaned.strip(" .,!?;:\"'`")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.lower()


def _rand_code(rng: random.Random) -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    prefix = rng.choice(alphabet) + rng.choice(alphabet)
    digits = rng.randint(1000, 9999)
    suffix = rng.choice(alphabet)
    return f"{prefix}-{digits}{suffix}"


def _rand_pin(rng: random.Random) -> str:
    return f"{rng.randint(100000, 999999)}"


def _rand_badge2(rng: random.Random) -> str:
    return f"{rng.randint(10, 99)}"


def _make_distractors(rng: random.Random, count: int) -> list[str]:
    out: list[str] = []
    for _ in range(count):
        tmpl = rng.choice(_DISTRACTOR_TEMPLATES)
        out.append(
            tmpl.format(
                n=rng.randint(2, 19),
                h=rng.randint(1, 9),
                b=rng.choice(["A", "B", "C", "D", "E"]),
                t=rng.randint(19, 24),
            )
        )
    return out


def _interleave_sentences(
    rng: random.Random, fact_sentences: list[str], distractor_sentences: list[str]
) -> str:
    combined = list(fact_sentences) + list(distractor_sentences)
    rng.shuffle(combined)
    return " ".join(combined)


def _build_easy_chunk_group(
    rng: random.Random,
    pool: dict[str, list[str]],
    facts_per_chunk: int,
    questions_per_chunk: int,
    distractor_count: int,
) -> SyntheticChunkGroup:
    num_people = max(1, min(facts_per_chunk, len(pool["names"])))
    chosen_names = rng.sample(pool["names"], k=num_people)
    chosen_cities = rng.sample(SHARED_CITIES, k=min(num_people, len(SHARED_CITIES)))
    chosen_items = rng.sample(SHARED_ITEMS, k=min(num_people, len(SHARED_ITEMS)))

    records: list[dict[str, str]] = []
    fact_sentences: list[str] = []
    for name, city, item in zip(chosen_names, chosen_cities, chosen_items):
        badge = _rand_badge2(rng)
        records.append({"name": name, "city": city, "item": item, "badge": badge})
        fact_sentences.append(
            f"{name} lives in {city}, carries a {item}, and has badge {badge}."
        )

    chunk_text = _interleave_sentences(
        rng, fact_sentences, _make_distractors(rng, distractor_count)
    )

    candidate_qas: list[tuple[str, str, str]] = []
    for rec in records:
        candidate_qas.append(
            (
                f"Which city does {rec['name']} live in? Reply with only the city name.",
                rec["city"],
                "key_value",
            )
        )
        candidate_qas.append(
            (
                f"What item does {rec['name']} carry? Reply with only the item name.",
                rec["item"],
                "key_value",
            )
        )
        candidate_qas.append(
            (
                f"What is {rec['name']}'s badge number? Reply with only the number.",
                rec["badge"],
                "key_value",
            )
        )

    rng.shuffle(candidate_qas)
    if questions_per_chunk <= len(candidate_qas):
        qas = candidate_qas[:questions_per_chunk]
    else:
        qas = [candidate_qas[i % len(candidate_qas)] for i in range(questions_per_chunk)]
    return SyntheticChunkGroup(chunk_text=chunk_text, qas=qas)


def _build_key_value_example(
    rng: random.Random,
    pool: dict[str, list[str]],
    facts_per_chunk: int,
    distractor_count: int,
) -> SyntheticExample:
    num_people = max(3, min(facts_per_chunk, len(pool["names"])))
    chosen_names = rng.sample(pool["names"], k=num_people)
    chosen_cities = rng.choices(SHARED_CITIES, k=num_people)
    chosen_roles = rng.choices(SHARED_ROLES, k=num_people)

    records: list[dict[str, str]] = []
    fact_sentences: list[str] = []
    for name, city, role in zip(chosen_names, chosen_cities, chosen_roles):
        pin = _rand_pin(rng)
        code = _rand_code(rng)
        records.append(
            {"name": name, "city": city, "role": role, "pin": pin, "code": code}
        )
        fact_sentences.append(
            f"Record: {name} works as {role} in {city}, uses access code {code}, and has security PIN {pin}."
        )

    chunk_text = _interleave_sentences(
        rng, fact_sentences, _make_distractors(rng, distractor_count)
    )
    target = rng.choice(records)
    ask_kind = rng.choice(["pin", "code", "city"])
    if ask_kind == "pin":
        question = f"What is {target['name']}'s security PIN? Reply with only the exact value."
        answer = target["pin"]
    elif ask_kind == "code":
        question = f"What is {target['name']}'s access code? Reply with only the exact value."
        answer = target["code"]
    else:
        question = f"Which city does {target['name']} work in? Reply with only the city name."
        answer = target["city"]

    return SyntheticExample(
        chunk_text=chunk_text,
        question=question,
        answer=answer,
        task_type="key_value",
        metadata={"entity": target["name"], "field": ask_kind},
    )


def _build_fact_update_example(
    rng: random.Random,
    pool: dict[str, list[str]],
    facts_per_chunk: int,
    distractor_count: int,
) -> SyntheticExample:
    num_people = max(3, min(facts_per_chunk - 1, len(pool["names"])))
    chosen_names = rng.sample(pool["names"], k=num_people)
    target_name = chosen_names[0]

    old_code = _rand_code(rng)
    new_code = _rand_code(rng)
    while new_code == old_code:
        new_code = _rand_code(rng)

    old_city, new_city = rng.sample(SHARED_CITIES, k=2)
    update_field = rng.choice(["code", "city"])

    distractors = _make_distractors(rng, distractor_count)
    other_facts = [
        f"Record: {name} is stationed in {rng.choice(SHARED_CITIES)} with access code {_rand_code(rng)}."
        for name in chosen_names[1:]
    ]
    middle_items = other_facts + distractors
    rng.shuffle(middle_items)
    split_idx = max(1, len(middle_items) // 2)

    if update_field == "code":
        first_stmt = f"Initial log: {target_name} was assigned access code {old_code}."
        update_stmt = (
            f"Update notice: {target_name}'s access code was revoked and replaced with {new_code}."
        )
        question = (
            f"What is {target_name}'s current updated access code? "
            f"Reply with only the exact code."
        )
        answer = new_code
    else:
        first_stmt = f"Initial log: {target_name} was stationed in {old_city}."
        update_stmt = (
            f"Transfer notice: {target_name} relocated from {old_city} to {new_city}."
        )
        question = (
            f"Which city is {target_name} currently located in after the transfer? "
            f"Reply with only the city name."
        )
        answer = new_city

    ordered_sentences = (
        middle_items[:split_idx]
        + [first_stmt]
        + middle_items[split_idx:]
        + [update_stmt]
    )
    chunk_text = " ".join(ordered_sentences)
    return SyntheticExample(
        chunk_text=chunk_text,
        question=question,
        answer=answer,
        task_type="fact_update",
        metadata={"entity": target_name, "field": update_field},
    )


def _build_multi_hop_example(
    rng: random.Random,
    pool: dict[str, list[str]],
    facts_per_chunk: int,
    distractor_count: int,
) -> SyntheticExample:
    num_links = max(
        2, min(facts_per_chunk // 2 + 1, len(pool["projects"]), len(pool["names"]))
    )
    names = rng.sample(pool["names"], k=num_links)
    projects = rng.sample(pool["projects"], k=num_links)

    fact_sentences: list[str] = []
    links: list[tuple[str, str, str]] = []
    for name, proj in zip(names, projects):
        key = _rand_code(rng)
        links.append((name, proj, key))
        fact_sentences.append(f"Assignment: {name} leads Project {proj}.")
        fact_sentences.append(f"Vault entry: Project {proj} uses master key {key}.")

    chunk_text = _interleave_sentences(
        rng, fact_sentences, _make_distractors(rng, distractor_count)
    )
    target_name, target_proj, target_key = rng.choice(links)
    question = (
        f"What is the master key for the project led by {target_name}? "
        f"Reply with only the exact key."
    )
    return SyntheticExample(
        chunk_text=chunk_text,
        question=question,
        answer=target_key,
        task_type="multi_hop",
        metadata={"entity": target_name, "project": target_proj},
    )


def _build_full_chunk_group(
    rng: random.Random,
    pool: dict[str, list[str]],
    facts_per_chunk: int,
    questions_per_chunk: int,
    distractor_count: int,
    idx_hint: int,
) -> SyntheticChunkGroup:
    if questions_per_chunk == 1:
        task_cycle = ("key_value", "key_value", "fact_update", "multi_hop")
        task = task_cycle[idx_hint % len(task_cycle)]
        if task == "key_value":
            ex = _build_key_value_example(rng, pool, facts_per_chunk, distractor_count)
        elif task == "fact_update":
            ex = _build_fact_update_example(rng, pool, facts_per_chunk, distractor_count)
        else:
            ex = _build_multi_hop_example(rng, pool, facts_per_chunk, distractor_count)
        return SyntheticChunkGroup(
            chunk_text=ex.chunk_text,
            qas=[(ex.question, ex.answer, ex.task_type)],
        )

    # Multi-QA full chunk: include key_value records, 1 fact_update, and 1 multi_hop link.
    num_people = max(3, min(facts_per_chunk, len(pool["names"])))
    chosen_names = rng.sample(pool["names"], k=num_people)
    chosen_projects = rng.sample(pool["projects"], k=min(2, len(pool["projects"])))

    kv_name_a, kv_name_b = chosen_names[0], chosen_names[1]
    upd_name = chosen_names[2]
    hop_name = chosen_names[-1]

    city_a, city_b = rng.sample(SHARED_CITIES, k=2)
    role_a, role_b = rng.choices(SHARED_ROLES, k=2)
    pin_a, pin_b = _rand_pin(rng), _rand_pin(rng)
    code_a, code_b = _rand_code(rng), _rand_code(rng)
    old_code = _rand_code(rng)
    new_code = _rand_code(rng)
    while new_code == old_code:
        new_code = _rand_code(rng)
    old_upd_city, new_upd_city = rng.sample(SHARED_CITIES, k=2)
    update_field = rng.choice(["code", "city"])
    proj_hop = chosen_projects[0]
    master_key = _rand_code(rng)

    if update_field == "code":
        initial_upd_stmt = f"Initial log: {upd_name} was assigned access code {old_code}."
        update_stmt = (
            f"Update notice: {upd_name}'s access code was revoked and replaced with {new_code}."
        )
        upd_qa = (
            f"What is {upd_name}'s current updated access code? Reply with only the exact code.",
            new_code,
            "fact_update",
        )
    else:
        initial_upd_stmt = f"Initial log: {upd_name} was stationed in {old_upd_city}."
        update_stmt = (
            f"Transfer notice: {upd_name} relocated from {old_upd_city} to {new_upd_city}."
        )
        upd_qa = (
            f"Which city is {upd_name} currently located in after the transfer? Reply with only the city name.",
            new_upd_city,
            "fact_update",
        )

    sentences_early = [
        f"Record: {kv_name_a} works as {role_a} in {city_a}, uses access code {code_a}, and has security PIN {pin_a}.",
        f"Record: {kv_name_b} works as {role_b} in {city_b}, uses access code {code_b}, and has security PIN {pin_b}.",
        initial_upd_stmt,
        f"Assignment: {hop_name} leads Project {proj_hop}.",
        f"Vault entry: Project {proj_hop} uses master key {master_key}.",
    ] + _make_distractors(rng, distractor_count)
    rng.shuffle(sentences_early)
    chunk_text = " ".join(sentences_early + [update_stmt])

    def _kv_qa(name: str, city: str, code: str, pin: str, kind: str) -> tuple[str, str, str]:
        if kind == "pin":
            return (
                f"What is {name}'s security PIN? Reply with only the exact value.",
                pin,
                "key_value",
            )
        if kind == "code":
            return (
                f"What is {name}'s access code? Reply with only the exact value.",
                code,
                "key_value",
            )
        return (
            f"Which city does {name} work in? Reply with only the city name.",
            city,
            "key_value",
        )

    kv_kinds = rng.sample(["pin", "code", "city"], k=2)
    extra_kind = next(k for k in ("pin", "code", "city") if k not in kv_kinds)
    candidate_qas: list[tuple[str, str, str]] = [
        _kv_qa(kv_name_a, city_a, code_a, pin_a, kv_kinds[0]),
        _kv_qa(kv_name_b, city_b, code_b, pin_b, kv_kinds[1]),
        upd_qa,
        (
            f"What is the master key for the project led by {hop_name}? Reply with only the exact key.",
            master_key,
            "multi_hop",
        ),
        _kv_qa(kv_name_a, city_a, code_a, pin_a, extra_kind),
    ]
    if questions_per_chunk <= len(candidate_qas):
        qas = candidate_qas[:questions_per_chunk]
    else:
        qas = [candidate_qas[i % len(candidate_qas)] for i in range(questions_per_chunk)]
    return SyntheticChunkGroup(chunk_text=chunk_text, qas=qas)


def generate_chunk_groups(
    split: str,
    num_chunks: int,
    facts_per_chunk: int = 2,
    questions_per_chunk: int = 2,
    distractor_sentences: int = 1,
    difficulty: str = "easy",
    seed: int = 42,
) -> list[SyntheticChunkGroup]:
    """Generate deterministic chunk groups paired with multiple questions per chunk."""
    if split not in SPLIT_POOLS:
        raise ValueError(f"Unknown split {split!r}; expected one of {list(SPLIT_POOLS)}")
    if difficulty not in {"easy", "full"}:
        raise ValueError(f"Unknown difficulty {difficulty!r}; expected 'easy' or 'full'")

    pool = SPLIT_POOLS[split]
    split_offset = {"train": 0, "val": 100_000, "test": 200_000}[split]
    rng = random.Random(seed + split_offset)

    groups: list[SyntheticChunkGroup] = []
    for idx in range(num_chunks):
        if difficulty == "easy":
            grp = _build_easy_chunk_group(
                rng, pool, facts_per_chunk, questions_per_chunk, distractor_sentences
            )
        else:
            grp = _build_full_chunk_group(
                rng,
                pool,
                facts_per_chunk,
                questions_per_chunk,
                distractor_sentences,
                idx_hint=idx,
            )
        groups.append(grp)
    return groups


def iter_streaming_chunk_groups(
    split: str,
    facts_per_chunk: int = 2,
    questions_per_chunk: int = 2,
    distractor_sentences: int = 1,
    difficulty: str = "easy",
    seed: int = 42,
) -> Iterator[SyntheticChunkGroup]:
    """Infinite stream of fresh non-repeating SyntheticChunkGroup samples."""
    if split not in SPLIT_POOLS:
        raise ValueError(f"Unknown split {split!r}; expected one of {list(SPLIT_POOLS)}")
    if difficulty not in {"easy", "full"}:
        raise ValueError(f"Unknown difficulty {difficulty!r}; expected 'easy' or 'full'")

    pool = SPLIT_POOLS[split]
    split_offset = {"train": 0, "val": 100_000, "test": 200_000}[split]
    rng = random.Random(seed + split_offset)

    idx = 0
    while True:
        if difficulty == "easy":
            yield _build_easy_chunk_group(
                rng, pool, facts_per_chunk, questions_per_chunk, distractor_sentences
            )
        else:
            yield _build_full_chunk_group(
                rng,
                pool,
                facts_per_chunk,
                questions_per_chunk,
                distractor_sentences,
                idx_hint=idx,
            )
        idx += 1


def generate_synthetic_examples(
    split: str,
    num_samples: int,
    facts_per_chunk: int = 5,
    distractor_sentences: int = 6,
    seed: int = 42,
    difficulty: str = "full",
) -> list[SyntheticExample]:
    """Generate deterministic, split-disjoint synthetic single-shot memory samples."""
    groups = generate_chunk_groups(
        split=split,
        num_chunks=num_samples,
        facts_per_chunk=facts_per_chunk,
        questions_per_chunk=1,
        distractor_sentences=distractor_sentences,
        difficulty=difficulty,
        seed=seed,
    )
    examples: list[SyntheticExample] = []
    for grp in groups:
        q, a, task_type = grp.qas[0]
        examples.append(
            SyntheticExample(
                chunk_text=grp.chunk_text,
                question=q,
                answer=a,
                task_type=task_type,
            )
        )
    return examples


def generate_synthetic_passage_and_qas(
    split: str = "val",
    num_facts: int = 5,
    distractor_sentences: int = 6,
    seed: int = 42,
) -> tuple[str, list[tuple[str, str]]]:
    """Generate one chunk and multiple (question, answer) pairs for Phase 0 sanity check."""
    if split not in SPLIT_POOLS:
        raise ValueError(f"Unknown split {split!r}")
    pool = SPLIT_POOLS[split]
    rng = random.Random(seed)

    count = max(2, min(num_facts, len(pool["names"])))
    names = rng.sample(pool["names"], k=count)
    cities = rng.choices(SHARED_CITIES, k=count)
    fact_sentences: list[str] = []
    qas: list[tuple[str, str]] = []

    for i, (name, city) in enumerate(zip(names, cities)):
        code = _rand_code(rng)
        pin = _rand_pin(rng)
        fact_sentences.append(
            f"Record: {name} is based in {city}, uses access code {code}, and has security PIN {pin}."
        )
        if i % 2 == 0:
            qas.append(
                (
                    f"What is {name}'s access code? Reply with only the exact code.",
                    code,
                )
            )
        else:
            qas.append(
                (
                    f"What is {name}'s security PIN? Reply with only the exact PIN.",
                    pin,
                )
            )

    chunk_text = _interleave_sentences(
        rng, fact_sentences, _make_distractors(rng, distractor_sentences)
    )
    return chunk_text, qas


def format_chat_prompt(
    tokenizer: Any,
    user_text: str,
    enable_thinking: bool = False,
    system_prompt: Optional[str] = None,
) -> str:
    """Format a user prompt using Qwen3 chat template with thinking disabled by default."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_text})
    if hasattr(tokenizer, "apply_chat_template") and getattr(
        tokenizer, "chat_template", None
    ):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    if system_prompt:
        return f"System: {system_prompt}\nUser: {user_text}\nAssistant:"
    return f"User: {user_text}\nAssistant:"


class DCMDataset(Dataset):  # type: ignore[misc]
    """PyTorch Dataset wrapper around SyntheticExample or SyntheticChunkGroup items."""

    def __init__(self, items: Sequence[Any]) -> None:
        self.items = list(items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Any:
        return self.items[idx]


class DCMStreamingChunkDataset(IterableDataset):  # type: ignore[misc]
    """Infinite streaming PyTorch IterableDataset yielding SyntheticChunkGroup items."""

    def __init__(
        self,
        split: str,
        facts_per_chunk: int = 2,
        questions_per_chunk: int = 2,
        distractor_sentences: int = 1,
        difficulty: str = "easy",
        seed: int = 42,
    ) -> None:
        self.split = split
        self.facts_per_chunk = facts_per_chunk
        self.questions_per_chunk = questions_per_chunk
        self.distractor_sentences = distractor_sentences
        self.difficulty = difficulty
        self.seed = seed

    def __iter__(self) -> Iterator[SyntheticChunkGroup]:
        return iter_streaming_chunk_groups(
            split=self.split,
            facts_per_chunk=self.facts_per_chunk,
            questions_per_chunk=self.questions_per_chunk,
            distractor_sentences=self.distractor_sentences,
            difficulty=self.difficulty,
            seed=self.seed,
        )


class DCMCollator:
    """Tokenizes chunk, teacher (full context), and student (query-only) sequences."""

    def __init__(
        self,
        tokenizer: Any,
        max_chunk_tokens: int = 512,
        max_query_tokens: int = 192,
        max_teacher_tokens: int = 704,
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

    def _encode_pair(
        self, prompt_str: str, answer_ids: list[int], max_total_len: int
    ) -> tuple[list[int], list[int], list[int]]:
        prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        max_prompt = max(1, max_total_len - len(answer_ids))
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids
        return prompt_ids, input_ids, labels

    def _pad_batch(
        self, sequences: list[list[int]], pad_value: int, left_pad: bool = False
    ):
        if torch is None:
            raise RuntimeError("PyTorch is required to use DCMCollator.")
        max_len = max(len(seq) for seq in sequences)
        batch_size = len(sequences)
        tensor = torch.full((batch_size, max_len), pad_value, dtype=torch.long)
        mask = torch.zeros((batch_size, max_len), dtype=torch.long)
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

    def _encode_qa_items(self, items: Sequence[tuple[str, str, str, str]]) -> dict[str, Any]:
        teacher_seqs: list[list[int]] = []
        teacher_labels_seqs: list[list[int]] = []
        teacher_prompt_seqs: list[list[int]] = []
        student_seqs: list[list[int]] = []
        student_labels_seqs: list[list[int]] = []
        student_prompt_seqs: list[list[int]] = []
        answer_texts: list[str] = []
        task_types: list[str] = []

        for chunk_text, question, answer, task_type in items:
            answer_ids = self.tokenizer.encode(answer, add_special_tokens=False)
            if self.eos_id is not None:
                answer_ids = answer_ids + [self.eos_id]

            teacher_user = f"Context:\n{chunk_text}\n\nQuestion:\n{question}"
            teacher_prompt_str = format_chat_prompt(
                self.tokenizer, teacher_user, enable_thinking=self.enable_thinking
            )
            t_prompt_ids, t_ids, t_lbls = self._encode_pair(
                teacher_prompt_str, answer_ids, self.max_teacher_tokens
            )

            student_user = f"Question:\n{question}"
            student_prompt_str = format_chat_prompt(
                self.tokenizer, student_user, enable_thinking=self.enable_thinking
            )
            s_prompt_ids, s_ids, s_lbls = self._encode_pair(
                student_prompt_str, answer_ids, self.max_query_tokens
            )

            teacher_prompt_seqs.append(t_prompt_ids)
            teacher_seqs.append(t_ids)
            teacher_labels_seqs.append(t_lbls)
            student_prompt_seqs.append(s_prompt_ids)
            student_seqs.append(s_ids)
            student_labels_seqs.append(s_lbls)
            answer_texts.append(answer)
            task_types.append(task_type)

        teacher_input_ids, teacher_attention_mask = self._pad_batch(
            teacher_seqs, pad_value=self.pad_id, left_pad=False
        )
        teacher_labels, _ = self._pad_batch(
            teacher_labels_seqs, pad_value=-100, left_pad=False
        )
        student_input_ids, student_attention_mask = self._pad_batch(
            student_seqs, pad_value=self.pad_id, left_pad=False
        )
        student_labels, _ = self._pad_batch(
            student_labels_seqs, pad_value=-100, left_pad=False
        )
        teacher_gen_input_ids, teacher_gen_attention_mask = self._pad_batch(
            teacher_prompt_seqs, pad_value=self.pad_id, left_pad=True
        )
        student_gen_input_ids, student_gen_attention_mask = self._pad_batch(
            student_prompt_seqs, pad_value=self.pad_id, left_pad=True
        )

        return {
            "teacher_input_ids": teacher_input_ids,
            "teacher_attention_mask": teacher_attention_mask,
            "teacher_labels": teacher_labels,
            "student_input_ids": student_input_ids,
            "student_attention_mask": student_attention_mask,
            "student_labels": student_labels,
            "teacher_gen_input_ids": teacher_gen_input_ids,
            "teacher_gen_attention_mask": teacher_gen_attention_mask,
            "student_gen_input_ids": student_gen_input_ids,
            "student_gen_attention_mask": student_gen_attention_mask,
            "answer_texts": answer_texts,
            "task_types": task_types,
        }

    def __call__(self, batch: Sequence[SyntheticExample]) -> dict[str, Any]:
        if torch is None:
            raise RuntimeError("PyTorch is required to use DCMCollator.")

        chunk_seqs: list[list[int]] = []
        qa_items: list[tuple[str, str, str, str]] = []
        for ex in batch:
            chunk_ids = self.tokenizer.encode(ex.chunk_text, add_special_tokens=False)
            if len(chunk_ids) > self.max_chunk_tokens:
                chunk_ids = chunk_ids[: self.max_chunk_tokens]
            chunk_seqs.append(chunk_ids)
            qa_items.append((ex.chunk_text, ex.question, ex.answer, ex.task_type))

        chunk_input_ids, chunk_attention_mask = self._pad_batch(
            chunk_seqs, pad_value=self.pad_id, left_pad=False
        )
        encoded = self._encode_qa_items(qa_items)
        encoded["chunk_input_ids"] = chunk_input_ids
        encoded["chunk_attention_mask"] = chunk_attention_mask
        encoded["questions_per_chunk"] = 1
        return encoded


class DCMChunkGroupCollator(DCMCollator):
    """Collates batches of SyntheticChunkGroup items with Q questions per chunk."""

    def __call__(self, batch: Sequence[SyntheticChunkGroup]) -> dict[str, Any]:  # type: ignore[override]
        if torch is None:
            raise RuntimeError("PyTorch is required to use DCMChunkGroupCollator.")
        if not batch:
            raise ValueError("Empty batch passed to DCMChunkGroupCollator.")

        q_count = len(batch[0].qas)
        chunk_seqs: list[list[int]] = []
        qa_items: list[tuple[str, str, str, str]] = []

        for grp in batch:
            if len(grp.qas) != q_count:
                raise ValueError(
                    f"All chunk groups in batch must share questions_per_chunk={q_count}, got {len(grp.qas)}"
                )
            chunk_ids = self.tokenizer.encode(grp.chunk_text, add_special_tokens=False)
            if len(chunk_ids) > self.max_chunk_tokens:
                chunk_ids = chunk_ids[: self.max_chunk_tokens]
            chunk_seqs.append(chunk_ids)
            for q, a, task_type in grp.qas:
                qa_items.append((grp.chunk_text, q, a, task_type))

        chunk_input_ids, chunk_attention_mask = self._pad_batch(
            chunk_seqs, pad_value=self.pad_id, left_pad=False
        )
        encoded = self._encode_qa_items(qa_items)
        encoded["chunk_input_ids"] = chunk_input_ids
        encoded["chunk_attention_mask"] = chunk_attention_mask
        encoded["questions_per_chunk"] = q_count
        return encoded
