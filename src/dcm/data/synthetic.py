"""Zero-leakage synthetic memory dataset (key-value, fact-update, multi-hop).

Pure-Python generation utilities have no PyTorch dependency so they can be
tested and inspected without a GPU environment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
import re
from typing import Any, Optional, Sequence

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - allows pure-Python unit tests without torch
    torch = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[misc,assignment]


# Strictly disjoint entity/city/project/role pools across train, val, and test splits
# so Static LoRA cannot memorize entity->value mappings during training.
SPLIT_POOLS: dict[str, dict[str, list[str]]] = {
    "train": {
        "names": [
            "Ayla Demir", "Bora Kaya", "Cem Yilmaz", "Derya Arslan", "Emre Sahin",
            "Funda Celik", "Gokhan Aydin", "Hande Koc", "Ilker Ozturk", "Jale Yildiz",
            "Kaan Ozkan", "Lale Aksoy", "Mert Erdogan", "Nazan Kurt", "Ozan Tekin",
            "Pinar Polat", "Riza Korkmaz", "Selin Cetin", "Tarik Dogan", "Umut Kilic",
            "Volkan Aslan", "Yeliz Yildirim", "Zeki Kaplan", "Asli Tas", "Baris Gunes",
            "Canan Acar", "Deniz Bulut", "Ece Karahan", "Ferhat Ucar", "Gizem Sari",
        ],
        "cities": [
            "Izmir", "Ankara", "Bursa", "Antalya", "Adana", "Trabzon", "Konya",
            "Eskisehir", "Mersin", "Kayseri", "Samsun", "Gaziantep", "Denizli",
            "Malatya", "Erzurum", "Bodrum",
        ],
        "projects": [
            "Atlas", "Beacon", "Cobalt", "Delta", "Ember", "Falcon", "Granite",
            "Harbor", "Ion", "Javelin", "Kestrel", "Lantern", "Mirage", "Nebula",
            "Onyx", "Pulse",
        ],
        "roles": [
            "Systems Lead", "Security Architect", "ML Engineer", "Data Analyst",
            "Release Manager", "Network Engineer", "Storage Lead", "QA Director",
        ],
        "code_prefixes": ["TR", "AX", "KM", "NV", "PL", "QR", "ST", "VX"],
    },
    "val": {
        "names": [
            "Clara Novak", "Henrik Lind", "Mateo Silva", "Nadia Vance",
            "Oscar Lindqvist", "Priya Nair", "Rafael Costa", "Sonia Patel",
            "Tomasz Zielinski", "Vera Ivanova",
        ],
        "cities": [
            "Zurich", "Vienna", "Prague", "Lisbon", "Dublin", "Oslo",
        ],
        "projects": [
            "Quartz", "Ripple", "Summit", "Tundra", "Vertex", "Zephyr",
        ],
        "roles": [
            "Platform Lead", "Cryptography Lead", "Compiler Lead", "Infra Lead",
        ],
        "code_prefixes": ["ZV", "QP", "WL", "FJ"],
    },
    "test": {
        "names": [
            "Elena Rostova", "Kenji Sato", "Lucas Moreau", "Maya Lin",
            "Nikolai Petrov", "Amara Okafor", "David Kim", "Sofia Rossi",
            "Hugo Weber", "Leila Haddad",
        ],
        "cities": [
            "Kyoto", "Montreal", "Helsinki", "Valencia", "Graz", "Bergen",
        ],
        "projects": [
            "Aegis", "Borealis", "Cascade", "Dynamo", "Equinox", "Horizon",
        ],
        "roles": [
            "Kernel Architect", "Runtime Lead", "Verification Lead", "Fleet Lead",
        ],
        "code_prefixes": ["HK", "BY", "DM", "EG"],
    },
}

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


def normalize_answer(text: str) -> str:
    """Normalize generated or gold answer text for exact-match comparison."""
    cleaned = text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    cleaned = cleaned.splitlines()[0].strip() if cleaned else ""
    cleaned = cleaned.strip(" .,!?;:\"'`")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.lower()


def _rand_code(rng: random.Random, prefixes: Sequence[str]) -> str:
    prefix = rng.choice(prefixes)
    digits = rng.randint(1000, 9999)
    suffix = rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ")
    return f"{prefix}-{digits}{suffix}"


def _rand_pin(rng: random.Random) -> str:
    return f"{rng.randint(100000, 999999)}"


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


def _build_key_value_example(
    rng: random.Random,
    pool: dict[str, list[str]],
    facts_per_chunk: int,
    distractor_count: int,
) -> SyntheticExample:
    num_people = max(3, min(facts_per_chunk, len(pool["names"])))
    chosen_names = rng.sample(pool["names"], k=num_people)
    chosen_cities = rng.choices(pool["cities"], k=num_people)
    chosen_roles = rng.choices(pool["roles"], k=num_people)

    records: list[dict[str, str]] = []
    fact_sentences: list[str] = []
    for name, city, role in zip(chosen_names, chosen_cities, chosen_roles):
        pin = _rand_pin(rng)
        code = _rand_code(rng, pool["code_prefixes"])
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

    old_code = _rand_code(rng, pool["code_prefixes"])
    new_code = _rand_code(rng, pool["code_prefixes"])
    while new_code == old_code:
        new_code = _rand_code(rng, pool["code_prefixes"])

    old_city, new_city = rng.sample(pool["cities"], k=2)
    update_field = rng.choice(["code", "city"])

    # Keep chronological ordering between initial assignment and overwrite.
    distractors = _make_distractors(rng, distractor_count)
    other_facts = [
        f"Record: {name} is stationed in {rng.choice(pool['cities'])} with access code {_rand_code(rng, pool['code_prefixes'])}."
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
    num_links = max(2, min(facts_per_chunk // 2 + 1, len(pool["projects"]), len(pool["names"])))
    names = rng.sample(pool["names"], k=num_links)
    projects = rng.sample(pool["projects"], k=num_links)

    fact_sentences: list[str] = []
    links: list[tuple[str, str, str]] = []
    for name, proj in zip(names, projects):
        key = _rand_code(rng, pool["code_prefixes"])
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


def generate_synthetic_examples(
    split: str,
    num_samples: int,
    facts_per_chunk: int = 5,
    distractor_sentences: int = 6,
    seed: int = 42,
) -> list[SyntheticExample]:
    """Generate deterministic, split-disjoint synthetic single-shot memory samples."""
    if split not in SPLIT_POOLS:
        raise ValueError(f"Unknown split {split!r}; expected one of {list(SPLIT_POOLS)}")

    pool = SPLIT_POOLS[split]
    split_offset = {"train": 0, "val": 100_000, "test": 200_000}[split]
    rng = random.Random(seed + split_offset)

    task_cycle = ("key_value", "key_value", "fact_update", "multi_hop")
    examples: list[SyntheticExample] = []
    for idx in range(num_samples):
        task = task_cycle[idx % len(task_cycle)]
        if task == "key_value":
            ex = _build_key_value_example(rng, pool, facts_per_chunk, distractor_sentences)
        elif task == "fact_update":
            ex = _build_fact_update_example(rng, pool, facts_per_chunk, distractor_sentences)
        else:
            ex = _build_multi_hop_example(rng, pool, facts_per_chunk, distractor_sentences)
        examples.append(ex)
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
    cities = rng.choices(pool["cities"], k=count)
    fact_sentences: list[str] = []
    qas: list[tuple[str, str]] = []

    for i, (name, city) in enumerate(zip(names, cities)):
        code = _rand_code(rng, pool["code_prefixes"])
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
    tokenizer: Any, user_text: str, enable_thinking: bool = False
) -> str:
    """Format a user prompt using Qwen3 chat template with thinking disabled by default."""
    messages = [{"role": "user", "content": user_text}]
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
    return f"User: {user_text}\nAssistant:"


class DCMDataset(Dataset):  # type: ignore[misc]
    """PyTorch Dataset wrapper around SyntheticExample items."""

    def __init__(self, examples: Sequence[SyntheticExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> SyntheticExample:
        return self.examples[idx]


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
            # Keep the tail of the prompt (where the question resides) if ever over budget.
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

    def __call__(self, batch: Sequence[SyntheticExample]) -> dict[str, Any]:
        if torch is None:
            raise RuntimeError("PyTorch is required to use DCMCollator.")

        chunk_seqs: list[list[int]] = []
        teacher_seqs: list[list[int]] = []
        teacher_labels_seqs: list[list[int]] = []
        teacher_prompt_seqs: list[list[int]] = []
        student_seqs: list[list[int]] = []
        student_labels_seqs: list[list[int]] = []
        student_prompt_seqs: list[list[int]] = []
        answer_texts: list[str] = []
        task_types: list[str] = []

        for ex in batch:
            chunk_ids = self.tokenizer.encode(ex.chunk_text, add_special_tokens=False)
            if len(chunk_ids) > self.max_chunk_tokens:
                chunk_ids = chunk_ids[: self.max_chunk_tokens]
            chunk_seqs.append(chunk_ids)

            answer_ids = self.tokenizer.encode(ex.answer, add_special_tokens=False)
            if self.eos_id is not None:
                answer_ids = answer_ids + [self.eos_id]

            teacher_user = (
                f"Context:\n{ex.chunk_text}\n\nQuestion:\n{ex.question}"
            )
            teacher_prompt_str = format_chat_prompt(
                self.tokenizer, teacher_user, enable_thinking=self.enable_thinking
            )
            t_prompt_ids, t_ids, t_lbls = self._encode_pair(
                teacher_prompt_str, answer_ids, self.max_teacher_tokens
            )

            student_user = f"Question:\n{ex.question}"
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
            answer_texts.append(ex.answer)
            task_types.append(ex.task_type)

        chunk_input_ids, chunk_attention_mask = self._pad_batch(
            chunk_seqs, pad_value=self.pad_id, left_pad=False
        )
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
            "chunk_input_ids": chunk_input_ids,
            "chunk_attention_mask": chunk_attention_mask,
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
