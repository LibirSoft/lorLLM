"""Data generators and collators for Dynamic Context Matrix experiments."""

from dcm.data.synthetic import (
    SPLIT_POOLS,
    DCMCollator,
    DCMDataset,
    SyntheticExample,
    format_chat_prompt,
    generate_synthetic_examples,
    generate_synthetic_passage_and_qas,
    normalize_answer,
)

__all__ = [
    "SPLIT_POOLS",
    "DCMCollator",
    "DCMDataset",
    "SyntheticExample",
    "format_chat_prompt",
    "generate_synthetic_examples",
    "generate_synthetic_passage_and_qas",
    "normalize_answer",
]
