"""Pure-Python unit tests for synthetic data generation and experiment configs."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

from dcm.config import ExperimentConfig, config_from_dict, load_config
from dcm.data.synthetic import (
    SPLIT_POOLS,
    generate_synthetic_examples,
    generate_synthetic_passage_and_qas,
    normalize_answer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSyntheticData(unittest.TestCase):
    def test_split_pools_are_strictly_disjoint(self) -> None:
        splits = ("train", "val", "test")
        for category in ("names", "cities", "projects", "roles", "code_prefixes"):
            seen: dict[str, set[str]] = {s: set(SPLIT_POOLS[s][category]) for s in splits}
            self.assertEqual(
                len(seen["train"] & seen["val"]),
                0,
                f"Overlap between train and val in {category}",
            )
            self.assertEqual(
                len(seen["train"] & seen["test"]),
                0,
                f"Overlap between train and test in {category}",
            )
            self.assertEqual(
                len(seen["val"] & seen["test"]),
                0,
                f"Overlap between val and test in {category}",
            )

    def test_determinism_for_fixed_seed(self) -> None:
        a = generate_synthetic_examples("train", num_samples=16, seed=123)
        b = generate_synthetic_examples("train", num_samples=16, seed=123)
        self.assertEqual(a, b)

        p1, qas1 = generate_synthetic_passage_and_qas("val", num_facts=5, seed=77)
        p2, qas2 = generate_synthetic_passage_and_qas("val", num_facts=5, seed=77)
        self.assertEqual(p1, p2)
        self.assertEqual(qas1, qas2)

    def test_all_task_types_and_grounding(self) -> None:
        examples = generate_synthetic_examples(
            split="val", num_samples=24, facts_per_chunk=5, seed=42
        )
        task_types = {ex.task_type for ex in examples}
        self.assertEqual(task_types, {"key_value", "fact_update", "multi_hop"})

        for ex in examples:
            self.assertTrue(ex.chunk_text.strip())
            self.assertTrue(ex.question.strip())
            self.assertTrue(ex.answer.strip())
            self.assertIn(ex.answer, ex.chunk_text)

    def test_phase0_passage_qas(self) -> None:
        chunk_text, qas = generate_synthetic_passage_and_qas(
            split="test", num_facts=5, distractor_sentences=4, seed=99
        )
        self.assertEqual(len(qas), 5)
        for q, a in qas:
            self.assertTrue(q.strip())
            self.assertTrue(a.strip())
            self.assertIn(a, chunk_text)

    def test_normalize_answer_handles_think_and_punctuation(self) -> None:
        raw = "<think>\nreasoning\n</think>\n\n  ZV-4821K. \nExtra line"
        self.assertEqual(normalize_answer(raw), "zv-4821k")


class TestConfig(unittest.TestCase):
    def test_config_from_dict_defaults(self) -> None:
        cfg = config_from_dict({"model": {"model_name": "Qwen/Qwen3-1.7B"}})
        self.assertIsInstance(cfg, ExperimentConfig)
        self.assertEqual(cfg.model.model_name, "Qwen/Qwen3-1.7B")
        self.assertEqual(cfg.lora.dynamic_mode, "fixed_a")

    def test_yaml_configs_if_pyyaml_installed(self) -> None:
        phase0_path = REPO_ROOT / "configs" / "phase0_sanity.yaml"
        phase1_path = REPO_ROOT / "configs" / "phase1_singleshot.yaml"
        self.assertTrue(phase0_path.is_file())
        self.assertTrue(phase1_path.is_file())

        if importlib.util.find_spec("yaml") is None:
            self.skipTest("pyyaml not installed in local environment")

        cfg0 = load_config(phase0_path)
        cfg1 = load_config(phase1_path)
        self.assertEqual(cfg0.model.model_name, "Qwen/Qwen3-0.6B")
        self.assertEqual(cfg1.model.model_name, "Qwen/Qwen3-0.6B")
        self.assertEqual(cfg1.lora.target_modules, ["mlp.down_proj"])
        self.assertEqual(cfg1.lora.dynamic_rank, 16)


if __name__ == "__main__":
    unittest.main()
