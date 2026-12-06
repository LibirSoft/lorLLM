"""Pure-Python unit tests for synthetic data generation and experiment configs."""

from __future__ import annotations

import importlib.util
from itertools import islice
from pathlib import Path
import unittest

from dcm.config import ExperimentConfig, config_from_dict, load_config
from dcm.data.synthetic import (
    SPLIT_POOLS,
    generate_chunk_groups,
    generate_synthetic_examples,
    generate_synthetic_passage_and_qas,
    iter_streaming_chunk_groups,
    normalize_answer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSyntheticData(unittest.TestCase):
    def test_split_pools_are_strictly_disjoint(self) -> None:
        splits = ("train", "val", "test")
        for category in ("first_names", "last_names", "names", "projects"):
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
            split="val", num_samples=24, facts_per_chunk=5, seed=42, difficulty="full"
        )
        task_types = {ex.task_type for ex in examples}
        self.assertEqual(task_types, {"key_value", "fact_update", "multi_hop"})

        for ex in examples:
            self.assertTrue(ex.chunk_text.strip())
            self.assertTrue(ex.question.strip())
            self.assertTrue(ex.answer.strip())
            self.assertIn(ex.answer, ex.chunk_text)

    def test_chunk_groups_easy_and_full_and_streaming(self) -> None:
        easy_groups = generate_chunk_groups(
            split="val",
            num_chunks=10,
            facts_per_chunk=2,
            questions_per_chunk=2,
            distractor_sentences=1,
            difficulty="easy",
            seed=42,
        )
        self.assertEqual(len(easy_groups), 10)
        for grp in easy_groups:
            self.assertEqual(len(grp.qas), 2)
            for q, a, t in grp.qas:
                self.assertTrue(q.strip())
                self.assertTrue(a.strip())
                self.assertEqual(t, "key_value")
                self.assertIn(a, grp.chunk_text)

        full_groups = generate_chunk_groups(
            split="test",
            num_chunks=6,
            facts_per_chunk=4,
            questions_per_chunk=4,
            distractor_sentences=4,
            difficulty="full",
            seed=42,
        )
        self.assertEqual(len(full_groups), 6)
        full_tasks = set()
        for grp in full_groups:
            self.assertEqual(len(grp.qas), 4)
            for q, a, t in grp.qas:
                self.assertTrue(q.strip())
                self.assertTrue(a.strip())
                self.assertIn(a, grp.chunk_text)
                full_tasks.add(t)
        self.assertEqual(full_tasks, {"key_value", "fact_update", "multi_hop"})

        stream_items = list(
            islice(
                iter_streaming_chunk_groups(
                    split="train",
                    facts_per_chunk=2,
                    questions_per_chunk=2,
                    distractor_sentences=1,
                    difficulty="easy",
                    seed=42,
                ),
                32,
            )
        )
        self.assertEqual(len(stream_items), 32)
        unique_chunks = {grp.chunk_text for grp in stream_items}
        self.assertEqual(len(unique_chunks), 32)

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
        config_names = (
            "phase0_sanity.yaml",
            "phase1_singleshot.yaml",
            "phase1_v2_easy.yaml",
            "phase1_v2_hard.yaml",
            "phase1_v3_direct_kv.yaml",
            "phase1_v4_bidir_kv.yaml",
            "phase1_v4_hard.yaml",
            "phase1_v5_whitened_kv.yaml",
            "phase1_v5_hard.yaml",
        )
        for name in config_names:
            self.assertTrue((REPO_ROOT / "configs" / name).is_file(), name)

        if importlib.util.find_spec("yaml") is None:
            self.skipTest("pyyaml not installed in local environment")

        cfg0 = load_config(REPO_ROOT / "configs" / "phase0_sanity.yaml")
        cfg1 = load_config(REPO_ROOT / "configs" / "phase1_singleshot.yaml")
        cfg2a = load_config(REPO_ROOT / "configs" / "phase1_v2_easy.yaml")
        cfg2b = load_config(REPO_ROOT / "configs" / "phase1_v2_hard.yaml")
        cfg3 = load_config(REPO_ROOT / "configs" / "phase1_v3_direct_kv.yaml")
        cfg4a = load_config(REPO_ROOT / "configs" / "phase1_v4_bidir_kv.yaml")
        cfg4b = load_config(REPO_ROOT / "configs" / "phase1_v4_hard.yaml")
        cfg5a = load_config(REPO_ROOT / "configs" / "phase1_v5_whitened_kv.yaml")
        cfg5b = load_config(REPO_ROOT / "configs" / "phase1_v5_hard.yaml")

        self.assertEqual(cfg0.model.model_name, "Qwen/Qwen3-0.6B")
        self.assertEqual(cfg1.lora.target_modules, ["mlp.down_proj"])

        self.assertEqual(cfg2a.lora.dynamic_mode, "dynamic_ab")
        self.assertEqual(cfg2a.lora.target_modules, ["self_attn.v_proj", "mlp.down_proj"])
        self.assertEqual(cfg2a.data.difficulty, "easy")
        self.assertEqual(cfg2a.data.questions_per_chunk, 2)
        self.assertTrue(cfg2a.data.streaming_train)

        self.assertEqual(cfg2b.lora.dynamic_mode, "dynamic_ab")
        self.assertEqual(cfg2b.data.difficulty, "full")
        self.assertEqual(cfg2b.data.questions_per_chunk, 4)
        self.assertTrue(cfg2b.data.streaming_train)
        self.assertEqual(cfg2b.train.init_from, "runs/phase1_v2_easy/best.pt")

        self.assertEqual(cfg3.writer.writer_type, "direct_kv")
        self.assertEqual(cfg3.writer.val_mixer_layers, 0)
        self.assertEqual(cfg3.lora.static_rank, 0)
        self.assertEqual(cfg3.lora.dynamic_rank, 32)
        self.assertEqual(cfg3.lora.dynamic_mode, "dynamic_ab")
        self.assertEqual(cfg3.lora.target_modules, ["self_attn.v_proj"])

        self.assertEqual(cfg4a.writer.writer_type, "direct_kv")
        self.assertEqual(cfg4a.writer.val_mixer_layers, 2)
        self.assertEqual(cfg4a.lora.target_modules, ["self_attn.k_proj", "self_attn.v_proj"])
        self.assertEqual(cfg4a.lora.static_rank, 16)
        self.assertEqual(cfg4a.lora.dynamic_rank, 32)

        self.assertEqual(cfg4b.writer.val_mixer_layers, 2)
        self.assertEqual(cfg4b.data.difficulty, "full")
        self.assertEqual(cfg4b.train.init_from, "runs/phase1_v4_bidir_kv/best.pt")

        self.assertEqual(cfg5a.writer.writer_type, "direct_kv")
        self.assertEqual(cfg5a.writer.bidir_chunk_layers, 2)
        self.assertTrue(cfg5a.writer.whitened_keys)
        self.assertTrue(cfg5a.writer.use_input_layernorm)
        self.assertEqual(cfg5a.lora.static_rank, 0)
        self.assertEqual(cfg5a.lora.target_modules, ["self_attn.v_proj"])

        self.assertEqual(cfg5b.writer.bidir_chunk_layers, 2)
        self.assertTrue(cfg5b.writer.whitened_keys)
        self.assertEqual(cfg5b.data.difficulty, "full")
        self.assertEqual(cfg5b.train.init_from, "runs/phase1_v5_whitened_kv/best.pt")


if __name__ == "__main__":
    unittest.main()
