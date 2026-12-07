"""Pure-Python unit tests for Phase 2 multi-chunk episodes, pools, and YAML config."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import random
import unittest

from dcm.config import load_config
from dcm.data.multi_chunk import (
    CITY_POOLS,
    PROJECT_POOLS,
    generate_multi_chunk_episode,
    generate_multi_chunk_episodes,
)
from dcm.data.synthetic import SPLIT_POOLS

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestMultiChunkData(unittest.TestCase):
    def test_pools_strictly_disjoint_and_high_cardinality(self) -> None:
        splits = ("train", "val", "test")
        self.assertGreaterEqual(len(CITY_POOLS["train"]), 1200)
        self.assertGreaterEqual(len(CITY_POOLS["val"]), 30)
        self.assertGreaterEqual(len(CITY_POOLS["test"]), 30)

        for pool_map, label in (
            (CITY_POOLS, "cities"),
            (PROJECT_POOLS, "projects"),
            ({s: SPLIT_POOLS[s]["names"] for s in splits}, "names"),
        ):
            sets = {s: set(pool_map[s]) for s in splits}
            self.assertEqual(len(sets["train"] & sets["val"]), 0, f"train/val overlap in {label}")
            self.assertEqual(len(sets["train"] & sets["test"]), 0, f"train/test overlap in {label}")
            self.assertEqual(len(sets["val"] & sets["test"]), 0, f"val/test overlap in {label}")

    def test_episode_structure_and_contrastive_coquery(self) -> None:
        for num_chunks in (2, 4, 8):
            ep = generate_multi_chunk_episode(
                split="test",
                num_chunks=num_chunks,
                rng=random.Random(100 + num_chunks),
                intermediate_eval_chunk=2,
            )
            self.assertEqual(len(ep.chunks), num_chunks)
            for chunk in ep.chunks:
                self.assertTrue(chunk.strip())

            tasks = {qa.task_type for qa in ep.final_qas}
            self.assertIn("early_recall", tasks)
            self.assertIn("recent_recall", tasks)
            self.assertIn("cross_chunk_update", tasks)
            self.assertIn("cross_chunk_multihop", tasks)
            if num_chunks >= 3:
                self.assertIn("mid_recall", tasks)
                self.assertEqual(len(ep.intermediate_qas), 2)
            else:
                self.assertEqual(len(ep.intermediate_qas), 0)

            full_text = "\n".join(ep.chunks)
            upd_qas = [q for q in ep.final_qas if q.task_type == "cross_chunk_update"]
            early_qas = [q for q in ep.final_qas if q.task_type == "early_recall"]
            self.assertEqual(len(upd_qas), 1)
            self.assertIsNotNone(upd_qas[0].old_answer)
            self.assertNotEqual(upd_qas[0].old_answer, upd_qas[0].answer)
            self.assertIn(upd_qas[0].answer, full_text)
            self.assertIn(upd_qas[0].old_answer, ep.chunks[0])

            # Early co-query targets the SAME updated entity's un-updated attribute in Chunk 0.
            upd_entity_prefix = upd_qas[0].question.split(" is ")[-1].split("'s")[0].split(" currently")[0]
            self.assertTrue(len(upd_entity_prefix) > 2)
            self.assertIn(early_qas[0].answer, ep.chunks[0])
            self.assertIn(upd_entity_prefix, early_qas[0].question)

            for qa in ep.final_qas:
                self.assertIn(qa.answer, full_text)

    def test_determinism_and_phase2_config(self) -> None:
        a = generate_multi_chunk_episodes("val", num_episodes=5, num_chunks=4, seed=242)
        b = generate_multi_chunk_episodes("val", num_episodes=5, num_chunks=4, seed=242)
        self.assertEqual(a, b)

        cfg_path = REPO_ROOT / "configs" / "phase2_recurrent_v1.yaml"
        self.assertTrue(cfg_path.is_file())
        if importlib.util.find_spec("yaml") is None:
            self.skipTest("pyyaml not installed")
        cfg = load_config(cfg_path)
        self.assertEqual(cfg.lora.dynamic_rank, 64)
        self.assertEqual(cfg.lora.dynamic_alpha, 64.0)
        self.assertEqual(cfg.lora.static_rank, 0)
        self.assertEqual(cfg.writer.recurrence_mode, "slot_bank")
        self.assertEqual(cfg.writer.num_write_queries, 32)
        self.assertTrue(cfg.writer.per_layer_film)
        self.assertEqual(cfg.data.min_chunks, 2)
        self.assertEqual(cfg.data.max_chunks, 6)
        self.assertEqual(cfg.data.eval_chunks, [4, 8])
        self.assertEqual(cfg.train.init_from, "runs/phase1_v5_whitened_kv/best.pt")


if __name__ == "__main__":
    unittest.main()
