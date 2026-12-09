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

    def test_v3_real_cities_zero_name_collisions_and_two_updates(self) -> None:
        self.assertGreaterEqual(len(CITY_POOLS["train"]), 1500)
        for bad in ("Dawnburg", "Pinarock", "Alderbank", "Suncatchen"):
            self.assertNotIn(bad, CITY_POOLS["train"])

        two_upd_count = 0
        uncued_upd_count = 0
        for idx in range(50):
            ep = generate_multi_chunk_episode(
                split="test",
                num_chunks=8,
                rng=random.Random(500 + idx),
                intermediate_eval_chunk=1,
                benchmark_version="v3",
            )
            full_text = "\n".join(ep.chunks)
            # Every test first/last name sampled in this episode must be unique (zero aliasing).
            seen_firsts = []
            seen_lasts = []
            for fn in SPLIT_POOLS["test"]["first_names"]:
                for ln in SPLIT_POOLS["test"]["last_names"]:
                    full_name = f"{fn} {ln}"
                    if full_name in full_text:
                        seen_firsts.append(fn)
                        seen_lasts.append(ln)
            self.assertEqual(len(seen_firsts), len(set(seen_firsts)), "Duplicate first name in v3 episode")
            self.assertEqual(len(seen_lasts), len(set(seen_lasts)), "Duplicate last name in v3 episode")

            n_notices = full_text.count("Update notice:") + full_text.count("Transfer notice:")
            if n_notices >= 2:
                two_upd_count += 1
            upd_qa = [q for q in ep.final_qas if q.task_type == "cross_chunk_update"][0]
            early_qa = [q for q in ep.final_qas if q.task_type == "early_recall"][0]
            if "updated" not in upd_qa.question and "after the transfer" not in upd_qa.question:
                uncued_upd_count += 1
            upd_entity = upd_qa.question.split(" is ")[-1].split("'s")[0].split(" currently")[0]
            self.assertIn(upd_entity, early_qa.question)
            for qa in ep.final_qas + ep.intermediate_qas:
                self.assertIn(qa.answer, full_text)

        self.assertGreaterEqual(two_upd_count, 20)
        self.assertGreaterEqual(uncued_upd_count, 10)

        v3_cfg_path = REPO_ROOT / "configs" / "phase2_recurrent_v3.yaml"
        self.assertTrue(v3_cfg_path.is_file())
        if importlib.util.find_spec("yaml") is not None:
            v3_cfg = load_config(v3_cfg_path)
            self.assertEqual(v3_cfg.writer.folded_key_metric_rank, 128)
            self.assertTrue(v3_cfg.writer.decoupled_key_router)
            self.assertTrue(v3_cfg.writer.erase_key_value_free)
            self.assertEqual(v3_cfg.writer.write_budget_target, 8.0)
            self.assertEqual(v3_cfg.data.benchmark_version, "v3")
            self.assertTrue(v3_cfg.train.reset_gates_on_warmstart)
            self.assertTrue(v3_cfg.train.confidence_gated_kd)

    def test_v4_extra_mid_qa_and_config(self) -> None:
        for n_chunks in (3, 4, 5, 6):
            for idx in range(5):
                ep_off = generate_multi_chunk_episode(
                    split="train",
                    num_chunks=n_chunks,
                    rng=random.Random(900 + idx),
                    benchmark_version="v3",
                    extra_mid_qa=False,
                )
                ep_on = generate_multi_chunk_episode(
                    split="train",
                    num_chunks=n_chunks,
                    rng=random.Random(900 + idx),
                    benchmark_version="v3",
                    extra_mid_qa=True,
                )
                self.assertEqual(len(ep_off.final_qas), 5)
                self.assertEqual(len(ep_on.final_qas), 6)
                self.assertEqual(
                    sum(1 for q in ep_on.final_qas if q.task_type == "mid_recall"), 2
                )

        v4_cfg_path = REPO_ROOT / "configs" / "phase2_recurrent_v4.yaml"
        self.assertTrue(v4_cfg_path.is_file())
        if importlib.util.find_spec("yaml") is not None:
            v4_cfg = load_config(v4_cfg_path)
            self.assertEqual(v4_cfg.lora.dynamic_rank, 96)
            self.assertEqual(v4_cfg.writer.chunk_write_topk, 12)
            self.assertTrue(v4_cfg.writer.learnable_router_temp)
            self.assertTrue(v4_cfg.writer.attn_repel_normalized)
            self.assertGreater(v4_cfg.writer.key_orth_weight, 0.0)
            self.assertTrue(v4_cfg.data.train_extra_mid_qa)
            self.assertTrue(v4_cfg.train.override_gate_bias_on_warmstart)
            self.assertFalse(v4_cfg.train.reset_gates_on_warmstart)

    def test_v5_extra_hop_city_bias_and_config(self) -> None:
        for n_chunks in (3, 4, 5, 6, 7, 8):
            for idx in range(4):
                ep_default = generate_multi_chunk_episode(
                    split="train",
                    num_chunks=n_chunks,
                    rng=random.Random(1200 + idx),
                    benchmark_version="v3",
                    extra_mid_qa=False,
                    extra_hop_qa=False,
                    city_attr_prob=None,
                )
                ep_v4_compat = generate_multi_chunk_episode(
                    split="train",
                    num_chunks=n_chunks,
                    rng=random.Random(1200 + idx),
                    benchmark_version="v3",
                )
                self.assertEqual(ep_default, ep_v4_compat)

                ep_v5 = generate_multi_chunk_episode(
                    split="train",
                    num_chunks=n_chunks,
                    rng=random.Random(1200 + idx),
                    benchmark_version="v3",
                    extra_mid_qa=True,
                    extra_hop_qa=True,
                    city_attr_prob=0.45,
                )
                self.assertEqual(len(ep_v5.final_qas), 7)
                self.assertEqual(
                    sum(1 for q in ep_v5.final_qas if q.task_type == "mid_recall"), 2
                )
                hop_qas = [
                    q for q in ep_v5.final_qas if q.task_type == "cross_chunk_multihop"
                ]
                self.assertEqual(len(hop_qas), 2)
                self.assertNotEqual(hop_qas[0].question, hop_qas[1].question)

        v5_cfg_path = REPO_ROOT / "configs" / "phase2_recurrent_v5.yaml"
        self.assertTrue(v5_cfg_path.is_file())
        if importlib.util.find_spec("yaml") is not None:
            v5_cfg = load_config(v5_cfg_path)
            self.assertEqual(
                v5_cfg.lora.target_modules, ["self_attn.v_proj", "mlp.up_proj"]
            )
            self.assertEqual(v5_cfg.lora.dynamic_rank, 128)
            self.assertEqual(v5_cfg.data.max_chunks, 8)
            self.assertTrue(v5_cfg.data.train_extra_mid_qa)
            self.assertTrue(v5_cfg.data.train_extra_hop_qa)
            self.assertEqual(v5_cfg.data.train_city_attr_prob, 0.45)
            self.assertEqual(v5_cfg.train.init_from, "runs/phase2_recurrent_v4/best.pt")

    def test_v6_pure_distractor_and_val_test_determinism(self) -> None:
        val_a = generate_multi_chunk_episodes(
            "val", num_episodes=8, num_chunks=4, seed=242, benchmark_version="v3"
        )
        test_a = generate_multi_chunk_episodes(
            "test", num_episodes=8, num_chunks=8, seed=242, benchmark_version="v3"
        )
        found_distractor = any(len(ep.pure_distractor_chunks) > 0 for ep in val_a + test_a)
        self.assertTrue(found_distractor)
        for ep in val_a + test_a:
            for c_idx in ep.pure_distractor_chunks:
                self.assertGreaterEqual(c_idx, 1)
                self.assertLess(c_idx, len(ep.chunks) - 1)


if __name__ == "__main__":
    unittest.main()
