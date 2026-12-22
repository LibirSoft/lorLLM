"""CPU-only unit tests for Faz 0 Anti-Memorization Diverse Worlds, Memorization Diag & 2x2 Diversity.

Run with:
    CUDA_VISIBLE_DEVICES="" .venv/bin/python3 -m unittest tests/test_faz0_diverse_and_diag.py -v
"""
from __future__ import annotations

import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from typing import Any

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.build_dcm_v2_diverse_worlds import (
    LAYER_POOL,
    SERVICE_POOL,
    build_diverse_world,
    generate_all_splits,
)
from scripts import eval_faz0_2x2_diversity as div2x2
from scripts import eval_faz0_memorization_diag as memdiag
from src.dcm.backbone_residual_v9 import inject_backbone_residual_lora, set_eval_mode
from src.dcm.faz0_utils import (
    DiverseTwoAxisRetriever,
    compute_copycat_baseline,
    compute_diverse_ceiling,
    effective_rules_from_world,
    extract_code_rule_bits,
    load_jsonl_gz,
    save_jsonl_gz,
)
from src.dcm.v2_conventions import ALL_RULES, check_conventions_ast, evaluate_functional_tests

WORLDS_2AXIS_PATH = ROOT / "data/dcm_v2_conventions/worlds_2axis_22.jsonl"


class TinyTransformer(nn.Module):
    """Minimal multi-layer CPU model with v_proj & up_proj matching Qwen naming."""

    def __init__(self, vocab: int = 48, hidden: int = 24, inter: int = 40, n_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            blk = nn.Module()
            blk.v_proj = nn.Linear(hidden, hidden, bias=False)
            blk.up_proj = nn.Linear(hidden, inter, bias=False)
            blk.down_proj = nn.Linear(inter, hidden, bias=False)
            self.layers.append(blk)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> Any:
        _ = attention_mask, use_cache
        h = self.embed(input_ids)
        for blk in self.layers:
            h = h + 0.1 * blk.v_proj(h) + 0.1 * blk.down_proj(torch.relu(blk.up_proj(h)))

        class _Out:
            pass

        o = _Out()
        o.logits = self.lm_head(h)
        return o

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 4,
        do_sample: bool = False,
        pad_token_id: int = 0,
        eos_token_id: int = 1,
        use_cache: bool = True,
    ) -> torch.Tensor:
        _ = attention_mask, do_sample, pad_token_id, eos_token_id, use_cache
        cur = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(cur).logits
            nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


class DummyTokenizer:
    """Minimal CPU tokenizer supporting left-padding and chat templates."""

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "right"

    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        _ = tokenize, add_generation_prompt, enable_thinking
        return "\n".join(m["content"] for m in msgs)

    def __call__(
        self,
        texts: str | list[str],
        return_tensors: str | None = None,
        padding: bool = False,
        truncation: bool = True,
        max_length: int = 128,
        add_special_tokens: bool = False,
    ) -> dict[str, Any]:
        _ = padding, truncation, add_special_tokens
        if isinstance(texts, str):
            seq = [2 + (ord(c) % 40) for c in texts[:max_length]]
            return {"input_ids": seq, "attention_mask": [1] * len(seq)}
        seqs = [[2 + (ord(c) % 40) for c in t[:max_length]] for t in texts]
        max_l = max(len(s) for s in seqs)
        ids_rows, mask_rows = [], []
        for s in seqs:
            pad_n = max_l - len(s)
            if self.padding_side == "left":
                ids_rows.append([self.pad_token_id] * pad_n + s)
                mask_rows.append([0] * pad_n + [1] * len(s))
            else:
                ids_rows.append(s + [self.pad_token_id] * pad_n)
                mask_rows.append([1] * len(s) + [0] * pad_n)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(ids_rows, dtype=torch.long),
                "attention_mask": torch.tensor(mask_rows, dtype=torch.long),
            }
        return {"input_ids": ids_rows, "attention_mask": mask_rows}

    def batch_decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> list[str]:
        _ = skip_special_tokens
        return [f"def dummy_{i}(items, limit):\n    return {{'value': {int(row[0].item())}}}\n" for i, row in enumerate(token_ids)]


class TestFaz0DiverseAndDiag(unittest.TestCase):
    def test_1_diverse_world_generation_properties_and_anti_leakage(self) -> None:
        """Verify variable 3-6x3-6 grids, random rule bindings, zero leakage, disjoint splits, 100% AST+unit pass."""
        worlds = [
            build_diverse_world(
                world_id=f"diverse_test_{i:03d}",
                split="test",
                seed=9000 + i,
                n_history=24,
                n_familiar=4,
                n_unseen=4,
                verify_unit_tests=True,
            )
            for i in range(24)
        ]

        seen_n_svc = {w["n_services"] for w in worlds}
        seen_n_lay = {w["n_layers"] for w in worlds}
        self.assertTrue(seen_n_svc.issubset({3, 4, 5, 6}) and len(seen_n_svc) >= 3)
        self.assertTrue(seen_n_lay.issubset({3, 4, 5, 6}) and len(seen_n_lay) >= 3)

        all_services_used = {s for w in worlds for s in w["services"]}
        all_layers_used = {l for w in worlds for l in w["layers"]}
        self.assertGreaterEqual(len(all_services_used), 16)
        self.assertGreaterEqual(len(all_layers_used), 12)
        self.assertTrue(all_services_used.issubset(set(SERVICE_POOL)))
        self.assertTrue(all_layers_used.issubset(set(LAYER_POOL)))

        binding_sigs = set()
        for w in worlds:
            wid = w["world_id"]
            rb = w["rule_binding"]
            self.assertIn(len(rb["service"]), (5, 6, 7, 8))
            self.assertIn(len(rb["layer"]), (5, 6, 7, 8))
            self.assertIn(len(rb["global"]), (0, 1, 2, 3, 4))
            all_bound = rb["service"] + rb["layer"] + rb["global"]
            self.assertEqual(len(all_bound), len(ALL_RULES))
            self.assertEqual(set(all_bound), set(ALL_RULES))
            binding_sigs.add((tuple(sorted(rb["service"])), tuple(sorted(rb["layer"])), tuple(sorted(rb["global"]))))

            # Balance check for service & layer rules
            for r in rb["service"]:
                bits = [w["rules"]["service"][s][r] for s in w["services"]]
                self.assertLessEqual(abs(sum(bits) - (len(bits) - sum(bits))), 1)
            for r in rb["layer"]:
                bits = [w["rules"]["layer"][l][r] for l in w["layers"]]
                self.assertLessEqual(abs(sum(bits) - (len(bits) - sum(bits))), 1)

            # Strict disjointness & zero world_id leakage
            hist_pairs = {h["pair"] for h in w["history"]}
            hist_fns = {h["func_name"] for h in w["history"]}
            fam_pairs = {t["pair"] for t in w["test_familiar_pair"]}
            fam_fns = {t["func_name"] for t in w["test_familiar_pair"]}
            uns_pairs = {t["pair"] for t in w["test_unseen_pair"]}
            uns_fns = {t["func_name"] for t in w["test_unseen_pair"]}

            self.assertTrue(hist_pairs.isdisjoint(uns_pairs))
            self.assertTrue(fam_pairs.issubset(hist_pairs))
            self.assertTrue(hist_fns.isdisjoint(fam_fns))
            self.assertTrue(hist_fns.isdisjoint(uns_fns))
            self.assertTrue(fam_fns.isdisjoint(uns_fns))

            for h in w["history"]:
                self.assertNotIn(wid, h["task_prompt"])
                self.assertNotIn(wid, h["accepted_code"])
                eff = effective_rules_from_world(w, h["service"], h["layer"])
                self.assertTrue(check_conventions_ast(h["accepted_code"], h["func_name"], eff)["all_passed"])
                # Verify extract_code_rule_bits recovers exact 16-rule fingerprint!
                bits = extract_code_rule_bits(h["accepted_code"], h["func_name"])
                self.assertEqual(bits, eff)

            for t in w["test_familiar_pair"] + w["test_unseen_pair"]:
                self.assertNotIn(wid, t["task_prompt"])
                self.assertNotIn(wid, t["reference_code"])
                self.assertTrue(check_conventions_ast(t["reference_code"], t["func_name"], t["target_rules"])["all_passed"])
                self.assertTrue(
                    evaluate_functional_tests(t["reference_code"], t["func_name"], t["arg2_name"], t["test_cases"])[
                        "all_tests_passed"
                    ]
                )

        # Rule bindings actually vary across worlds
        self.assertGreaterEqual(len(binding_sigs), 18)

        # Round-trip save_jsonl_gz / load_jsonl_gz (.jsonl.gz and .jsonl)
        with tempfile.TemporaryDirectory() as td:
            gz_path = Path(td) / "sample.jsonl.gz"
            plain_path = Path(td) / "sample.jsonl"
            save_jsonl_gz(gz_path, worlds[:3])
            save_jsonl_gz(plain_path, worlds[:3])
            self.assertEqual(len(load_jsonl_gz(gz_path)), 3)
            self.assertEqual(load_jsonl_gz(gz_path)[0]["world_id"], worlds[0]["world_id"])
            self.assertEqual(load_jsonl_gz(plain_path)[2]["rule_binding"], worlds[2]["rule_binding"])

    def test_2_copycat_baseline_and_diverse_ceiling_math(self) -> None:
        """Verify exact copycat baseline on locked_12..15 matches Opus's 65.6%-70.3% range & ceiling math."""
        self.assertTrue(WORLDS_2AXIS_PATH.exists(), f"Missing {WORLDS_2AXIS_PATH}")
        all_worlds = load_jsonl_gz(WORLDS_2AXIS_PATH)
        by_id = {w["world_id"]: w for w in all_worlds}

        for wi, wid in enumerate(("locked_12", "locked_13", "locked_14", "locked_15")):
            w = by_id[wid]
            hist = list(w["history"])
            random.Random(42 * 1009 + wi).shuffle(hist)
            ev24 = hist[:24]
            cc = compute_copycat_baseline(ev24, w["test_tasks"], w["rules"])
            self.assertGreaterEqual(cc["same_service_copycat_pct"], 65.5)
            self.assertLessEqual(cc["same_service_copycat_pct"], 70.4)
            self.assertGreaterEqual(cc["same_layer_copycat_pct"], 65.5)
            self.assertLessEqual(cc["same_layer_copycat_pct"], 70.4)
            self.assertEqual(cc["max_copycat_pct"], max(cc["same_service_copycat_pct"], cc["same_layer_copycat_pct"]))

            # Ceiling with full N=24 (all 4 services & 4 layers seen) must be 100.0%
            ceil24 = compute_diverse_ceiling(ev24, w["test_tasks"], w)
            self.assertEqual(ceil24["ceiling_rule_pct"], 100.0)
            self.assertEqual(ceil24["ceiling_all16_pct"], 100.0)

        # Diverse world ceiling with custom rule_binding & missing service / empty history
        dw = build_diverse_world("diverse_math_00", "test", seed=12345, n_history=24, n_familiar=4, n_unseen=4)
        c_full = compute_diverse_ceiling(dw["history"], dw["test_unseen_pair"], dw)
        self.assertEqual(c_full["ceiling_rule_pct"], 100.0)
        self.assertEqual(c_full["ceiling_all16_pct"], 100.0)

        c_empty = compute_diverse_ceiling([], dw["test_unseen_pair"], dw)
        self.assertEqual(c_empty["ceiling_rule_pct"], 50.0)

        # Drop one service from history and verify exact analytical drop!
        dropped_svc = dw["test_unseen_pair"][0]["service"]
        filtered_hist = [h for h in dw["history"] if h["service"] != dropped_svc]
        c_drop = compute_diverse_ceiling(filtered_hist, [dw["test_unseen_pair"][0]], dw)
        n_svc_r = len(dw["rule_binding"]["service"])
        expected_pct = round(100.0 * (16.0 - 0.5 * n_svc_r) / 16.0, 2)
        self.assertAlmostEqual(c_drop["ceiling_rule_pct"], expected_pct, delta=0.05)

    def test_3_cli_help_for_all_faz0_scripts(self) -> None:
        """Verify all Faz 0 scripts parse --help cleanly on CPU."""
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        scripts = [
            ROOT / "scripts/build_dcm_v2_diverse_worlds.py",
            ROOT / "scripts/eval_faz0_memorization_diag.py",
            ROOT / "scripts/eval_faz0_2x2_diversity.py",
        ]
        for sp in scripts:
            proc = subprocess.run(
                [sys.executable, str(sp), "--help"],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{sp} --help failed:\n{proc.stderr}")

    def test_4_memorization_diag_cpu_smoke(self) -> None:
        """Smoke test eval_faz0_memorization_diag.py 3-bucket pipeline on CPU TinyTransformer."""
        all_worlds = load_jsonl_gz(WORLDS_2AXIS_PATH)
        w12 = next(w for w in all_worlds if w["world_id"] == "locked_12")

        events_train, buckets = memdiag.select_three_buckets(
            world=w12,
            world_idx=0,
            seed=42,
            n_train=24,
            n_seen_eval=4,
            n_familiar_eval=6,
        )
        self.assertEqual(len(events_train), 24)
        self.assertEqual(len(buckets["seen_exact"]), 4)
        self.assertEqual(len(buckets["familiar_pair_new_task"]), 6)
        self.assertEqual(len(buckets["unseen_pair"]), 16)

        torch.manual_seed(0)
        model = TinyTransformer(n_layers=4)
        tok = DummyTokenizer()
        wrapped = inject_backbone_residual_lora(model, r_backbone=4, r_residual=2, last_n_layers=2)
        tele = memdiag.train_world_residual_converged(
            model=model,
            tok=tok,
            wrapped=wrapped,
            events_train=events_train[:4],
            device=torch.device("cpu"),
            lr=1e-3,
            steps=3,
            batch_size=2,
            early_stop_loss=0.0,
            max_seq_len=64,
            seed=42,
        )
        self.assertEqual(tele["steps_run"], 3)
        set_eval_mode(wrapped, "backbone_residual")

        per_world_entry: dict[str, Any] = {"world_id": "locked_12", "buckets": {}}
        for bname in ("seen_exact", "familiar_pair_new_task", "unseen_pair"):
            res = memdiag.evaluate_bucket_with_fingerprints(
                model=model,
                tok=tok,
                world=w12,
                events_train=events_train,
                tasks=buckets[bname][:2],
                bucket_name=bname,
                device=torch.device("cpu"),
                eval_batch_size=2,
                max_new_tokens=4,
                max_input_tokens=64,
            )
            self.assertEqual(len(res["per_task"]), 2)
            self.assertIn("generated_code", res["per_task"][0])
            self.assertIn("nearest_train_match_pct", res["per_task"][0])
            self.assertIn("copycat_baseline", res)
            per_world_entry["buckets"][bname] = res

        summary = memdiag.summarize_diag_worlds({"locked_12": per_world_entry})
        self.assertIn("diagnosis", summary)
        self.assertIn("seen_exact", summary["buckets"])
        self.assertIn("familiar_pair_new_task", summary["buckets"])
        self.assertIn("unseen_pair", summary["buckets"])

    def test_5_diversity_2x2_cpu_smoke_and_gate_logic(self) -> None:
        """Smoke test eval_faz0_2x2_diversity.py training, eval bundle, and Opus gate calculation on CPU."""
        train_w = [
            build_diverse_world(f"diverse_tr_{i:02d}", "train", seed=500 + i, n_history=24, n_familiar=4, n_unseen=4, verify_unit_tests=False)
            for i in range(4)
        ]
        val_w = [
            build_diverse_world(f"diverse_va_{i:02d}", "val", seed=600 + i, n_history=24, n_familiar=4, n_unseen=4, verify_unit_tests=False)
            for i in range(2)
        ]

        # Verify DiverseTwoAxisRetriever returns same-service & same-layer PRs with zero world_id leakage
        ret = DiverseTwoAxisRetriever(val_w[0]["history"])
        t0 = val_w[0]["test_unseen_pair"][0]
        docs = ret.retrieve(t0["service"], t0["layer"], k=3, rng=random.Random(7), avoid_exact_pair=True)
        self.assertEqual(len(docs), 3)
        self.assertTrue(any(d["service"] == t0["service"] for d in docs))
        self.assertTrue(any(d["layer"] == t0["layer"] for d in docs))
        ctx = ret.format_reference_block(docs)
        self.assertNotIn(val_w[0]["world_id"], ctx)

        torch.manual_seed(0)
        model = TinyTransformer(n_layers=4)
        tok = DummyTokenizer()
        wrapped = div2x2.inject_single_lora_last_n(model, r=4, alpha=8.0, last_n_layers=2)
        self.assertEqual(len(wrapped), 4)

        tr_stats = div2x2.train_single_run(
            model=model,
            tok=tok,
            wrapped=wrapped,
            world_pool=train_w,
            n_examples=4,
            batch_size=2,
            lr=1e-3,
            max_seq_len=96,
            min_refs=2,
            max_refs=3,
            device=torch.device("cpu"),
            seed=42,
            run_name="C",
        )
        self.assertEqual(tr_stats["steps"], 2)
        self.assertGreater(tr_stats["lora_delta_fro_norm"], 0.0)

        bundle = div2x2.build_fixed_eval_bundle(val_w, unseen_per_world=2, familiar_per_world=2, eval_refs=2, seed=42)
        self.assertEqual(bundle["n_unseen_tasks"], 4)
        self.assertEqual(bundle["n_familiar_tasks"], 4)

        ev = div2x2.evaluate_on_bundle(
            model=model,
            tok=tok,
            eval_bundle=bundle,
            device=torch.device("cpu"),
            eval_batch_size=2,
            max_new_tokens=4,
            max_input_tokens=96,
            n_sample_codes=2,
        )
        self.assertIn("unseen_rule_pct", ev)
        self.assertIn("familiar_rule_pct", ev)
        self.assertEqual(len(ev["sample_unseen_codes"]), 2)

        # Gate logic verification (PASS vs FAIL)
        gate_pass = div2x2.compute_faz0_gate({
            "A": {"eval": {"unseen_rule_pct": 68.0}},
            "B": {"eval": {"unseen_rule_pct": 66.0}},
            "C": {"eval": {"unseen_rule_pct": 80.5}},
            "D": {"eval": {"unseen_rule_pct": 88.0}},
        })
        self.assertEqual(gate_pass["verdict"], "PASS")
        self.assertEqual(gate_pass["C_minus_A_diversity_1000ex_pp"], 12.5)
        self.assertEqual(gate_pass["D_minus_B_diversity_4000ex_pp"], 22.0)

        gate_fail = div2x2.compute_faz0_gate({
            "A": {"eval": {"unseen_rule_pct": 70.0}},
            "B": {"eval": {"unseen_rule_pct": 71.0}},
            "C": {"eval": {"unseen_rule_pct": 74.0}},
            "D": {"eval": {"unseen_rule_pct": 76.0}},
        })
        self.assertEqual(gate_fail["verdict"], "FAIL")

    def test_6_mini_generate_all_splits(self) -> None:
        """Verify end-to-end generate_all_splits creates all 5 .jsonl.gz files + dataset_stats.json."""
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "mini_diverse"
            stats = generate_all_splits(
                out_dir=out_dir,
                base_seed=777,
                n_train=4,
                n_val=2,
                n_locked_per_group=2,
                workers=1,
                verify_train_unit_tests=True,
            )
            self.assertEqual(stats["total_worlds"], 12)
            for fname in (
                "train_4.jsonl.gz",
                "val_2.jsonl.gz",
                "locked_p1_2.jsonl.gz",
                "locked_p2_2.jsonl.gz",
                "locked_p3_2.jsonl.gz",
                "dataset_stats.json",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Missing {fname}")


if __name__ == "__main__":
    unittest.main()
