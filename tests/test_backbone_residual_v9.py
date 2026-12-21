"""CPU-only unit tests for lorLLM v9 Step-0 (BackboneResidualLoRA & Composition Curve).

Run with:
    CUDA_VISIBLE_DEVICES="" .venv/bin/python3 -m unittest tests/test_backbone_residual_v9.py -v
"""
from __future__ import annotations

import json
import math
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
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.dcm.backbone_residual_v9 import (
    BackboneResidualLoRALinear,
    BalancedTwoAxisRetriever,
    SharedBM25Retriever,
    batched_greedy_generate,
    clip_all_residual_norms_,
    compute_information_ceiling,
    compute_weight_norms,
    inject_backbone_residual_lora,
    load_backbone_state,
    reset_all_residuals,
    save_backbone_state,
    score_generated_tasks,
    set_eval_mode,
    set_train_stage,
    unwrap_backbone_residual_lora,
)
from src.dcm.v2_conventions import ALL_RULES, LAYER_RULES, SERVICE_RULES, render_canonical_code

WORLDS_2AXIS_PATH = ROOT / "data/dcm_v2_conventions/worlds_2axis_22.jsonl"


class TinyTransformer(nn.Module):
    """Minimal multi-layer CPU model with v_proj & up_proj matching Qwen naming."""

    def __init__(self, vocab: int = 40, hidden: int = 24, inter: int = 40, n_layers: int = 6) -> None:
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
        logits = self.lm_head(h)

        class _Out:
            pass

        o = _Out()
        o.logits = logits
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
    """Minimal tokenizer supporting left-padding check & batch_decode on CPU."""

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "right"
        self.seen_padding_sides: list[str] = []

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
        max_length: int = 64,
        add_special_tokens: bool = False,
    ) -> dict[str, Any]:
        _ = padding, truncation, add_special_tokens
        if isinstance(texts, str):
            seq = [2 + (ord(c) % 30) for c in texts[:max_length]]
            return {"input_ids": seq, "attention_mask": [1] * len(seq)}
        self.seen_padding_sides.append(self.padding_side)
        seqs = [[2 + (ord(c) % 30) for c in t[:max_length]] for t in texts]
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
        return [f"def dummy_{i}():\n    return {int(row[0].item())}\n" for i, row in enumerate(token_ids)]


class TestBackboneResidualV9(unittest.TestCase):
    def test_1_zero_init_identity_stage_isolation_and_frobenius_clipping(self) -> None:
        """Verify step-0 bit-for-bit identity, strict freeze/unfreeze isolation, and exact O(r^2) Frobenius clipping."""
        torch.manual_seed(0)
        model = TinyTransformer(n_layers=6)
        wrapped = inject_backbone_residual_lora(
            model,
            r_backbone=4,
            alpha_backbone=8.0,
            r_residual=3,
            alpha_residual=6.0,
            last_n_layers=4,
            target_names=("v_proj", "up_proj"),
        )
        self.assertEqual(len(wrapped), 8)  # 4 layers x 2 projections

        x = torch.randint(0, 40, (2, 7))
        # Step 0: base == backbone == backbone_residual bit-for-bit
        set_eval_mode(wrapped, "base")
        y_base = model(x).logits.detach()
        set_eval_mode(wrapped, "backbone")
        y_bb0 = model(x).logits.detach()
        set_eval_mode(wrapped, "backbone_residual")
        y_br0 = model(x).logits.detach()
        self.assertTrue(torch.equal(y_base, y_bb0))
        self.assertTrue(torch.equal(y_bb0, y_br0))

        # Stage 1: train backbone ONLY -> base and residual MUST stay bit-for-bit unchanged
        base_snap = {k: m.base.weight.detach().clone() for k, m in wrapped}
        res_a_snap = {k: m.residual_A.detach().clone() for k, m in wrapped}
        res_b_snap = {k: m.residual_B.detach().clone() for k, m in wrapped}

        bb_params = set_train_stage(wrapped, "backbone")
        self.assertEqual(len(bb_params), len(wrapped) * 2)
        for _, m in wrapped:
            self.assertFalse(m.base.weight.requires_grad)
            self.assertTrue(m.backbone_A.requires_grad and m.backbone_B.requires_grad)
            self.assertFalse(m.residual_A.requires_grad or m.residual_B.requires_grad)
            self.assertTrue(m.backbone_enabled and not m.residual_enabled)

        opt_bb = torch.optim.SGD(bb_params, lr=0.1)
        for _ in range(3):
            opt_bb.zero_grad()
            loss = model(x).logits.pow(2).mean()
            loss.backward()
            opt_bb.step()

        for k, m in wrapped:
            self.assertTrue(torch.equal(m.base.weight, base_snap[k]))
            self.assertTrue(torch.equal(m.residual_A, res_a_snap[k]))
            self.assertTrue(torch.equal(m.residual_B, res_b_snap[k]))

        # After backbone training, backbone != base, AND backbone_residual == backbone bit-for-bit!
        set_eval_mode(wrapped, "backbone")
        y_bb_trained = model(x).logits.detach()
        set_eval_mode(wrapped, "backbone_residual")
        y_br_step0 = model(x).logits.detach()
        self.assertFalse(torch.allclose(y_base, y_bb_trained, atol=1e-6))
        self.assertTrue(torch.equal(y_bb_trained, y_br_step0))

        # Stage 2: train residual ONLY -> base and backbone MUST stay bit-for-bit unchanged!
        bb_a_snap = {k: m.backbone_A.detach().clone() for k, m in wrapped}
        bb_b_snap = {k: m.backbone_B.detach().clone() for k, m in wrapped}

        res_params = set_train_stage(wrapped, "residual")
        self.assertEqual(len(res_params), len(wrapped) * 2)
        for _, m in wrapped:
            self.assertFalse(m.base.weight.requires_grad)
            self.assertFalse(m.backbone_A.requires_grad or m.backbone_B.requires_grad)
            self.assertTrue(m.residual_A.requires_grad and m.residual_B.requires_grad)
            self.assertTrue(m.backbone_enabled and m.residual_enabled)

        opt_res = torch.optim.SGD(res_params, lr=0.2)
        for _ in range(4):
            opt_res.zero_grad()
            loss = model(x).logits.pow(2).mean()
            loss.backward()
            opt_res.step()

        for k, m in wrapped:
            self.assertTrue(torch.equal(m.base.weight, base_snap[k]))
            self.assertTrue(torch.equal(m.backbone_A, bb_a_snap[k]))
            self.assertTrue(torch.equal(m.backbone_B, bb_b_snap[k]))

        # Exact Frobenius norm & clip_residual_norm_ match materialized ||B @ A||_F within 1e-4
        m0 = wrapped[0][1]
        with torch.no_grad():
            m0.residual_A.copy_(torch.randn_like(m0.residual_A))
            m0.residual_B.copy_(torch.randn_like(m0.residual_B) * 3.0)

        exact_unscaled = float(torch.linalg.norm(m0.residual_B @ m0.residual_A, ord="fro").item())
        exact_scaled = float(torch.linalg.norm(m0.residual_scaling * (m0.residual_B @ m0.residual_A), ord="fro").item())
        self.assertAlmostEqual(m0.residual_delta_fro_norm(include_scaling=False), exact_unscaled, delta=1e-4)
        self.assertAlmostEqual(m0.residual_delta_fro_norm(include_scaling=True), exact_scaled, delta=1e-4)

        cap = 1.5
        self.assertGreater(exact_scaled, cap)
        clipped = m0.clip_residual_norm_(max_norm=cap, include_scaling=True)
        exact_after = float(torch.linalg.norm(m0.residual_scaling * (m0.residual_B @ m0.residual_A), ord="fro").item())
        self.assertAlmostEqual(clipped, cap, delta=1e-4)
        self.assertAlmostEqual(exact_after, cap, delta=1e-4)

        # clip_all_residual_norms_ caps every layer
        stats = clip_all_residual_norms_(wrapped, max_norm=0.75)
        self.assertLessEqual(stats["max_layer_residual_fro_norm"], 0.75 + 1e-4)

        # reset_all_residuals restores exact backbone identity again!
        reset_all_residuals(wrapped)
        set_eval_mode(wrapped, "backbone_residual")
        self.assertTrue(torch.equal(y_bb_trained, model(x).logits.detach()))

        # Unwrap restores original base model cleanly
        n_restored = unwrap_backbone_residual_lora(model)
        self.assertEqual(n_restored, 8)
        self.assertTrue(torch.equal(y_base, model(x).logits.detach()))

    def test_2_save_and_load_backbone_state_roundtrip(self) -> None:
        """save_backbone_state / load_backbone_state preserves exact backbone tensors and leaves residuals untouched."""
        torch.manual_seed(7)
        model_a = TinyTransformer(n_layers=4)
        wrapped_a = inject_backbone_residual_lora(model_a, r_backbone=4, alpha_backbone=8.0, r_residual=2, alpha_residual=4.0, last_n_layers=2)
        with torch.no_grad():
            for _, m in wrapped_a:
                m.backbone_A.copy_(torch.randn_like(m.backbone_A))
                m.backbone_B.copy_(torch.randn_like(m.backbone_B))

        model_b = TinyTransformer(n_layers=4)
        wrapped_b = inject_backbone_residual_lora(model_b, r_backbone=4, alpha_backbone=8.0, r_residual=2, alpha_residual=4.0, last_n_layers=2)
        with torch.no_grad():
            for _, m in wrapped_b:
                m.residual_B.fill_(0.42)
        res_before = {k: (m.residual_A.detach().clone(), m.residual_B.detach().clone()) for k, m in wrapped_b}

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "backbone.pt"
            save_backbone_state(wrapped_a, ckpt, metadata={"tag": "unit_test"})
            meta = load_backbone_state(wrapped_b, ckpt)

        self.assertEqual(meta["tag"], "unit_test")
        self.assertEqual(meta["n_layers"], len(wrapped_a))
        for (ka, ma), (kb, mb) in zip(wrapped_a, wrapped_b):
            self.assertEqual(ka, kb)
            self.assertTrue(torch.equal(ma.backbone_A, mb.backbone_A))
            self.assertTrue(torch.equal(ma.backbone_B, mb.backbone_B))
            self.assertTrue(torch.equal(mb.residual_A, res_before[kb][0]))
            self.assertTrue(torch.equal(mb.residual_B, res_before[kb][1]))
        norms = compute_weight_norms(wrapped_b)
        self.assertGreater(norms["backbone_delta_fro_norm"], 0.0)

    def test_3_and_4_information_ceiling_and_zero_pair_overlap_on_worlds_2axis(self) -> None:
        """Verify exact analytical ceiling on locked_12..15 across N=4,8,16,24 AND zero (service, layer) overlap."""
        self.assertTrue(WORLDS_2AXIS_PATH.exists(), f"Missing dataset: {WORLDS_2AXIS_PATH}")
        with WORLDS_2AXIS_PATH.open("r", encoding="utf-8") as f:
            worlds = [json.loads(line) for line in f if line.strip()]
        by_id = {w["world_id"]: w for w in worlds}

        # Zero (service, layer) pair overlap across ALL 22 worlds!
        for w in worlds:
            hp = {(e["service"], e["layer"]) for e in w["history"]}
            tp = {(t["service"], t["layer"]) for t in w["test_tasks"]}
            self.assertTrue(hp.isdisjoint(tp), f"Overlap in {w['world_id']}: {hp & tp}")

        test_worlds = [by_id[f"locked_{i:02d}"] for i in range(12, 16)]

        # 1) Unshuffled prefix ceiling
        prefix_means: dict[int, dict[str, float]] = {}
        for n_ev in (4, 8, 16, 24):
            cs = [compute_information_ceiling(w["history"][:n_ev], w["test_tasks"], w["rules"]) for w in test_worlds]
            prefix_means[n_ev] = {
                "rule": round(sum(c["ceiling_rule_pct"] for c in cs) / len(cs), 2),
                "svc": round(sum(c["ceiling_service_pct"] for c in cs) / len(cs), 2),
                "lay": round(sum(c["ceiling_layer_pct"] for c in cs) / len(cs), 2),
                "all16": round(sum(c["ceiling_all16_pct"] for c in cs) / len(cs), 2),
            }

        # Monotonicity across N
        self.assertLessEqual(prefix_means[4]["rule"], prefix_means[8]["rule"])
        self.assertLessEqual(prefix_means[8]["rule"], prefix_means[16]["rule"])
        self.assertLessEqual(prefix_means[16]["rule"], prefix_means[24]["rule"])
        self.assertGreaterEqual(prefix_means[4]["rule"], 75.0)
        self.assertLessEqual(prefix_means[4]["rule"], 90.0)
        self.assertAlmostEqual(prefix_means[16]["rule"], 100.0, delta=0.01)
        self.assertAlmostEqual(prefix_means[16]["all16"], 100.0, delta=0.01)
        self.assertAlmostEqual(prefix_means[24]["rule"], 100.0, delta=0.01)

        # 2) Shuffled across seeds 42, 43, 44 (matches eval_v9_composition_curve.py exactly)
        shuffled_means: dict[int, dict[str, float]] = {}
        for n_ev in (4, 8, 16, 24):
            cs_all = []
            for seed in (42, 43, 44):
                for wi, w in enumerate(test_worlds):
                    hist = list(w["history"])
                    random.Random(seed * 1009 + wi).shuffle(hist)
                    cs_all.append(compute_information_ceiling(hist[:n_ev], w["test_tasks"], w["rules"]))
            shuffled_means[n_ev] = {
                "rule": round(sum(c["ceiling_rule_pct"] for c in cs_all) / len(cs_all), 2),
                "svc": round(sum(c["ceiling_service_pct"] for c in cs_all) / len(cs_all), 2),
                "lay": round(sum(c["ceiling_layer_pct"] for c in cs_all) / len(cs_all), 2),
                "all16": round(sum(c["ceiling_all16_pct"] for c in cs_all) / len(cs_all), 2),
            }

        self.assertLessEqual(shuffled_means[4]["rule"], shuffled_means[8]["rule"])
        self.assertLessEqual(shuffled_means[8]["rule"], shuffled_means[16]["rule"])
        self.assertLessEqual(shuffled_means[16]["rule"], shuffled_means[24]["rule"])
        self.assertGreaterEqual(shuffled_means[16]["rule"], 98.0)
        self.assertAlmostEqual(shuffled_means[24]["rule"], 100.0, delta=0.01)

        print(
            "\n  [ceiling locked_12..15 unshuffled] "
            + " | ".join(f"N={k}: rule={v['rule']:.2f}% all16={v['all16']:.2f}%" for k, v in prefix_means.items())
        )
        print(
            "  [ceiling locked_12..15 seeds 42-44] "
            + " | ".join(f"N={k}: rule={v['rule']:.2f}% all16={v['all16']:.2f}%" for k, v in shuffled_means.items())
        )

    def test_5_balanced_two_axis_retriever_strict_bounds(self) -> None:
        """BalancedTwoAxisRetriever returns 1 same-service + 1 same-layer distinct PR and never leaks past N."""
        events = [
            {"id": 0, "service": "billing", "layer": "public_api", "accepted_code": "x = 0"},
            {"id": 1, "service": "analytics", "layer": "admin", "accepted_code": "x = 1"},
            {"id": 2, "service": "ingest", "layer": "sdk", "accepted_code": "x = 2"},
            {"id": 3, "service": "audit", "layer": "worker", "accepted_code": "x = 3"},
        ]
        # Bounded to N=3 (event id=3 is strictly excluded!)
        ret3 = BalancedTwoAxisRetriever(events[:3], fill_fallback=True)
        docs = ret3.retrieve("billing", "admin", k=2)
        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0]["service"], "billing")
        self.assertEqual(docs[1]["layer"], "admin")
        self.assertNotEqual(docs[0]["id"], docs[1]["id"])
        self.assertTrue(all(d["id"] < 3 for d in docs))

        # Missing both axes in N=3 (audit / worker only at index 3): MUST NOT peek past N=3
        docs_miss = ret3.retrieve("audit", "worker", k=2)
        self.assertEqual(len(docs_miss), 2)
        self.assertTrue(all(d["id"] < 3 for d in docs_miss))

        # Single-event history (N=1)
        ret1 = BalancedTwoAxisRetriever(events[:1], fill_fallback=True)
        docs1 = ret1.retrieve("billing", "admin", k=2)
        self.assertEqual(len(docs1), 1)
        self.assertEqual(docs1[0]["id"], 0)
        self.assertIn("Service: `billing` | Layer: `public_api`", ret1.format_context("billing", "admin"))

        # SharedBM25Retriever basic sanity
        bm25 = SharedBM25Retriever([(f"{e['service']} {e['layer']} {e['accepted_code']}", e) for e in events[:3]])
        hits = bm25.retrieve("ingest sdk", top_k=1)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["id"], 2)

    def test_6_per_axis_metric_split_and_batched_eval_cpu(self) -> None:
        """Verify disjoint 8+8=16 rule split, exact scoring, and batched_greedy_generate left-padding restoration."""
        self.assertEqual(len(SERVICE_RULES), 8)
        self.assertEqual(len(LAYER_RULES), 8)
        self.assertTrue(set(SERVICE_RULES).isdisjoint(set(LAYER_RULES)))
        self.assertEqual(set(SERVICE_RULES) | set(LAYER_RULES), set(ALL_RULES))

        # Load 2 real tasks from locked_12 and test exact scoring:
        # 1) Exact reference code -> 100% rule, 100% service, 100% layer, 100% all16, 100% func, 100% joint
        # 2) Flipped service rules only -> 0% service, 100% layer, 50% rule, 0% all16, 100% func
        with WORLDS_2AXIS_PATH.open("r", encoding="utf-8") as f:
            worlds = [json.loads(line) for line in f if line.strip()]
        w12 = next(w for w in worlds if w["world_id"] == "locked_12")
        tasks = w12["test_tasks"][:2]

        perfect_outputs = [f"```python\n{t['reference_code'].strip()}\n```" for t in tasks]
        sc_perf = score_generated_tasks(tasks, perfect_outputs, [120, 140])
        self.assertEqual(sc_perf["mean_rule_pct"], 100.0)
        self.assertEqual(sc_perf["mean_service_rule_pct"], 100.0)
        self.assertEqual(sc_perf["mean_layer_rule_pct"], 100.0)
        self.assertEqual(sc_perf["mean_all16_pct"], 100.0)
        self.assertEqual(sc_perf["mean_func_pct"], 100.0)
        self.assertEqual(sc_perf["mean_parse_pct"], 100.0)
        self.assertEqual(sc_perf["mean_joint_pct"], 100.0)
        self.assertEqual(sc_perf["mean_prompt_tokens"], 130.0)

        flipped_svc_outputs = []
        for t in tasks:
            flipped_rules = dict(t["target_rules"])
            for r in SERVICE_RULES:
                flipped_rules[r] = 1 - flipped_rules[r]
            flipped_svc_outputs.append(render_canonical_code(t, flipped_rules))
        sc_flip = score_generated_tasks(tasks, flipped_svc_outputs, [100, 100])
        self.assertEqual(sc_flip["mean_service_rule_pct"], 0.0)
        self.assertEqual(sc_flip["mean_layer_rule_pct"], 100.0)
        self.assertEqual(sc_flip["mean_rule_pct"], 50.0)
        self.assertEqual(sc_flip["mean_all16_pct"], 0.0)
        self.assertEqual(sc_flip["mean_func_pct"], 100.0)
        self.assertEqual(sc_flip["mean_parse_pct"], 100.0)

        # Batched greedy generate sanity test on tiny CPU model + tokenizer
        torch.manual_seed(11)
        model = TinyTransformer(n_layers=2)
        tok = DummyTokenizer()
        self.assertEqual(tok.padding_side, "right")
        outs, plens = batched_greedy_generate(
            model=model,
            tok=tok,
            chat_prompts=["short prompt", "a much longer user prompt here", "mid prompt"],
            device=torch.device("cpu"),
            batch_size=2,
            max_new_tokens=3,
        )
        self.assertEqual(len(outs), 3)
        self.assertEqual(plens, [len("short prompt"), len("a much longer user prompt here"), len("mid prompt")])
        self.assertEqual(tok.seen_padding_sides, ["left", "left"])
        self.assertEqual(tok.padding_side, "right")  # cleanly restored!

    def test_7_cli_help_and_decision_gate(self) -> None:
        """Verify scripts/eval_v9_composition_curve.py imports cleanly, serves --help, and evaluates decision gate."""
        script_path = ROOT / "scripts/eval_v9_composition_curve.py"
        proc = subprocess.run(
            [sys.executable, str(script_path), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"--help failed: {proc.stderr}")
        self.assertIn("--n-events", proc.stdout)
        self.assertIn("--residual-max-norm", proc.stdout)
        self.assertIn("--resume", proc.stdout)

        import scripts.eval_v9_composition_curve as mod

        def _fake_summary(rule: float, svc: float, lay: float) -> dict[str, Any]:
            return {
                "by_n": {
                    "N_16": {
                        "arms": {
                            "backbone_plus_residual": {
                                "mean_rule_pct": {"mean": rule, "std": 0.5},
                                "mean_service_rule_pct": {"mean": svc, "std": 0.5},
                                "mean_layer_rule_pct": {"mean": lay, "std": 0.5},
                                "mean_all16_pct": {"mean": 50.0, "std": 1.0},
                                "mean_func_pct": {"mean": 98.0, "std": 0.5},
                            }
                        }
                    }
                }
            }

        self.assertEqual(mod.evaluate_decision_gate(_fake_summary(80.0, 78.0, 82.0))["verdict"], "PASS (weights compose!)")
        self.assertEqual(mod.evaluate_decision_gate(_fake_summary(55.0, 54.0, 56.0))["verdict"], "FAIL (composition bottleneck)")
        self.assertEqual(mod.evaluate_decision_gate(_fake_summary(68.0, 66.0, 70.0))["verdict"], "INTERMEDIATE")

    def test_8_stage1_and_stage2_training_helpers_cpu_smoke(self) -> None:
        """Smoke-test train_shared_backbone, train_world_residual, and strict split validation on CPU."""
        import scripts.eval_v9_composition_curve as mod

        with WORLDS_2AXIS_PATH.open("r", encoding="utf-8") as f:
            worlds = [json.loads(line) for line in f if line.strip()]
        by_id = {w["world_id"]: w for w in worlds}
        bb_worlds = [by_id[f"locked_{i:02d}"] for i in range(12)]
        te_worlds = [by_id[f"locked_{i:02d}"] for i in range(12, 16)]
        mod.validate_strict_disjoint_splits(bb_worlds, te_worlds)

        torch.manual_seed(3)
        model = TinyTransformer(n_layers=4)
        tok = DummyTokenizer()
        wrapped = inject_backbone_residual_lora(model, r_backbone=4, alpha_backbone=8.0, r_residual=2, alpha_residual=4.0, last_n_layers=2)

        bb_stats = mod.train_shared_backbone(
            model=model,
            tok=tok,
            wrapped=wrapped,
            backbone_worlds=bb_worlds[:2],
            device=torch.device("cpu"),
            prs_per_world=2,
            steps=3,
            batch_size=2,
            lr=1e-2,
            max_seq_len=64,
            seed=42,
        )
        self.assertEqual(bb_stats["steps"], 3)
        self.assertGreater(bb_stats["backbone_delta_fro_norm"], 0.0)

        bb_snap = {k: (m.backbone_A.detach().clone(), m.backbone_B.detach().clone()) for k, m in wrapped}
        res_stats = mod.train_world_residual(
            model=model,
            tok=tok,
            wrapped=wrapped,
            events_n=te_worlds[0]["history"][:4],
            device=torch.device("cpu"),
            lr=1e-2,
            batch_size=2,
            max_norm=1.0,
            fixed_steps=4,
            early_stop_loss=0.0,
            max_seq_len=64,
            seed=42,
        )
        self.assertEqual(res_stats["steps_run"], 4)
        self.assertLessEqual(res_stats["max_layer_residual_fro_norm"], 1.0 + 1e-4)
        # Backbone weights MUST remain completely frozen during Stage 2!
        for k, m in wrapped:
            self.assertTrue(torch.equal(m.backbone_A, bb_snap[k][0]))
            self.assertTrue(torch.equal(m.backbone_B, bb_snap[k][1]))


if __name__ == "__main__":
    unittest.main()
