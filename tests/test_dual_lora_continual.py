#!/usr/bin/env python3
"""Unit verification tests for Dual-LoRA continual learning system."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dcm.continual_libs import (
    build_library_blueprint,
    execute_solution_tests,
    instantiate_runtime_module,
)
from src.dcm.dual_lora import (
    DualLoRALinear,
    FastPromptGate,
    SingleLoRALinear,
    compute_masked_ce_kl_loss,
    compute_slow_orthogonal_bases,
    dual_weight_norms,
    export_dual_state,
    import_dual_state,
    inject_dual_lora,
    inject_single_lora,
    merge_dual_fast_into_slow_svd,
    project_fast_orthogonal_and_clamp,
    reset_dual_fast,
    set_dual_fast_gate,
    set_dual_mode,
    unwrap_lora,
)
from scripts.train_eval_dual_lora_continual import compute_auroc, train_sleep_kl_phase


class TinyLM(nn.Module):
    """Minimal causal LM with target projection names for fast CPU unit tests."""

    def __init__(self, vocab: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, dim, bias=False)
        self.down_proj = nn.Linear(dim, dim, bias=False)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = self.embed(input_ids)
        h = h + self.o_proj(self.q_proj(h) + self.v_proj(h))
        h = h + self.down_proj(torch.relu(self.up_proj(h)))
        return SimpleNamespace(logits=self.lm_head(h))


class TestContinualLibs(unittest.TestCase):
    def test_runtime_strict_kwargs_and_errors(self) -> None:
        nbp = build_library_blueprint("narel", seed=42)
        vbp = build_library_blueprint("veyra", seed=42)
        self.assertEqual(len(nbp["ops"]), 40)
        self.assertEqual(len(vbp["ops"]), 40)

        nmod = instantiate_runtime_module(nbp)
        vmod = instantiate_runtime_module(vbp)

        op = nbp["ops"][0]
        fn = getattr(nmod, op["name"])

        # Positional args MUST fail (keyword-only contract)
        with self.assertRaises(TypeError):
            fn(100.0, 20.0)

        # Wrong kwargs MUST fail
        with self.assertRaises(TypeError):
            fn(wrong_a=100.0, wrong_b=20.0)

        # Valid kwargs MUST return proprietary envelope
        res = fn(**{op["arg1"]: 100.0, op["arg2"]: 20.0})
        self.assertEqual(res[nbp["status_field"]], nbp["ok_status"])
        self.assertEqual(res[nbp["code_field"]], op["ok_code"])
        self.assertIn(op["out_key"], res[nbp["env_key"]])

        # Invalid negative input MUST raise NarelError with exact op error code
        with self.assertRaises(nmod.NarelError) as ctx:
            fn(**{op["arg1"]: -5.0, op["arg2"]: 20.0})
        self.assertEqual(ctx.exception.code, op["err_code"])

        # Execute wrong code MUST fail hidden test executor
        res_bad = execute_solution_tests("def solve(a, b): return 0", nmod, vmod, [{"args": [1, 2], "expected": 99}])
        self.assertFalse(res_bad["passed"])
        self.assertTrue(bool(res_bad["error"]))


class TestDualLoRAMath(unittest.TestCase):
    def test_additive_composition_and_exact_frobenius_norm(self) -> None:
        torch.manual_seed(0)
        base = nn.Linear(12, 10, bias=True)
        dual = DualLoRALinear(base, r_slow=4, alpha_slow=8.0, r_fast=2, alpha_fast=4.0, dropout=0.0)
        with torch.no_grad():
            dual.slow_B.normal_(0, 0.2)
            dual.fast_B.normal_(0, 0.3)

        x = torch.randn(3, 12)
        dual.slow_enabled = False
        dual.fast_enabled = False
        y0 = dual(x)

        dual.slow_enabled = True
        dual.fast_enabled = False
        ys = dual(x)

        dual.slow_enabled = False
        dual.fast_enabled = True
        yf = dual(x)

        dual.slow_enabled = True
        dual.fast_enabled = True
        ysf = dual(x)

        # Exact additive identity: (ys - y0) + (yf - y0) == (ysf - y0)
        self.assertTrue(torch.allclose(ysf - y0, (ys - y0) + (yf - y0), atol=1e-5))

        # Exact Frobenius norm identity: tr((B^T B)(A A^T)) == ||B @ A||_F^2
        full_slow = dual.slow_scaling * (dual.slow_B @ dual.slow_A)
        full_fast = dual.fast_scaling * (dual.fast_B @ dual.fast_A)
        self.assertAlmostEqual(
            dual.slow_delta_frobenius_norm_sq(),
            float(torch.sum(full_slow ** 2).item()),
            places=4,
        )
        self.assertAlmostEqual(
            dual.fast_delta_frobenius_norm_sq(),
            float(torch.sum(full_fast ** 2).item()),
            places=4,
        )

    def test_safe_fast_reset_preserves_nonzero_gradients(self) -> None:
        torch.manual_seed(1)
        base = nn.Linear(8, 6, bias=False)
        dual = DualLoRALinear(base, r_slow=4, alpha_slow=8.0, r_fast=2, alpha_fast=4.0, dropout=0.0)
        with torch.no_grad():
            dual.fast_B.normal_(0, 0.5)
        self.assertGreater(dual.fast_delta_frobenius_norm_sq(), 0.0)

        dual.reset_fast()
        # DeltaW_fast MUST be exactly zero right after reset
        self.assertEqual(dual.fast_delta_frobenius_norm_sq(), 0.0)
        # fast_A MUST NOT be zero (Kaiming init)
        self.assertGreater(float(dual.fast_A.abs().sum().item()), 0.0)

        # 1 backward step MUST produce non-zero gradients on fast_B!
        x = torch.randn(4, 8)
        y = dual(x).sum()
        y.backward()
        self.assertIsNotNone(dual.fast_B.grad)
        self.assertGreater(float(dual.fast_B.grad.abs().sum().item()), 0.0)

    def test_masked_ce_kl_zero_when_identical(self) -> None:
        torch.manual_seed(2)
        logits = torch.randn(2, 6, 10, requires_grad=True)
        labels = torch.tensor([[-100, -100, 3, 4, 5, 6], [-100, 1, 2, 3, -100, -100]])
        loss, ce_val, kl_val = compute_masked_ce_kl_loss(logits, logits.detach(), labels, kl_weight=0.5)
        self.assertAlmostEqual(kl_val, 0.0, places=6)
        self.assertGreater(ce_val, 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_t5_separated_frozen_teachers_zero_a_contamination(self) -> None:
        """Verify Astra's T5 invariant: on A-replay, Fast_B is OFF so step-0 KL_A == 0 while KL_B > 0."""
        torch.manual_seed(3)
        model = TinyLM(vocab=32, dim=16)
        wrapped = inject_dual_lora(model, r_slow=4, alpha_slow=8.0, r_fast=2, alpha_fast=4.0, dropout=0.0)

        # Simulate end of T3: Slow_A is non-zero, Fast_B is non-zero
        with torch.no_grad():
            for _, m in wrapped:
                m.slow_B.normal_(0, 0.1)
                m.fast_B.normal_(0, 0.2)

        teacher_slow_a = export_dual_state(wrapped, which="slow")
        teacher_fast_b = export_dual_state(wrapped, which="fast")

        # Record parameter object identities to prove in-place swap preserves optimizer refs
        param_ids_before = [id(m.slow_A) for _, m in wrapped] + [id(m.slow_B) for _, m in wrapped]

        data_b = [{"input_ids": [1, 2, 3, 4, 5, 6], "labels": [-100, -100, 3, 4, 5, 6]}] * 8
        data_a = [{"input_ids": [7, 8, 9, 10, 11, 12], "labels": [-100, -100, 9, 10, 11, 12]}] * 8

        log = train_sleep_kl_phase(
            model=model,
            wrapped=wrapped,
            primary_data=data_b,
            replay_data=data_a,
            replay_ratio=0.25,
            teacher_slow_cpu=teacher_slow_a,
            teacher_fast_cpu=teacher_fast_b,
            steps=2,
            lr=1e-3,
            kl_weight=0.5,
            temperature=1.0,
            eff_batch=8,
            micro_batch=2,
            pad_token_id=0,
            device=torch.device("cpu"),
            seed=42,
            phase_name="unit_test_T5",
        )
        param_ids_after = [id(m.slow_A) for _, m in wrapped] + [id(m.slow_B) for _, m in wrapped]
        self.assertEqual(param_ids_before, param_ids_after)

        # At step 0, Student == Base + Slow_A:
        #   A-replay teacher == Base + Slow_A (Fast_B OFF) => kl_replay_start MUST be 0.0!
        #   B-primary teacher == Base + Slow_A + Fast_B     => kl_primary_start MUST be > 0.0!
        self.assertIsNotNone(log["kl_replay_start"])
        self.assertLess(log["kl_replay_start"], 1e-5)
        self.assertGreater(log["kl_primary_start"], 1e-4)

        # Clean unwrap restores original nn.Linear modules
        restored = unwrap_lora(model)
        self.assertEqual(restored, 5)
        self.assertIsInstance(model.q_proj, nn.Linear)

    def test_v3_svd_merge_lossless_t2_and_exact_truncated_t5(self) -> None:
        """Verify thin-QR SVD warm-transfer is 0-error when Slow==0 and exact rank-r SVD when both active."""
        torch.manual_seed(7)
        base = nn.Linear(24, 20, bias=False)
        dual = DualLoRALinear(base, r_slow=6, alpha_slow=12.0, r_fast=4, alpha_fast=8.0, dropout=0.0)
        with torch.no_grad():
            dual.fast_B.normal_(0, 0.3)

        x = torch.randn(5, 24)
        dual.slow_enabled = False
        dual.fast_enabled = True
        y_fast_before = dual(x).detach()

        # T2 case: Slow == 0, r_fast (4) <= r_slow (6) => ZERO error!
        rel_err_t2 = dual.merge_fast_into_slow_svd(gamma=1.0)
        self.assertLess(rel_err_t2, 1e-6)
        dual.slow_enabled = True
        dual.fast_enabled = False
        y_slow_after = dual(x)
        self.assertTrue(torch.allclose(y_fast_before, y_slow_after, atol=1e-5))

        # All r_slow=6 slots (including 2 empty slots) must receive non-zero grads on slow_B!
        y_slow_after.sum().backward()
        self.assertGreater(float(dual.slow_B.grad[:, 4:].abs().sum().item()), 0.0)

        # T5 case: both Slow (r=6) and Fast (r=4) active => must match exact full-matrix rank-6 SVD!
        dual.zero_grad()
        with torch.no_grad():
            dual.slow_B.normal_(0, 0.25)
            dual.fast_B.normal_(0, 0.25)
            full_target = (
                dual.slow_scaling * (dual.slow_B @ dual.slow_A)
                + 0.5 * dual.fast_scaling * (dual.fast_B @ dual.fast_A)
            )
            u, s, vh = torch.linalg.svd(full_target, full_matrices=False)
            exact_rank6 = (u[:, :6] * s[:6].unsqueeze(0)) @ vh[:6, :]

        rel_err_t5 = dual.merge_fast_into_slow_svd(gamma=0.5)
        self.assertGreater(rel_err_t5, 0.0)
        got_slow = dual.slow_scaling * (dual.slow_B @ dual.slow_A)
        self.assertTrue(torch.allclose(got_slow, exact_rank6, atol=1e-4))

    def test_v3_double_orthogonal_projection_and_norm_cap(self) -> None:
        """Verify fast_A _|_ slow_A, fast_B _|_ slow_B, and per-layer ||DeltaW_fast|| <= ratio * ||DeltaW_slow||."""
        torch.manual_seed(9)
        model = TinyLM(vocab=32, dim=24)
        wrapped = inject_dual_lora(model, r_slow=4, alpha_slow=8.0, r_fast=4, alpha_fast=8.0, dropout=0.0)
        with torch.no_grad():
            for _, m in wrapped:
                m.slow_B.normal_(0, 0.2)
                m.fast_B.normal_(0, 1.5)  # Deliberately 7x louder than Slow!

        bases = compute_slow_orthogonal_bases(wrapped)
        info = project_fast_orthogonal_and_clamp(wrapped, bases, max_fast_to_slow_ratio=0.85)
        self.assertEqual(info["clamped_layers"], len(wrapped))

        for _, m in wrapped:
            in_overlap = float((m.fast_A @ m.slow_A.t()).abs().max().item())
            out_overlap = float((m.slow_B.t() @ m.fast_B).abs().max().item())
            self.assertLess(in_overlap, 1e-5)
            self.assertLess(out_overlap, 1e-5)

            slow_n = m.slow_delta_frobenius_norm_sq() ** 0.5
            fast_n = m.fast_delta_frobenius_norm_sq() ** 0.5
            self.assertLessEqual(fast_n, 0.85 * slow_n + 1e-4)

    def test_v4_fast_prompt_gate_and_auroc(self) -> None:
        """Verify split-calibrated one-class PCA FastPromptGate handles massive outlier channels cleanly."""
        torch.manual_seed(11)
        dim = 64
        # Simulate Qwen3-style massive shared outlier channels (norm ~100) + low-rank domain subspace
        shared_outlier = torch.zeros(dim)
        shared_outlier[0] = 100.0
        shared_outlier[1] = -80.0
        sub_b = torch.zeros(4, dim)
        sub_b[0, 2:18] = 1.0
        sub_b[1, 18:34] = 1.0
        sub_b[2, 2:10] = -1.0
        sub_b[3, 10:18] = 1.0
        sub_a = torch.zeros(4, dim)
        sub_a[0, 34:50] = 1.0
        sub_a[1, 50:64] = 1.0

        b_train = shared_outlier + torch.randn(128, 4) @ sub_b + 0.05 * torch.randn(128, dim)
        b_test = shared_outlier + torch.randn(32, 4) @ sub_b + 0.05 * torch.randn(32, dim)
        a_test = shared_outlier + torch.randn(32, 4) @ sub_a + 0.05 * torch.randn(32, dim)

        gate = FastPromptGate(k_std=4.0, n_components=8, layer_idx=0)
        fit_stats = gate.fit(b_train)
        self.assertEqual(fit_stats["n_fit"], 96)
        self.assertEqual(fit_stats["n_cal"], 32)

        g_b, s_b = gate.score(b_test)
        g_a, s_a = gate.score(a_test)
        self.assertGreater(float(g_b.mean().item()), 0.95)
        self.assertLess(float(g_a.mean().item()), 0.01)

        auroc = compute_auroc(s_b.tolist(), s_a.tolist())
        self.assertEqual(auroc, 1.0)

    def test_v4_per_example_batch_fast_gate_broadcast(self) -> None:
        """Verify per-example (B,) fast_gate tensor masks Fast per sample in both 2D and 3D inputs."""
        torch.manual_seed(13)
        base = nn.Linear(16, 12, bias=False)
        dual = DualLoRALinear(base, r_slow=4, alpha_slow=8.0, r_fast=4, alpha_fast=8.0, dropout=0.0)
        with torch.no_grad():
            dual.slow_B.normal_(0, 0.2)
            dual.fast_B.normal_(0, 0.3)

        for x in (torch.randn(2, 16), torch.randn(2, 5, 16)):
            # Reference Slow-only and Slow+Fast outputs
            dual.slow_enabled = True
            dual.fast_enabled = False
            y_slow_only = dual(x).detach()

            dual.fast_enabled = True
            dual.fast_gate = 1.0
            y_slow_plus_fast = dual(x).detach()

            # Per-example gate: sample 0 -> 0.0 (Slow-only), sample 1 -> 1.0 (Slow+Fast)
            set_dual_fast_gate([("layer", dual)], torch.tensor([0.0, 1.0]))
            y_gated = dual(x).detach()
            self.assertTrue(torch.allclose(y_gated[0], y_slow_only[0], atol=1e-5))
            self.assertTrue(torch.allclose(y_gated[1], y_slow_plus_fast[1], atol=1e-5))
            self.assertFalse(torch.allclose(y_slow_only[1], y_slow_plus_fast[1], atol=1e-4))
            set_dual_fast_gate([("layer", dual)], 1.0)


class TestGeneratedDatasetIntegrity(unittest.TestCase):
    def test_seed42_splits_and_zero_leakage(self) -> None:
        data_dir = ROOT / "data" / "dual_lora_continual" / "seed_42"
        if not (data_dir / "summary.json").exists():
            self.skipTest("seed_42 dataset not generated yet (run build_dual_lora_continual_data.py --seed 42)")
        manifest = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["counts"]["narel_train"], 1200)
        self.assertEqual(manifest["counts"]["narel_val"], 150)
        self.assertEqual(manifest["counts"]["narel_test"], 300)
        self.assertEqual(manifest["counts"]["veyra_train"], 1200)
        self.assertEqual(manifest["counts"]["veyra_val"], 150)
        self.assertEqual(manifest["counts"]["veyra_test"], 300)
        self.assertEqual(manifest["counts"]["mixed_test"], 100)

        bps = json.loads((data_dir / "blueprints.json").read_text(encoding="utf-8"))
        err_codes = {op["err_code"] for op in bps["narel"]["ops"] + bps["veyra"]["ops"]}

        for split_file in ["narel_test.jsonl", "veyra_test.jsonl", "mixed_test.jsonl"]:
            rows = [json.loads(line) for line in (data_dir / split_file).read_text(encoding="utf-8").splitlines() if line]
            for r in rows:
                # Zero proprietary error code leakage in prompt!
                for code in err_codes:
                    self.assertNotIn(code, r["prompt"], f"Error code {code} leaked in {r['id']}")
                # Non-bug_fix tasks must NOT leak proprietary function name in prompt!
                if r["task_type"] != "bug_fix":
                    for fn_name in r["ops_used"]:
                        self.assertNotIn(fn_name, r["prompt"], f"Function {fn_name} leaked in {r['id']}")


if __name__ == "__main__":
    unittest.main()
