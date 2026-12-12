"""Unit tests for CompactHyperMemoryWriter, dense probes, and state propagation."""

from __future__ import annotations

import unittest

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TORCH = False

from dcm.config import LoRAConfig, WriterConfig
from dcm.data.dense_probes import build_continuation_probes, build_span_cloze_probes


class TestDenseProbesPurePython(unittest.TestCase):
    def test_span_cloze_and_continuation_probes(self) -> None:
        body = (
            "In 1893, Albert Zahm built a pioneering wind tunnel at Notre Dame to study flight stability. "
            "During those early tests, researchers measured lift forces across curved wooden airfoils with precision."
        )
        cloze = build_span_cloze_probes("Aerodynamics", body, max_probes=6)
        self.assertGreaterEqual(len(cloze), 2)
        for q, ans in cloze:
            self.assertIn("[____]", q)
            self.assertTrue(ans)

        cont = build_continuation_probes("Aerodynamics", body, max_probes=4)
        self.assertGreaterEqual(len(cont), 2)
        for q_prefix, suffix in cont:
            self.assertIn("Continue", q_prefix.replace("continue", "Continue"))
            self.assertGreaterEqual(len(suffix.split()), 3)


@unittest.skipUnless(_HAS_TORCH, "PyTorch required for CompactHyperMemoryWriter tests")
class TestCompactHyperMemoryWriter(unittest.TestCase):
    def _build_synthetic_specs(self, hidden_size: int = 128, inter_size: int = 256, num_layers: int = 4):
        from dcm.dynamic_lora import TargetModuleSpec

        specs = []
        for l_idx in range(num_layers):
            specs.append(
                TargetModuleSpec(
                    name=f"model.layers.{l_idx}.self_attn.v_proj",
                    layer_idx=l_idx,
                    suffix="self_attn.v_proj",
                    in_features=hidden_size,
                    out_features=hidden_size,
                )
            )
            specs.append(
                TargetModuleSpec(
                    name=f"model.layers.{l_idx}.mlp.up_proj",
                    layer_idx=l_idx,
                    suffix="mlp.up_proj",
                    in_features=hidden_size,
                    out_features=inter_size,
                )
            )
        return specs

    def test_forward_gradients_and_recurrence(self) -> None:
        from dcm.compact_writer import CompactHyperMemoryWriter
        from dcm.memory_writer import build_memory_writer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        hidden_size = 64
        inter_size = 128
        num_layers = 2
        rank = 8
        specs = self._build_synthetic_specs(hidden_size, inter_size, num_layers)
        cfg = WriterConfig(
            writer_type="compact_hyper",
            writer_dim=64,
            num_heads=4,
            num_layers=2,
            use_input_layernorm=True,
            b_init_scale=3e-5,
        )
        writer = build_memory_writer(
            hidden_size=hidden_size,
            num_model_layers=num_layers,
            target_specs=specs,
            dynamic_rank=rank,
            dynamic_mode="dynamic_ab",
            writer_cfg=cfg,
        ).to(device)
        self.assertIsInstance(writer, CompactHyperMemoryWriter)

        bsz, seq_len = 2, 32
        hs = tuple(torch.randn(bsz, seq_len, hidden_size, device=device) for _ in range(num_layers + 1))
        mask = torch.ones(bsz, seq_len, dtype=torch.long, device=device)
        mask[1, 24:] = 0
        target_inputs = {
            sp.name: torch.randn(bsz, seq_len, hidden_size, device=device)
            for sp in specs
            if "mlp." in sp.suffix
        }

        mem1 = writer(hs, mask, prev_memory=None, target_inputs=target_inputs)
        self.assertIsNotNone(mem1.latent_state)
        self.assertEqual(mem1.latent_state.shape, (bsz, len(specs), rank, cfg.writer_dim))
        self.assertIsNotNone(mem1.attn_diversity_loss)
        self.assertLess(mem1.mean_b_norm(), 1.0)
        self.assertLess(float(mem1.attn_diversity_loss.item()), 0.5)
        self.assertEqual(len(mem1.layers), len(specs))

        # Verify A and B are genuinely chunk-specific at Step 0 (no constant leak)
        cos_a_vals = [
            float(
                torch.nn.functional.cosine_similarity(
                    st.A[0].reshape(-1), st.A[1].reshape(-1), dim=0
                ).item()
            )
            for st in mem1.layers.values()
        ]
        cos_b_vals = [
            float(
                torch.nn.functional.cosine_similarity(
                    st.B[0].reshape(-1), st.B[1].reshape(-1), dim=0
                ).item()
            )
            for st in mem1.layers.values()
        ]
        mean_cos_a = sum(cos_a_vals) / len(cos_a_vals)
        mean_cos_b = sum(cos_b_vals) / len(cos_b_vals)
        self.assertLess(abs(mean_cos_a), 0.35)
        self.assertLess(abs(mean_cos_b), 0.35)

        # Check exact A/B shapes and BF16 byte accounting
        mem1_bf16 = mem1.to(dtype=torch.bfloat16)
        expected_elems = bsz * num_layers * (rank * hidden_size + hidden_size * rank + rank * hidden_size + inter_size * rank)
        self.assertEqual(mem1_bf16.memory_bytes(), expected_elems * 2)

        # Check repeat_interleave and roll_batch preserve latent_state
        rep = mem1.repeat_interleave(3)
        self.assertEqual(rep.latent_state.shape[0], bsz * 3)
        rolled = mem1.roll_batch(shift=1)
        self.assertTrue(torch.allclose(rolled.latent_state[0], mem1.latent_state[1]))

        # Multi-chunk fixed-size recurrence (t=1 -> t=2 -> t=3 -> t=4)
        mem = mem1
        for _ in range(3):
            hs_next = tuple(torch.randn(bsz, seq_len, hidden_size, device=device) for _ in range(num_layers + 1))
            mem = writer(hs_next, mask, prev_memory=mem, target_inputs=target_inputs)
            self.assertEqual(mem.to(dtype=torch.bfloat16).memory_bytes(), expected_elems * 2)

        # Verify end-to-end gradient flow into BOTH A-path, B-path, and recurrent gates
        loss = mem.attn_diversity_loss + sum(
            st.B.square().mean() + st.A.square().mean() for st in mem.layers.values()
        )
        loss.backward()

        nonzero_grads = sum(
            1 for p in writer.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0
        )
        self.assertGreater(nonzero_grads, len(list(writer.parameters())) // 2)
        self.assertIsNotNone(writer.state_gate.weight.grad)
        self.assertIsNotNone(writer.retain_gate.bias.grad)
        self.assertIsNotNone(writer.key_q_proj.weight.grad)
        self.assertIsNotNone(writer.val_q_proj.weight.grad)

    def test_qwen3_scale_bf16_memory_budget(self) -> None:
        from dcm.memory_writer import build_memory_writer

        specs = self._build_synthetic_specs(hidden_size=1024, inter_size=3072, num_layers=28)
        cfg = WriterConfig(writer_type="compact_hyper", writer_dim=512, num_heads=8, num_layers=2)
        writer = build_memory_writer(
            hidden_size=1024,
            num_model_layers=28,
            target_specs=specs,
            dynamic_rank=16,
            dynamic_mode="dynamic_ab",
            writer_cfg=cfg,
        )
        hs = tuple(torch.randn(1, 6, 1024) for _ in range(29))
        mask = torch.ones(1, 6, dtype=torch.long)
        mem = writer(hs, mask, prev_memory=None).to(dtype=torch.bfloat16)
        self.assertAlmostEqual(mem.memory_mib(), 5.25, places=6)


if __name__ == "__main__":
    unittest.main()
