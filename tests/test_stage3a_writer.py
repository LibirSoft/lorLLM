"""CPU unit tests for Stage 3A writer extensions & Stage 2B bug fixes."""

from __future__ import annotations

import unittest
import torch
import torch.nn.functional as F

from dcm.config import WriterConfig
from dcm.dynamic_lora import TargetModuleSpec
from dcm.memory_writer import DirectKVMemoryWriter
from dcm.stage2b_losses import compute_replace_and_noop_loss


def _make_writer(stage3a_gate: bool = True, kv_tau_max: float = 20.0) -> DirectKVMemoryWriter:
    specs = [
        TargetModuleSpec("layers.0.self_attn.v_proj", 0, "self_attn.v_proj", 32, 32, dynamic_rank=8),
        TargetModuleSpec("layers.1.self_attn.v_proj", 1, "self_attn.v_proj", 32, 32, dynamic_rank=8),
        TargetModuleSpec("layers.0.mlp.up_proj", 0, "mlp.up_proj", 32, 48, dynamic_rank=4),
        TargetModuleSpec("layers.1.mlp.up_proj", 1, "mlp.up_proj", 32, 48, dynamic_rank=4),
    ]
    wcfg = WriterConfig(
        writer_type="direct_kv",
        writer_dim=32,
        num_heads=4,
        num_write_queries=8,
        recurrence_mode="kv_bank",
        whitened_keys=True,
        kv_use_ema_centering=True,
        kv_center_gamma_ramp_steps=0,
        kv_metric_rank=4,
        kv_conflict_ema_centering=True,
        kv_atomic_replace=True,
        kv_atomic_k_rep_v=2,
        kv_atomic_k_rep_up=1,
        kv_atomic_temp_start=0.15,
        kv_atomic_temp_end=0.15,
        selection_temp_start=0.15,
        selection_temp_end=0.15,
        stage3a_write_gate=stage3a_gate,
        stage3a_pin_quota_v=4,
        stage3a_pin_quota_up=2,
        kv_tau_max=kv_tau_max,
        kv_replace_logit_bce=True,
    )
    return DirectKVMemoryWriter(
        hidden_size=32,
        num_model_layers=2,
        target_specs=specs,
        dynamic_rank=8,
        dynamic_mode="dynamic_ab",
        writer_cfg=wcfg,
    )


def _rand_hs(bsz: int = 3, seq_len: int = 10, dim: int = 32, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    hs = tuple(torch.randn(bsz, seq_len, dim, generator=g) for _ in range(3))
    mask = torch.ones(bsz, seq_len, dtype=torch.long)
    goal_h = torch.randn(bsz, dim, generator=g)
    return hs, mask, goal_h


class TestStage3AWriter(unittest.TestCase):
    def test_skip_free_pin_heterogeneous_batch_and_ema_immunity(self) -> None:
        torch.manual_seed(123)
        writer = _make_writer(stage3a_gate=True)
        writer.train()

        # Step 0: initialize bank for batch size 3
        hs0, mask0, goal0 = _rand_hs(bsz=3, seed=1)
        mem0 = writer(hs0, mask0, goal_hidden=goal0, chunk_idx=0, write_mode_override=torch.tensor([2, 2, 2]))
        self.assertIsNotNone(mem0.write_gate_logits)
        self.assertEqual(tuple(mem0.write_gate_logits.shape), (3, 3))

        # Check all-SKIP batch does NOT change EMA buffers or memory state!
        ema_before = {
            k: v.clone()
            for k, v in writer.named_buffers()
            if "ema_mean_" in k
        }
        hs_skip, mask_skip, _ = _rand_hs(bsz=3, seed=99)
        mem_skip = writer(
            hs_skip, mask_skip, prev_memory=mem0, goal_hidden=goal0, chunk_idx=1,
            write_mode_override=torch.tensor([0, 0, 0]),
        )
        for k, v in writer.named_buffers():
            if "ema_mean_" in k:
                self.assertTrue(torch.equal(v, ema_before[k]), f"EMA buffer {k} drifted on all-SKIP!")
        for lname, st0 in mem0.layers.items():
            st1 = mem_skip.layers[lname]
            self.assertTrue(torch.equal(st0.K_bank, st1.K_bank), f"K_bank changed on SKIP for {lname}")
            self.assertTrue(torch.equal(st0.V_raw, st1.V_raw), f"V_raw changed on SKIP for {lname}")

        # Heterogeneous batch: b=0 SKIP, b=1 FREE, b=2 PIN
        hs1, mask1, _ = _rand_hs(bsz=3, seed=7)
        mem1 = writer(
            hs1, mask1, prev_memory=mem0, goal_hidden=goal0, chunk_idx=1,
            write_mode_override=torch.tensor([0, 1, 2]),
        )

        for lname, st0 in mem0.layers.items():
            st1 = mem1.layers[lname]
            pin_q = 4 if "v_proj" in lname else 2
            # b=0 (SKIP): entire bank untouched
            self.assertTrue(torch.equal(st0.K_bank[0], st1.K_bank[0]), f"b=0 SKIP altered {lname}")
            self.assertTrue(torch.equal(st0.V_raw[0], st1.V_raw[0]), f"b=0 SKIP altered V {lname}")
            # b=1 (FREE): pinned region [:pin_q] bit-identical, working region [pin_q:] updated
            self.assertTrue(torch.equal(st0.K_bank[1, :pin_q], st1.K_bank[1, :pin_q]), f"b=1 FREE broke PIN in {lname}")
            self.assertTrue(torch.equal(st0.V_raw[1, :, :pin_q], st1.V_raw[1, :, :pin_q]), f"b=1 FREE broke PIN V in {lname}")
            # b=2 (PIN): working region [pin_q:] bit-identical
            self.assertTrue(torch.equal(st0.K_bank[2, pin_q:], st1.K_bank[2, pin_q:]), f"b=2 PIN broke WORK in {lname}")
            self.assertTrue(torch.equal(st0.V_raw[2, :, pin_q:], st1.V_raw[2, :, pin_q:]), f"b=2 PIN broke WORK V in {lname}")

        # Backward through gate + K_bank + V_raw + replace_logit_mat must succeed cleanly
        loss = F.cross_entropy(mem1.write_gate_logits, torch.tensor([0, 1, 2]))
        for st in mem1.layers.values():
            loss = loss + st.B.square().mean() + st.A.square().mean()
            if st.replace_logit_mat is not None:
                loss = loss + 0.01 * st.replace_logit_mat.square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_persistent_memory_bytes_unchanged(self) -> None:
        w_b5 = _make_writer(stage3a_gate=False)
        w_s3 = _make_writer(stage3a_gate=True)
        hs, mask, goal = _rand_hs(bsz=1, seed=5)
        m_b5 = w_b5(hs, mask, chunk_idx=0).strip_ephemeral().to(dtype=torch.bfloat16)
        m_s3 = w_s3(hs, mask, goal_hidden=goal, chunk_idx=0, write_mode_override=torch.tensor([2])).strip_ephemeral().to(dtype=torch.bfloat16)
        self.assertEqual(m_b5.persistent_memory_bytes(), m_s3.persistent_memory_bytes())

    def test_bounded_tau_and_provenance_logit_bce_multichunk(self) -> None:
        torch.manual_seed(77)
        writer = _make_writer(stage3a_gate=True, kv_tau_max=20.0)
        # Artificially push tau logits huge to verify clamp prevents gradient blowup
        for p in writer.erase_tau_logits.values():
            p.data.fill_(50.0)
        for p in writer.update_v_tau_logits.values():
            p.data.fill_(50.0)

        hs0, m0, g0 = _rand_hs(bsz=1, seed=10)
        mem = writer(hs0, m0, goal_hidden=g0, chunk_idx=0, write_mode_override=torch.tensor([2]))
        # Write 2 FREE steps, then a PIN update at chunk_idx=3 (old_ci=0 != new_ci-1!)
        for ci in (1, 2):
            hsi, mi, _ = _rand_hs(bsz=1, seed=10 + ci)
            mem = writer(hsi, mi, prev_memory=mem, goal_hidden=g0, chunk_idx=ci, write_mode_override=torch.tensor([1]))

        hs3, m3, _ = _rand_hs(bsz=1, seed=13)
        mem3 = writer(hs3, m3, prev_memory=mem, goal_hidden=g0, chunk_idx=3, write_mode_override=torch.tensor([2]))

        # Verify prev_slot_chunk_id tracks chunk 0 in the pinned slots even after chunks 1 & 2!
        for lname, st in mem3.layers.items():
            pin_q = 4 if "v_proj" in lname else 2
            self.assertTrue(torch.all(st.prev_slot_chunk_id[0, :pin_q] == 0), f"PIN slots lost chunk 0 provenance in {lname}")
            self.assertIsNotNone(st.replace_logit_mat)
            # Bounded logit BCE gradient check
            col_l = st.replace_logit_mat[0].max(dim=0).values
            t = torch.zeros_like(col_l)
            t[0] = 1.0
            loss = F.binary_cross_entropy_with_logits(col_l, t)
            self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
