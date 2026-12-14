"""CPU-only unit tests for Stage 2B kv_bank math, calibration, atomic replace, and losses."""

from __future__ import annotations

import math
import unittest

import torch

from dcm.config import WriterConfig, load_config
from dcm.dynamic_lora import TargetModuleSpec
from dcm.memory_writer import DirectKVMemoryWriter
from dcm.stage2b_losses import (
    compute_fp_erase_loss,
    compute_orth_and_center_loss,
)


def _make_tiny_specs(hidden: int = 32, n_layers: int = 2) -> list[TargetModuleSpec]:
    specs: list[TargetModuleSpec] = []
    for l_idx in range(n_layers):
        specs.append(
            TargetModuleSpec(
                name=f"model.layers.{l_idx}.self_attn.v_proj",
                layer_idx=l_idx,
                suffix="self_attn.v_proj",
                in_features=hidden,
                out_features=hidden,
                dynamic_rank=8,
            )
        )
        specs.append(
            TargetModuleSpec(
                name=f"model.layers.{l_idx}.mlp.up_proj",
                layer_idx=l_idx,
                suffix="mlp.up_proj",
                in_features=hidden,
                out_features=hidden * 2,
                dynamic_rank=4,
            )
        )
    return specs


def _make_tiny_writer(
    hidden: int = 32,
    n_layers: int = 2,
    kv_use_ema_centering: bool = True,
    kv_metric_rank: int = 8,
    kv_conflict_ema_centering: bool = True,
    kv_atomic_replace: bool = True,
    ramp_steps: int = 400,
) -> DirectKVMemoryWriter:
    cfg = WriterConfig(
        writer_type="direct_kv",
        recurrence_mode="kv_bank",
        writer_dim=32,
        num_heads=4,
        num_layers=1,
        whitened_keys=True,
        use_input_layernorm=True,
        per_layer_film=True,
        decoupled_key_router=True,
        use_target_outputs=False,
        max_memory_norm=80.0,
        erase_key_dim=16,
        erase_theta_init=0.80,
        erase_tau_init=16.0,
        erase_deadzone_margin=0.06,
        importance_hidden_dim=32,
        kv_use_ema_centering=kv_use_ema_centering,
        kv_center_gamma_max=0.75,
        kv_center_gamma_ramp_steps=ramp_steps,
        kv_metric_rank=kv_metric_rank,
        kv_conflict_ema_centering=kv_conflict_ema_centering,
        kv_atomic_replace=kv_atomic_replace,
        kv_atomic_k_rep_v=2,
        kv_atomic_k_rep_up=1,
        kv_atomic_temp_start=0.20,
        kv_atomic_match_threshold=0.50,
    )
    return DirectKVMemoryWriter(
        hidden_size=hidden,
        num_model_layers=n_layers,
        target_specs=_make_tiny_specs(hidden=hidden, n_layers=n_layers),
        dynamic_rank=8,
        dynamic_mode="dynamic_ab",
        writer_cfg=cfg,
    )


class TestStage2BMath(unittest.TestCase):
    def test_identity_warmstart_matches_b0_exactly(self) -> None:
        torch.manual_seed(0)
        w_b0 = _make_tiny_writer(
            kv_use_ema_centering=False,
            kv_metric_rank=0,
            kv_conflict_ema_centering=False,
            kv_atomic_replace=False,
            ramp_steps=0,
        )
        w_b1 = _make_tiny_writer(
            kv_use_ema_centering=True,
            kv_metric_rank=8,
            kv_conflict_ema_centering=False,
            kv_atomic_replace=False,
            ramp_steps=400,  # ramp_factor starts at 0.0 -> exact identity
        )
        w_b1.load_state_dict(w_b0.state_dict(), strict=False)
        w_b0.eval()
        w_b1.eval()

        hs = [torch.randn(2, 10, 32) for _ in range(3)]
        mask = torch.ones(2, 10, dtype=torch.long)
        m0 = w_b0(hs, mask, prev_memory=None)
        m1 = w_b1(hs, mask, prev_memory=None)
        for name in m0.layers:
            diff_a = (m0.layers[name].A - m1.layers[name].A).abs().max().item()
            diff_b = (m0.layers[name].B - m1.layers[name].B).abs().max().item()
            self.assertLess(diff_a, 1e-5, f"Identity mismatch in A for {name}: {diff_a}")
            self.assertLess(diff_b, 1e-5, f"Identity mismatch in B for {name}: {diff_b}")

    def test_folded_metric_linear_equivalence_and_persistent_size(self) -> None:
        torch.manual_seed(1)
        w = _make_tiny_writer(ramp_steps=0)
        w.eval()
        # Set non-zero metric gains and non-zero EMA mean
        for hk in w.kv_metric_gains:
            w.kv_metric_gains[hk].data.uniform_(-0.8, 0.8)
            getattr(w, f"key_ema_mean_{hk}").uniform_(-0.2, 0.2)
            getattr(w, f"key_ema_ready_{hk}").fill_(True)

        hk = w._group_specs[0][0]
        K_raw = torch.nn.functional.normalize(torch.randn(1, 2, 8, 32), dim=-1)
        V_raw = torch.randn(1, 2, 32, 8) * 0.1
        w.max_memory_norm = None  # test exact linear identity without norm cap
        A_folded, _ = w.derive_read_ab(hk, K_raw, V_raw)

        K_tilde, Q, g = w._transform_kv_keys(hk, K_raw, update_ema=False)
        assert Q is not None and g is not None
        x = torch.randn(1, 2, 32)
        # Apply P to x explicitly: P x = x + Q diag(g) Q^T x
        xQ = torch.einsum("bgd,dm->bgm", x, Q)
        Px = x + torch.einsum("bgm,gm,dm->bgd", xQ, g, Q)

        # Compute A_tilde @ (P x) vs A_folded @ x
        gram = torch.matmul(K_tilde, K_tilde.transpose(-1, -2))
        ridge = torch.nn.functional.softplus(w.key_ridge_logits[hk].view(1, 1, 1, 1) + w.layer_ridge_deltas[hk]) + w.key_ridge_floor
        scale = torch.exp(w.key_log_scales[hk].view(1, 1, 1, 1) + w.layer_key_scale_deltas[hk])
        A_tilde = torch.linalg.solve(gram + ridge * torch.eye(8).view(1, 1, 8, 8), K_tilde) * scale

        lhs = torch.einsum("bgrd,bgd->bgr", A_folded, x)
        rhs = torch.einsum("bgrd,bgd->bgr", A_tilde, Px)
        self.assertLess((lhs - rhs).abs().max().item(), 1e-4)

        # Verify persistent BF16 size has ZERO extra tensors beyond K_bank + V_raw
        hs = [torch.randn(1, 10, 32) for _ in range(3)]
        mask = torch.ones(1, 10, dtype=torch.long)
        mem = w(hs, mask, prev_memory=None)
        stripped = mem.strip_ephemeral().to(dtype=torch.bfloat16)
        expected_bytes = 2 * (
            (8 * 32 + 32 * 8) * 2 + (4 * 32 + 64 * 4) * 2
        )
        self.assertEqual(stripped.persistent_memory_bytes(), expected_bytes)
        rederived = w.derive_memory_read_views(stripped)
        self.assertEqual(len(rederived.layers), 4)

    def test_atomic_replace_invariants_and_st_gradients(self) -> None:
        torch.manual_seed(2)
        w = _make_tiny_writer(kv_atomic_replace=True, ramp_steps=0)
        w.train()
        hk = w._group_specs[0][0]
        # Force high match on slot (0, 0) <-> cand (0, 0) with different V -> guaranteed hard replace
        K_old = torch.nn.functional.normalize(torch.randn(2, 2, 8, 32), dim=-1)
        k_cand = torch.nn.functional.normalize(torch.randn(2, 2, 8, 32), dim=-1)
        k_cand[:, :, 0] = K_old[:, :, 0]  # identical key -> sim_e = 1.0
        V_old = torch.randn(2, 2, 32, 8)
        v_cand = torch.randn(2, 2, 32, 8)
        v_cand[:, :, :, 0] = -V_old[:, :, :, 0]  # opposite value -> sim_v = -1.0 -> D_ij ~ 1.0
        p_old = torch.full((2, 2, 8), 0.5)
        p_new = torch.full((2, 2, 8), 0.6)
        e_cand = w._project_conflict_keys(hk, k_cand, update_ema=False)

        K_star, V_star, p_old_adj, p_new_adj, R_mat, sim_e, rep_rate = w._atomic_replace_kv(
            hk, K_old, V_old, p_old, k_cand, v_cand, p_new, e_cand
        )
        self.assertGreater(rep_rate, 0.0)
        # Slot 0 replaced in-place with candidate 0 and protected (p=2.0); cand 0 masked (-1.0)
        self.assertLess((V_star[:, :, :, 0] - v_cand[:, :, :, 0]).abs().max().item(), 1e-5)
        self.assertTrue(torch.all(p_old_adj[:, :, 0] == 2.0))
        self.assertTrue(torch.all(p_new_adj[:, :, 0] == -1.0))
        # Unmatched old slots keep exact original p_old (ZERO blanket erase!)
        unmatched = p_old_adj < 1.5
        self.assertTrue(torch.allclose(p_old_adj[unmatched], p_old[unmatched]))

        # Verify gradients flow through Z_st to conflict_k_skip and erase_theta_logits
        loss = K_star.square().mean() + V_star.square().mean()
        loss.backward()
        self.assertIsNotNone(w.conflict_k_skip[hk].weight.grad)
        self.assertGreater(w.conflict_k_skip[hk].weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(w.erase_theta_logits[hk].grad)

    def test_calibration_reduces_unrelated_sim_and_sets_theta(self) -> None:
        torch.manual_seed(3)
        w = _make_tiny_writer(kv_use_ema_centering=True, kv_metric_rank=8, kv_conflict_ema_centering=True, ramp_steps=0)
        w.eval()
        # Synthetic highly anisotropic keys (like Qwen up_proj mean cos ~0.92)
        common_dir = torch.nn.functional.normalize(torch.ones(1, 2, 1, 32), dim=-1)
        k_samples = {}
        for hk, *_ in w._group_specs:
            r = w._group_ranks[hk]
            chunks = [
                torch.nn.functional.normalize(common_dir + 0.06 * torch.randn(4, 2, r, 32), dim=-1)
                for _ in range(8)
            ]
            k_samples[hk] = chunks
        stats = w.calibrate_stage2b_buffers(k_samples)
        for hk in stats:
            self.assertGreater(stats[hk]["mu_k_norm"], 0.85)
            self.assertGreaterEqual(stats[hk]["calibrated_theta"], 0.55)
            self.assertLessEqual(stats[hk]["calibrated_theta"], 0.94)
            # After calibration, centered K_tilde has much lower mean cosine!
            K_a = k_samples[hk][0][:1]
            K_b = k_samples[hk][1][:1]
            raw_cos = torch.matmul(K_a, K_b.transpose(-1, -2)).mean().item()
            Kt_a, _, _ = w._transform_kv_keys(hk, K_a, update_ema=False)
            Kt_b, _, _ = w._transform_kv_keys(hk, K_b, update_ema=False)
            cen_cos = torch.matmul(Kt_a, Kt_b.transpose(-1, -2)).abs().mean().item()
            self.assertLess(cen_cos, raw_cos - 0.3)

    def test_s2b_yaml_configs_and_thin_memory_selection(self) -> None:
        for name in (
            "configs/phase4_s2b_b1_geometry.yaml",
            "configs/phase4_s2b_b2_conflict.yaml",
            "configs/phase4_s2b_b3_atomic.yaml",
            "configs/phase4_s2b_b4_geom_atomic.yaml",
            "configs/phase4_s2b_b5_main.yaml",
        ):
            cfg = load_config(name)
            self.assertTrue(cfg.train.stage2b_mode)
            self.assertTrue(cfg.train.strict_bf16_eval)
            self.assertEqual(cfg.lora.dynamic_rank_by_module["self_attn.v_proj"], 32)
            self.assertEqual(cfg.lora.dynamic_rank_by_module["mlp.up_proj"], 8)

        # Verify select_thin_memory produces exact reduced ranks (4V+1Up) with valid gradients
        w = _make_tiny_writer(ramp_steps=0)
        w.train()
        hs = [torch.randn(1, 10, 32) for _ in range(3)]
        mask = torch.ones(1, 10, dtype=torch.long)
        mem = w(hs, mask, prev_memory=None)
        thin = w.select_thin_memory(mem, r_v=4, r_up=1)
        for lname, st in thin.layers.items():
            expected_r = 4 if "v_proj" in lname else 1
            self.assertEqual(st.A.shape[1], expected_r)
            self.assertEqual(st.B.shape[2], expected_r)
        loss = sum(st.A.square().mean() + st.B.square().mean() for st in thin.layers.values())
        loss.backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in w.importance_out.parameters() if p.grad is not None), 0.0)

    def test_orth_center_and_fp_losses(self) -> None:
        from dcm.data.multi_chunk import MultiChunkEpisode
        from dcm.data.stage2_episodes import Stage2Episode

        dummy_ep = Stage2Episode(episode=MultiChunkEpisode(chunks=["a", "b"], intermediate_qas=[], final_qas=[], source="test"))
        k1 = torch.nn.functional.normalize(torch.ones(1, 8, 32) + 0.05 * torch.randn(1, 8, 32), dim=-1).requires_grad_(True)
        k2 = torch.nn.functional.normalize(torch.ones(1, 8, 32) + 0.05 * torch.randn(1, 8, 32), dim=-1).requires_grad_(True)
        ov, ou, ctr = compute_orth_and_center_loss(
            [{"l0.self_attn.v_proj": k1, "l0.mlp.up_proj": k1}, {"l0.self_attn.v_proj": k2, "l0.mlp.up_proj": k2}],
            [dummy_ep],
            margin_v=0.35,
            margin_up=0.40,
            device=torch.device("cpu"),
        )
        self.assertGreater(ov.item(), 0.1)
        self.assertGreater(ou.item(), 0.1)
        self.assertGreater(ctr.item(), 0.5)

        sim_e = torch.full((1, 8, 8), 0.85, requires_grad=True)
        fp_l, mean_max = compute_fp_erase_loss([(1, {"l0.mlp.up_proj": sim_e})], [dummy_ep], 0.55, torch.device("cpu"))
        self.assertAlmostEqual(fp_l.item(), (0.85 - 0.55) ** 2, places=4)
        self.assertAlmostEqual(mean_max, 0.85, places=4)

    def test_stage2b_curriculum_and_update_phrasings(self) -> None:
        from collections import Counter
        from dcm.data.stage2_episodes import Stage2EpisodeSampler

        class _MockSquad:
            def __init__(self) -> None:
                self.articles = [
                    {
                        "title": f"Topic{i}",
                        "paras": [
                            {
                                "context": f"Topic{i} is a historical benchmark entity founded in 19{10+i} in Sector{i}. " * 4,
                                "qas": [
                                    {
                                        "question": f"When was Topic{i} founded?",
                                        "answer": f"19{10+i}",
                                        "answers": (f"19{10+i}",),
                                        "answer_start": 45,
                                    }
                                ],
                            }
                        ],
                    }
                    for i in range(12)
                ]

        sampler = Stage2EpisodeSampler(_MockSquad(), split="train", seed=42, stage2b_curriculum=True)
        # Check N=8 share rises across curriculum stages (15% -> 30% -> 40%)
        n8_early = sum(1 for _ in range(400) if sampler.sample_curriculum_num_chunks(100) == 8) / 400.0
        n8_late = sum(1 for _ in range(400) if sampler.sample_curriculum_num_chunks(1500) == 8) / 400.0
        self.assertGreater(n8_late, n8_early + 0.15)

        # Check all 4 update phrasings appear and noop has old_answer=None & task_type='update_noop'
        phrasings = Counter()
        for _ in range(120):
            ep = sampler.sample_sequential_update(num_chunks=4)
            spec = ep.update_spec
            assert spec is not None
            ph = spec["phrasing"]
            phrasings[ph] += 1
            if ph == "noop":
                self.assertTrue(spec["is_noop"])
                self.assertEqual(spec["updated_qa"].task_type, "update_noop")
                self.assertIsNone(spec["updated_qa"].old_answer)
            else:
                self.assertFalse(spec["is_noop"])
                self.assertEqual(spec["updated_qa"].task_type, "update_new")
                self.assertIsNotNone(spec["updated_qa"].old_answer)
        for required in ("clean_overwrite", "explicit_correction", "reversed_order", "noop"):
            self.assertGreater(phrasings[required], 5, f"Missing phrasing {required}: {phrasings}")

    def test_multichunk_bptt_no_inplace_ema_error(self) -> None:
        torch.manual_seed(99)
        w = _make_tiny_writer(
            kv_use_ema_centering=True,
            kv_metric_rank=4,
            kv_conflict_ema_centering=True,
            kv_atomic_replace=True,
            ramp_steps=0,
        )
        w.train()
        w.set_center_ramp_factor(0.5)
        w.kv_atomic_temp = 0.15
        mask = torch.ones(2, 8, dtype=torch.long)
        mem = None
        for _ in range(4):
            hs = [torch.randn(2, 8, 32) for _ in range(3)]
            mem = w(hs, mask, prev_memory=mem)
        assert mem is not None
        thin = w.select_thin_memory(mem, r_v=4, r_up=1)
        loss = sum(
            st.A.square().mean() + st.B.square().mean()
            for st in mem.layers.values()
        ) + sum(
            st.A.square().mean() + st.B.square().mean()
            for st in thin.layers.values()
        )
        loss.backward()
        self.assertGreater(
            sum(p.grad.abs().sum().item() for p in w.parameters() if p.grad is not None),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
