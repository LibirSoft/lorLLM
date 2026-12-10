"""PyTorch mathematical & invariant tests for Phase 2 Slot-Bank recurrence."""

from __future__ import annotations

import importlib.util
import unittest

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required for slot-bank math tests")
class TestSlotBankMath(unittest.TestCase):
    def test_push_through_equivalence_and_zero_grad_safety(self) -> None:
        import torch
        import torch.nn.functional as F

        torch.manual_seed(7)
        B, G, R, D = 2, 3, 16, 64
        K = F.normalize(torch.randn(B, G, R, D), p=2, dim=-1)
        u = torch.tensor(
            [[1.0, 0.0, 0.85, 0.25, 0.0] + [0.6] * (R - 5)] * G,
            dtype=torch.float32,
        ).unsqueeze(0).expand(B, -1, -1).clone().requires_grad_(True)
        K_req = K.clone().detach().requires_grad_(True)
        ridge = 0.1
        eye = torch.eye(R).view(1, 1, R, R)

        # Push-through formulation: (D G + ridge*I)^{-1} D K
        gram = torch.matmul(K_req, K_req.transpose(-1, -2))
        u_col = u.unsqueeze(-1)
        A_push = torch.linalg.solve(u_col * gram + ridge * eye, u_col * K_req)

        # Verify exact zero row at u_r == 0.
        max_zero_err = float(A_push[:, :, 1, :].abs().max().item())
        self.assertTrue(
            torch.allclose(A_push[:, :, 1, :], torch.zeros_like(A_push[:, :, 1, :]), atol=1e-6),
            f"Expected zero row at u=0, got max abs {max_zero_err}",
        )

        # Verify exact equivalence against sqrt(u) formulation on positive entries.
        sqrt_u = torch.sqrt(u.clamp_min(0.0)).unsqueeze(-1)
        K_tilde = sqrt_u * K_req
        G_tilde = torch.matmul(K_tilde, K_tilde.transpose(-1, -2))
        A_sqrt = sqrt_u * torch.linalg.solve(G_tilde + ridge * eye, K_tilde)
        self.assertTrue(torch.allclose(A_push, A_sqrt, atol=1e-5, rtol=1e-4))

        # Verify zero-NaN finite gradients even when u_r == 0.
        loss = (A_push ** 2).sum()
        loss.backward()
        self.assertIsNotNone(u.grad)
        self.assertTrue(torch.isfinite(u.grad).all().item())
        self.assertTrue(torch.isfinite(K_req.grad).all().item())

    def test_no_cat_router_projection_equivalence_and_warmstart_step0(self) -> None:
        import torch
        import torch.nn.functional as F

        from dcm.config import WriterConfig
        from dcm.dynamic_lora import TargetModuleSpec
        from dcm.memory_writer import DirectKVMemoryWriter

        torch.manual_seed(11)
        B, L, T_c, D = 2, 4, 12, 64
        specs = [
            TargetModuleSpec(
                name=f"model.layers.{i}.self_attn.v_proj",
                layer_idx=i,
                suffix="self_attn.v_proj",
                in_features=D,
                out_features=D,
            )
            for i in range(L)
        ]
        legacy_cfg = WriterConfig(
            writer_type="direct_kv",
            writer_dim=64,
            num_heads=4,
            bidir_chunk_layers=1,
            whitened_keys=True,
            use_input_layernorm=True,
            recurrence_mode="legacy",
            num_write_queries=8,
            per_layer_film=False,
        )
        p2_cfg = WriterConfig(
            writer_type="direct_kv",
            writer_dim=64,
            num_heads=4,
            bidir_chunk_layers=1,
            whitened_keys=True,
            use_input_layernorm=True,
            recurrence_mode="legacy",
            num_write_queries=8,
            per_layer_film=True,
        )
        w1 = DirectKVMemoryWriter(D, L, specs, dynamic_rank=8, dynamic_mode="dynamic_ab", writer_cfg=legacy_cfg)
        w2 = DirectKVMemoryWriter(D, L, specs, dynamic_rank=16, dynamic_mode="dynamic_ab", writer_cfg=p2_cfg)
        # Warm-start w2 from w1 (strict=False)
        w2.load_state_dict(w1.state_dict(), strict=False)

        hs = tuple(torch.randn(B, T_c, D) for _ in range(L + 1))
        mask = torch.ones(B, T_c, dtype=torch.long)

        # Explicit torch.cat check for router_key_proj
        h_in = torch.randn(B, L, T_c, D)
        h_last = torch.randn(B, T_c, D)
        ref = w1.router_key_proj(torch.cat([h_in, h_last.unsqueeze(1).expand(-1, L, -1, -1)], dim=-1))
        opt = F.linear(h_in, w1.router_key_proj.weight[:, :D], w1.router_key_proj.bias) + F.linear(
            h_last, w1.router_key_proj.weight[:, D:], None
        ).unsqueeze(1)
        self.assertTrue(torch.allclose(ref, opt, atol=1e-5))

        # Step-0 warm-start produces bit-close memory tensors.
        w1.eval()
        w2.eval()
        m1 = w1(hs, mask)
        m2 = w2(hs, mask)
        for sp in specs:
            self.assertTrue(torch.allclose(m1.layers[sp.name].A, m2.layers[sp.name].A, atol=1e-5))
            self.assertTrue(torch.allclose(m1.layers[sp.name].B, m2.layers[sp.name].B, atol=1e-5))

    def test_slot_bank_recurrent_multiturn_and_eviction(self) -> None:
        import torch

        from dcm.config import WriterConfig
        from dcm.dynamic_lora import TargetModuleSpec
        from dcm.memory_writer import DirectKVMemoryWriter

        torch.manual_seed(19)
        B, L, T_c, D = 2, 2, 10, 64
        specs = [
            TargetModuleSpec(
                name=f"model.layers.{i}.self_attn.v_proj",
                layer_idx=i,
                suffix="self_attn.v_proj",
                in_features=D,
                out_features=D,
            )
            for i in range(L)
        ]
        cfg = WriterConfig(
            writer_type="direct_kv",
            writer_dim=64,
            num_heads=4,
            bidir_chunk_layers=1,
            whitened_keys=True,
            use_input_layernorm=True,
            recurrence_mode="slot_bank",
            num_write_queries=8,
            per_layer_film=True,
            sparsity_weight=0.005,
        )
        writer = DirectKVMemoryWriter(
            D, L, specs, dynamic_rank=16, dynamic_mode="dynamic_ab", writer_cfg=cfg
        )
        mask = torch.ones(B, T_c, dtype=torch.long)
        mem = None
        for step in range(5):
            hs = tuple(torch.randn(B, T_c, D) for _ in range(L + 1))
            cap = 12 if step % 2 == 0 else 16
            mem = writer(hs, mask, prev_memory=mem, capacity_limit=cap)
            st = mem.layers[specs[0].name]
            self.assertLessEqual(st.A.shape[1], cap)
            self.assertEqual(st.K_bank.shape[1], st.A.shape[1])
            self.assertTrue(torch.isfinite(st.A).all().item())
            self.assertTrue(torch.isfinite(st.B).all().item())

        # Verify end-to-end differentiable backward across 5 sequential updates.
        assert mem is not None and mem.write_sparsity is not None
        loss = sum((st.A ** 2).sum() + (st.B ** 2).sum() for st in mem.layers.values()) + mem.write_sparsity
        loss.backward()
        grads = [p.grad for p in writer.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 0)
        self.assertTrue(all(torch.isfinite(g).all().item() for g in grads))

    def test_checkpoint_context_fn_preserves_multi_memory_gradients(self) -> None:
        import torch
        import torch.nn as nn
        import torch.utils.checkpoint as cp

        from dcm.config import LoRAConfig
        from dcm.dynamic_lora import (
            DynamicLayerState,
            DynamicLoRALinear,
            DynamicLoRAManager,
            DynamicMemoryState,
        )

        torch.manual_seed(13)
        manager = DynamicLoRAManager()
        base = nn.Linear(16, 16, bias=False)
        lora_cfg = LoRAConfig(
            target_modules=["proj"],
            static_rank=0,
            dynamic_rank=4,
            dynamic_alpha=4.0,
            dynamic_mode="dynamic_ab",
        )
        layer = DynamicLoRALinear(base, "layer.0.proj", lora_cfg, manager)

        x_data = torch.randn(2, 5, 16)
        a1_data = torch.randn(2, 4, 16)
        b1_data = torch.randn(2, 16, 4)
        a2_data = torch.randn(2, 4, 16)
        b2_data = torch.randn(2, 16, 4)

        # Reference pass without checkpointing.
        x_ref = x_data.clone().requires_grad_(True)
        A1_ref = a1_data.clone().requires_grad_(True)
        B1_ref = b1_data.clone().requires_grad_(True)
        A2_ref = a2_data.clone().requires_grad_(True)
        B2_ref = b2_data.clone().requires_grad_(True)
        mem1_ref = DynamicMemoryState({"layer.0.proj": DynamicLayerState(B=B1_ref, A=A1_ref)})
        mem2_ref = DynamicMemoryState({"layer.0.proj": DynamicLayerState(B=B2_ref, A=A2_ref)})

        with manager.with_memory(mem1_ref):
            y1_ref = layer(x_ref)
        with manager.with_memory(mem2_ref):
            y2_ref = layer(x_ref)
        loss_ref = (y1_ref ** 2).sum() + 0.5 * (y2_ref ** 2).sum()
        loss_ref.backward()
        ref_grads = [t.grad.clone() for t in (A1_ref, B1_ref, A2_ref, B2_ref)]

        # Checkpointed pass: both contexts exit BEFORE backward().
        x_ckpt = x_data.clone().requires_grad_(True)
        A1_ckpt = a1_data.clone().requires_grad_(True)
        B1_ckpt = b1_data.clone().requires_grad_(True)
        A2_ckpt = a2_data.clone().requires_grad_(True)
        B2_ckpt = b2_data.clone().requires_grad_(True)
        mem1_ckpt = DynamicMemoryState({"layer.0.proj": DynamicLayerState(B=B1_ckpt, A=A1_ckpt)})
        mem2_ckpt = DynamicMemoryState({"layer.0.proj": DynamicLayerState(B=B2_ckpt, A=A2_ckpt)})

        with manager.with_memory(mem1_ckpt):
            y1_c = cp.checkpoint(
                layer,
                x_ckpt,
                use_reentrant=False,
                context_fn=manager.checkpoint_context_fn,
            )
        with manager.with_memory(mem2_ckpt):
            y2_c = cp.checkpoint(
                layer,
                x_ckpt,
                use_reentrant=False,
                context_fn=manager.checkpoint_context_fn,
            )

        self.assertIsNone(manager.memory)
        loss_ckpt = (y1_c ** 2).sum() + 0.5 * (y2_c ** 2).sum()
        loss_ckpt.backward()
        self.assertIsNone(manager.memory)

        for name, ckpt_t, ref_g in zip(
            ("A1", "B1", "A2", "B2"),
            (A1_ckpt, B1_ckpt, A2_ckpt, B2_ckpt),
            ref_grads,
        ):
            self.assertIsNotNone(ckpt_t.grad, f"Missing gradient for {name}")
            self.assertTrue(
                torch.allclose(ckpt_t.grad, ref_g, atol=1e-5, rtol=1e-4),
                f"Gradient mismatch for {name}",
            )

    def test_centered_erase_key_resists_anisotropic_over_erasing(self) -> None:
        import torch

        from dcm.config import WriterConfig
        from dcm.dynamic_lora import TargetModuleSpec
        from dcm.memory_writer import DirectKVMemoryWriter

        torch.manual_seed(29)
        H = 32
        specs = [
            TargetModuleSpec(
                name=f"model.layers.{i}.self_attn.v_proj",
                layer_idx=i,
                suffix="self_attn.v_proj",
                in_features=H,
                out_features=H,
            )
            for i in range(2)
        ]
        writer_cfg = WriterConfig(
            writer_type="direct_kv",
            writer_dim=32,
            num_heads=4,
            num_layers=1,
            bidir_chunk_layers=0,
            whitened_keys=True,
            use_input_layernorm=True,
            recurrence_mode="slot_bank",
            num_write_queries=4,
            per_layer_film=True,
            salience_threshold=0.15,
            erase_theta_init=0.65,
            erase_tau_init=8.0,
            erase_key_dim=64,
            use_intra_dedup=False,
        )
        writer = DirectKVMemoryWriter(
            hidden_size=H,
            num_model_layers=2,
            target_specs=specs,
            dynamic_rank=8,
            dynamic_mode="dynamic_ab",
            writer_cfg=writer_cfg,
        )

        # Construct two distinct chunks sharing a massive common anisotropic cone direction
        # (raw cosine > 0.95 between chunks) to verify centered E_bank prevents over-erasing.
        B, T = 2, 10
        cone = torch.randn(1, 1, H)
        cone = cone / cone.norm(dim=-1, keepdim=True)
        hs1 = [10.0 * cone + 0.4 * torch.randn(B, T, H) for _ in range(3)]
        hs2 = [10.0 * cone + 0.4 * torch.randn(B, T, H) for _ in range(3)]
        mask = torch.ones(B, T, dtype=torch.long)

        m1 = writer(hs1, mask)
        m2 = writer(hs2, mask, prev_memory=m1, capacity_limit=8)

        e1 = m1.layers[specs[0].name].E_bank
        e2 = m2.layers[specs[0].name].E_bank
        self.assertIsNotNone(e1)
        self.assertIsNotNone(e2)
        self.assertEqual(tuple(e2.shape), (B, 8, 64))
        self.assertGreater(m2.mean_usage(), m1.mean_usage() * 1.4)

        loss = sum((st.A ** 2).sum() + (st.B ** 2).sum() for st in m2.layers.values())
        loss.backward()
        ek_grads = [p.grad for p in writer.erase_key_projs.parameters() if p.grad is not None]
        th_grads = [p.grad for p in writer.erase_theta_logits.parameters() if p.grad is not None]
        self.assertGreater(len(ek_grads), 0)
        self.assertGreater(len(th_grads), 0)
        self.assertTrue(all(torch.isfinite(g).all().item() and g.abs().sum().item() > 0 for g in ek_grads))
        self.assertTrue(all(torch.isfinite(g).all().item() and g.abs().sum().item() > 0 for g in th_grads))

    def test_folded_residual_metric_equivalence_and_step0_warmstart(self) -> None:
        import torch
        import torch.nn.functional as F

        from dcm.config import WriterConfig
        from dcm.dynamic_lora import TargetModuleSpec
        from dcm.memory_writer import DirectKVMemoryWriter

        torch.manual_seed(41)
        B, L, T_c, D = 2, 2, 10, 32
        specs = [
            TargetModuleSpec(
                name=f"model.layers.{i}.self_attn.v_proj",
                layer_idx=i,
                suffix="self_attn.v_proj",
                in_features=D,
                out_features=D,
            )
            for i in range(L)
        ]
        base_cfg = WriterConfig(
            writer_type="direct_kv",
            writer_dim=32,
            num_heads=4,
            bidir_chunk_layers=0,
            whitened_keys=True,
            use_input_layernorm=True,
            recurrence_mode="slot_bank",
            num_write_queries=6,
            per_layer_film=True,
            erase_key_dim=16,
            erase_key_value_free=True,
            use_intra_dedup=False,
        )
        v3_cfg = WriterConfig(
            writer_type="direct_kv",
            writer_dim=32,
            num_heads=4,
            bidir_chunk_layers=0,
            whitened_keys=True,
            use_input_layernorm=True,
            recurrence_mode="slot_bank",
            num_write_queries=6,
            per_layer_film=True,
            erase_key_dim=16,
            erase_key_value_free=True,
            folded_key_metric_rank=8,
            decoupled_key_router=True,
            write_budget_target=4.0,
            write_budget_weight=0.02,
            attn_repel_weight=0.02,
            use_intra_dedup=False,
        )
        w_base = DirectKVMemoryWriter(D, L, specs, dynamic_rank=8, dynamic_mode="dynamic_ab", writer_cfg=base_cfg)
        w_v3 = DirectKVMemoryWriter(D, L, specs, dynamic_rank=8, dynamic_mode="dynamic_ab", writer_cfg=v3_cfg)
        w_v3.load_state_dict(w_base.state_dict(), strict=False)
        w_base.eval()
        w_v3.eval()

        hs = tuple(torch.randn(B, T_c, D) for _ in range(L + 1))
        mask = torch.ones(B, T_c, dtype=torch.long)
        m_base = w_base(hs, mask)
        m_v3 = w_v3(hs, mask)
        for sp in specs:
            self.assertTrue(torch.allclose(m_base.layers[sp.name].A, m_v3.layers[sp.name].A, atol=1e-5))
            self.assertTrue(torch.allclose(m_base.layers[sp.name].B, m_v3.layers[sp.name].B, atol=1e-5))

        # Verify algebraic equivalence A_folded @ x == A_tilde @ (P_l @ x) * exp(scale) when gains != 0
        with torch.no_grad():
            for p in w_v3.key_metric_gains.values():
                p.fill_(0.35)
        m_v3_non0 = w_v3(hs, mask)
        hk = "self_attn__v_proj__32x32".replace("__v_proj", ".v_proj").replace(".", "__")
        u_hat = F.normalize(w_v3.key_metric_u[hk], p=2, dim=0, eps=1e-6)
        v_hat = F.normalize(w_v3.key_metric_v[hk], p=2, dim=0, eps=1e-6)
        g = 3.0 * torch.tanh(w_v3.key_metric_gains[hk])
        for l_idx, sp in enumerate(specs):
            P_l = torch.eye(D) + (u_hat * g[l_idx].unsqueeze(0)) @ v_hat.transpose(0, 1)
            frob_sq_ratio = float((P_l ** 2).sum().item()) / float(D)
            P_hat = P_l / (frob_sq_ratio ** 0.5)
            self.assertAlmostEqual(float((P_hat ** 2).sum().item()) / float(D), 1.0, places=5)
            # Reconstruct folded A_l directly from stored K_bank/usage and check exact match on random x
            st = m_v3_non0.layers[sp.name]
            K_b = st.K_bank
            gram = torch.matmul(K_b, K_b.transpose(-1, -2))
            u_col = st.usage.unsqueeze(-1)
            ridge = F.softplus(w_v3.key_ridge_logits[hk] + w_v3.layer_ridge_deltas[hk][0, l_idx]) + 0.02
            A_tilde = torch.linalg.solve(u_col * gram + ridge * torch.eye(K_b.shape[1]), u_col * K_b)
            scale = torch.exp(w_v3.key_log_scales[hk] + w_v3.layer_key_scale_deltas[hk][0, l_idx])
            x_probe = torch.randn(B, 4, D)
            out_folded = torch.einsum("bti,bri->btr", x_probe, st.A)
            out_ref = torch.einsum("bti,bri->btr", x_probe @ P_hat.transpose(0, 1), A_tilde) * scale
            self.assertTrue(torch.allclose(out_folded, out_ref, atol=1e-4, rtol=1e-4))

    def test_v3_aux_losses_value_free_ebank_and_confidence_kd(self) -> None:
        import torch

        from dcm.config import WriterConfig
        from dcm.dynamic_lora import TargetModuleSpec
        from dcm.losses import compute_distillation_loss_from_topk
        from dcm.memory_writer import DirectKVMemoryWriter

        torch.manual_seed(53)
        B, L, T_c, D = 2, 2, 8, 32
        specs = [
            TargetModuleSpec(
                name=f"model.layers.{i}.self_attn.v_proj",
                layer_idx=i,
                suffix="self_attn.v_proj",
                in_features=D,
                out_features=D,
            )
            for i in range(L)
        ]
        cfg = WriterConfig(
            writer_type="direct_kv",
            writer_dim=32,
            num_heads=4,
            bidir_chunk_layers=0,
            whitened_keys=True,
            use_input_layernorm=True,
            recurrence_mode="slot_bank",
            num_write_queries=4,
            per_layer_film=True,
            gate_init_bias=0.0,
            erase_key_dim=16,
            erase_key_value_free=True,
            folded_key_metric_rank=8,
            decoupled_key_router=True,
            write_budget_target=4.0,
            write_budget_weight=0.02,
            attn_repel_weight=0.02,
            use_intra_dedup=False,
        )
        writer = DirectKVMemoryWriter(D, L, specs, dynamic_rank=8, dynamic_mode="dynamic_ab", writer_cfg=cfg)
        mask = torch.ones(B, T_c, dtype=torch.long)
        hs = tuple(torch.randn(B, T_c, D) for _ in range(L + 1))
        m1 = writer(hs, mask)
        self.assertIsNotNone(m1.write_budget_loss)
        self.assertIsNotNone(m1.attn_repel_loss)
        # 4 queries with threshold=0.15 -> w_cand.sum() < 4.0 -> hinge loss is exactly 0
        self.assertAlmostEqual(float(m1.write_budget_loss.item()), 0.0, places=6)

        m2 = writer(tuple(torch.randn(B, T_c, D) for _ in range(L + 1)), mask, prev_memory=m1, capacity_limit=8)
        loss = (
            sum((st.A ** 2).sum() + (st.B ** 2).sum() for st in m2.layers.values())
            + m2.write_budget_loss
            + m2.attn_repel_loss
        )
        loss.backward()
        for attr in ("key_metric_u", "key_metric_v", "key_metric_gains", "erase_key_in_norms"):
            params = list(getattr(writer, attr).parameters())
            self.assertGreater(len(params), 0)
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params))
        for p in writer.key_router_v_proj.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all().item())

        # Verify confidence_gated_kd zeros out wrong-teacher KL tokens.
        s_logits = torch.randn(2, 4, 16, requires_grad=True)
        labels = torch.tensor([[-100, 3, 5, 7], [-100, 2, 4, 6]])
        # Force top-0 teacher index != target for every valid token
        wrong_idx = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]], dtype=torch.long)
        t_vals = torch.tensor([[5.0, 1.0]] * 6)
        tgts = labels[:, 1:].reshape(-1)
        _, stats = compute_distillation_loss_from_topk(
            s_logits, labels, t_vals, wrong_idx, tgts, lambda_kd=1.0, lambda_lm=1.0, confidence_gated_kd=True
        )
        self.assertAlmostEqual(stats["kd_loss"], 0.0, places=6)
        self.assertAlmostEqual(stats["kd_keep_ratio"], 0.0, places=6)

    def test_v4_topk_capacity_losses_router_temps_and_v3_warmstart(self) -> None:
        import torch

        from dcm.config import WriterConfig
        from dcm.dynamic_lora import TargetModuleSpec
        from dcm.memory_writer import DirectKVMemoryWriter

        torch.manual_seed(61)
        B, L, T_c, D = 2, 2, 12, 32
        specs = [
            TargetModuleSpec(
                name=f"model.layers.{i}.self_attn.v_proj",
                layer_idx=i,
                suffix="self_attn.v_proj",
                in_features=D,
                out_features=D,
            )
            for i in range(L)
        ]
        v3_cfg = WriterConfig(
            writer_type="direct_kv",
            writer_dim=32,
            num_heads=4,
            bidir_chunk_layers=0,
            whitened_keys=True,
            use_input_layernorm=True,
            recurrence_mode="slot_bank",
            num_write_queries=32,
            per_layer_film=True,
            gate_init_bias=0.0,
            erase_key_dim=16,
            erase_key_value_free=True,
            folded_key_metric_rank=8,
            decoupled_key_router=True,
            use_intra_dedup=False,
        )
        v4_cfg = WriterConfig(
            writer_type="direct_kv",
            writer_dim=32,
            num_heads=4,
            bidir_chunk_layers=0,
            whitened_keys=True,
            use_input_layernorm=True,
            recurrence_mode="slot_bank",
            num_write_queries=32,
            chunk_write_topk=12,
            per_layer_film=True,
            gate_init_bias=1.0,
            erase_key_dim=16,
            erase_key_value_free=True,
            folded_key_metric_rank=8,
            key_metric_gain_init_std=0.05,
            decoupled_key_router=True,
            learnable_router_temp=True,
            router_temp_init=2.0,
            attn_repel_weight=0.05,
            attn_repel_normalized=True,
            key_orth_weight=0.15,
            key_orth_margin=0.25,
            key_attn_entropy_weight=0.015,
            gate_bimodal_weight=0.02,
            key_ridge_floor=0.01,
            use_intra_dedup=False,
        )
        w_v3 = DirectKVMemoryWriter(
            D, L, specs, dynamic_rank=64, dynamic_mode="dynamic_ab", writer_cfg=v3_cfg
        )
        w_v4 = DirectKVMemoryWriter(
            D, L, specs, dynamic_rank=96, dynamic_mode="dynamic_ab", writer_cfg=v4_cfg
        )
        # Verify v3 -> v4 warmstart has zero shape mismatches and zero unexpected keys.
        v3_sd = w_v3.state_dict()
        v4_sd = w_v4.state_dict()
        for k, v in v3_sd.items():
            self.assertIn(k, v4_sd)
            self.assertEqual(v4_sd[k].shape, v.shape)
        incompat = w_v4.load_state_dict(v3_sd, strict=False)
        self.assertEqual(incompat.unexpected_keys, [])
        self.assertEqual(
            sorted(incompat.missing_keys), ["key_router_log_temp", "router_log_temp"]
        )

        # Verify non-zero init gains work on fresh v4 writer.
        w_fresh = DirectKVMemoryWriter(
            D, L, specs, dynamic_rank=96, dynamic_mode="dynamic_ab", writer_cfg=v4_cfg
        )
        self.assertGreater(
            float(w_fresh.key_metric_gains["self_attn__v_proj__32x32"].abs().sum().item()),
            0.0,
        )

        # Verify chunk_write_topk=12 keeps <= 12 slots after 1 chunk, <= 48 after 4, <= 96 after 8.
        mask = torch.ones(B, T_c, dtype=torch.long)
        mem = None
        for step_idx in range(1, 9):
            hs = tuple(torch.randn(B, T_c, D) for _ in range(L + 1))
            mem = w_fresh(hs, mask, prev_memory=mem, capacity_limit=96)
            r_slots = mem.layers[specs[0].name].K_bank.shape[1]
            if step_idx == 1:
                self.assertLessEqual(r_slots, 12)
            elif step_idx == 4:
                self.assertLessEqual(r_slots, 48)
            elif step_idx == 8:
                self.assertLessEqual(r_slots, 96)

        assert mem is not None
        for loss_attr in (
            "attn_repel_loss",
            "key_orth_loss",
            "key_attn_entropy_loss",
            "gate_bimodal_loss",
        ):
            t_val = getattr(mem, loss_attr)
            self.assertIsNotNone(t_val, f"Missing {loss_attr}")
            self.assertTrue(torch.isfinite(t_val).all().item())

        total = (
            sum((st.A ** 2).sum() + (st.B ** 2).sum() for st in mem.layers.values())
            + mem.attn_repel_loss
            + mem.key_orth_loss
            + mem.key_attn_entropy_loss
            + mem.gate_bimodal_loss
        )
        total.backward()
        for attr in ("key_metric_u", "key_metric_v", "key_metric_gains"):
            params = list(getattr(w_fresh, attr).parameters())
            self.assertTrue(
                all(
                    p.grad is not None
                    and torch.isfinite(p.grad).all().item()
                    and p.grad.abs().sum().item() > 0.0
                    for p in params
                ),
                f"Zero/missing grad for {attr}",
            )
        # On a fresh writer key_router_*_proj are zero-init so q_key_delta=0 at step 0;
        # router_log_temp gets immediate gradient, and key_router_log_temp gets gradient
        # as soon as key_router_*_proj are non-zero (step 1+ or v3 warmstart).
        self.assertIsNotNone(w_fresh.router_log_temp)
        self.assertIsNotNone(w_fresh.router_log_temp.grad)
        self.assertTrue(torch.isfinite(w_fresh.router_log_temp.grad).all().item())
        self.assertGreater(float(w_fresh.router_log_temp.grad.abs().sum().item()), 0.0)
        self.assertIsNotNone(w_fresh.key_router_log_temp)
        self.assertIsNotNone(w_fresh.key_router_log_temp.grad)
        self.assertTrue(torch.isfinite(w_fresh.key_router_log_temp.grad).all().item())

        with torch.no_grad():
            w_fresh.key_router_q_proj.weight.normal_(std=0.1)
        w_fresh.zero_grad()
        m_warm = w_fresh(
            tuple(torch.randn(B, T_c, D) for _ in range(L + 1)), mask
        )
        warm_loss = (
            sum((st.A ** 2).sum() + (st.B ** 2).sum() for st in m_warm.layers.values())
            + m_warm.key_attn_entropy_loss
        )
        warm_loss.backward()
        self.assertGreater(
            float(w_fresh.key_router_log_temp.grad.abs().sum().item()), 0.0
        )

    def test_v5_dual_target_vproj_and_mlp_up_proj_and_warmstart(self) -> None:
        import torch

        from dcm.config import WriterConfig
        from dcm.dynamic_lora import TargetModuleSpec
        from dcm.memory_writer import DirectKVMemoryWriter

        torch.manual_seed(73)
        B, L, T_c, D = 2, 2, 10, 16
        specs: list[TargetModuleSpec] = []
        for i in range(L):
            specs.append(
                TargetModuleSpec(
                    name=f"model.layers.{i}.self_attn.v_proj",
                    layer_idx=i,
                    suffix="self_attn.v_proj",
                    in_features=D,
                    out_features=D,
                )
            )
            specs.append(
                TargetModuleSpec(
                    name=f"model.layers.{i}.mlp.up_proj",
                    layer_idx=i,
                    suffix="mlp.up_proj",
                    in_features=D,
                    out_features=D * 3,
                )
            )

        v5_cfg = WriterConfig(
            writer_type="direct_kv",
            writer_dim=16,
            num_heads=4,
            bidir_chunk_layers=0,
            whitened_keys=True,
            use_input_layernorm=True,
            recurrence_mode="slot_bank",
            num_write_queries=16,
            chunk_write_topk=12,
            per_layer_film=True,
            gate_init_bias=1.0,
            erase_key_dim=8,
            erase_key_value_free=True,
            folded_key_metric_rank=4,
            key_metric_gain_init_std=0.05,
            decoupled_key_router=True,
            learnable_router_temp=True,
            router_temp_init=2.0,
            attn_repel_weight=0.06,
            attn_repel_normalized=True,
            key_orth_weight=0.25,
            key_orth_margin=0.20,
            key_attn_entropy_weight=0.025,
            gate_bimodal_weight=0.025,
            key_ridge_floor=0.01,
            use_intra_dedup=False,
        )
        writer = DirectKVMemoryWriter(
            D, L, specs, dynamic_rank=128, dynamic_mode="dynamic_ab", writer_cfg=v5_cfg
        )
        hs = tuple(torch.randn(B, T_c, D) for _ in range(L + 1))
        mask = torch.ones(B, T_c, dtype=torch.long)

        # Verify target_inputs is actually used for mlp.up_proj instead of hidden_states[l].
        mlp_targets_a = {
            f"model.layers.{i}.mlp.up_proj": torch.randn(B, T_c, D) for i in range(L)
        }
        mlp_targets_b = {
            f"model.layers.{i}.mlp.up_proj": torch.randn(B, T_c, D) * 3.0
            for i in range(L)
        }
        mem_a = writer(hs, mask, target_inputs=mlp_targets_a)
        mem_b = writer(hs, mask, target_inputs=mlp_targets_b)

        mlp_name0 = "model.layers.0.mlp.up_proj"
        v_name0 = "model.layers.0.self_attn.v_proj"
        self.assertEqual(mem_a.layers[mlp_name0].B.shape, (B, D * 3, 12))
        self.assertEqual(mem_a.layers[mlp_name0].A.shape, (B, 12, D))
        self.assertFalse(
            torch.allclose(mem_a.layers[mlp_name0].K_bank, mem_b.layers[mlp_name0].K_bank)
        )
        self.assertTrue(
            torch.allclose(mem_a.layers[v_name0].K_bank, mem_b.layers[v_name0].K_bank)
        )

        # Verify gradients flow through both self_attn.v_proj and mlp.up_proj parameter groups.
        loss = (
            sum((st.A ** 2).sum() + (st.B ** 2).sum() for st in mem_a.layers.values())
            + mem_a.key_orth_loss
            + mem_a.attn_repel_loss
            + mem_a.key_attn_entropy_loss
            + mem_a.gate_bimodal_loss
        )
        loss.backward()
        v_hk = "self_attn__v_proj__16x16"
        mlp_hk = "mlp__up_proj__16x48"
        for hk in (v_hk, mlp_hk):
            for p_dict_name in ("val_mlps", "b_gates", "key_mlps", "key_metric_gains"):
                mod_or_p = getattr(writer, p_dict_name)[hk]
                params = (
                    list(mod_or_p.parameters())
                    if isinstance(mod_or_p, torch.nn.Module)
                    else [mod_or_p]
                )
                self.assertTrue(
                    all(
                        p.grad is not None and torch.isfinite(p.grad).all().item()
                        for p in params
                    ),
                    f"Non-finite/None grad for {p_dict_name}[{hk}]",
                )
                self.assertTrue(
                    any(float(p.grad.abs().sum().item()) > 0.0 for p in params),
                    f"All-zero grad for {p_dict_name}[{hk}]",
                )

    def test_v6_deadzone_erase_span_conv_budget_and_tail_weights(self) -> None:
        import math
        import torch

        from dcm.config import WriterConfig
        from dcm.dynamic_lora import TargetModuleSpec
        from dcm.losses import compute_distillation_loss_from_topk
        from dcm.memory_writer import DirectKVMemoryWriter

        torch.manual_seed(77)
        B, T_c, D, L = 2, 10, 16, 2
        specs = [
            TargetModuleSpec(
                name=f"model.layers.{i}.self_attn.v_proj",
                layer_idx=i,
                suffix="self_attn.v_proj",
                in_features=D,
                out_features=D,
            )
            for i in range(L)
        ]

        # (a) val_span_conv zero-init preserves step-0 output bit-for-bit.
        base_cfg = WriterConfig(
            writer_type="direct_kv",
            writer_dim=16,
            num_heads=4,
            bidir_chunk_layers=0,
            whitened_keys=True,
            recurrence_mode="slot_bank",
            num_write_queries=8,
            chunk_write_topk=4,
            erase_key_dim=8,
            erase_key_value_free=True,
            erase_theta_init=0.78,
            erase_tau_init=14.0,
            erase_deadzone_margin=0.12,
            erase_use_projected_keys=True,
            erase_collateral_weight=0.04,
            write_budget_pre_topk=True,
            write_budget_target=3.0,
            write_budget_weight=0.03,
            distractor_gate_weight=0.15,
            folded_key_metric_rank=4,
            decoupled_key_router=True,
            val_span_conv_kernel=0,
        )
        span_cfg = WriterConfig(
            **{**base_cfg.__dict__, "val_span_conv_kernel": 5}
        )
        w_no_conv = DirectKVMemoryWriter(D, L, specs, dynamic_rank=32, dynamic_mode="dynamic_ab", writer_cfg=base_cfg)
        w_with_conv = DirectKVMemoryWriter(D, L, specs, dynamic_rank=32, dynamic_mode="dynamic_ab", writer_cfg=span_cfg)
        w_with_conv.load_state_dict(w_no_conv.state_dict(), strict=False)

        hs = tuple(torch.randn(B, T_c, D) for _ in range(L + 1))
        mask = torch.ones(B, T_c, dtype=torch.long)
        is_dist = torch.tensor([True, False], dtype=torch.bool)
        mem0 = w_no_conv(hs, mask, is_pure_distractor=is_dist)
        mem1 = w_with_conv(hs, mask, is_pure_distractor=is_dist)
        self.assertTrue(torch.allclose(mem0.layers[specs[0].name].B, mem1.layers[specs[0].name].B, atol=1e-6))

        # (b) Dead-zone erase yields exact 0.0 for sim <= theta - margin.
        theta = torch.tensor(0.78)
        tau = torch.tensor(14.0)
        sims = torch.tensor([0.20, 0.50, 0.65, 0.78, 0.90])
        gated = w_with_conv._deadzone_erase_gate(sims, theta, tau)
        self.assertEqual(float(gated[0].item()), 0.0)
        self.assertEqual(float(gated[1].item()), 0.0)
        self.assertEqual(float(gated[2].item()), 0.0)
        self.assertGreater(float(gated[3].item()), 0.3)
        self.assertGreater(float(gated[4].item()), 0.8)

        # (c) Second step produces finite & differentiable v6 losses (budget, distractor, collateral).
        hs2 = tuple(torch.randn(B, T_c, D) for _ in range(L + 1))
        mem2 = w_with_conv(hs2, mask, prev_memory=mem1, is_pure_distractor=torch.tensor([False, True]))
        for t in (mem2.write_budget_loss, mem2.distractor_gate_loss, mem2.erase_collateral_loss):
            self.assertIsNotNone(t)
            self.assertTrue(torch.isfinite(t).all().item())
        loss = (
            sum((st.A ** 2).sum() + (st.B ** 2).sum() for st in mem2.layers.values())
            + mem2.write_budget_loss
            + mem2.distractor_gate_loss
            + mem2.erase_collateral_loss
        )
        loss.backward()
        self.assertTrue(
            all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in w_with_conv.parameters() if p.grad is not None)
        )

        # (d) tail_token_weight / eos_token_weight upweight continuation tokens cleanly.
        V, eos_id = 12, 11
        logits = torch.randn(1, 6, V, requires_grad=True)
        labels = torch.tensor([[-100, -100, 3, 4, 5, eos_id]], dtype=torch.long)
        t_vals = torch.randn(4, 4)
        t_idx = torch.randint(0, V, (4, 4))
        t_tgt = torch.tensor([3, 4, 5, eos_id], dtype=torch.long)
        l_tail, _ = compute_distillation_loss_from_topk(
            logits, labels, t_vals, t_idx, t_tgt,
            tail_token_weight=2.0, eos_token_weight=0.5, eos_token_id=eos_id,
        )
        l_tail.backward()
        g_norm_tok1 = float(logits.grad[0, 1].abs().sum().item())
        g_norm_tok2 = float(logits.grad[0, 2].abs().sum().item())
        g_norm_eos = float(logits.grad[0, 4].abs().sum().item())
        self.assertGreater(g_norm_tok1, 0.0)
        self.assertGreater(g_norm_tok2, 0.0)
        self.assertGreater(g_norm_eos, 0.0)

    def test_phase3_v2_leaky_gate_min_write_and_detached_collateral_grad(self) -> None:
        import torch

        from dcm.config import WriterConfig
        from dcm.dynamic_lora import TargetModuleSpec
        from dcm.memory_writer import DirectKVMemoryWriter

        torch.manual_seed(77)
        B, L, T_c, D = 2, 2, 8, 32
        specs = [
            TargetModuleSpec(
                name=f"model.layers.{i}.self_attn.v_proj",
                layer_idx=i,
                suffix="self_attn.v_proj",
                in_features=D,
                out_features=D,
            )
            for i in range(L)
        ]
        # Force all gates deeply below salience_threshold via gate_init_bias=-4.0 (w_raw ~ 0.018 < 0.05).
        cfg = WriterConfig(
            writer_type="direct_kv",
            writer_dim=32,
            num_heads=4,
            bidir_chunk_layers=0,
            whitened_keys=True,
            use_input_layernorm=True,
            recurrence_mode="slot_bank",
            num_write_queries=8,
            chunk_write_topk=6,
            per_layer_film=True,
            gate_init_bias=-4.0,
            salience_threshold=0.05,
            gate_leaky_slope=0.05,
            min_write_target=4.0,
            min_write_weight=0.05,
            erase_key_dim=16,
            erase_key_value_free=True,
            erase_collateral_weight=0.03,
            erase_deadzone_margin=0.08,
            use_intra_dedup=False,
        )
        writer = DirectKVMemoryWriter(D, L, specs, dynamic_rank=16, dynamic_mode="dynamic_ab", writer_cfg=cfg)
        writer.train()
        mask = torch.ones(B, T_c, dtype=torch.long)

        # (1) Forward w_hat == 0 below threshold -> usage == 0, YET min_write_loss passes positive gradient to b_gates!
        hs1 = tuple(torch.randn(B, T_c, D) for _ in range(L + 1))
        m1 = writer(hs1, mask, is_pure_distractor=torch.tensor([False, False]))
        self.assertIsNotNone(m1.min_write_loss)
        self.assertAlmostEqual(m1.mean_usage(), 0.0, places=6)
        writer.zero_grad(set_to_none=True)
        m1.min_write_loss.backward()
        b_gate_grad = writer.b_gates["self_attn__v_proj__32x32"].bias.grad
        self.assertIsNotNone(b_gate_grad)
        self.assertGreater(float(b_gate_grad.abs().item()), 1e-5)

        # (2) Detached erase_collateral_loss gives ZERO gradient to b_gates while still updating erase_theta_logits!
        with torch.no_grad():
            writer.b_gates["self_attn__v_proj__32x32"].bias.fill_(1.0)
        m_prev = writer(hs1, mask)
        hs2 = tuple(torch.randn(B, T_c, D) for _ in range(L + 1))
        m2 = writer(hs2, mask, prev_memory=m_prev.detach())
        writer.zero_grad(set_to_none=True)
        m2.erase_collateral_loss.backward()
        collat_gate_grad = writer.b_gates["self_attn__v_proj__32x32"].bias.grad
        self.assertTrue(collat_gate_grad is None or float(collat_gate_grad.abs().item()) == 0.0)


if __name__ == "__main__":
    unittest.main()
