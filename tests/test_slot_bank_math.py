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


if __name__ == "__main__":
    unittest.main()
