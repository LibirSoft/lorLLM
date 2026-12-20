"""CPU-only unit tests for lorLLM MoE-LoRA v8 (Zero local GPU!)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dcm.continuous_v7 import FastAdapterBundle, FastWriter4B
from src.dcm.moe_lora_v8 import (
    MoELoRALinear,
    MoEShadowBridge,
    MoEVersionGuard,
    PathDictionaryRouter,
    PrototypeMoERouter,
    bind_moe_route,
    inject_moe_lora,
    unwrap_moe_lora,
)


class TinyMoETransformer(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 24, inter: int = 40, n_layers: int = 6) -> None:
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

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, output_hidden_states: bool = False, use_cache: bool = False):
        h = self.embed(input_ids)
        hs = [h]
        for blk in self.layers:
            h = h + 0.1 * blk.v_proj(h) + 0.1 * blk.down_proj(torch.relu(blk.up_proj(h)))
            hs.append(h)
        logits = self.lm_head(h)

        class _Out:
            pass

        o = _Out()
        o.logits = logits
        o.hidden_states = tuple(hs) if output_hidden_states else None
        return o


class TestMoELoRAV8(unittest.TestCase):
    def test_hard_top1_exclusivity_and_depth_coexistence(self) -> None:
        """Slow bank on last 4 layers (K=4, r=4) coexists cleanly with Fast on last 2 layers (r=2)."""
        torch.manual_seed(0)
        model = TinyMoETransformer(n_layers=6)
        wrapped, specs4 = inject_moe_lora(model, num_experts=4, r_expert=4, alpha_expert=8.0, last_n_layers=4)
        self.assertEqual(len(wrapped), 8)  # last 4 layers x 2 projections

        # Commit non-zero weights to expert 1 ONLY
        for _, m in wrapped:
            na = torch.ones_like(m.slow_A[1]) * 0.2
            nb = torch.ones_like(m.slow_B[1]) * 0.2
            m.commit_expert_atomic(1, na, nb, 1)

        # Build Fast bundle covering ONLY the last 2 layers (layers 4 & 5)
        fast_weights = {}
        for name, m in wrapped:
            if ".4." in name or ".5." in name:
                fast_weights[name] = (
                    torch.ones((1, 2, m.in_features)) * 0.3,
                    torch.ones((1, m.out_features, 2)) * 0.3,
                )
        fb = FastAdapterBundle(weights=fast_weights, scaling=1.0, bundle_id=7)

        x = torch.randint(0, 32, (2, 6))
        bind_moe_route(wrapped, "base")
        y_base = model(x).logits.detach()

        bind_moe_route(wrapped, "slow", expert_idx=0)
        y_slow0 = model(x).logits.detach()
        self.assertTrue(torch.allclose(y_base, y_slow0, atol=1e-5))  # expert 0 still B=0

        bind_moe_route(wrapped, "slow", expert_idx=1, fast_bundle=fb)  # fast_bundle MUST be ignored in slow mode!
        y_slow1 = model(x).logits.detach()
        self.assertFalse(torch.allclose(y_base, y_slow1, atol=1e-4))
        for _, m in wrapped:
            self.assertIsNone(m.fast_active)  # mathematically enforces zero Slow+Fast collision!

        bind_moe_route(wrapped, "fast", expert_idx=1, fast_bundle=fb)
        y_fast = model(x).logits.detach()
        self.assertFalse(torch.allclose(y_base, y_fast, atol=1e-4))
        self.assertFalse(torch.allclose(y_slow1, y_fast, atol=1e-4))

        unwrap_moe_lora(model)
        self.assertTrue(torch.allclose(y_base, model(x).logits.detach(), atol=1e-5))

    def test_zero_oracle_prototype_router_allocation_and_parity_handoff(self) -> None:
        """PrototypeMoERouter allocates 3 distinct domains online without world_id and honors Parity Handoff."""
        torch.manual_seed(1)
        router = PrototypeMoERouter(num_experts=4, allocate_threshold=0.5, min_sim_threshold=0.2, min_margin=0.05)

        # 3 orthogonal synthetic domain vectors with shared boilerplate offset
        boilerplate = torch.ones(32) * 2.0
        d0 = boilerplate + torch.cat([torch.ones(8), torch.zeros(24)])
        d1 = boilerplate + torch.cat([torch.zeros(8), torch.ones(8), torch.zeros(16)])
        d2 = boilerplate + torch.cat([torch.zeros(16), torch.ones(8), torch.zeros(8)])
        unknown = boilerplate + torch.cat([torch.zeros(24), torch.ones(8)])

        k0, _ = router.assign_or_allocate_expert([d0 + 0.02 * torch.randn(32) for _ in range(4)])
        router.mark_expert_consolidated(k0, parity_reached=True)
        k1, _ = router.assign_or_allocate_expert([d1 + 0.02 * torch.randn(32) for _ in range(4)])
        # Simulate k1 NOT YET reaching parity -> Fast must stay serving d1!
        router.mark_expert_consolidated(k1, parity_reached=False)
        router.register_unretired_fast(k1, [d1])
        k2, _ = router.assign_or_allocate_expert([d2 + 0.02 * torch.randn(32) for _ in range(4)])
        router.mark_expert_consolidated(k2, parity_reached=True)

        self.assertEqual(len({k0, k1, k2}), 3)

        # Queries route accurately: d0 -> slow k0, d1 -> fast (unretired parity!), d2 -> slow k2, unknown -> base
        r0 = router.route(d0)
        r1 = router.route(d1, allow_fast=True)
        r1_slow_only = router.route(d1, allow_fast=False)
        r2 = router.route(d2)
        ru = router.route(unknown)

        self.assertEqual((r0.route_mode, r0.expert_idx), ("slow", k0))
        self.assertEqual((r1.route_mode, r1.expert_idx), ("fast", k1))
        self.assertEqual((r1_slow_only.route_mode, r1_slow_only.expert_idx), ("slow", k1))
        self.assertEqual((r2.route_mode, r2.expert_idx), ("slow", k2))
        self.assertEqual(ru.route_mode, "base")

        # Once k1 reaches parity, d1 cleanly hands off to slow k1!
        router.mark_expert_consolidated(k1, parity_reached=True)
        r1_after = router.route(d1, allow_fast=True)
        self.assertEqual((r1_after.route_mode, r1_after.expert_idx), ("slow", k1))

    def test_moe_shadow_bridge_commit_rollback_and_version_guard(self) -> None:
        torch.manual_seed(2)
        model = TinyMoETransformer(n_layers=4)
        wrapped, _ = inject_moe_lora(model, num_experts=2, r_expert=4, alpha_expert=8.0, last_n_layers=2)
        guard = MoEVersionGuard()
        bridge = MoEShadowBridge(wrapped, micro_steps=3, lr=5e-3, kl_weight_new=0.0, kl_weight_replay=0.5)

        ids = torch.randint(0, 32, (2, 8))
        mask = torch.ones_like(ids)
        lbl = ids.clone()
        lbl[:, :3] = -100

        rep = bridge.consolidate_expert(
            model=model,
            expert_idx=0,
            fast_frozen=None,
            new_batches=[(ids, mask, lbl)],
            replay_batches=[],
            val_batches=[(ids, mask, lbl)],
            device=torch.device("cpu"),
            guard=guard,
        )
        self.assertTrue(rep.committed)
        self.assertEqual(rep.new_version, 1)
        self.assertEqual(wrapped[0][1].expert_versions, [1, 0])

        # Verify expert-aware KV-cache guard invalidates on expert switch
        self.assertTrue(guard.check_or_invalidate("slow", 0, 1, 0))
        self.assertFalse(guard.check_or_invalidate("slow", 1, 0, 0))
        self.assertEqual(guard.cache_invalidations, 1)

        # Force norm overflow rollback: live expert 0 weights MUST remain untouched!
        prev_b = wrapped[0][1].slow_B[0].clone()
        strict_bridge = MoEShadowBridge(wrapped, micro_steps=2, lr=5e-3, max_expert_norm=1e-6)
        rep2 = strict_bridge.consolidate_expert(
            model=model, expert_idx=0, fast_frozen=None, new_batches=[(ids, mask, lbl)],
            replay_batches=[], val_batches=[], device=torch.device("cpu"),
        )
        self.assertFalse(rep2.committed)
        self.assertIn("norm_overflow", rep2.reason)
        self.assertTrue(torch.equal(prev_b, wrapped[0][1].slow_B[0]))

    def test_path_dictionary_router(self) -> None:
        pr = PathDictionaryRouter(num_experts=4)
        k_a = pr.assign("Repo: workspace/locked_12/billing/admin.py\nImplement foo")
        k_b = pr.assign("Repo: workspace/locked_13/billing/admin.py\nImplement foo")
        self.assertNotEqual(k_a, k_b)
        pr.mark_committed(k_a)
        self.assertEqual(pr.route("Repo: workspace/locked_12/orders/sdk.py\nDo X").expert_idx, k_a)
        self.assertEqual(pr.route("File: billing/admin.py\nBlind prompt").route_mode, "base")


if __name__ == "__main__":
    unittest.main()
