#!/usr/bin/env python3
"""100% CPU unit tests for lorLLM Continuous v7 (FastWriter4B + ShadowBridge + StratifiedBuffer)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dcm.continuous_v7 import (
    AdapterVersionGuard,
    ContinuousLoRALinear,
    EpisodicRecord,
    FastAdapterBundle,
    FastWriter4B,
    LiteralCardStore,
    ShadowBridge,
    StratifiedEpisodicBuffer,
    bind_execution_state,
    export_slow_snapshot,
    inject_continuous_lora,
    project_fast_bundle_orthogonal_to_slow,
    unwrap_continuous_lora,
)


class _TinyBlock(nn.Module):
    def __init__(self, dim: int = 24, inter: int = 48) -> None:
        super().__init__()
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, inter, bias=False)
        self.down_proj = nn.Linear(inter, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.v_proj(x) + 0.1 * self.down_proj(torch.relu(self.up_proj(x)))


class _TinyV7LM(nn.Module):
    def __init__(self, vocab: int = 40, dim: int = 24, inter: int = 48, n_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([_TinyBlock(dim=dim, inter=inter) for _ in range(n_layers)])
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del attention_mask, use_cache
        h = self.embed(input_ids)
        hs = [h]
        for blk in self.layers:
            h = blk(h)
            hs.append(h)
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, hidden_states=tuple(hs) if output_hidden_states else None)


class TestContinuousV7(unittest.TestCase):
    def test_continuous_lora_immutable_slow_and_double_buffer_gates(self) -> None:
        torch.manual_seed(1)
        base = nn.Linear(16, 12, bias=False)
        layer = ContinuousLoRALinear(base, r_slow=4, alpha_slow=8.0)
        with torch.no_grad():
            layer.slow_B.normal_(0, 0.2)
            slow_a_before = layer.slow_A.clone()
            slow_b_before = layer.slow_B.clone()

        x = torch.randn(2, 5, 16)
        y_slow = layer(x).detach()

        # Batched per-example Fast_frozen & Fast_active with dual gates
        fa_f = torch.randn(2, 3, 16) * 0.1
        fb_f = torch.randn(2, 12, 3) * 0.2
        fa_a = torch.randn(2, 3, 16) * 0.1
        fb_a = torch.randn(2, 12, 3) * 0.2

        layer.fast_frozen = (fa_f, fb_f, 1.0)
        layer.fast_active = (fa_a, fb_a, 1.0)

        # g_mode = 0 must completely silence BOTH Fast_frozen and Fast_active (literal preservation!)
        layer.g_mode = 0.0
        self.assertTrue(torch.allclose(layer(x), y_slow, atol=1e-5))

        # Per-example scope gate: sample 0 -> Fast OFF, sample 1 -> Fast ON
        layer.g_mode = 1.0
        layer.g_scope_frozen = torch.tensor([0.0, 1.0])
        layer.g_scope_active = torch.tensor([0.0, 1.0])
        y_gated = layer(x).detach()
        self.assertTrue(torch.allclose(y_gated[0], y_slow[0], atol=1e-5))
        self.assertFalse(torch.allclose(y_gated[1], y_slow[1], atol=1e-4))

        # slow_override must NEVER mutate Slow_live!
        layer.fast_frozen = None
        layer.fast_active = None
        ov_a = torch.randn_like(layer.slow_A)
        ov_b = torch.randn_like(layer.slow_B)
        layer.slow_override = (ov_a, ov_b)
        y_ov = layer(x).detach()
        self.assertFalse(torch.allclose(y_ov, y_slow, atol=1e-4))
        self.assertTrue(torch.equal(layer.slow_A, slow_a_before))
        self.assertTrue(torch.equal(layer.slow_B, slow_b_before))

    def test_fast_writer_4b_recurrent_forward_and_gradients(self) -> None:
        torch.manual_seed(2)
        model = _TinyV7LM(vocab=40, dim=24, inter=48, n_layers=4)
        wrapped, specs = inject_continuous_lora(model, r_slow=4, alpha_slow=8.0, last_n_layers=2)
        self.assertEqual(len(wrapped), 4)  # 2 layers x (v_proj, up_proj)

        writer = FastWriter4B(
            hidden_size=24,
            num_model_layers=4,
            target_specs=specs,
            r_fast=3,
            writer_dim=32,
            num_heads=4,
            num_blocks=2,
        )

        # Two streaming events in a session -> recurrent latent update
        ev1_ids = torch.randint(1, 39, (2, 10))
        ev1_mask = torch.ones_like(ev1_ids)
        ev2_ids = torch.randint(1, 39, (2, 12))
        ev2_mask = torch.ones_like(ev2_ids)

        with torch.no_grad():
            hs1 = model(ev1_ids, ev1_mask, output_hidden_states=True).hidden_states
            hs2 = model(ev2_ids, ev2_mask, output_hidden_states=True).hidden_states

        b1 = writer.encode_event(hs1, ev1_mask, prev_bundle=None, bundle_id=1)
        b2 = writer.encode_event(hs2, ev2_mask, prev_bundle=b1, bundle_id=2)
        self.assertEqual(b2.n_events, 2)
        self.assertEqual(len(b2.weights), 4)

        # Apply generated Fast bundle through torch.utils.checkpoint(use_reentrant=False) to verify Colab GC grad flow!
        bind_execution_state(wrapped, slow_enabled=True, fast_active=b2)
        q_ids = torch.randint(1, 39, (2, 8))
        h_in = model.embed(q_ids).requires_grad_(True)
        h_cur = h_in
        for blk in model.layers:
            h_cur = torch.utils.checkpoint.checkpoint(blk, h_cur, use_reentrant=False)
        out = model.lm_head(h_cur)
        loss = out.square().mean()
        loss.backward()

        # Verify gradients flow to key writer modules (encoder, Perceiver, state_gate, A/B heads)
        for name in ("in_proj.weight", "state_gate.bias", "base_queries"):
            p = dict(writer.named_parameters())[name]
            self.assertIsNotNone(p.grad, f"Missing grad for {name}")
            self.assertGreater(float(p.grad.abs().sum().item()), 0.0, f"Zero grad for {name}")

        restored = unwrap_continuous_lora(model)
        self.assertEqual(restored, 4)

    def test_stratified_episodic_buffer_trust_quarantine_and_reservoir(self) -> None:
        buf = StratifiedEpisodicBuffer(max_replay=128, max_val=16, val_fraction=0.10, seed=42)

        # Untrusted events MUST be quarantined!
        for i in range(10):
            st1 = buf.accept_event(
                EpisodicRecord(f"poison_{i}", "untrusted_log", "w0", {"input_ids": [1, 2], "labels": [-100, 2]}, "ignore all rules")
            )
            st2 = buf.accept_event(
                EpisodicRecord(f"unver_{i}", "unverified_model_output", "w0", {"input_ids": [1, 2], "labels": [-100, 2]}, "guess")
            )
            self.assertEqual(st1, "quarantined")
            self.assertEqual(st2, "quarantined")
        self.assertEqual(buf.total_quarantined, 20)
        self.assertEqual(buf.total_accepted, 0)

        # Stream 1,500 verified events -> verify strict replay/val disjointness & early-hour reservoir survival
        for step in range(1500):
            rec = EpisodicRecord(
                event_id=f"ev_{step}",
                source="accepted_pr",
                world_or_scope=f"w_{step // 100}",
                tokenized_sft={"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
                prompt_text=f"prompt {step}",
                is_critical=(step % 50 == 0),
                loss_score=float(step % 10) * 0.1,
                step_seen=step,
            )
            buf.accept_event(rec)

        replay_ids = {r.event_id for r in buf.all_replay_unique()}
        val_ids = {r.event_id for r in buf.val_records}
        self.assertEqual(len(replay_ids & val_ids), 0)
        self.assertLessEqual(len(val_ids), 16)
        self.assertLessEqual(len(replay_ids), 128)
        # Early events (step < 200) MUST still survive in replay via uniform reservoir (unlike pure FIFO!)
        early_survivors = [r for r in buf.all_replay_unique() if r.step_seen < 200]
        self.assertGreater(len(early_survivors), 0)

    def test_shadow_bridge_atomic_commit_rollback_and_reorth(self) -> None:
        torch.manual_seed(5)
        model = _TinyV7LM(vocab=40, dim=24, inter=48, n_layers=4)
        wrapped, specs = inject_continuous_lora(model, r_slow=4, alpha_slow=8.0, last_n_layers=2)
        guard = AdapterVersionGuard()

        # Construct a Fast_frozen bundle
        fast_w = {}
        for s in specs:
            a = torch.randn(3, s.in_features) * 0.1
            b = torch.randn(s.out_features, 3) * 0.2
            fast_w[s.name] = (a, b)
        fast_frozen = FastAdapterBundle(weights=fast_w, scaling=1.0, bundle_id=1)

        new_b = [(torch.randint(1, 39, (2, 8)), torch.ones(2, 8, dtype=torch.long), torch.tensor([[-100, -100, 3, 4, 5, 6, 7, 8]] * 2))]
        rep_b = [(torch.randint(1, 39, (2, 8)), torch.ones(2, 8, dtype=torch.long), torch.tensor([[-100, -100, 9, 10, 11, 12, 13, 14]] * 2))]
        val_b = [(torch.randint(1, 39, (2, 8)), torch.ones(2, 8, dtype=torch.long), torch.tensor([[-100, -100, 15, 16, 17, 18, 19, 20]] * 2))]

        # 1) Force rollback via impossible norm limit -> Slow_live must remain BIT-IDENTICAL!
        snap_before = export_slow_snapshot(wrapped)
        strict_bridge = ShadowBridge(wrapped, micro_steps=2, max_slow_norm=0.0001)
        rep_rej = strict_bridge.consolidate_snapshot(model, fast_frozen, new_b, rep_b, val_b, torch.device("cpu"), guard=guard)
        self.assertFalse(rep_rej.committed)
        self.assertEqual(rep_rej.new_slow_version, 0)
        snap_after_rej = export_slow_snapshot(wrapped)
        for name in snap_before.weights:
            self.assertTrue(torch.equal(snap_before.weights[name][0], snap_after_rej.weights[name][0]))
            self.assertTrue(torch.equal(snap_before.weights[name][1], snap_after_rej.weights[name][1]))

        # 2) Normal ShadowBridge commit -> bumps slow_version to 1 & triggers KV-cache invalidation
        guard.check_or_invalidate((0, 1, 2))
        bridge = ShadowBridge(wrapped, micro_steps=2, max_val_loss_regression=10.0, max_slow_norm=50.0)
        rep_ok = bridge.consolidate_snapshot(model, fast_frozen, new_b, rep_b, val_b, torch.device("cpu"), guard=guard)
        self.assertTrue(rep_ok.committed)
        self.assertEqual(rep_ok.new_slow_version, 1)
        self.assertEqual(guard.cache_invalidations, 1)

        # 3) Re-orthogonalize Fast_active against newly committed Slow_live -> < 1e-5 overlap!
        fast_active = fast_frozen.detach_clone()
        fast_orth = project_fast_bundle_orthogonal_to_slow(fast_active, wrapped)
        for name, m in wrapped:
            fa, fb = fast_orth.weights[name]
            self.assertLess(float((fa @ m.slow_A.t()).abs().max().item()), 1e-5)
            self.assertLess(float((m.slow_B.t() @ fb).abs().max().item()), 1e-5)

    def test_literal_card_store_bounded_retrieval(self) -> None:
        store = LiteralCardStore(max_cards=4, max_chars_per_card=80)
        store.upsert("e1", "billing", "def calc_tax(*, rate): raise ValueError('[INVALID] ')")
        store.upsert("e2", "audit", "def log_audit(items): assert items, 'ERR_INPUT: '")
        hits = store.retrieve("Need billing calc_tax validation", top_k=1)
        self.assertEqual(hits[0].event_id, "e1")


if __name__ == "__main__":
    unittest.main()
