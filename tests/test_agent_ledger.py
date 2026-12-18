"""Unit & Anti-Leakage Tests for `agent_ledger_v1` (Stage 3A Benchmark)."""

from __future__ import annotations

import math
import unittest

from dcm.data.agent_ledger import (
    SPLIT_ENTITY_POOLS,
    SPLIT_PHRASINGS,
    AgentLedgerEpisode,
    AgentLedgerGenerator,
    build_locked_agent_ledger_manifest,
)


def _roc_auc(y_true: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def _fit_simple_logreg_auc(xs: list[list[float]], ys: list[int]) -> float:
    """Simple 2-fold CV logistic regression AUC on metadata features."""
    n = len(ys)
    d = len(xs[0])
    # Standardize
    means = [sum(row[j] for row in xs) / n for j in range(d)]
    stds = [
        max(1e-6, math.sqrt(sum((row[j] - means[j]) ** 2 for row in xs) / n))
        for j in range(d)
    ]
    xn = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in xs]
    mid = n // 2
    preds = [0.0] * n
    for fold in (0, 1):
        tr_idx = range(0, mid) if fold == 0 else range(mid, n)
        te_idx = range(mid, n) if fold == 0 else range(0, mid)
        w = [0.0] * d
        b = 0.0
        lr = 0.1
        for _ in range(120):
            gw = [0.0] * d
            gb = 0.0
            for idx in tr_idx:
                z = b + sum(w[j] * xn[idx][j] for j in range(d))
                z = max(-20.0, min(20.0, z))
                p = 1.0 / (1.0 + math.exp(-z))
                err = p - ys[idx]
                gb += err
                for j in range(d):
                    gw[j] += err * xn[idx][j]
            m = float(len(tr_idx))
            b -= lr * (gb / m)
            for j in range(d):
                w[j] -= lr * (gw[j] / m + 0.01 * w[j])
        for idx in te_idx:
            preds[idx] = b + sum(w[j] * xn[idx][j] for j in range(d))
    return _roc_auc(ys, preds)


class TestAgentLedger(unittest.TestCase):
    def test_splits_strictly_disjoint(self) -> None:
        splits = ("train", "val", "test")
        for key in SPLIT_ENTITY_POOLS["train"]:
            sets = {s: set(SPLIT_ENTITY_POOLS[s][key]) for s in splits}
            self.assertEqual(len(sets["train"] & sets["val"]), 0, f"Overlap train/val in {key}")
            self.assertEqual(len(sets["train"] & sets["test"]), 0, f"Overlap train/test in {key}")
            self.assertEqual(len(sets["val"] & sets["test"]), 0, f"Overlap val/test in {key}")
        for key in SPLIT_PHRASINGS["train"]:
            sets = {s: set(SPLIT_PHRASINGS[s][key]) for s in splits}
            self.assertEqual(len(sets["train"] & sets["val"]), 0, f"Template overlap train/val {key}")
            self.assertEqual(len(sets["train"] & sets["test"]), 0, f"Template overlap train/test {key}")
            self.assertEqual(len(sets["val"] & sets["test"]), 0, f"Template overlap val/test {key}")

    def test_counterfactual_twin_invariance(self) -> None:
        gen = AgentLedgerGenerator(split="val", seed=123)
        for h in (8, 16, 32, 64):
            for fam in AgentLedgerGenerator.FAMILIES:
                ep_a, ep_b = gen.sample_twin_pair(horizon=h, family=fam, long_gap=True)
                self.assertEqual(ep_a.horizon, h)
                self.assertEqual(ep_b.horizon, h)
                self.assertEqual(ep_a.goal, ep_b.goal)
                self.assertEqual(ep_a.twin_id, ep_b.twin_id)
                # Final 2 steps must be bit-identical across Twin A and Twin B
                self.assertEqual([s.text for s in ep_a.steps[-2:]], [s.text for s in ep_b.steps[-2:]])
                # ACT_CHOICE probes must have IDENTICAL prompts and IDENTICAL 4 option strings
                for pa, pb in zip(ep_a.probes, ep_b.probes):
                    self.assertEqual(pa.prompt, pb.prompt)
                    self.assertNotEqual(pa.gold, pb.gold)
                    if pa.kind == "ACT_CHOICE":
                        self.assertEqual(pa.options, pb.options)
                        self.assertIn(pa.gold, pa.options)
                        self.assertIn(pb.gold, pb.options)
                # Round-trip serialization
                rt = AgentLedgerEpisode.from_dict(ep_a.to_dict())
                self.assertEqual(rt.episode_id, ep_a.episode_id)
                self.assertEqual(len(rt.steps), h)

    def test_metadata_leakage_auc_check(self) -> None:
        gen = AgentLedgerGenerator(split="val", seed=999)
        xs: list[list[float]] = []
        ys: list[int] = []
        for _ in range(80):
            ep = gen.sample_episode(horizon=16)
            for s in ep.steps[1:]:  # step 0 is the known kickoff anchor
                xs.append([
                    float(len(s.text)),
                    float(s.idx) / float(ep.horizon),
                    1.0 if s.role == "USER" else 0.0,
                    1.0 if s.role == "TOOL" else 0.0,
                ])
                ys.append(0 if s.write_label == "SKIP" else 1)
        auc = _fit_simple_logreg_auc(xs, ys)
        print(f"[Leakage check] step>=1 write_label metadata AUC = {auc:.3f}")
        self.assertLessEqual(auc, 0.65, f"Metadata shortcut detected (Fable gate <=0.65): AUC={auc:.3f}")

    def test_manifest_determinism(self) -> None:
        m1 = build_locked_agent_ledger_manifest("val", horizons=(8, 16), twin_pairs_per_horizon=5, seed=7)
        m2 = build_locked_agent_ledger_manifest("val", horizons=(8, 16), twin_pairs_per_horizon=5, seed=7)
        self.assertEqual(m1["sha256"], m2["sha256"])
        self.assertEqual(m1["total_episodes"], 20)


if __name__ == "__main__":
    unittest.main()
