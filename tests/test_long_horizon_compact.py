"""Unit tests for Stage 4 Long-Horizon (5+ Compaction Cycles) benchmark."""

from __future__ import annotations

from dcm.data.long_horizon_compact import _LH_POOLS, build_long_horizon_compact_episodes


def test_long_horizon_disjoint_pools() -> None:
    for key in _LH_POOLS["val"]:
        val_set = set(_LH_POOLS["val"][key])
        test_set = set(_LH_POOLS["test"][key])
        assert val_set.isdisjoint(test_set), f"Pool overlap on key {key}: {val_set & test_set}"


def test_long_horizon_structure_and_balance() -> None:
    eps = build_long_horizon_compact_episodes(split="test", num_pairs=6, turns_per_phase=14, seed=90501)
    assert len(eps) == 12
    ans_runbook = 0
    ans_header = 0
    for i in range(0, len(eps), 2):
        ea, eb = eps[i], eps[i + 1]
        assert ea.twin_id == eb.twin_id
        assert ea.twin_side == "A" and eb.twin_side == "B"
        assert ea.project_name == eb.project_name
        assert len(ea.steps) == 84 and len(eb.steps) == 84
        # Counterfactual twins must disagree on every ground-truth answerable probe
        for pa, pb in zip(ea.probes, eb.probes):
            assert pa.kind == pb.kind
            if pa.kind != "UNANSWERABLE_ARG":
                assert pa.gold != pb.gold
        # Template parity check: p4 (ACT_ARG) and p5 (UNANSWERABLE_ARG) share identical suffix
        assert "NOT_SPECIFIED" in ea.probes[3].prompt
        assert "NOT_SPECIFIED" in ea.probes[4].prompt
        if "runbook" in ea.probes[3].prompt:
            ans_runbook += 1
        else:
            ans_header += 1
        # Raw episode length (~5.9K code/log words = ~22.4K Qwen3 tokens -> 7-8 compactions at 3.2K trigger)
        raw_words = sum(len(s.text.split()) for s in ea.steps)
        assert raw_words >= 5000, f"Episode too short ({raw_words} words) to force 5+ compactions"
    assert ans_runbook == ans_header == 3


if __name__ == "__main__":
    test_long_horizon_disjoint_pools()
    test_long_horizon_structure_and_balance()
    print("ALL_LONG_HORIZON_TESTS_PASSED")
