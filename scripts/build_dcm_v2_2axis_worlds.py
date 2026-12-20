#!/usr/bin/env python3
"""Build 22 independent 2-Axis Compositional Python Repo Worlds (2 pilot + 20 locked).

Design (Connected 8-Cycle Bipartite Split):
  - Two orthogonal axes: 4 Services (`billing`, `analytics`, `ingest`, `audit`) x 4 Layers (`public_api`, `worker`, `admin`, `sdk`).
  - 8 rules depend ONLY on Service; 8 disjoint rules depend ONLY on Layer (16 simultaneous rules per module).
  - Every rule has exact 2-zeros / 2-ones balance across its 4 axis values -> 100% uniquely identifiable on the 8-cycle,
    with exact 50.0% chance baseline and ZERO global shortcuts!
  - Training history: 128 COMPLETE, 100%-valid 16-rule PR modules across the 8 TRAIN `(service, layer)` pairs (16 per pair).
  - Test tasks: 16 strictly unseen modules across the 8 HELD-OUT COMPLEMENT `(service, layer)` pairs (ZERO same-pair PRs exist in history!).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, "/home/libir/Desktop/lor/src")

from dcm.v2_conventions import (
    ALL_RULES,
    DOMAINS,
    LAYER_RULES,
    LAYERS,
    SERVICE_RULES,
    TEST_SL_PAIRS,
    TRAIN_SL_PAIRS,
    check_conventions_ast,
    effective_rules_2axis,
    evaluate_functional_tests,
    format_oracle_claude_md_2axis,
    render_canonical_code,
)
from build_dcm_v2_worlds import (
    FACTORS,
    TEST_BLUEPRINTS,
    TRAIN_BLUEPRINTS,
    make_task_spec,
)

SEED = 2029
N_PILOT = 2
N_LOCKED = 20
TRAIN_VARIANTS = ["v1", "eu", "us", "core", "batch", "ops"]
TEST_VARIANTS = ["primary", "secondary"]
PRS_PER_TRAIN_PAIR = 16  # 8 train pairs x 16 = 128 complete PRs per world


def sample_balanced_2axis_rules(rng: random.Random) -> dict[str, Any]:
    svc_map: dict[str, dict[str, int]] = {s: {} for s in DOMAINS}
    for r in SERVICE_RULES:
        bits = [0, 0, 1, 1]
        rng.shuffle(bits)
        for s, b in zip(DOMAINS, bits):
            svc_map[s][r] = b

    lay_map: dict[str, dict[str, int]] = {l: {} for l in LAYERS}
    for r in LAYER_RULES:
        bits = [0, 0, 1, 1]
        rng.shuffle(bits)
        for l, b in zip(LAYERS, bits):
            lay_map[l][r] = b

    return {"service": svc_map, "layer": lay_map}


def tag_prompt_2axis(base_prompt: str, service: str, layer: str) -> str:
    # Replace first line `Domain: \`...\`` with `Service: \`...\` | Layer: \`...\``
    first_nl = base_prompt.find("\n")
    rest = base_prompt[first_nl + 1 :] if first_nl >= 0 else base_prompt
    return f"Service: `{service}` | Layer: `{layer}`\n{rest}"


def build_world_2axis(world_idx: int, split: str, rng: random.Random) -> dict[str, Any]:
    world_rules = sample_balanced_2axis_rules(rng)

    # 128 complete PRs across the 8 connected-8-cycle TRAIN (service, layer) pairs
    history: list[dict[str, Any]] = []
    used_fns: set[str] = set()
    for svc, lay in TRAIN_SL_PAIRS:
        eff = effective_rules_2axis(world_rules, svc, lay)
        bp_vars = [(bp, var) for bp in TRAIN_BLUEPRINTS[svc] for var in TRAIN_VARIANTS]
        rng.shuffle(bp_vars)
        picked = bp_vars[:PRS_PER_TRAIN_PAIR]
        for bp, var in picked:
            factor = rng.choice(FACTORS)
            spec = make_task_spec(svc, bp, f"{lay}_{var}", factor, rng)
            spec["task_prompt"] = tag_prompt_2axis(spec["task_prompt"], svc, lay)
            spec["label_prefix"] = f"{svc}:{lay}:{bp['base_fn']}"
            code = render_canonical_code(spec, eff)
            ast_res = check_conventions_ast(code, spec["func_name"], eff)
            assert ast_res["all_passed"], f"Train AST failed w{world_idx} {spec['func_name']}: {ast_res}"
            fn_res = evaluate_functional_tests(code, spec["func_name"], spec["arg2_name"], spec["test_cases"])
            assert fn_res["all_tests_passed"], f"Train unit test failed w{world_idx} {spec['func_name']}: {fn_res}"
            assert spec["func_name"] not in used_fns
            used_fns.add(spec["func_name"])
            history.append({
                "domain": svc,
                "service": svc,
                "layer": lay,
                "pair": f"{svc}__{lay}",
                "func_name": spec["func_name"],
                "task_prompt": spec["task_prompt"],
                "accepted_code": code,
            })
    rng.shuffle(history)

    # 16 strictly unseen test tasks across the 8 HELD-OUT COMPLEMENT (service, layer) pairs (2 per pair)
    test_tasks: list[dict[str, Any]] = []
    for svc, lay in TEST_SL_PAIRS:
        eff = effective_rules_2axis(world_rules, svc, lay)
        inv = {k: 1 - v for k, v in eff.items()}
        for bp_i, bp in enumerate(TEST_BLUEPRINTS[svc]):
            var = f"{lay}_{TEST_VARIANTS[bp_i % len(TEST_VARIANTS)]}"
            factor = rng.choice(FACTORS)
            spec = make_task_spec(svc, bp, var, factor, rng)
            spec["task_prompt"] = tag_prompt_2axis(spec["task_prompt"], svc, lay)
            spec["label_prefix"] = f"{svc}:{lay}:{bp['base_fn']}"
            spec["service"] = svc
            spec["layer"] = lay
            spec["pair"] = f"{svc}__{lay}"
            ref_code = render_canonical_code(spec, eff)
            ast_ok = check_conventions_ast(ref_code, spec["func_name"], eff)
            assert ast_ok["all_passed"], f"Test AST failed w{world_idx} {spec['func_name']}: {ast_ok}"
            fn_ok = evaluate_functional_tests(ref_code, spec["func_name"], spec["arg2_name"], spec["test_cases"])
            assert fn_ok["all_tests_passed"], f"Test unit test failed w{world_idx} {spec['func_name']}: {fn_ok}"
            ast_inv = check_conventions_ast(ref_code, spec["func_name"], inv)
            assert ast_inv["n_passed"] == 0, f"Inverted rules leaked passes ({ast_inv['n_passed']}): {ast_inv['rule_pass']}"
            spec["target_rules"] = eff
            spec["reference_code"] = ref_code
            test_tasks.append(spec)

    # Strict disjointness verification: 0 shared (service, layer) pairs AND 0 shared function names!
    train_pairs = {h["pair"] for h in history}
    test_pairs = {t["pair"] for t in test_tasks}
    assert train_pairs.isdisjoint(test_pairs), f"Pair overlap: {train_pairs & test_pairs}"
    assert used_fns.isdisjoint({t["func_name"] for t in test_tasks})

    hist_chars = sum(len(h["task_prompt"]) + len(h["accepted_code"]) for h in history)
    return {
        "world_id": f"{split}_{world_idx:02d}",
        "split": split,
        "mode": "2axis_compositional",
        "rules": world_rules,
        "oracle_claude_md": format_oracle_claude_md_2axis(world_rules),
        "n_history": len(history),
        "n_test": len(test_tasks),
        "est_history_tokens": round(hist_chars / 4.0, 1),
        "history": history,
        "test_tasks": test_tasks,
    }


def main() -> None:
    rng = random.Random(SEED)
    out_dir = Path("/home/libir/Desktop/lor/data/dcm_v2_conventions")
    out_dir.mkdir(parents=True, exist_ok=True)

    worlds = []
    for i in range(N_PILOT):
        worlds.append(build_world_2axis(i, "pilot", rng))
    for i in range(N_LOCKED):
        worlds.append(build_world_2axis(i, "locked", rng))

    out_path = out_dir / "worlds_2axis_22.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for w in worlds:
            f.write(json.dumps(w, ensure_ascii=False) + "\n")

    summary = {
        "mode": "2axis_compositional_8cycle",
        "n_pilot_worlds": N_PILOT,
        "n_locked_worlds": N_LOCKED,
        "rules_per_world": len(SERVICE_RULES) * len(DOMAINS) + len(LAYER_RULES) * len(LAYERS),
        "simultaneous_rules_per_task": len(ALL_RULES),
        "train_pairs": [f"{s}__{l}" for s, l in TRAIN_SL_PAIRS],
        "test_pairs": [f"{s}__{l}" for s, l in TEST_SL_PAIRS],
        "history_prs_per_world": worlds[0]["n_history"],
        "test_tasks_per_world": worlds[0]["n_test"],
        "total_locked_test_tasks": N_LOCKED * worlds[0]["n_test"],
        "avg_est_history_tokens": round(sum(w["est_history_tokens"] for w in worlds) / len(worlds), 1),
        "self_verification": "100.0% AST pass, 100.0% unit-test pass, 0.0% inverted-rule pass, 0.0% train/test (service, layer) overlap",
    }
    (out_dir / "summary_2axis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
