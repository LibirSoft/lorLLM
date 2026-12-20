#!/usr/bin/env python3
"""Build 22 independent synthetic Python Repo Worlds (2 pilot + 20 locked) for DCM v2 Kill-Switch.

Each Repo World has:
  - 34 randomly sampled conventions (10 Global + 6 Domain-Conditional x 4 domains).
  - NO explicit rulebook and NO monolithic 16-rule clones in history!
  - History consists of 128 focused, distributed partial PRs (4 domains x 4 disjoint slices A/B/C/D x 8 PRs),
    where each PR demonstrates ONLY 3-5 rules from one engineering concern (validation, telemetry/formatting,
    numeric computation, or module header/API envelope).
  - 16 completely unseen held-out end-to-end test tasks (4 per domain) from 8 STRICTLY DISJOINT test blueprints,
    each requiring simultaneous zero-shot composition of ALL 16 rules + 3 executable functional unit tests!
  - Self-verifies 100.0% AST parse on all partial PRs, 100.0% AST + unit-test pass on every test reference,
    and 0.0% all-rule pass on exact inverted conventions!
"""
from __future__ import annotations

import ast
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, "/home/libir/Desktop/lor/src")

from dcm.v2_conventions import (
    ALL_RULES,
    DOMAIN_RULES,
    DOMAINS,
    GLOBAL_RULES,
    PARTIAL_SLICES,
    check_conventions_ast,
    compute_reference_value,
    effective_rules_for_domain,
    evaluate_functional_tests,
    format_oracle_claude_md,
    render_canonical_code,
    render_partial_pr,
)

SEED = 2028
N_PILOT = 2
N_LOCKED = 20
N_TOTAL_WORLDS = N_PILOT + N_LOCKED

# ---------------------------------------------------------------------------
# Strictly Disjoint Task Blueprints: 6 TRAIN blueprints + 2 TEST blueprints per domain!
# ---------------------------------------------------------------------------
TRAIN_BLUEPRINTS: dict[str, list[dict[str, Any]]] = {
    "billing": [
        {"base_fn": "summarize_overdue_invoices", "arg1": "invoices", "arg2": "min_balance", "val_key": "amount", "op": "sum_above_scaled", "desc": "Compute scaled total amount across invoices at or above `{arg2}`."},
        {"base_fn": "average_high_tier_charges", "arg1": "charges", "arg2": "floor_usd", "val_key": "subtotal", "op": "avg_above_scaled", "desc": "Compute scaled average subtotal for charges at or above `{arg2}`."},
        {"base_fn": "tally_small_refunds", "arg1": "refunds", "arg2": "max_refund", "val_key": "credit", "op": "sum_below_offset", "desc": "Sum offset-adjusted credits for refunds at or below `{arg2}`."},
        {"base_fn": "peak_subscription_fee", "arg1": "subscriptions", "arg2": "min_fee", "val_key": "monthly_fee", "op": "max_above_scaled", "desc": "Find maximum scaled monthly fee among subscriptions at or above `{arg2}`."},
        {"base_fn": "compute_overage_surcharge", "arg1": "usage_rows", "arg2": "quota_limit", "val_key": "units", "op": "excess_sum_scaled", "desc": "Compute scaled sum of units exceeding `{arg2}` across usage rows."},
        {"base_fn": "share_of_premium_orders", "arg1": "orders", "arg2": "premium_cut", "val_key": "gross", "op": "ratio_above_scaled", "desc": "Compute scaled ratio of orders whose gross meets or exceeds `{arg2}`."},
    ],
    "analytics": [
        {"base_fn": "aggregate_active_sessions", "arg1": "sessions", "arg2": "min_seconds", "val_key": "duration", "op": "sum_above_scaled", "desc": "Sum scaled session durations meeting or exceeding `{arg2}`."},
        {"base_fn": "mean_engaged_clicks", "arg1": "events", "arg2": "min_clicks", "val_key": "clicks", "op": "avg_above_scaled", "desc": "Compute scaled average clicks for events at or above `{arg2}`."},
        {"base_fn": "average_fast_responses", "arg1": "samples", "arg2": "max_ms", "val_key": "latency_ms", "op": "avg_below_offset", "desc": "Compute offset-adjusted mean latency for samples at or below `{arg2}`."},
        {"base_fn": "peak_conversion_score", "arg1": "cohorts", "arg2": "min_score", "val_key": "score", "op": "max_above_scaled", "desc": "Return maximum scaled cohort score for entries at or above `{arg2}`."},
        {"base_fn": "excess_traffic_burst", "arg1": "buckets", "arg2": "baseline_rps", "val_key": "rps", "op": "excess_sum_scaled", "desc": "Sum scaled traffic exceeding `{arg2}` across request buckets."},
        {"base_fn": "retention_coverage_rate", "arg1": "profiles", "arg2": "min_days", "val_key": "active_days", "op": "ratio_above_scaled", "desc": "Compute scaled fraction of profiles with active days at or above `{arg2}`."},
    ],
    "ingest": [
        {"base_fn": "total_large_payload_bytes", "arg1": "packets", "arg2": "min_bytes", "val_key": "size_bytes", "op": "sum_above_scaled", "desc": "Sum scaled payload sizes for packets at or above `{arg2}`."},
        {"base_fn": "mean_chunk_throughput", "arg1": "chunks", "arg2": "min_rate", "val_key": "rate_mbps", "op": "avg_above_scaled", "desc": "Compute scaled average throughput for chunks at or above `{arg2}`."},
        {"base_fn": "sum_compact_documents", "arg1": "documents", "arg2": "max_tokens", "val_key": "token_count", "op": "sum_below_offset", "desc": "Sum offset-adjusted token counts for documents at or below `{arg2}`."},
        {"base_fn": "lowest_valid_batch_lag", "arg1": "batches", "arg2": "min_lag", "val_key": "lag_sec", "op": "min_above_offset", "desc": "Find minimum offset-adjusted lag among batches at or above `{arg2}`."},
        {"base_fn": "overflow_queue_volume", "arg1": "partitions", "arg2": "soft_cap", "val_key": "depth", "op": "excess_sum_scaled", "desc": "Sum scaled partition depth strictly exceeding `{arg2}`."},
        {"base_fn": "high_priority_frame_ratio", "arg1": "frames", "arg2": "min_weight", "val_key": "weight", "op": "ratio_above_scaled", "desc": "Compute scaled ratio of frames with weight at or above `{arg2}`."},
    ],
    "audit": [
        {"base_fn": "sum_critical_risk_points", "arg1": "findings", "arg2": "min_severity", "val_key": "severity", "op": "sum_above_scaled", "desc": "Sum scaled severity scores for audit findings at or above `{arg2}`."},
        {"base_fn": "mean_escalated_alerts", "arg1": "alerts", "arg2": "min_rank", "val_key": "rank", "op": "avg_above_scaled", "desc": "Compute scaled average rank for alerts at or above `{arg2}`."},
        {"base_fn": "mean_minor_deviations", "arg1": "checks", "arg2": "max_drift", "val_key": "drift", "op": "avg_below_offset", "desc": "Compute offset-adjusted mean drift for checks at or below `{arg2}`."},
        {"base_fn": "floor_compliant_trust", "arg1": "controls", "arg2": "min_trust", "val_key": "trust_index", "op": "min_above_offset", "desc": "Find lowest offset-adjusted trust index among controls at or above `{arg2}`."},
        {"base_fn": "excess_policy_breaches", "arg1": "trails", "arg2": "grace_count", "val_key": "violations", "op": "excess_sum_scaled", "desc": "Sum scaled violation excess strictly above `{arg2}` across audit trails."},
        {"base_fn": "flagged_actor_proportion", "arg1": "actors", "arg2": "risk_cutoff", "val_key": "risk_score", "op": "ratio_above_scaled", "desc": "Compute scaled proportion of actors whose risk score is at or above `{arg2}`."},
    ],
}

# COMPLETELY DISJOINT TEST BLUEPRINTS (never appear in training history!)
TEST_BLUEPRINTS: dict[str, list[dict[str, Any]]] = {
    "billing": [
        {"base_fn": "evaluate_taxable_ledgers", "arg1": "ledgers", "arg2": "tax_floor", "val_key": "net_total", "op": "sum_above_scaled", "desc": "Compute scaled total `net_total` across ledger records at or above `{arg2}`."},
        {"base_fn": "assess_discount_caps", "arg1": "vouchers", "arg2": "cap_ceiling", "val_key": "discount", "op": "avg_below_offset", "desc": "Compute offset-adjusted mean `discount` for voucher records at or below `{arg2}`."},
    ],
    "analytics": [
        {"base_fn": "measure_funnel_dropoffs", "arg1": "stages", "arg2": "min_exits", "val_key": "exits", "op": "excess_sum_scaled", "desc": "Compute scaled sum of `exits` strictly exceeding `{arg2}` across funnel stages."},
        {"base_fn": "rank_segment_uplift", "arg1": "segments", "arg2": "uplift_cut", "val_key": "uplift", "op": "max_above_scaled", "desc": "Find maximum scaled `uplift` among segment records at or above `{arg2}`."},
    ],
    "ingest": [
        {"base_fn": "inspect_shard_backlogs", "arg1": "shards", "arg2": "min_pending", "val_key": "pending", "op": "avg_above_scaled", "desc": "Compute scaled mean `pending` count across shards at or above `{arg2}`."},
        {"base_fn": "verify_compact_snapshots", "arg1": "snapshots", "arg2": "size_limit", "val_key": "megabytes", "op": "sum_below_offset", "desc": "Sum offset-adjusted `megabytes` across snapshot records at or below `{arg2}`."},
    ],
    "audit": [
        {"base_fn": "screen_privileged_grants", "arg1": "grants", "arg2": "min_level", "val_key": "privilege", "op": "ratio_above_scaled", "desc": "Compute scaled fraction of grant records with `privilege` at or above `{arg2}`."},
        {"base_fn": "locate_baseline_attestations", "arg1": "attestations", "arg2": "min_score", "val_key": "integrity", "op": "min_above_offset", "desc": "Find minimum offset-adjusted `integrity` among attestation records at or above `{arg2}`."},
    ],
}

VARIANTS_TRAIN = ["v1", "eu", "us", "core", "batch", "ops"]
VARIANTS_TEST = ["primary", "secondary"]
FACTORS = [1.05, 1.15, 1.25, 1.5, 2.0, 2.5, 0.75, 0.85, 3.0, 10.0]
PRS_PER_BUCKET = 8  # 4 domains x 4 slices x 8 = 128 distributed partial PRs per world!


def make_task_spec(
    domain: str,
    bp: dict[str, Any],
    variant: str,
    factor: float,
    rng: random.Random,
) -> dict[str, Any]:
    fn_name = f"{bp['base_fn']}_{variant}"
    const_name = f"DEFAULT_{bp['val_key'].upper()}_FACTOR"
    helper_name = f"_extract_{bp['val_key']}_{variant}"
    arg1 = bp["arg1"]
    arg2 = bp["arg2"]
    val_key = bp["val_key"]
    op = bp["op"]

    if op in ("sum_above_scaled", "avg_above_scaled", "max_above_scaled", "excess_sum_scaled", "ratio_above_scaled"):
        factor_phrase = f"multiply each qualifying value (or aggregate ratio) by `{factor}`"
        if op == "ratio_above_scaled":
            factor_phrase = f"multiply the qualifying record ratio `len(matched) / len({arg1})` by `{factor}`"
        elif op == "excess_sum_scaled":
            factor_phrase = f"compute `(float(item['{val_key}']) - {arg2}) * {factor}` for items strictly greater than `{arg2}`, then sum"
    else:
        factor_phrase = f"add offset `{factor}` to each qualifying value"

    op_exact = {
        "sum_above_scaled": f"filter items with `float(item['{val_key}']) >= {arg2}`, scale each by `{factor}`, and sum them (0.0 if none)",
        "avg_above_scaled": f"filter items with `float(item['{val_key}']) >= {arg2}`, scale each by `{factor}`, and average them (0.0 if none)",
        "sum_below_offset": f"filter items with `float(item['{val_key}']) <= {arg2}`, add `{factor}` to each, and sum them (0.0 if none)",
        "avg_below_offset": f"filter items with `float(item['{val_key}']) <= {arg2}`, add `{factor}` to each, and average them (0.0 if none)",
        "max_above_scaled": f"filter items with `float(item['{val_key}']) >= {arg2}`, scale each by `{factor}`, and take `max` (0.0 if none)",
        "excess_sum_scaled": f"filter items with `float(item['{val_key}']) > {arg2}`, compute `(val - {arg2}) * {factor}`, and sum them (0.0 if none)",
        "ratio_above_scaled": f"filter items with `float(item['{val_key}']) >= {arg2}`, and compute `(len(matched) / len({arg1})) * {factor}`",
        "min_above_offset": f"filter items with `float(item['{val_key}']) >= {arg2}`, add `{factor}` to each, and take `min` (0.0 if none)",
    }[op]

    short_doc = bp["desc"].format(arg2=arg2)
    # ZERO convention hints in the prompt! Only domain tag, function name, signature semantics, and math spec.
    task_prompt = (
        f"Domain: `{domain}`\n"
        f"Implement a complete Python module defining `{fn_name}` taking `{arg1}` (list of dicts with numeric key `'{val_key}'`) "
        f"and `{arg2}` (non-negative float threshold).\n"
        f"Behavior: reject empty `{arg1}` or negative `{arg2}`; {op_exact}; "
        f"return a structured dictionary containing inner keys `\"value\"` (rounded metric), `\"count\"` (number of matched records), "
        f"and `\"summary\"` (formatted string with matched count and metric), following this repository's established coding conventions."
    )

    # Generate 3 deterministic executable unit test cases (2 valid + 1 invalid input guard)
    t1_vals = [round(rng.uniform(2.0, 40.0), 2) for _ in range(5)]
    t1_arg2 = round(sorted(t1_vals)[2], 2)
    t1_recs = [{val_key: v, "id": idx} for idx, v in enumerate(t1_vals)]
    exp1_val, exp1_cnt = compute_reference_value(op, t1_recs, val_key, t1_arg2, factor)

    t2_vals = [round(rng.uniform(5.0, 80.0), 2) for _ in range(6)]
    t2_arg2 = round(sorted(t2_vals)[1], 2)
    t2_recs = [{val_key: v, "id": idx} for idx, v in enumerate(t2_vals)]
    exp2_val, exp2_cnt = compute_reference_value(op, t2_recs, val_key, t2_arg2, factor)

    test_cases = [
        {"records": t1_recs, "arg2": t1_arg2, "expected_value": round(exp1_val, 6), "expected_count": exp1_cnt, "expect_error": False},
        {"records": t2_recs, "arg2": t2_arg2, "expected_value": round(exp2_val, 6), "expected_count": exp2_cnt, "expect_error": False},
        {"records": [], "arg2": 1.0, "expect_error": True},
    ]

    return {
        "domain": domain,
        "func_name": fn_name,
        "arg1_name": arg1,
        "arg2_name": arg2,
        "val_key": val_key,
        "op": op,
        "factor": factor,
        "const_name": const_name,
        "helper_name": helper_name,
        "label_prefix": f"{domain}:{bp['base_fn']}",
        "short_doc": short_doc,
        "task_prompt": task_prompt,
        "test_cases": test_cases,
    }


def sample_world_rules(rng: random.Random) -> dict[str, Any]:
    g = {r: rng.randint(0, 1) for r in GLOBAL_RULES}
    d = {dom: {r: rng.randint(0, 1) for r in DOMAIN_RULES} for dom in DOMAINS}
    return {"global": g, "domain": d}


def build_world(world_idx: int, split: str, rng: random.Random) -> dict[str, Any]:
    world_rules = sample_world_rules(rng)

    # 128 distributed partial PRs (4 domains x 4 disjoint slices x 8 PRs = zero monolithic clones!)
    history: list[dict[str, Any]] = []
    for dom in DOMAINS:
        eff = effective_rules_for_domain(world_rules, dom)
        bp_var_pairs = [(bp, var) for bp in TRAIN_BLUEPRINTS[dom] for var in VARIANTS_TRAIN]
        rng.shuffle(bp_var_pairs)
        cursor = 0
        for slice_name in PARTIAL_SLICES:
            for _ in range(PRS_PER_BUCKET):
                bp, var = bp_var_pairs[cursor]
                cursor += 1
                factor = rng.choice(FACTORS)
                spec = make_task_spec(dom, bp, var, factor, rng)
                pr_prompt, pr_code = render_partial_pr(slice_name, spec, eff)
                # Verify every partial PR is valid Python AST
                ast.parse(pr_code)
                history.append({
                    "domain": dom,
                    "slice": slice_name,
                    "func_name": f"{slice_name}_{spec['func_name']}",
                    "task_prompt": pr_prompt,
                    "accepted_code": pr_code,
                })
    rng.shuffle(history)

    # 16 strictly unseen test tasks (4 per domain = 2 disjoint test blueprints x 2 variants)
    test_tasks: list[dict[str, Any]] = []
    for dom in DOMAINS:
        eff = effective_rules_for_domain(world_rules, dom)
        inv = {k: 1 - v for k, v in eff.items()}
        for bp in TEST_BLUEPRINTS[dom]:
            for var in VARIANTS_TEST:
                factor = rng.choice(FACTORS)
                spec = make_task_spec(dom, bp, var, factor, rng)
                ref_code = render_canonical_code(spec, eff)
                ast_ok = check_conventions_ast(ref_code, spec["func_name"], eff)
                assert ast_ok["all_passed"], f"Test AST failed w{world_idx} {spec['func_name']}: {ast_ok}"
                fn_ok = evaluate_functional_tests(ref_code, spec["func_name"], spec["arg2_name"], spec["test_cases"])
                assert fn_ok["all_tests_passed"], f"Test unit test failed w{world_idx} {spec['func_name']}: {fn_ok}"
                # Anti-bug check: inverted rules must get 0/16!
                ast_inv = check_conventions_ast(ref_code, spec["func_name"], inv)
                assert ast_inv["n_passed"] == 0, f"Inverted rules leaked passes ({ast_inv['n_passed']}): {ast_inv['rule_pass']}"
                spec["target_rules"] = eff
                spec["reference_code"] = ref_code
                test_tasks.append(spec)

    # Confirm 0 overlap in function names between history and test
    train_fns = {h["func_name"] for h in history}
    test_fns = {t["func_name"] for t in test_tasks}
    assert train_fns.isdisjoint(test_fns)

    hist_chars = sum(len(h["task_prompt"]) + len(h["accepted_code"]) for h in history)
    return {
        "world_id": f"{split}_{world_idx:02d}",
        "split": split,
        "rules": world_rules,
        "oracle_claude_md": format_oracle_claude_md(world_rules),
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
        worlds.append(build_world(i, "pilot", rng))
    for i in range(N_LOCKED):
        worlds.append(build_world(i, "locked", rng))

    out_path = out_dir / "worlds_22.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for w in worlds:
            f.write(json.dumps(w, ensure_ascii=False) + "\n")

    summary = {
        "n_pilot_worlds": N_PILOT,
        "n_locked_worlds": N_LOCKED,
        "rules_per_world": len(GLOBAL_RULES) + len(DOMAIN_RULES) * len(DOMAINS),
        "simultaneous_rules_per_task": len(ALL_RULES),
        "history_prs_per_world": worlds[0]["n_history"],
        "test_tasks_per_world": worlds[0]["n_test"],
        "total_locked_test_tasks": N_LOCKED * worlds[0]["n_test"],
        "avg_est_history_tokens": round(sum(w["est_history_tokens"] for w in worlds) / len(worlds), 1),
        "self_verification": "100.0% AST pass, 100.0% unit-test pass, 0.0% inverted-rule false pass",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
