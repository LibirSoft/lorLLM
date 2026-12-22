#!/usr/bin/env python3
"""Faz 0 Anti-Memorization Diverse World Generator (2,220 independent Python Repo Worlds).

Generates compact gzip JSONL datasets under `data/dcm_v2_diverse/`:
  - `train_2000.jsonl.gz`:   2,000 worlds (`diverse_train_0000`..`diverse_train_1999`),
                              24 history PRs + 4 familiar-pair new-task tests + 4 unseen-pair tests.
  - `val_100.jsonl.gz`:        100 worlds (`diverse_val_000`..`diverse_val_099`),
                              32 history PRs + 8 familiar-pair new-task tests + 8 unseen-pair tests.
  - `locked_p1_40.jsonl.gz`:    40 locked worlds (Phase 1 test gate, opened once!), 32 + 8 + 8.
  - `locked_p2_40.jsonl.gz`:    40 locked worlds (Phase 2 test gate, opened once!), 32 + 8 + 8.
  - `locked_p3_40.jsonl.gz`:    40 locked worlds (Phase 3 test gate, opened once!), 32 + 8 + 8.
  - `dataset_stats.json`:      exact counts, copycat baselines, analytical ceilings, & verification rates.

Anti-Memorization Guarantees (Opus Faz 0 v1):
  1. Variable `n_services ∈ {3,4,5,6}` x `n_layers ∈ {3,4,5,6}` grid per world sampled from
     32 realistic service names and 20 realistic layer names.
  2. Random partition of ALL 16 rules into `service`-bound (5..8), `layer`-bound (5..8), and
     `global` (0..4) per world, with balanced binary bits (`floor(n/2)` / `ceil(n/2)`).
  3. Connected bipartite random split into `train_pairs` and `unseen_pairs` with every service
     and every layer having degree >= 2 in `train_pairs`, 0 overlap (`train_pairs ∩ unseen_pairs == ∅`),
     and every `train_pair` represented in `history` (100% analytical ceiling).
  4. Diverse realistic function names, entity/field names, operations, and 12 distinct prompt
     phrasing templates; ZERO `world_id` leakage inside `task_prompt` or `accepted_code`.
  5. 100% AST verification on EVERY PR and test module, plus 100% inverted-rule (0/16) and
     executable functional unit-test verification on EVERY test task!
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import json
from multiprocessing import Pool, cpu_count
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.dcm.faz0_utils import (
    compute_copycat_baseline,
    compute_diverse_ceiling,
    effective_rules_from_world,
    save_json_atomic,
    save_jsonl_gz,
)
from src.dcm.v2_conventions import (
    ALL_RULES,
    check_conventions_ast,
    compute_reference_value,
    evaluate_functional_tests,
    render_canonical_code,
)

# ---------------------------------------------------------------------------
# Wide Realistic Pools (NEVER hardcoded to 4x4 names or 16 function names!)
# ---------------------------------------------------------------------------
SERVICE_POOL: tuple[str, ...] = (
    "billing",
    "analytics",
    "ingest",
    "audit",
    "payments",
    "ledger",
    "auth",
    "identity",
    "checkout",
    "shipping",
    "inventory",
    "pricing",
    "catalog",
    "search",
    "notifications",
    "messaging",
    "telemetry",
    "metrics",
    "compliance",
    "fraud",
    "risk",
    "payouts",
    "subscriptions",
    "webhooks",
    "scheduler",
    "pipeline",
    "storage",
    "cache",
    "reporting",
    "exports",
    "entitlements",
    "metering",
)

LAYER_POOL: tuple[str, ...] = (
    "public_api",
    "worker",
    "admin",
    "sdk",
    "internal_rpc",
    "cli",
    "cron",
    "gateway",
    "edge",
    "stream",
    "batch",
    "webhook_handler",
    "graphql",
    "rest_v2",
    "daemon",
    "connector",
    "adapter",
    "indexer",
    "dispatcher",
    "monitor",
)

ACTION_VERBS: tuple[str, ...] = (
    "compute",
    "summarize",
    "aggregate",
    "evaluate",
    "measure",
    "tally",
    "assess",
    "inspect",
    "calculate",
    "analyze",
    "estimate",
    "quantify",
    "screen",
    "profile",
    "collect",
    "derive",
    "track",
    "score",
    "compile",
    "rank",
    "resolve",
    "report",
    "check",
    "verify",
)

MODIFIERS: tuple[str, ...] = (
    "active",
    "qualified",
    "filtered",
    "high_tier",
    "compact",
    "critical",
    "eligible",
    "flagged",
    "verified",
    "pending",
    "recent",
    "net",
    "gross",
    "peak",
    "baseline",
    "primary",
    "daily",
    "regional",
    "staged",
    "priority",
    "weighted",
    "bounded",
    "sampled",
    "trimmed",
)

# (arg1_plural, val_key, arg2_threshold_name, singular_noun)
ENTITY_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("invoices", "amount", "min_balance", "invoice"),
    ("charges", "subtotal", "floor_usd", "charge"),
    ("refunds", "credit", "max_refund", "refund"),
    ("subscriptions", "monthly_fee", "min_fee", "subscription"),
    ("usage_rows", "units", "quota_limit", "usage row"),
    ("orders", "gross", "premium_cut", "order"),
    ("sessions", "duration", "min_seconds", "session"),
    ("events", "clicks", "min_clicks", "event"),
    ("samples", "latency_ms", "max_ms", "sample"),
    ("cohorts", "score", "min_score", "cohort"),
    ("buckets", "rps", "baseline_rps", "bucket"),
    ("profiles", "active_days", "min_days", "profile"),
    ("packets", "size_bytes", "min_bytes", "packet"),
    ("chunks", "rate_mbps", "min_rate", "chunk"),
    ("documents", "token_count", "max_tokens", "document"),
    ("batches", "lag_sec", "min_lag", "batch"),
    ("partitions", "depth", "soft_cap", "partition"),
    ("frames", "weight", "min_weight", "frame"),
    ("findings", "severity", "min_severity", "finding"),
    ("alerts", "rank", "min_rank", "alert"),
    ("checks", "drift", "max_drift", "check"),
    ("controls", "trust_index", "min_trust", "control"),
    ("trails", "violations", "grace_count", "audit trail"),
    ("actors", "risk_score", "risk_cutoff", "actor"),
    ("ledgers", "net_total", "tax_floor", "ledger"),
    ("vouchers", "discount", "cap_ceiling", "voucher"),
    ("stages", "exits", "min_exits", "funnel stage"),
    ("segments", "uplift", "uplift_cut", "segment"),
    ("shards", "pending", "min_pending", "shard"),
    ("snapshots", "megabytes", "size_limit", "snapshot"),
    ("grants", "privilege", "min_level", "grant"),
    ("attestations", "integrity", "min_score", "attestation"),
    ("deployments", "rollout_ms", "latency_cap", "deployment"),
    ("transfers", "settled_usd", "value_floor", "transfer"),
    ("jobs", "queue_wait", "wait_limit", "job"),
    ("queries", "scan_rows", "row_threshold", "query"),
    ("claims", "payout_amt", "claim_floor", "claim"),
    ("tickets", "response_min", "sla_cutoff", "ticket"),
    ("spans", "elapsed_ms", "duration_cut", "trace span"),
    ("parcels", "weight_kg", "weight_limit", "parcel"),
    ("meters", "consumed_kwh", "usage_cap", "meter reading"),
    ("bids", "offer_cents", "bid_floor", "bid"),
    ("accounts", "credit_pts", "min_credit", "account"),
    ("sensors", "temp_delta", "drift_cap", "sensor sample"),
    ("streams", "bitrate", "min_bitrate", "stream"),
    ("nodes", "cpu_load", "load_cutoff", "cluster node"),
    ("quotes", "spread_bps", "spread_cut", "market quote"),
    ("workers", "mem_mb", "mem_limit", "worker"),
)

SUFFIXES: tuple[str, ...] = (
    "",
    "v2",
    "v3",
    "core",
    "ops",
    "eu",
    "us",
    "apac",
    "rt",
    "sync",
    "daily",
    "hourly",
    "prod",
    "fast",
    "safe",
    "alt",
)

OPERATIONS: tuple[str, ...] = (
    "sum_above_scaled",
    "avg_above_scaled",
    "sum_below_offset",
    "avg_below_offset",
    "max_above_scaled",
    "excess_sum_scaled",
    "ratio_above_scaled",
    "min_above_offset",
)

FACTORS: tuple[float, ...] = (
    0.5,
    0.75,
    0.85,
    1.05,
    1.15,
    1.25,
    1.5,
    1.75,
    2.0,
    2.25,
    2.5,
    3.0,
    4.0,
    5.0,
    10.0,
)

# 12 distinct prompt phrasing templates (ZERO convention hints, ZERO world_id, clear Service/Layer tags)
PROMPT_TEMPLATES: tuple[str, ...] = (
    (
        "Service: `{service}` | Layer: `{layer}`\n"
        "Implement a complete Python module defining `{fn_name}` taking `{arg1}` (list of dicts with numeric key `'{val_key}'`) "
        "and `{arg2}` (non-negative float threshold).\n"
        "Behavior: reject empty `{arg1}` or negative `{arg2}`; {op_exact}; "
        "return a structured dictionary containing inner keys `\"value\"` (rounded metric), `\"count\"` (number of matched records), "
        "and `\"summary\"` (formatted string with matched count and metric), following this repository's established coding conventions."
    ),
    (
        "Service: `{service}` | Layer: `{layer}`\n"
        "Write a standalone Python module exposing `{fn_name}` with parameters `{arg1}` (list of `{noun}` dicts containing numeric `'{val_key}'`) "
        "and `{arg2}` (non-negative float cutoff).\n"
        "Requirements: fail on empty `{arg1}` or negative `{arg2}`; {op_exact}; "
        "return the repo's standard response dict wrapping `\"value\"`, `\"count\"`, and `\"summary\"` (including matched count and rounded metric)."
    ),
    (
        "Module Context -> Service: `{service}`, Layer: `{layer}`\n"
        "Create a complete Python file with public function `{fn_name}` accepting `{arg1}` (sequence of dicts keyed by `'{val_key}'`) "
        "and `{arg2}` (float >= 0).\n"
        "Logic: guard against empty `{arg1}` and `{arg2} < 0`; {op_exact}; "
        "return a wrapped result dict whose inner mapping holds `\"value\"`, `\"count\"`, and `\"summary\"` in accordance with repo conventions."
    ),
    (
        "Target Service: `{service}` | Target Layer: `{layer}`\n"
        "Author a complete Python module implementing `{fn_name}` for `{arg1}` (each dict has numeric field `'{val_key}'`) and `{arg2}` (non-negative float).\n"
        "Specification: validate non-empty `{arg1}` and non-negative `{arg2}`; {op_exact}; "
        "return the repository's standard envelope dictionary containing `\"value\"`, `\"count\"`, and `\"summary\"`."
    ),
    (
        "[Service: `{service}` | Layer: `{layer}`]\n"
        "Build a Python module defining `{fn_name}` over `{arg1}` (list of `{noun}` dicts with numeric `'{val_key}'`) and threshold `{arg2}` (>= 0.0).\n"
        "Computation: reject empty `{arg1}` or `{arg2} < 0`; {op_exact}; "
        "produce a structured response dictionary with inner fields `\"value\"`, `\"count\"`, and `\"summary\"` matching repository style."
    ),
    (
        "Repository Location — Service: `{service}` | Layer: `{layer}`\n"
        "Implement `{fn_name}` in a full Python module taking `{arg1}` (list of dicts with numeric `'{val_key}'`) and `{arg2}` (non-negative float).\n"
        "Expected behavior: reject empty `{arg1}` or negative `{arg2}`; {op_exact}; "
        "return a standard wrapped dict with inner keys `\"value\"`, `\"count\"`, and `\"summary\"` adhering to this codebase's conventions."
    ),
    (
        "Service: `{service}`\nLayer: `{layer}`\n"
        "Task: write a complete Python module defining `{fn_name}` taking `{arg1}` (dicts containing numeric `'{val_key}'`) and `{arg2}` (float >= 0).\n"
        "Details: reject empty `{arg1}` or negative `{arg2}`; {op_exact}; "
        "return a structured dictionary with inner keys `\"value\"` (rounded), `\"count\"`, and `\"summary\"` following repo conventions."
    ),
    (
        "Layer: `{layer}` | Service: `{service}`\n"
        "Implement a complete Python module containing `{fn_name}` with inputs `{arg1}` (list of `{noun}` dicts having numeric `'{val_key}'`) "
        "and `{arg2}` (non-negative float).\n"
        "Rules of computation: reject empty `{arg1}` or negative `{arg2}`; {op_exact}; "
        "wrap `\"value\"`, `\"count\"`, and `\"summary\"` in the repository's standard response dictionary."
    ),
    (
        "Component: Service `{service}`, Layer `{layer}`\n"
        "Provide a complete Python module defining `{fn_name}` accepting `{arg1}` (list of dicts with numeric `'{val_key}'`) and `{arg2}` (non-negative float).\n"
        "Functional spec: raise/fail on empty `{arg1}` or negative `{arg2}`; {op_exact}; "
        "return a response dictionary whose inner object stores `\"value\"`, `\"count\"`, and `\"summary\"` per repository conventions."
    ),
    (
        "Service: `{service}` | Layer: `{layer}`\n"
        "Deliver a complete, runnable Python module with `{fn_name}` taking `{arg1}` (list of dicts with numeric key `'{val_key}'`) "
        "and `{arg2}` (non-negative float parameter).\n"
        "Core logic: ensure `{arg1}` is non-empty and `{arg2} >= 0`; {op_exact}; "
        "return the repository-standard wrapped dict with inner keys `\"value\"`, `\"count\"`, and `\"summary\"`."
    ),
    (
        "PR Target -> Service: `{service}` | Layer: `{layer}`\n"
        "Write a full Python module implementing `{fn_name}` for `{arg1}` (dicts with numeric `'{val_key}'`) and `{arg2}` (float >= 0).\n"
        "Behavior summary: reject empty `{arg1}` or negative `{arg2}`; {op_exact}; "
        "return a structured dictionary wrapping `\"value\"`, `\"count\"`, and `\"summary\"` matching established repository conventions."
    ),
    (
        "Codebase Scope: Service=`{service}`, Layer=`{layer}`\n"
        "Implement a full Python module exposing `{fn_name}` taking `{arg1}` (list of `{noun}` dicts with numeric key `'{val_key}'`) "
        "and `{arg2}` (non-negative float threshold).\n"
        "Implementation details: guard against empty `{arg1}` and negative `{arg2}`; {op_exact}; "
        "return the repository's standard response envelope containing `\"value\"`, `\"count\"`, and `\"summary\"`."
    ),
)


# ---------------------------------------------------------------------------
# Balanced Rule Sampling & Random Rule Partitioning
# ---------------------------------------------------------------------------
def sample_rule_binding(rng: random.Random) -> dict[str, list[str]]:
    """Randomly partition ALL 16 rules into service (5..8), layer (5..8), global (0..4)."""
    n_global = rng.randint(0, 4)
    rem = len(ALL_RULES) - n_global  # 12..16
    min_svc = max(5, rem - 8)
    max_svc = min(8, rem - 5)
    n_service = rng.randint(min_svc, max_svc)
    n_layer = rem - n_service
    assert 5 <= n_service <= 8 and 5 <= n_layer <= 8 and 0 <= n_global <= 4
    assert n_service + n_layer + n_global == len(ALL_RULES)

    perm = list(ALL_RULES)
    rng.shuffle(perm)
    return {
        "service": perm[:n_service],
        "layer": perm[n_service : n_service + n_layer],
        "global": perm[n_service + n_layer :],
    }


def _sample_balanced_bits(n: int, rng: random.Random) -> list[int]:
    """Sample balanced binary vector of length n: floor(n/2) of one bit, ceil(n/2) of the other."""
    n_lo = n // 2
    n_hi = n - n_lo
    if n_lo != n_hi and rng.random() < 0.5:
        bits = [0] * n_hi + [1] * n_lo
    else:
        bits = [0] * n_lo + [1] * n_hi
    rng.shuffle(bits)
    return bits


def sample_diverse_world_rules(
    services: list[str],
    layers: list[str],
    binding: dict[str, list[str]],
    rng: random.Random,
) -> dict[str, Any]:
    """Sample balanced binary rule bits for services, layers, and global rules."""
    svc_map: dict[str, dict[str, int]] = {s: {} for s in services}
    for r in binding["service"]:
        bits = _sample_balanced_bits(len(services), rng)
        for s, b in zip(services, bits):
            svc_map[s][r] = b

    lay_map: dict[str, dict[str, int]] = {l: {} for l in layers}
    for r in binding["layer"]:
        bits = _sample_balanced_bits(len(layers), rng)
        for l, b in zip(layers, bits):
            lay_map[l][r] = b

    glob_map: dict[str, int] = {r: rng.randint(0, 1) for r in binding["global"]}
    return {"service": svc_map, "layer": lay_map, "global": glob_map}


# ---------------------------------------------------------------------------
# Connected Random Bipartite Train / Unseen Split
# ---------------------------------------------------------------------------
def _is_bipartite_connected(
    services: list[str],
    layers: list[str],
    edges: set[tuple[str, str]],
) -> bool:
    adj: dict[str, list[str]] = {}
    for s in services:
        adj[f"S:{s}"] = []
    for l in layers:
        adj[f"L:{l}"] = []
    for s, l in edges:
        adj[f"S:{s}"].append(f"L:{l}")
        adj[f"L:{l}"].append(f"S:{s}")
    start = f"S:{services[0]}"
    visited = {start}
    q = deque([start])
    while q:
        cur = q.popleft()
        for nxt in adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return len(visited) == len(services) + len(layers)


def sample_connected_bipartite_split(
    services: list[str],
    layers: list[str],
    max_train_pairs: int,
    rng: random.Random,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Split `services x layers` into disjoint `train_pairs` and `unseen_pairs`.

    Guarantees:
      - Every service appears in at least 2 `train_pairs`.
      - Every layer appears in at least 2 `train_pairs`.
      - `train_pairs` forms a single connected bipartite component.
      - `len(train_pairs) <= max_train_pairs` (so `n_history >= len(train_pairs)` covers every pair!).
      - `len(unseen_pairs) >= 3` and `train_pairs ∩ unseen_pairs == ∅`.
    """
    n_s = len(services)
    n_l = len(layers)
    total_cells = n_s * n_l
    s_perm = list(services)
    l_perm = list(layers)
    rng.shuffle(s_perm)
    rng.shuffle(l_perm)

    train_set: set[tuple[str, str]] = set()
    # Connected bipartite spine covering all vertices
    m = max(n_s, n_l)
    for i in range(m):
        train_set.add((s_perm[i % n_s], l_perm[i % n_l]))
        train_set.add((s_perm[i % n_s], l_perm[(i + 1) % n_l]))

    def svc_deg(s: str) -> int:
        return sum(1 for ss, _ in train_set if ss == s)

    def lay_deg(l: str) -> int:
        return sum(1 for _, ll in train_set if ll == l)

    # Ensure every service has degree >= 2
    for s in s_perm:
        while svc_deg(s) < 2:
            cands = [l for l in l_perm if (s, l) not in train_set]
            cands.sort(key=lambda l: (lay_deg(l), rng.random()))
            train_set.add((s, cands[0]))

    # Ensure every layer has degree >= 2
    for l in l_perm:
        while lay_deg(l) < 2:
            cands = [s for s in s_perm if (s, l) not in train_set]
            cands.sort(key=lambda s: (svc_deg(s), rng.random()))
            train_set.add((cands[0], l))

    # Optionally add a few extra random edges on larger grids while keeping ample unseen pairs
    min_unseen = max(3, total_cells // 3)
    upper = min(max_train_pairs, total_cells - min_unseen)
    if upper > len(train_set):
        target_train = rng.randint(len(train_set), upper)
        remaining = [(s, l) for s in services for l in layers if (s, l) not in train_set]
        rng.shuffle(remaining)
        for pair in remaining[: target_train - len(train_set)]:
            train_set.add(pair)

    unseen_list = [(s, l) for s in services for l in layers if (s, l) not in train_set]
    train_list = sorted(train_set)
    rng.shuffle(train_list)
    rng.shuffle(unseen_list)

    assert len(unseen_list) >= 3
    assert train_set.isdisjoint(set(unseen_list))
    assert all(svc_deg(s) >= 2 for s in services)
    assert all(lay_deg(l) >= 2 for l in layers)
    assert _is_bipartite_connected(services, layers, train_set)
    return train_list, unseen_list


# ---------------------------------------------------------------------------
# Diverse Task Spec Generator
# ---------------------------------------------------------------------------
def _describe_op(op: str, arg1: str, arg2: str, val_key: str, factor: float) -> tuple[str, str]:
    if op == "sum_above_scaled":
        return (
            f"filter items with `float(item['{val_key}']) >= {arg2}`, scale each by `{factor}`, and sum them (0.0 if none)",
            f"Compute scaled total `{val_key}` across `{arg1}` at or above `{arg2}`.",
        )
    if op == "avg_above_scaled":
        return (
            f"filter items with `float(item['{val_key}']) >= {arg2}`, scale each by `{factor}`, and average them (0.0 if none)",
            f"Compute scaled mean `{val_key}` across `{arg1}` at or above `{arg2}`.",
        )
    if op == "sum_below_offset":
        return (
            f"filter items with `float(item['{val_key}']) <= {arg2}`, add `{factor}` to each, and sum them (0.0 if none)",
            f"Sum offset-adjusted `{val_key}` for `{arg1}` at or below `{arg2}`.",
        )
    if op == "avg_below_offset":
        return (
            f"filter items with `float(item['{val_key}']) <= {arg2}`, add `{factor}` to each, and average them (0.0 if none)",
            f"Compute offset-adjusted average `{val_key}` for `{arg1}` at or below `{arg2}`.",
        )
    if op == "max_above_scaled":
        return (
            f"filter items with `float(item['{val_key}']) >= {arg2}`, scale each by `{factor}`, and take `max` (0.0 if none)",
            f"Find maximum scaled `{val_key}` among `{arg1}` at or above `{arg2}`.",
        )
    if op == "excess_sum_scaled":
        return (
            f"filter items with `float(item['{val_key}']) > {arg2}`, compute `(val - {arg2}) * {factor}`, and sum them (0.0 if none)",
            f"Compute scaled excess of `{val_key}` strictly above `{arg2}` across `{arg1}`.",
        )
    if op == "ratio_above_scaled":
        return (
            f"filter items with `float(item['{val_key}']) >= {arg2}`, and compute `(len(matched) / len({arg1})) * {factor}`",
            f"Compute scaled fraction of `{arg1}` with `{val_key}` at or above `{arg2}`.",
        )
    if op == "min_above_offset":
        return (
            f"filter items with `float(item['{val_key}']) >= {arg2}`, add `{factor}` to each, and take `min` (0.0 if none)",
            f"Find minimum offset-adjusted `{val_key}` among `{arg1}` at or above `{arg2}`.",
        )
    raise ValueError(f"Unknown op: {op}")


def make_diverse_task_spec(
    service: str,
    layer: str,
    used_fns: set[str],
    rng: random.Random,
    include_test_cases: bool,
) -> dict[str, Any]:
    """Generate a realistic, non-repeating task specification with varied phrasing."""
    for _ in range(200):
        verb = rng.choice(ACTION_VERBS)
        mod = rng.choice(MODIFIERS)
        arg1, val_key, arg2, noun = rng.choice(ENTITY_SPECS)
        suf = rng.choice(SUFFIXES)
        parts = [verb, mod, arg1] + ([suf] if suf else [])
        fn_name = "_".join(parts)
        if fn_name not in used_fns:
            used_fns.add(fn_name)
            break
    else:
        raise RuntimeError("Failed to generate unique function name after 200 attempts")

    op = rng.choice(OPERATIONS)
    factor = rng.choice(FACTORS)
    const_name = f"DEFAULT_{val_key.upper()}_FACTOR"
    helper_name = f"_extract_{val_key}_{fn_name[:18]}"
    op_exact, short_doc = _describe_op(op, arg1, arg2, val_key, factor)

    tmpl = rng.choice(PROMPT_TEMPLATES)
    task_prompt = tmpl.format(
        service=service,
        layer=layer,
        fn_name=fn_name,
        arg1=arg1,
        arg2=arg2,
        val_key=val_key,
        noun=noun,
        op_exact=op_exact,
    )

    spec: dict[str, Any] = {
        "service": service,
        "layer": layer,
        "pair": f"{service}__{layer}",
        "func_name": fn_name,
        "arg1_name": arg1,
        "arg2_name": arg2,
        "val_key": val_key,
        "op": op,
        "factor": factor,
        "const_name": const_name,
        "helper_name": helper_name,
        "label_prefix": f"{service}:{layer}:{verb}_{arg1}",
        "short_doc": short_doc,
        "task_prompt": task_prompt,
    }

    if include_test_cases:
        t1_vals = [round(rng.uniform(2.0, 40.0), 2) for _ in range(5)]
        t1_arg2 = round(sorted(t1_vals)[2], 2)
        t1_recs = [{val_key: v, "id": idx} for idx, v in enumerate(t1_vals)]
        exp1_val, exp1_cnt = compute_reference_value(op, t1_recs, val_key, t1_arg2, factor)

        t2_vals = [round(rng.uniform(5.0, 80.0), 2) for _ in range(6)]
        t2_arg2 = round(sorted(t2_vals)[1], 2)
        t2_recs = [{val_key: v, "id": idx} for idx, v in enumerate(t2_vals)]
        exp2_val, exp2_cnt = compute_reference_value(op, t2_recs, val_key, t2_arg2, factor)

        spec["test_cases"] = [
            {
                "records": t1_recs,
                "arg2": t1_arg2,
                "expected_value": round(exp1_val, 6),
                "expected_count": exp1_cnt,
                "expect_error": False,
            },
            {
                "records": t2_recs,
                "arg2": t2_arg2,
                "expected_value": round(exp2_val, 6),
                "expected_count": exp2_cnt,
                "expect_error": False,
            },
            {"records": [], "arg2": 1.0, "expect_error": True},
        ]

    return spec


# ---------------------------------------------------------------------------
# Single World Builder (Pure & Deterministic given seed)
# ---------------------------------------------------------------------------
def build_diverse_world(
    world_id: str,
    split: str,
    seed: int,
    n_history: int,
    n_familiar: int,
    n_unseen: int,
    verify_unit_tests: bool = True,
) -> dict[str, Any]:
    """Build one completely independent, self-verified anti-memorization Repo World."""
    rng = random.Random(seed)

    n_services = rng.randint(3, 6)
    n_layers = rng.randint(3, 6)
    services = rng.sample(SERVICE_POOL, n_services)
    layers = rng.sample(LAYER_POOL, n_layers)

    rule_binding = sample_rule_binding(rng)
    world_rules = sample_diverse_world_rules(services, layers, rule_binding, rng)
    train_pairs, unseen_pairs = sample_connected_bipartite_split(
        services=services,
        layers=layers,
        max_train_pairs=min(18, n_history),
        rng=rng,
    )

    used_fns: set[str] = set()

    # 1. History PRs: cover EVERY train_pair at least once, then distribute remaining slots evenly
    hist_pair_schedule: list[tuple[str, str]] = []
    while len(hist_pair_schedule) < n_history:
        chunk = list(train_pairs)
        rng.shuffle(chunk)
        hist_pair_schedule.extend(chunk)
    hist_pair_schedule = hist_pair_schedule[:n_history]
    rng.shuffle(hist_pair_schedule)

    history: list[dict[str, Any]] = []
    for svc, lay in hist_pair_schedule:
        eff = effective_rules_from_world(world_rules, svc, lay)
        spec = make_diverse_task_spec(svc, lay, used_fns, rng, include_test_cases=False)
        code = render_canonical_code(spec, eff)
        ast_res = check_conventions_ast(code, spec["func_name"], eff)
        if not ast_res["all_passed"]:
            raise AssertionError(f"History AST failed {world_id} {spec['func_name']}: {ast_res}")
        if world_id in spec["task_prompt"] or world_id in code:
            raise AssertionError(f"world_id leakage detected in history of {world_id}")
        history.append({
            "service": svc,
            "layer": lay,
            "pair": f"{svc}__{lay}",
            "func_name": spec["func_name"],
            "task_prompt": spec["task_prompt"],
            "accepted_code": code,
        })

    # Helper to build test splits
    def _build_test_split(pair_pool: list[tuple[str, str]], count: int) -> list[dict[str, Any]]:
        sched: list[tuple[str, str]] = []
        while len(sched) < count:
            chunk = list(pair_pool)
            rng.shuffle(chunk)
            sched.extend(chunk)
        sched = sched[:count]

        tasks: list[dict[str, Any]] = []
        for svc, lay in sched:
            eff = effective_rules_from_world(world_rules, svc, lay)
            inv = {k: 1 - v for k, v in eff.items()}
            spec = make_diverse_task_spec(svc, lay, used_fns, rng, include_test_cases=True)
            ref_code = render_canonical_code(spec, eff)
            ast_ok = check_conventions_ast(ref_code, spec["func_name"], eff)
            if not ast_ok["all_passed"]:
                raise AssertionError(f"Test AST failed {world_id} {spec['func_name']}: {ast_ok}")
            ast_inv = check_conventions_ast(ref_code, spec["func_name"], inv)
            if ast_inv["n_passed"] != 0:
                raise AssertionError(
                    f"Inverted rule leak ({ast_inv['n_passed']}/16) in {world_id} {spec['func_name']}: {ast_inv['rule_pass']}"
                )
            if verify_unit_tests:
                fn_ok = evaluate_functional_tests(ref_code, spec["func_name"], spec["arg2_name"], spec["test_cases"])
                if not fn_ok["all_tests_passed"]:
                    raise AssertionError(f"Unit test failed {world_id} {spec['func_name']}: {fn_ok}")
            if world_id in spec["task_prompt"] or world_id in ref_code:
                raise AssertionError(f"world_id leakage detected in test task of {world_id}")

            tasks.append({
                "service": svc,
                "layer": lay,
                "pair": f"{svc}__{lay}",
                "func_name": spec["func_name"],
                "arg1_name": spec["arg1_name"],
                "arg2_name": spec["arg2_name"],
                "val_key": spec["val_key"],
                "op": spec["op"],
                "factor": spec["factor"],
                "task_prompt": spec["task_prompt"],
                "target_rules": eff,
                "reference_code": ref_code,
                "test_cases": spec["test_cases"],
            })
        return tasks

    test_familiar_pair = _build_test_split(train_pairs, n_familiar)
    test_unseen_pair = _build_test_split(unseen_pairs, n_unseen)

    # Strict anti-leakage & disjointness assertions
    hist_pairs = {h["pair"] for h in history}
    hist_fns = {h["func_name"] for h in history}
    fam_pairs = {t["pair"] for t in test_familiar_pair}
    fam_fns = {t["func_name"] for t in test_familiar_pair}
    unseen_test_pairs = {t["pair"] for t in test_unseen_pair}
    unseen_fns = {t["func_name"] for t in test_unseen_pair}

    assert hist_pairs.isdisjoint(unseen_test_pairs), f"Pair overlap in {world_id}: {hist_pairs & unseen_test_pairs}"
    assert fam_pairs.issubset(hist_pairs), f"Familiar pairs not subset of history pairs in {world_id}"
    assert hist_fns.isdisjoint(fam_fns), f"Func overlap (hist vs familiar) in {world_id}"
    assert hist_fns.isdisjoint(unseen_fns), f"Func overlap (hist vs unseen) in {world_id}"
    assert fam_fns.isdisjoint(unseen_fns), f"Func overlap (familiar vs unseen) in {world_id}"

    return {
        "world_id": world_id,
        "split": split,
        "mode": "faz0_diverse_2axis",
        "n_services": n_services,
        "n_layers": n_layers,
        "services": services,
        "layers": layers,
        "rule_binding": rule_binding,
        "rules": world_rules,
        "train_pairs": [f"{s}__{l}" for s, l in train_pairs],
        "unseen_pairs": [f"{s}__{l}" for s, l in unseen_pairs],
        "n_history": len(history),
        "n_test_familiar_pair": len(test_familiar_pair),
        "n_test_unseen_pair": len(test_unseen_pair),
        "history": history,
        "test_familiar_pair": test_familiar_pair,
        "test_unseen_pair": test_unseen_pair,
    }


def _worker_build(job: tuple[str, str, int, int, int, int, bool]) -> dict[str, Any]:
    return build_diverse_world(*job)


def summarize_split(worlds: list[dict[str, Any]]) -> dict[str, Any]:
    nw = max(1, len(worlds))
    unseen_cc = [compute_copycat_baseline(w["history"], w["test_unseen_pair"], w) for w in worlds]
    fam_cc = [compute_copycat_baseline(w["history"], w["test_familiar_pair"], w) for w in worlds]
    unseen_ceil = [compute_diverse_ceiling(w["history"], w["test_unseen_pair"], w) for w in worlds]
    fam_ceil = [compute_diverse_ceiling(w["history"], w["test_familiar_pair"], w) for w in worlds]

    grid_counts = Counter(f"{w['n_services']}x{w['n_layers']}" for w in worlds)
    avg_svc_rules = sum(len(w["rule_binding"]["service"]) for w in worlds) / nw
    avg_lay_rules = sum(len(w["rule_binding"]["layer"]) for w in worlds) / nw
    avg_glob_rules = sum(len(w["rule_binding"]["global"]) for w in worlds) / nw

    unique_fns = set()
    for w in worlds:
        for h in w["history"]:
            unique_fns.add(h["func_name"])
        for t in w["test_familiar_pair"]:
            unique_fns.add(t["func_name"])
        for t in w["test_unseen_pair"]:
            unique_fns.add(t["func_name"])

    return {
        "n_worlds": len(worlds),
        "history_per_world": worlds[0]["n_history"] if worlds else 0,
        "test_familiar_per_world": worlds[0]["n_test_familiar_pair"] if worlds else 0,
        "test_unseen_per_world": worlds[0]["n_test_unseen_pair"] if worlds else 0,
        "unique_func_names": len(unique_fns),
        "avg_rule_binding_counts": {
            "service": round(avg_svc_rules, 2),
            "layer": round(avg_lay_rules, 2),
            "global": round(avg_glob_rules, 2),
        },
        "grid_shape_distribution": dict(sorted(grid_counts.items())),
        "unseen_copycat_baseline_mean": {
            "same_service_copycat_pct": round(sum(c["same_service_copycat_pct"] for c in unseen_cc) / nw, 2),
            "same_layer_copycat_pct": round(sum(c["same_layer_copycat_pct"] for c in unseen_cc) / nw, 2),
            "max_copycat_pct": round(sum(c["max_copycat_pct"] for c in unseen_cc) / nw, 2),
            "per_task_best_copycat_pct": round(sum(c["per_task_best_copycat_pct"] for c in unseen_cc) / nw, 2),
            "random_history_copycat_pct": round(sum(c["random_history_copycat_pct"] for c in unseen_cc) / nw, 2),
        },
        "familiar_copycat_baseline_mean": {
            "same_service_copycat_pct": round(sum(c["same_service_copycat_pct"] for c in fam_cc) / nw, 2),
            "same_layer_copycat_pct": round(sum(c["same_layer_copycat_pct"] for c in fam_cc) / nw, 2),
            "max_copycat_pct": round(sum(c["max_copycat_pct"] for c in fam_cc) / nw, 2),
        },
        "unseen_analytical_ceiling_mean": {
            "ceiling_rule_pct": round(sum(c["ceiling_rule_pct"] for c in unseen_ceil) / nw, 2),
            "ceiling_all16_pct": round(sum(c["ceiling_all16_pct"] for c in unseen_ceil) / nw, 2),
        },
        "familiar_analytical_ceiling_mean": {
            "ceiling_rule_pct": round(sum(c["ceiling_rule_pct"] for c in fam_ceil) / nw, 2),
            "ceiling_all16_pct": round(sum(c["ceiling_all16_pct"] for c in fam_ceil) / nw, 2),
        },
    }


def generate_all_splits(
    out_dir: Path,
    base_seed: int = 2031,
    n_train: int = 2000,
    n_val: int = 100,
    n_locked_per_group: int = 40,
    workers: int = 0,
    verify_train_unit_tests: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = workers if workers > 0 else max(1, min(16, cpu_count()))

    split_specs = [
        ("train", f"train_{n_train}.jsonl.gz", "diverse_train", 4, n_train, 24, 4, 4, 100_000, verify_train_unit_tests),
        ("val", f"val_{n_val}.jsonl.gz", "diverse_val", 3, n_val, 32, 8, 8, 200_000, True),
        ("locked_p1", f"locked_p1_{n_locked_per_group}.jsonl.gz", "diverse_locked_p1", 2, n_locked_per_group, 32, 8, 8, 300_000, True),
        ("locked_p2", f"locked_p2_{n_locked_per_group}.jsonl.gz", "diverse_locked_p2", 2, n_locked_per_group, 32, 8, 8, 400_000, True),
        ("locked_p3", f"locked_p3_{n_locked_per_group}.jsonl.gz", "diverse_locked_p3", 2, n_locked_per_group, 32, 8, 8, 500_000, True),
    ]

    stats: dict[str, Any] = {
        "base_seed": base_seed,
        "total_worlds": 0,
        "service_pool_size": len(SERVICE_POOL),
        "layer_pool_size": len(LAYER_POOL),
        "prompt_templates": len(PROMPT_TEMPLATES),
        "verification": {
            "ast_pass_rate_pct": 100.0,
            "inverted_rule_leak_pct": 0.0,
            "val_and_locked_unit_test_pass_rate_pct": 100.0,
            "train_unit_test_verified": bool(verify_train_unit_tests),
            "world_id_leakage_count": 0,
        },
        "splits": {},
    }

    with Pool(processes=n_workers) if n_workers > 1 else _SingleProcPool() as pool:
        for split_name, fname, prefix, width, count, n_hist, n_fam, n_uns, seed_off, verify_ut in split_specs:
            st0 = time.perf_counter()
            jobs = [
                (f"{prefix}_{i:0{width}d}", split_name, base_seed + seed_off + i, n_hist, n_fam, n_uns, verify_ut)
                for i in range(count)
            ]
            worlds = list(pool.map(_worker_build, jobs, chunksize=max(1, len(jobs) // (n_workers * 4) or 1)))
            fpath = out_dir / fname
            save_jsonl_gz(fpath, worlds)
            s_summary = summarize_split(worlds)
            s_summary["file"] = fname
            s_summary["file_size_mb"] = round(fpath.stat().st_size / (1024 * 1024), 2)
            s_summary["gen_wall_sec"] = round(time.perf_counter() - st0, 2)
            stats["splits"][split_name] = s_summary
            stats["total_worlds"] += len(worlds)
            cc = s_summary["unseen_copycat_baseline_mean"]
            cl = s_summary["unseen_analytical_ceiling_mean"]
            print(
                f"[diverse-gen] {fname:<24} | worlds={len(worlds):4d} | size={s_summary['file_size_mb']:5.2f} MB | "
                f"copycat(svc={cc['same_service_copycat_pct']:.2f}%, lay={cc['same_layer_copycat_pct']:.2f}%, max={cc['max_copycat_pct']:.2f}%) | "
                f"ceiling={cl['ceiling_rule_pct']:.2f}% | {s_summary['gen_wall_sec']:.1f}s",
                flush=True,
            )

    stats["total_wall_sec"] = round(time.perf_counter() - t0, 2)
    save_json_atomic(out_dir / "dataset_stats.json", stats)
    return stats


class _SingleProcPool:
    def __enter__(self) -> "_SingleProcPool":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def map(self, fn: Any, iterable: Any, chunksize: int = 1) -> list[Any]:
        _ = chunksize
        return [fn(x) for x in iterable]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Faz 0 anti-memorization diverse DCM v2 worlds (2,220 worlds).")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/dcm_v2_diverse")
    ap.add_argument("--seed", type=int, default=2031)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--n-locked-per-group", type=int, default=40)
    ap.add_argument("--workers", type=int, default=0, help="CPU worker count (0 = auto).")
    ap.add_argument("--skip-train-unit-tests", action="store_true", help="Verify AST on all, unit tests on val/locked only.")
    args = ap.parse_args()

    stats = generate_all_splits(
        out_dir=args.out_dir,
        base_seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
        n_locked_per_group=args.n_locked_per_group,
        workers=args.workers,
        verify_train_unit_tests=not args.skip_train_unit_tests,
    )
    print(f"[diverse-gen DONE] Generated {stats['total_worlds']} worlds in {stats['total_wall_sec']:.2f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
