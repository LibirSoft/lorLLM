"""Synthetic Zero-Leakage Executable Python Libraries for Dual-LoRA Continual Learning.

Topic A — `narel`: Warehouse, stock, reservations, lot holds, reorder & fulfillment (40 functions).
Topic B — `veyra`: Scheduling, resource allocation, preemption & DAG dependencies (40 functions).

Every library is deterministically parameterized by `seed` so:
  - Base LLMs have ~0% zero-shot pass@1 (brand-new function names, proprietary kwargs,
    custom error codes NRL-101..140 / VYR-201..240, proprietary return envelopes & business rules).
  - Every generated training/validation/test solution executes against the REAL runtime library
    inside an isolated namespace and is 100% deterministically verified via hidden unit tests.
"""
from __future__ import annotations

import ast
import math
import random
import re
import types
from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# 40 Distinct Domain Operations for Topic A (Narel) & Topic B (Veyra)
# ---------------------------------------------------------------------------
NAREL_SPECS: list[dict[str, Any]] = [
    # Group 1: Stock & Lot Intake (10 ops)
    {"id": 1, "name": "intake_lot_batch", "concept": "register an incoming warehouse lot batch", "kind": "intake", "arg1": "lot_qty", "arg2": "unit_cost", "out_key": "booked_total"},
    {"id": 2, "name": "stage_dock_pallet", "concept": "stage a pallet at the receiving dock", "kind": "intake", "arg1": "pallet_units", "arg2": "tare_kg", "out_key": "staged_weight"},
    {"id": 3, "name": "verify_crate_seal", "concept": "verify crate seal integrity and compute cleared count", "kind": "intake", "arg1": "crate_count", "arg2": "defect_cap", "out_key": "cleared_crates"},
    {"id": 4, "name": "quarantine_lot_hold", "concept": "place suspect inventory under lot quarantine hold", "kind": "intake", "arg1": "lot_items", "arg2": "risk_band", "out_key": "held_units"},
    {"id": 5, "name": "release_qc_stock", "concept": "release quality-checked stock into active inventory", "kind": "intake", "arg1": "qc_units", "arg2": "pass_ratio", "out_key": "released_qty"},
    {"id": 6, "name": "log_coldchain_drop", "concept": "record a cold-chain delivery batch", "kind": "intake", "arg1": "chilled_qty", "arg2": "temp_margin", "out_key": "accepted_cold"},
    {"id": 7, "name": "absorb_return_sku", "concept": "absorb returned SKU stock after restock haircut", "kind": "intake", "arg1": "ret_units", "arg2": "grade_tier", "out_key": "restocked_qty"},
    {"id": 8, "name": "split_bulk_drum", "concept": "split bulk drum volume into sellable units", "kind": "intake", "arg1": "drum_liters", "arg2": "pack_size", "out_key": "packed_units"},
    {"id": 9, "name": "stamp_expiry_lot", "concept": "stamp expiry shelf-life score on an incoming lot", "kind": "intake", "arg1": "shelf_days", "arg2": "batch_qty", "out_key": "fresh_score"},
    {"id": 10, "name": "merge_vendor_asn", "concept": "reconcile vendor advance shipment notice quantities", "kind": "intake", "arg1": "asn_units", "arg2": "variance_tol", "out_key": "reconciled_qty"},
    # Group 2: Reservations & Allocation (10 ops)
    {"id": 11, "name": "lock_bin_reserve", "concept": "lock an inventory reservation against a storage bin", "kind": "reserve", "arg1": "req_units", "arg2": "avail_units", "out_key": "locked_qty"},
    {"id": 12, "name": "claim_priority_hold", "concept": "claim a priority fulfillment reservation hold", "kind": "reserve", "arg1": "order_qty", "arg2": "tier_rank", "out_key": "claimed_qty"},
    {"id": 13, "name": "extend_hold_lease", "concept": "extend the TTL window of an active stock hold", "kind": "reserve", "arg1": "cur_ttl", "arg2": "extra_mins", "out_key": "new_ttl"},
    {"id": 14, "name": "carve_buffer_stock", "concept": "carve safety buffer units from free stock", "kind": "reserve", "arg1": "free_qty", "arg2": "safety_pct", "out_key": "buffer_qty"},
    {"id": 15, "name": "pin_channel_quota", "concept": "pin channel quota allocation for a storefront", "kind": "reserve", "arg1": "quota_req", "arg2": "pool_cap", "out_key": "pinned_quota"},
    {"id": 16, "name": "prealloc_wave_pick", "concept": "pre-allocate units for a wave picking run", "kind": "reserve", "arg1": "wave_demand", "arg2": "zone_stock", "out_key": "wave_alloc"},
    {"id": 17, "name": "ringfence_vip_lot", "concept": "ringfence stock units for VIP contract fulfillment", "kind": "reserve", "arg1": "vip_need", "arg2": "lot_bal", "out_key": "fenced_qty"},
    {"id": 18, "name": "thaw_expired_hold", "concept": "release expired reservation holds back to free pool", "kind": "reserve", "arg1": "held_bal", "arg2": "age_mins", "out_key": "thawed_qty"},
    {"id": 19, "name": "swap_reserve_aisle", "concept": "transfer a reservation across warehouse aisles", "kind": "reserve", "arg1": "move_qty", "arg2": "aisle_cap", "out_key": "moved_qty"},
    {"id": 20, "name": "cap_backorder_slip", "concept": "cap backorder slip units against inbound supply", "kind": "reserve", "arg1": "back_qty", "arg2": "inbound_qty", "out_key": "capped_back"},
    # Group 3: Picking, Packing & Dispatch (10 ops)
    {"id": 21, "name": "commit_shelf_pick", "concept": "commit picked units from a shelf slot", "kind": "fulfill", "arg1": "pick_qty", "arg2": "slot_bal", "out_key": "picked_net"},
    {"id": 22, "name": "seal_parcel_carton", "concept": "pack items into a parcel carton and compute billable mass", "kind": "fulfill", "arg1": "item_count", "arg2": "unit_grams", "out_key": "parcel_mass"},
    {"id": 23, "name": "route_carrier_bay", "concept": "compute bay load score for carrier dispatch", "kind": "fulfill", "arg1": "carton_qty", "arg2": "bay_limit", "out_key": "bay_load"},
    {"id": 24, "name": "stage_express_tote", "concept": "stage an express tote for rapid dispatch", "kind": "fulfill", "arg1": "tote_items", "arg2": "sla_mins", "out_key": "express_score"},
    {"id": 25, "name": "verify_manifest_sum", "concept": "verify outbound manifest unit checksum", "kind": "fulfill", "arg1": "scan_qty", "arg2": "exp_qty", "out_key": "verified_qty"},
    {"id": 26, "name": "split_multi_carton", "concept": "split an order into cartons under weight ceiling", "kind": "fulfill", "arg1": "total_items", "arg2": "max_per_box", "out_key": "box_count"},
    {"id": 27, "name": "weigh_pallet_load", "concept": "compute gross pallet load including wrap allowance", "kind": "fulfill", "arg1": "net_kg", "arg2": "box_qty", "out_key": "gross_kg"},
    {"id": 28, "name": "emit_bol_tally", "concept": "tally bill-of-lading pieces for freight pickup", "kind": "fulfill", "arg1": "skid_qty", "arg2": "pieces_skid", "out_key": "bol_pieces"},
    {"id": 29, "name": "flag_short_pick", "concept": "compute shortage delta on a partial shelf pick", "kind": "fulfill", "arg1": "ordered_qty", "arg2": "found_qty", "out_key": "short_delta"},
    {"id": 30, "name": "close_dispatch_wave", "concept": "close a dispatch wave and compute net throughput", "kind": "fulfill", "arg1": "shipped_qty", "arg2": "canceled_qty", "out_key": "wave_net"},
    # Group 4: Reorder, Audit & Slotting (10 ops)
    {"id": 31, "name": "calc_reorder_point", "concept": "calculate SKU reorder trigger point", "kind": "audit", "arg1": "daily_burn", "arg2": "lead_days", "out_key": "reorder_pt"},
    {"id": 32, "name": "audit_bin_drift", "concept": "measure cycle-count inventory drift for a bin", "kind": "audit", "arg1": "book_qty", "arg2": "phys_qty", "out_key": "drift_abs"},
    {"id": 33, "name": "score_aisle_heat", "concept": "score aisle pick velocity heat index", "kind": "audit", "arg1": "picks_day", "arg2": "sku_slots", "out_key": "heat_index"},
    {"id": 34, "name": "rebalance_bin_tier", "concept": "compute stock transfer needed to rebalance a bin tier", "kind": "audit", "arg1": "src_bal", "arg2": "target_bal", "out_key": "transfer_qty"},
    {"id": 35, "name": "trim_dead_stock", "concept": "calculate markdown clearance volume for slow stock", "kind": "audit", "arg1": "idle_qty", "arg2": "idle_days", "out_key": "trim_qty"},
    {"id": 36, "name": "price_storage_rent", "concept": "price warehouse bin storage rent fee", "kind": "audit", "arg1": "pallet_days", "arg2": "zone_rate", "out_key": "rent_fee"},
    {"id": 37, "name": "forecast_safety_pad", "concept": "forecast seasonal safety stock padding", "kind": "audit", "arg1": "base_demand", "arg2": "surge_idx", "out_key": "pad_units"},
    {"id": 38, "name": "rank_lot_fefo", "concept": "rank lot FEFO dispatch priority score", "kind": "audit", "arg1": "days_left", "arg2": "lot_size", "out_key": "fefo_rank"},
    {"id": 39, "name": "cap_shrink_writeoff", "concept": "compute approved inventory shrinkage write-off", "kind": "audit", "arg1": "lost_units", "arg2": "unit_val", "out_key": "writeoff_amt"},
    {"id": 40, "name": "rollup_site_health", "concept": "roll up warehouse site fill-rate health metric", "kind": "audit", "arg1": "filled_ord", "arg2": "total_ord", "out_key": "health_pct"},
]

VEYRA_SPECS: list[dict[str, Any]] = [
    # Group 1: Slot Windows & Cadence (10 ops)
    {"id": 1, "name": "claim_slot_window", "concept": "claim an execution slot window on a worker lane", "kind": "slot", "arg1": "dur_secs", "arg2": "lane_cap", "out_key": "granted_secs"},
    {"id": 2, "name": "align_cron_tick", "concept": "align a job interval to the scheduler tick quantum", "kind": "slot", "arg1": "raw_secs", "arg2": "tick_step", "out_key": "aligned_secs"},
    {"id": 3, "name": "shift_blackout_gap", "concept": "shift a scheduled start past a maintenance blackout", "kind": "slot", "arg1": "start_min", "arg2": "gap_mins", "out_key": "shifted_min"},
    {"id": 4, "name": "pack_batch_frame", "concept": "pack task durations into a fixed execution frame", "kind": "slot", "arg1": "task_count", "arg2": "unit_ms", "out_key": "frame_ms"},
    {"id": 5, "name": "extend_lease_ttl", "concept": "renew a worker execution lease duration", "kind": "slot", "arg1": "cur_lease", "arg2": "renew_sec", "out_key": "total_lease"},
    {"id": 6, "name": "jitter_retry_wait", "concept": "compute deterministic retry backoff wait time", "kind": "slot", "arg1": "attempt_no", "arg2": "base_ms", "out_key": "wait_ms"},
    {"id": 7, "name": "slice_burst_epoch", "concept": "slice a burst job into bounded time epochs", "kind": "slot", "arg1": "total_ms", "arg2": "epoch_ms", "out_key": "epoch_cnt"},
    {"id": 8, "name": "pad_warmup_lead", "concept": "add container warmup lead time to a job window", "kind": "slot", "arg1": "run_sec", "arg2": "cold_sec", "out_key": "padded_sec"},
    {"id": 9, "name": "clamp_deadline_slack", "concept": "compute remaining deadline slack before timeout", "kind": "slot", "arg1": "due_sec", "arg2": "est_sec", "out_key": "slack_sec"},
    {"id": 10, "name": "merge_idle_spans", "concept": "merge adjacent idle worker spans into net capacity", "kind": "slot", "arg1": "span_a", "arg2": "span_b", "out_key": "merged_span"},
    # Group 2: Resource Allocation & Quotas (10 ops)
    {"id": 11, "name": "bind_core_share", "concept": "bind CPU core shares to a compute job", "kind": "alloc", "arg1": "req_cores", "arg2": "node_cores", "out_key": "bound_cores"},
    {"id": 12, "name": "carve_vram_slice", "concept": "carve GPU VRAM megabytes from a host pool", "kind": "alloc", "arg1": "req_mb", "arg2": "free_mb", "out_key": "carved_mb"},
    {"id": 13, "name": "assign_io_tokens", "concept": "assign disk I/O token budget to a pipeline stage", "kind": "alloc", "arg1": "stage_wt", "arg2": "pool_iops", "out_key": "io_budget"},
    {"id": 14, "name": "pin_numa_worker", "concept": "compute NUMA worker concurrency allocation", "kind": "alloc", "arg1": "threads", "arg2": "socket_cap", "out_key": "pinned_thr"},
    {"id": 15, "name": "reserve_net_lane", "concept": "reserve network bandwidth slice for data shuffle", "kind": "alloc", "arg1": "req_mbps", "arg2": "link_mbps", "out_key": "net_slice"},
    {"id": 16, "name": "balance_shard_pool", "concept": "distribute shards across available worker nodes", "kind": "alloc", "arg1": "shard_cnt", "arg2": "node_cnt", "out_key": "per_node"},
    {"id": 17, "name": "meter_tenant_burst", "concept": "meter tenant burst credits against quota ceiling", "kind": "alloc", "arg1": "burst_req", "arg2": "cred_bal", "out_key": "burst_ok"},
    {"id": 18, "name": "reclaim_zombie_mem", "concept": "reclaim idle memory pages from stalled tasks", "kind": "alloc", "arg1": "alloc_mb", "arg2": "used_mb", "out_key": "freed_mb"},
    {"id": 19, "name": "scale_replica_set", "concept": "compute target replica count under load pressure", "kind": "alloc", "arg1": "cur_reps", "arg2": "load_pct", "out_key": "next_reps"},
    {"id": 20, "name": "cap_queue_inflight", "concept": "cap concurrent in-flight tasks for a queue", "kind": "alloc", "arg1": "pending_n", "arg2": "max_conc", "out_key": "admitted_n"},
    # Group 3: Priority & Preemption (10 ops)
    {"id": 21, "name": "preempt_lease_unit", "concept": "compute preemption priority delta for evicting a lease", "kind": "preempt", "arg1": "challenger_p", "arg2": "holder_p", "out_key": "evict_score"},
    {"id": 22, "name": "boost_aging_job", "concept": "apply starvation aging boost to a waiting job", "kind": "preempt", "arg1": "base_prio", "arg2": "wait_mins", "out_key": "eff_prio"},
    {"id": 23, "name": "rank_urgent_queue", "concept": "compute urgency rank from priority and SLA weight", "kind": "preempt", "arg1": "prio_lvl", "arg2": "sla_wt", "out_key": "urgent_rank"},
    {"id": 24, "name": "charge_evict_cost", "concept": "compute checkpoint penalty cost for task eviction", "kind": "preempt", "arg1": "elapsed_s", "arg2": "ckpt_rate", "out_key": "evict_cost"},
    {"id": 25, "name": "shield_critical_pod", "concept": "compute disruption shield margin for critical tasks", "kind": "preempt", "arg1": "crit_tier", "arg2": "active_pods", "out_key": "shield_cnt"},
    {"id": 26, "name": "throttle_noisy_peer", "concept": "compute throttle factor for an over-quota tenant", "kind": "preempt", "arg1": "over_pct", "arg2": "base_rate", "out_key": "throttled_r"},
    {"id": 27, "name": "drain_worker_node", "concept": "compute graceful drain timeout for a retiring node", "kind": "preempt", "arg1": "active_jobs", "arg2": "avg_rem_s", "out_key": "drain_sec"},
    {"id": 28, "name": "park_low_tier_run", "concept": "compute deferral delay for parking a low-tier run", "kind": "preempt", "arg1": "queue_len", "arg2": "tier_idx", "out_key": "defer_sec"},
    {"id": 29, "name": "award_fair_weight", "concept": "award fair-share scheduling weight to a team pool", "kind": "preempt", "arg1": "team_jobs", "arg2": "fair_cap", "out_key": "fair_wt"},
    {"id": 30, "name": "demote_flaky_task", "concept": "demote scheduling priority after repeated task crashes", "kind": "preempt", "arg1": "cur_prio", "arg2": "fail_cnt", "out_key": "new_prio"},
    # Group 4: DAG Dependencies & Graph Orchestration (10 ops)
    {"id": 31, "name": "resolve_dag_frontier", "concept": "compute ready DAG frontier width from pending edges", "kind": "dag", "arg1": "total_nodes", "arg2": "blocked_n", "out_key": "ready_cnt"},
    {"id": 32, "name": "measure_crit_path", "concept": "measure critical path duration across two stages", "kind": "dag", "arg1": "stage1_s", "arg2": "stage2_s", "out_key": "crit_sec"},
    {"id": 33, "name": "gate_fanin_join", "concept": "verify fan-in barrier completion count", "kind": "dag", "arg1": "done_up", "arg2": "req_up", "out_key": "join_rem"},
    {"id": 34, "name": "propagate_skip_mask", "concept": "compute downstream skipped nodes after upstream skip", "kind": "dag", "arg1": "child_cnt", "arg2": "depth_lvl", "out_key": "skipped_n"},
    {"id": 35, "name": "budget_dag_parallel", "concept": "compute parallel worker cap for a DAG level", "kind": "dag", "arg1": "level_width", "arg2": "max_par", "out_key": "par_cap"},
    {"id": 36, "name": "score_stage_skew", "concept": "score straggler skew ratio across parallel tasks", "kind": "dag", "arg1": "slow_ms", "arg2": "med_ms", "out_key": "skew_idx"},
    {"id": 37, "name": "plan_ckpt_stride", "concept": "plan DAG checkpoint stride interval", "kind": "dag", "arg1": "step_cnt", "arg2": "risk_lvl", "out_key": "ckpt_every"},
    {"id": 38, "name": "count_retry_wave", "concept": "compute total retry attempts allowed in a DAG wave", "kind": "dag", "arg1": "failed_n", "arg2": "max_tries", "out_key": "retry_ops"},
    {"id": 39, "name": "estimate_dag_eta", "concept": "estimate remaining DAG completion time", "kind": "dag", "arg1": "rem_tasks", "arg2": "rate_min", "out_key": "eta_mins"},
    {"id": 40, "name": "rollup_dag_yield", "concept": "roll up DAG workflow success yield score", "kind": "dag", "arg1": "ok_nodes", "arg2": "all_nodes", "out_key": "yield_pct"},
]


def build_library_blueprint(lib_name: str, seed: int) -> dict[str, Any]:
    """Deterministically generate non-guessable proprietary rules for all 40 functions of a library."""
    assert lib_name in ("narel", "veyra")
    rng = random.Random(seed * 1009 + (17 if lib_name == "narel" else 53))
    base_specs = NAREL_SPECS if lib_name == "narel" else VEYRA_SPECS
    err_prefix = "NRL" if lib_name == "narel" else "VYR"
    err_base = 100 if lib_name == "narel" else 200
    err_class = "NarelError" if lib_name == "narel" else "VeyraError"

    # Proprietary library-level envelope conventions (randomized per seed so base LLM cannot guess!)
    if lib_name == "narel":
        env_key = rng.choice(["data", "ledger", "stock_out"])
        status_field = rng.choice(["status", "state"])
        ok_status = rng.choice(["NAREL_OK", "COMMITTED", "CLEARED"])
        code_field = "rc_code"
    else:
        env_key = rng.choice(["payload", "schedule", "plan_out"])
        status_field = rng.choice(["verdict", "outcome"])
        ok_status = rng.choice(["VEYRA_OK", "SCHEDULED", "ADMITTED"])
        code_field = "vy_code"

    ops: list[dict[str, Any]] = []
    for sp in base_specs:
        # Randomize exact proprietary arithmetic rule & error guard per function!
        formula_mode = rng.choice(["weighted_sum", "capped_ratio", "scaled_diff", "tiered_product"])
        k_mult = rng.choice([1.1, 1.25, 1.5, 2.0, 0.8, 0.9])
        k_bias = rng.choice([2, 3, 5, 7, 10])
        min_arg1 = rng.choice([1, 2, 5])
        max_arg1 = rng.choice([500, 1000, 2000])
        round_digits = rng.choice([1, 2])
        err_code = f"{err_prefix}-{err_base + sp['id']:03d}"
        ok_code = f"{err_prefix}-0{sp['id']:02d}"
        ops.append({
            **sp,
            "formula_mode": formula_mode,
            "k_mult": k_mult,
            "k_bias": k_bias,
            "min_arg1": min_arg1,
            "max_arg1": max_arg1,
            "round_digits": round_digits,
            "err_code": err_code,
            "ok_code": ok_code,
        })

    return {
        "lib_name": lib_name,
        "seed": seed,
        "err_class": err_class,
        "env_key": env_key,
        "status_field": status_field,
        "ok_status": ok_status,
        "code_field": code_field,
        "ops": ops,
    }


def _compute_op_value(op: dict[str, Any], a1: float, a2: float) -> float:
    m = op["formula_mode"]
    km = float(op["k_mult"])
    kb = float(op["k_bias"])
    if m == "weighted_sum":
        val = (a1 * km) + (a2 + kb)
    elif m == "capped_ratio":
        denom = max(1.0, a2 + kb)
        val = min(a1 * km, (a1 / denom) * 100.0 + kb)
    elif m == "scaled_diff":
        val = abs(a1 - a2) * km + kb
    else:  # tiered_product
        val = (a1 + kb) * km + (a2 * 0.5)
    return round(float(val), int(op["round_digits"]))


def instantiate_runtime_module(bp: dict[str, Any]) -> types.ModuleType:
    """Create a REAL, executable Python module object for `narel` or `veyra` from its blueprint."""
    mod = types.ModuleType(bp["lib_name"])

    class _LibError(Exception):
        def __init__(self, code: str, detail: str) -> None:
            super().__init__(f"[{code}] {detail}")
            self.code = code
            self.detail = detail

    _LibError.__name__ = bp["err_class"]
    setattr(mod, bp["err_class"], _LibError)
    setattr(mod, "ENV_KEY", bp["env_key"])
    setattr(mod, "STATUS_FIELD", bp["status_field"])
    setattr(mod, "OK_STATUS", bp["ok_status"])

    def _make_fn(op_cfg: dict[str, Any]):
        a1_name = op_cfg["arg1"]
        a2_name = op_cfg["arg2"]
        min_a1 = op_cfg["min_arg1"]
        max_a1 = op_cfg["max_arg1"]
        err_code = op_cfg["err_code"]
        ok_code = op_cfg["ok_code"]
        out_key = op_cfg["out_key"]
        env_key = bp["env_key"]
        status_field = bp["status_field"]
        ok_status = bp["ok_status"]
        code_field = bp["code_field"]
        fn_name = op_cfg["name"]

        def _impl(**kwargs: Any) -> dict[str, Any]:
            # Strict keyword-only contract! Wrong kwarg names immediately raise TypeError!
            expected = {a1_name, a2_name}
            got = set(kwargs.keys())
            if got != expected:
                raise TypeError(
                    f"{bp['lib_name']}.{fn_name}() requires exact keyword args {sorted(expected)}, got {sorted(got)}"
                )
            v1 = kwargs[a1_name]
            v2 = kwargs[a2_name]
            if not isinstance(v1, (int, float)) or not isinstance(v2, (int, float)):
                raise _LibError(err_code, f"non-numeric inputs for {fn_name}")
            if v1 < min_a1 or v1 > max_a1 or v2 < 0:
                raise _LibError(
                    err_code,
                    f"{a1_name}={v1} out of [{min_a1}, {max_a1}] or negative {a2_name}={v2}",
                )
            val = _compute_op_value(op_cfg, float(v1), float(v2))
            return {
                "lib": bp["lib_name"],
                "op": fn_name,
                status_field: ok_status,
                code_field: ok_code,
                env_key: {
                    out_key: val,
                    "ok_code": ok_code,
                    "input_a": float(v1),
                    "input_b": float(v2),
                },
            }

        _impl.__name__ = fn_name
        return _impl

    for op_cfg in bp["ops"]:
        setattr(mod, op_cfg["name"], _make_fn(op_cfg))

    return mod


def extract_python_code(raw: str) -> str:
    """Extract Python code block if fenced, otherwise return raw stripped text."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return raw.strip()


def execute_solution_tests(
    code: str,
    narel_mod: types.ModuleType,
    veyra_mod: types.ModuleType,
    test_cases: list[dict[str, Any]],
    entry_fn: str = "solve",
) -> dict[str, Any]:
    """Execute generated code against real `narel` / `veyra` runtime modules & hidden unit tests."""
    clean = extract_python_code(code)
    try:
        ast.parse(clean)
    except SyntaxError as e:
        return {"parse_ok": False, "passed": False, "n_passed": 0, "n_total": len(test_cases), "error": f"SyntaxError: {e}"}

    # Provide custom import hook so `import narel` / `import veyra` resolves to our exact seed modules!
    real_import = __import__

    def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        if name == "narel":
            return narel_mod
        if name == "veyra":
            return veyra_mod
        if name in ("math", "typing", "collections", "functools", "itertools", "statistics"):
            return real_import(name, globals_, locals_, fromlist, level)
        raise ImportError(f"Blocked import: {name}")

    safe_builtins = dict(__builtins__) if isinstance(__builtins__, dict) else dict(vars(__builtins__))
    safe_builtins["__import__"] = _safe_import
    ns: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "narel": narel_mod,
        "veyra": veyra_mod,
    }
    try:
        exec(compile(clean, "<generated>", "exec"), ns, ns)
    except Exception as e:
        return {"parse_ok": True, "passed": False, "n_passed": 0, "n_total": len(test_cases), "error": f"ExecError: {type(e).__name__}: {e}"}

    fn = ns.get(entry_fn)
    if not callable(fn):
        return {"parse_ok": True, "passed": False, "n_passed": 0, "n_total": len(test_cases), "error": f"Missing callable `{entry_fn}`"}

    n_ok = 0
    first_err = None
    for tc in test_cases:
        try:
            got = fn(*tc["args"])
        except Exception as e:
            if first_err is None:
                first_err = f"RuntimeError({type(e).__name__}: {e})"
            continue

        exp = tc["expected"]
        if _values_equal(got, exp):
            n_ok += 1
        elif first_err is None:
            first_err = f"Mismatch: got={got!r} vs expected={exp!r}"

    return {
        "parse_ok": True,
        "passed": n_ok == len(test_cases),
        "n_passed": n_ok,
        "n_total": len(test_cases),
        "error": first_err,
    }


def _values_equal(a: Any, b: Any, tol: float = 1e-3) -> bool:
    if isinstance(b, bool):
        return isinstance(a, bool) and a == b
    if isinstance(b, (int, float)):
        return isinstance(a, (int, float)) and not isinstance(a, bool) and abs(float(a) - float(b)) <= tol
    if isinstance(b, str):
        return isinstance(a, str) and a == b
    if isinstance(b, list):
        return isinstance(a, (list, tuple)) and len(a) == len(b) and all(_values_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(b, dict):
        return isinstance(a, dict) and set(a.keys()) == set(b.keys()) and all(_values_equal(a[k], b[k], tol) for k in b)
    return a == b
