"""Reusable utilities for Faz 0 Anti-Memorization DCM v2 benchmarks and diagnostics.

Provides:
  - `load_jsonl_gz` / `save_jsonl_gz` / `save_json_atomic`: compact gzip JSONL & atomic JSON I/O.
  - `get_rule_binding` & `effective_rules_from_world`: unified rule lookup for BOTH legacy 2-axis
    worlds (`worlds_2axis_22.jsonl`) and diverse anti-memorization worlds (`rule_binding` with
    random `service` / `layer` / `global` partitions).
  - `extract_code_rule_bits`: extracts the 16-rule binary fingerprint from any Python module via AST.
  - `compute_copycat_baseline`: exact expected accuracy of a single-example copycat copying
    (a) a random same-service PR, (b) a random same-layer PR, and (c) max of the two.
  - `compute_diverse_ceiling`: exact analytical information ceiling respecting custom `rule_binding`.
  - `score_diverse_tasks`: deterministic AST + unit-test evaluator split into service/layer/global
    rules with optional per-task detailed outputs & copycat-fingerprint diagnostics.
  - `DiverseTwoAxisRetriever`: 2..k reference PR retriever (prioritizing >=1 same-service PR and
    >=1 same-layer PR with ZERO `world_id` leakage).
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import random
from typing import Any, Sequence

try:
    from src.dcm.v2_conventions import (
        ALL_RULES,
        LAYER_RULES,
        SERVICE_RULES,
        check_conventions_ast,
        evaluate_functional_tests,
        extract_python_code,
    )
except ImportError:  # pragma: no cover - when PYTHONPATH=src only
    from dcm.v2_conventions import (
        ALL_RULES,
        LAYER_RULES,
        SERVICE_RULES,
        check_conventions_ast,
        evaluate_functional_tests,
        extract_python_code,
    )

_ALL_ZEROS_RULES: dict[str, int] = {r: 0 for r in ALL_RULES}
_ALL_ONES_RULES: dict[str, int] = {r: 1 for r in ALL_RULES}


# =============================================================================
# 1. File I/O Helpers
# =============================================================================
def load_jsonl_gz(path: str | Path) -> list[dict[str, Any]]:
    """Load a `.jsonl` or `.jsonl.gz` file into a list of parsed JSON dicts."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    records: list[dict[str, Any]] = []
    with opener(p, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl_gz(path: str | Path, records: Sequence[dict[str, Any]], compresslevel: int = 6) -> None:
    """Atomically save records to `.jsonl.gz` or `.jsonl`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    if p.suffix == ".gz":
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=compresslevel) as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    else:
        with tmp.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, p)


def save_json_atomic(path: str | Path, data: dict[str, Any]) -> None:
    """Atomically write pretty-printed JSON to disk."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


# =============================================================================
# 2. Rule Binding & Effective Rule Lookup
# =============================================================================
def _unwrap_rules(world_or_rules: dict[str, Any]) -> dict[str, Any]:
    if "rules" in world_or_rules and isinstance(world_or_rules["rules"], dict):
        return world_or_rules["rules"]
    return world_or_rules


def get_rule_binding(world_or_rules: dict[str, Any]) -> dict[str, list[str]]:
    """Return `{"service": [...], "layer": [...], "global": [...]}` for diverse or legacy 2-axis worlds."""
    if "rule_binding" in world_or_rules and isinstance(world_or_rules["rule_binding"], dict):
        rb = world_or_rules["rule_binding"]
        return {
            "service": list(rb.get("service", [])),
            "layer": list(rb.get("layer", [])),
            "global": list(rb.get("global", [])),
        }

    rules = _unwrap_rules(world_or_rules)
    svc_map = rules.get("service", {})
    lay_map = rules.get("layer", {})
    glob_map = rules.get("global", {})

    if svc_map and lay_map:
        first_svc = next(iter(svc_map.values()))
        first_lay = next(iter(lay_map.values()))
        return {
            "service": list(first_svc.keys()),
            "layer": list(first_lay.keys()),
            "global": list(glob_map.keys()) if isinstance(glob_map, dict) else [],
        }

    return {
        "service": list(SERVICE_RULES),
        "layer": list(LAYER_RULES),
        "global": [],
    }


def effective_rules_from_world(
    world_or_rules: dict[str, Any],
    service: str,
    layer: str,
) -> dict[str, int]:
    """Compute exact 16-rule dict for `(service, layer)` in either legacy 2-axis or diverse worlds."""
    rules = _unwrap_rules(world_or_rules)
    eff: dict[str, int] = {}
    glob_map = rules.get("global")
    if isinstance(glob_map, dict):
        for r, v in glob_map.items():
            eff[r] = int(v)
    for r, v in rules["service"][service].items():
        eff[r] = int(v)
    for r, v in rules["layer"][layer].items():
        eff[r] = int(v)
    return eff


# =============================================================================
# 3. Code 16-Rule Fingerprint Extractor
# =============================================================================
def extract_code_rule_bits(code: str, func_name: str) -> dict[str, int | None]:
    """Extract the 16-rule binary fingerprint (`0`, `1`, or `None`) of a Python module via AST."""
    res0 = check_conventions_ast(code, func_name, _ALL_ZEROS_RULES)
    if not res0["parse_ok"]:
        return {r: None for r in ALL_RULES}
    res1 = check_conventions_ast(code, func_name, _ALL_ONES_RULES)
    bits: dict[str, int | None] = {}
    for r in ALL_RULES:
        p0 = bool(res0["rule_pass"].get(r, False))
        p1 = bool(res1["rule_pass"].get(r, False))
        if p0 and not p1:
            bits[r] = 0
        elif p1 and not p0:
            bits[r] = 1
        else:
            bits[r] = None
    return bits


def match_rule_bits_pct(
    gen_bits: dict[str, int | None],
    ref_rules: dict[str, int],
) -> float:
    """Return exact percentage of ALL_RULES where `gen_bits[r] == ref_rules[r]`."""
    hits = sum(1 for r in ALL_RULES if gen_bits.get(r) == ref_rules.get(r))
    return round(100.0 * hits / float(len(ALL_RULES)), 2)


# =============================================================================
# 4. Exact Copycat Baseline & Analytical Ceiling
# =============================================================================
def _task_target_rules(task: dict[str, Any], world_rules: dict[str, Any]) -> dict[str, int]:
    if "target_rules" in task and isinstance(task["target_rules"], dict):
        return {r: int(task["target_rules"][r]) for r in ALL_RULES}
    return effective_rules_from_world(world_rules, str(task["service"]), str(task["layer"]))


def _expected_pool_match(
    pool_rules: Sequence[dict[str, int]],
    target_rules: dict[str, int],
) -> float:
    if not pool_rules:
        return 0.5
    n_rules = float(len(ALL_RULES))
    total = 0.0
    for pr_rules in pool_rules:
        hits = sum(1 for r in ALL_RULES if pr_rules[r] == target_rules[r])
        total += hits / n_rules
    return total / float(len(pool_rules))


def compute_copycat_baseline(
    history_events: Sequence[dict[str, Any]],
    test_tasks: Sequence[dict[str, Any]],
    world_rules: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact expected accuracy of a single-example copycat.

    Evaluates:
      - (a) `same_service_copycat_pct`: copies a uniformly random same-service PR from `history_events`
            (falling back to a random PR from `history_events` if that service was never seen).
      - (b) `same_layer_copycat_pct`: copies a uniformly random same-layer PR from `history_events`
            (falling back to a random PR from `history_events` if that layer was never seen).
      - (c) `max_copycat_pct`: `max(same_service_copycat_pct, same_layer_copycat_pct)` (best single-axis
            copycat strategy overall) AND `per_task_best_copycat_pct` (mean over tasks of max(a_t, b_t)).
      - `random_history_copycat_pct`: copies a uniformly random PR from `history_events`.
    """
    rules = _unwrap_rules(world_rules)
    n_tasks = len(test_tasks)
    if n_tasks == 0:
        return {
            "same_service_copycat_pct": 0.0,
            "same_layer_copycat_pct": 0.0,
            "max_copycat_pct": 0.0,
            "per_task_best_copycat_pct": 0.0,
            "random_history_copycat_pct": 0.0,
            "n_tasks": 0,
            "n_events": len(history_events),
        }

    # Precompute effective 16-rule dict for every history event
    all_hist_rules: list[dict[str, int]] = []
    by_svc: dict[str, list[dict[str, int]]] = {}
    by_lay: dict[str, list[dict[str, int]]] = {}
    for ev in history_events:
        svc = str(ev["service"])
        lay = str(ev["layer"])
        eff = effective_rules_from_world(rules, svc, lay)
        all_hist_rules.append(eff)
        by_svc.setdefault(svc, []).append(eff)
        by_lay.setdefault(lay, []).append(eff)

    svc_sum = 0.0
    lay_sum = 0.0
    best_sum = 0.0
    rand_sum = 0.0

    for task in test_tasks:
        svc = str(task["service"])
        lay = str(task["layer"])
        tr = _task_target_rules(task, rules)

        svc_pool = by_svc.get(svc) or all_hist_rules
        lay_pool = by_lay.get(lay) or all_hist_rules

        sa = _expected_pool_match(svc_pool, tr)
        la = _expected_pool_match(lay_pool, tr)
        ra = _expected_pool_match(all_hist_rules, tr)

        svc_sum += sa
        lay_sum += la
        best_sum += max(sa, la)
        rand_sum += ra

    svc_pct = round(100.0 * svc_sum / float(n_tasks), 2)
    lay_pct = round(100.0 * lay_sum / float(n_tasks), 2)
    return {
        "same_service_copycat_pct": svc_pct,
        "same_layer_copycat_pct": lay_pct,
        "max_copycat_pct": max(svc_pct, lay_pct),
        "per_task_best_copycat_pct": round(100.0 * best_sum / float(n_tasks), 2),
        "random_history_copycat_pct": round(100.0 * rand_sum / float(n_tasks), 2),
        "n_tasks": n_tasks,
        "n_events": len(history_events),
    }


def compute_diverse_ceiling(
    history_events: Sequence[dict[str, Any]],
    test_tasks: Sequence[dict[str, Any]],
    world: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact analytical information ceiling respecting each world's custom `rule_binding`."""
    binding = get_rule_binding(world)
    svc_rules = binding["service"]
    lay_rules = binding["layer"]
    glob_rules = binding["global"]
    n_s = len(svc_rules)
    n_l = len(lay_rules)
    n_g = len(glob_rules)
    n_tot = max(1, n_s + n_l + n_g)

    seen_services = {str(e["service"]) for e in history_events}
    seen_layers = {str(e["layer"]) for e in history_events}
    has_history = len(history_events) > 0

    n_tasks = len(test_tasks)
    if n_tasks == 0:
        return {
            "ceiling_rule_pct": 0.0,
            "ceiling_service_pct": 0.0,
            "ceiling_layer_pct": 0.0,
            "ceiling_global_pct": 0.0 if n_g > 0 else None,
            "ceiling_all16_pct": 0.0,
            "n_seen_services": len(seen_services),
            "n_seen_layers": len(seen_layers),
            "n_events": len(history_events),
        }

    svc_sum = 0.0
    lay_sum = 0.0
    glob_sum = 0.0
    rule_sum = 0.0
    all16_sum = 0.0

    for task in test_tasks:
        svc_seen = str(task["service"]) in seen_services
        lay_seen = str(task["layer"]) in seen_layers

        p_s = 1.0 if svc_seen else 0.5
        p_l = 1.0 if lay_seen else 0.5
        p_g = 1.0 if has_history else 0.5

        p_rule = (n_s * p_s + n_l * p_l + n_g * p_g) / float(n_tot)
        p_all16 = (
            (1.0 if svc_seen else (0.5 ** n_s))
            * (1.0 if lay_seen else (0.5 ** n_l))
            * (1.0 if has_history else (0.5 ** n_g))
        )

        svc_sum += p_s
        lay_sum += p_l
        glob_sum += p_g
        rule_sum += p_rule
        all16_sum += p_all16

    return {
        "ceiling_rule_pct": round(100.0 * rule_sum / float(n_tasks), 2),
        "ceiling_service_pct": round(100.0 * svc_sum / float(n_tasks), 2),
        "ceiling_layer_pct": round(100.0 * lay_sum / float(n_tasks), 2),
        "ceiling_global_pct": round(100.0 * glob_sum / float(n_tasks), 2) if n_g > 0 else None,
        "ceiling_all16_pct": round(100.0 * all16_sum / float(n_tasks), 2),
        "n_seen_services": len(seen_services),
        "n_seen_layers": len(seen_layers),
        "n_events": len(history_events),
    }


# =============================================================================
# 5. Deterministic Diverse Scoring (Service / Layer / Global Split)
# =============================================================================
def score_diverse_tasks(
    test_tasks: Sequence[dict[str, Any]],
    raw_outputs: Sequence[str],
    prompt_tokens: Sequence[int],
    world_or_binding: dict[str, Any],
    include_per_task: bool = False,
) -> dict[str, Any]:
    """Deterministically score tasks respecting per-world `rule_binding` (service/layer/global)."""
    if len(test_tasks) != len(raw_outputs) or len(test_tasks) != len(prompt_tokens):
        raise ValueError(
            f"Length mismatch: tasks={len(test_tasks)}, outputs={len(raw_outputs)}, prompt_tokens={len(prompt_tokens)}"
        )

    if "service" in world_or_binding and "layer" in world_or_binding and isinstance(world_or_binding["service"], list):
        binding = {
            "service": list(world_or_binding["service"]),
            "layer": list(world_or_binding["layer"]),
            "global": list(world_or_binding.get("global", [])),
        }
    else:
        binding = get_rule_binding(world_or_binding)

    svc_rules = binding["service"]
    lay_rules = binding["layer"]
    glob_rules = binding["global"]

    n = len(test_tasks)
    if n == 0:
        out: dict[str, Any] = {
            "n_tasks": 0,
            "mean_rule_pct": 0.0,
            "mean_service_rule_pct": 0.0,
            "mean_layer_rule_pct": 0.0,
            "mean_global_rule_pct": None if not glob_rules else 0.0,
            "mean_all16_pct": 0.0,
            "mean_func_pct": None,
            "mean_parse_pct": 0.0,
            "mean_joint_pct": None,
            "mean_prompt_tokens": 0.0,
            "per_rule_pct": {r: 0.0 for r in ALL_RULES},
        }
        if include_per_task:
            out["per_task"] = []
        return out

    rule_hits: dict[str, int] = {r: 0 for r in ALL_RULES}
    tot_p, tot_n = 0, 0
    svc_p, svc_n = 0, 0
    lay_p, lay_n = 0, 0
    glob_p, glob_n = 0, 0
    all16_ok = 0
    parse_ok = 0
    func_tested = 0
    func_ok = 0
    joint_ok = 0
    per_task_records: list[dict[str, Any]] = []

    for task, raw, ptoks in zip(test_tasks, raw_outputs, prompt_tokens):
        code = extract_python_code(raw)
        target_rules = task["target_rules"]
        ast_res = check_conventions_ast(code, task["func_name"], target_rules)
        rpass = ast_res["rule_pass"]

        for r in ALL_RULES:
            if rpass.get(r, False):
                rule_hits[r] += 1

        tot_p += int(ast_res["n_passed"])
        tot_n += int(ast_res["n_total"])
        svc_p += sum(1 for r in svc_rules if rpass.get(r, False))
        svc_n += len(svc_rules)
        lay_p += sum(1 for r in lay_rules if rpass.get(r, False))
        lay_n += len(lay_rules)
        glob_p += sum(1 for r in glob_rules if rpass.get(r, False))
        glob_n += len(glob_rules)

        if ast_res["parse_ok"]:
            parse_ok += 1
        if ast_res["all_passed"]:
            all16_ok += 1

        fn_passed: bool | None = None
        fn_err: str | None = None
        if task.get("test_cases") and task.get("arg2_name"):
            fn_res = evaluate_functional_tests(code, task["func_name"], task["arg2_name"], task["test_cases"])
            func_tested += 1
            fn_passed = bool(fn_res["all_tests_passed"])
            fn_err = fn_res.get("error")
            if fn_passed:
                func_ok += 1
            if ast_res["all_passed"] and fn_passed:
                joint_ok += 1

        if include_per_task:
            per_task_records.append({
                "func_name": task["func_name"],
                "service": task["service"],
                "layer": task["layer"],
                "pair": task.get("pair", f"{task['service']}__{task['layer']}"),
                "parse_ok": bool(ast_res["parse_ok"]),
                "ast_error": ast_res.get("error"),
                "n_passed": int(ast_res["n_passed"]),
                "n_total": int(ast_res["n_total"]),
                "all_passed": bool(ast_res["all_passed"]),
                "rule_pass": dict(rpass),
                "func_passed": fn_passed,
                "func_error": fn_err,
                "prompt_tokens": int(ptoks),
                "generated_code": code,
            })

    res: dict[str, Any] = {
        "n_tasks": n,
        "mean_rule_pct": round(100.0 * tot_p / max(1, tot_n), 2),
        "mean_service_rule_pct": round(100.0 * svc_p / max(1, svc_n), 2),
        "mean_layer_rule_pct": round(100.0 * lay_p / max(1, lay_n), 2),
        "mean_global_rule_pct": round(100.0 * glob_p / glob_n, 2) if glob_n > 0 else None,
        "mean_all16_pct": round(100.0 * all16_ok / float(n), 2),
        "mean_func_pct": round(100.0 * func_ok / float(func_tested), 2) if func_tested > 0 else None,
        "mean_parse_pct": round(100.0 * parse_ok / float(n), 2),
        "mean_joint_pct": round(100.0 * joint_ok / float(func_tested), 2) if func_tested > 0 else None,
        "mean_prompt_tokens": round(sum(prompt_tokens) / float(n), 1),
        "per_rule_pct": {r: round(100.0 * rule_hits[r] / float(n), 2) for r in ALL_RULES},
    }
    if include_per_task:
        res["per_task"] = per_task_records
    return res


# =============================================================================
# 6. Diverse In-Context 2-Axis Reference PR Retriever (ZERO world_id!)
# =============================================================================
class DiverseTwoAxisRetriever:
    """Retrieves 2..k reference PRs from a world's `history`, prioritizing >=1 same-service
    and >=1 same-layer PR (distinct PRs whenever available, ZERO `world_id` anywhere!).
    """

    def __init__(self, history_events: Sequence[dict[str, Any]]) -> None:
        self.events: list[dict[str, Any]] = list(history_events)

    def retrieve(
        self,
        service: str,
        layer: str,
        k: int = 2,
        rng: random.Random | None = None,
        avoid_exact_pair: bool = False,
        shuffle_order: bool = False,
    ) -> list[dict[str, Any]]:
        if k <= 0 or not self.events:
            return []

        if avoid_exact_pair:
            svc_idxs = [i for i, e in enumerate(self.events) if e.get("service") == service and e.get("layer") != layer]
            lay_idxs = [i for i, e in enumerate(self.events) if e.get("layer") == layer and e.get("service") != service]
            # Fall back to exact pair only if no other-axis PR exists
            if not svc_idxs:
                svc_idxs = [i for i, e in enumerate(self.events) if e.get("service") == service]
            if not lay_idxs:
                lay_idxs = [i for i, e in enumerate(self.events) if e.get("layer") == layer]
        else:
            svc_idxs = [i for i, e in enumerate(self.events) if e.get("service") == service]
            lay_idxs = [i for i, e in enumerate(self.events) if e.get("layer") == layer]

        if rng is not None:
            svc_idxs = list(svc_idxs)
            lay_idxs = list(lay_idxs)
            rng.shuffle(svc_idxs)
            rng.shuffle(lay_idxs)

        chosen: list[int] = []
        if svc_idxs and lay_idxs:
            found = False
            for si in svc_idxs:
                for li in lay_idxs:
                    if si != li:
                        chosen = [si, li]
                        found = True
                        break
                if found:
                    break
            if not found:
                chosen = [svc_idxs[0]]
        elif svc_idxs:
            chosen = [svc_idxs[0]]
        elif lay_idxs:
            chosen = [lay_idxs[0]]

        chosen = chosen[:k]

        # Fill extra slots up to min(k, len(events)) with additional distinct PRs
        target_len = min(k, len(self.events))
        if len(chosen) < target_len:
            rem = [i for i in range(len(self.events)) if i not in chosen]
            if avoid_exact_pair:
                non_exact = [
                    i for i in rem
                    if not (self.events[i].get("service") == service and self.events[i].get("layer") == layer)
                ]
                rem = non_exact + [i for i in rem if i not in non_exact]
            if rng is not None:
                rng.shuffle(rem)
            for idx in rem:
                if len(chosen) >= target_len:
                    break
                chosen.append(idx)

        if shuffle_order and rng is not None and len(chosen) > 1:
            rng.shuffle(chosen)

        return [self.events[i] for i in chosen]

    @staticmethod
    def format_reference_block(docs: Sequence[dict[str, Any]]) -> str:
        """Format retrieved PRs into a clean, world_id-free context block."""
        if not docs:
            return ""
        parts = [
            "Reference accepted PRs from this repository (infer and compose the repository's "
            "service-level, layer-level, and global coding conventions from these examples):"
        ]
        for idx, pr in enumerate(docs, start=1):
            svc = pr.get("service", "unknown")
            lay = pr.get("layer", "unknown")
            parts.append(
                f"### Reference PR #{idx} (Service: `{svc}` | Layer: `{lay}`)\n"
                f"```python\n{pr['accepted_code'].strip()}\n```"
            )
        return "\n\n".join(parts)

    def format_context(
        self,
        service: str,
        layer: str,
        k: int = 2,
        rng: random.Random | None = None,
        avoid_exact_pair: bool = False,
        shuffle_order: bool = False,
    ) -> str:
        docs = self.retrieve(
            service=service,
            layer=layer,
            k=k,
            rng=rng,
            avoid_exact_pair=avoid_exact_pair,
            shuffle_order=shuffle_order,
        )
        return self.format_reference_block(docs)
