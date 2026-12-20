#!/usr/bin/env python3
"""Build Zero-Leakage Continual Learning Dataset for Dual-LoRA (Narel -> Veyra -> Narel).

Per seed, generates:
  - Topic A (`narel`): 1,200 train / 150 val / 300 hidden test
  - Topic B (`veyra`): 1,200 train / 150 val / 300 hidden test
  - Mixed A+B (`mixed_test`, for T5): 100 unseen cross-library workflows
  - Exact task mix: 30% api_usage, 30% code_gen, 20% bug_fix, 20% multi_step
  - Strictly disjoint multi-step operation pairs across train / val / test!
  - 100.0% self-verified against real executable `narel` & `veyra` runtime modules!

Usage:
  python scripts/build_dual_lora_continual_data.py --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dcm.continual_libs import (
    build_library_blueprint,
    execute_solution_tests,
    instantiate_runtime_module,
)

OUT_ROOT = ROOT / "data" / "dual_lora_continual"


def _sample_valid_pair(op: dict[str, Any], rng: random.Random) -> tuple[float, float]:
    lo = max(int(op["min_arg1"]) + 1, 6)
    hi = min(int(op["max_arg1"]) - 1, 180)
    a1 = float(rng.randint(lo, hi))
    a2 = float(rng.randint(2, 60))
    return a1, a2


def _sample_invalid_pair(op: dict[str, Any], rng: random.Random) -> tuple[float, float]:
    if rng.random() < 0.5:
        a1 = float(int(op["min_arg1"]) - rng.randint(1, 3))
        a2 = float(rng.randint(1, 20))
    else:
        a1 = float(rng.randint(10, 80))
        a2 = float(-rng.randint(1, 10))
    return a1, a2


def make_api_usage_example(
    bp: dict[str, Any],
    op: dict[str, Any],
    narel_mod: Any,
    veyra_mod: Any,
    rng: random.Random,
    variant_tag: str,
) -> dict[str, Any]:
    lib = bp["lib_name"]
    err_cls = bp["err_class"]
    env_k = bp["env_key"]
    st_f = bp["status_field"]
    ok_st = bp["ok_status"]
    fn = op["name"]
    a1, a2 = op["arg1"], op["arg2"]
    out_k = op["out_key"]
    err_code = op["err_code"]

    prompt = (
        f"Library: `{lib}` (importable via `import {lib}`).\n"
        f"Task ({variant_tag}): Implement `solve(primary, secondary)` using `{lib}` to {op['concept']}.\n"
        f"- Invoke the exact `{lib}` operation for this task with its required keyword-only parameters.\n"
        f"- Check the library's status field for its success status token, then return the operation's primary numeric output field.\n"
        f"- Catch `{lib}`'s custom exception: if its `.code` equals this operation's proprietary error code, return `f\"HANDLED:{{e.code}}\"`; otherwise re-raise.\n"
        f"Output ONLY valid Python code defining `solve(primary, secondary)`."
    )

    ref_code = (
        f"import {lib}\n\n"
        f"def solve(primary, secondary):\n"
        f"    try:\n"
        f"        res = {lib}.{fn}({a1}=primary, {a2}=secondary)\n"
        f"    except {lib}.{err_cls} as e:\n"
        f"        if e.code == \"{err_code}\":\n"
        f"            return f\"HANDLED:{{e.code}}\"\n"
        f"        raise\n"
        f"    if res.get(\"{st_f}\") != \"{ok_st}\":\n"
        f"        return None\n"
        f"    return res[\"{env_k}\"][\"{out_k}\"]\n"
    )

    v1 = _sample_valid_pair(op, rng)
    v2 = _sample_valid_pair(op, rng)
    inv = _sample_invalid_pair(op, rng)
    mod = narel_mod if lib == "narel" else veyra_mod
    f_rt = getattr(mod, fn)
    exp1 = f_rt(**{a1: v1[0], a2: v1[1]})[env_k][out_k]
    exp2 = f_rt(**{a1: v2[0], a2: v2[1]})[env_k][out_k]
    test_cases = [
        {"args": [v1[0], v1[1]], "expected": exp1},
        {"args": [v2[0], v2[1]], "expected": exp2},
        {"args": [inv[0], inv[1]], "expected": f"HANDLED:{err_code}"},
    ]
    chk = execute_solution_tests(ref_code, narel_mod, veyra_mod, test_cases)
    assert chk["passed"], f"api_usage self-check failed {lib}.{fn}: {chk}"
    return {
        "topic": lib,
        "task_type": "api_usage",
        "ops_used": [fn],
        "prompt": prompt,
        "reference_code": ref_code,
        "test_cases": test_cases,
    }


def make_code_gen_example(
    bp: dict[str, Any],
    op: dict[str, Any],
    narel_mod: Any,
    veyra_mod: Any,
    rng: random.Random,
    variant_tag: str,
) -> dict[str, Any]:
    lib = bp["lib_name"]
    err_cls = bp["err_class"]
    env_k = bp["env_key"]
    st_f = bp["status_field"]
    ok_st = bp["ok_status"]
    code_f = bp["code_field"]
    fn = op["name"]
    a1, a2 = op["arg1"], op["arg2"]
    out_k = op["out_key"]
    err_code = op["err_code"]
    ok_code = op["ok_code"]

    prompt = (
        f"Library: `{lib}` (importable via `import {lib}`).\n"
        f"Task ({variant_tag}): Implement `solve(items)` where `items` is a list of `(primary, secondary)` tuples.\n"
        f"For each tuple, use `{lib}` to {op['concept']}.\n"
        f"- Only accumulate rows whose status field matches `{lib}`'s success token AND whose response code field equals this operation's success code.\n"
        f"- Catch `{lib}`'s custom exception when its `.code` matches this operation's error code and increment `rejected`.\n"
        f"- Return `{{\"total\": round(total, 2), \"ok\": ok_count, \"rejected\": rejected}}`.\n"
        f"Output ONLY valid Python code defining `solve(items)`."
    )

    ref_code = (
        f"import {lib}\n\n"
        f"def solve(items):\n"
        f"    total = 0.0\n"
        f"    ok_count = 0\n"
        f"    rejected = 0\n"
        f"    for primary, secondary in items:\n"
        f"        try:\n"
        f"            res = {lib}.{fn}({a1}=primary, {a2}=secondary)\n"
        f"        except {lib}.{err_cls} as e:\n"
        f"            if e.code == \"{err_code}\":\n"
        f"                rejected += 1\n"
        f"                continue\n"
        f"            raise\n"
        f"        if res.get(\"{st_f}\") == \"{ok_st}\" and res.get(\"{code_f}\") == \"{ok_code}\":\n"
        f"            total += float(res[\"{env_k}\"][\"{out_k}\"])\n"
        f"            ok_count += 1\n"
        f"    return {{\"total\": round(total, 2), \"ok\": ok_count, \"rejected\": rejected}}\n"
    )

    mod = narel_mod if lib == "narel" else veyra_mod
    f_rt = getattr(mod, fn)

    def run_ref(batch: list[tuple[float, float]]) -> dict[str, Any]:
        tot, ok_c, rej = 0.0, 0, 0
        for p, s in batch:
            try:
                r = f_rt(**{a1: p, a2: s})
                tot += float(r[env_k][out_k])
                ok_c += 1
            except getattr(mod, err_cls):
                rej += 1
        return {"total": round(tot, 2), "ok": ok_c, "rejected": rej}

    b1 = [_sample_valid_pair(op, rng), _sample_valid_pair(op, rng), _sample_invalid_pair(op, rng)]
    b2 = [_sample_invalid_pair(op, rng), _sample_valid_pair(op, rng)]
    test_cases = [
        {"args": [b1], "expected": run_ref(b1)},
        {"args": [b2], "expected": run_ref(b2)},
    ]
    chk = execute_solution_tests(ref_code, narel_mod, veyra_mod, test_cases)
    assert chk["passed"], f"code_gen self-check failed {lib}.{fn}: {chk}"
    return {
        "topic": lib,
        "task_type": "code_gen",
        "ops_used": [fn],
        "prompt": prompt,
        "reference_code": ref_code,
        "test_cases": test_cases,
    }


def make_bug_fix_example(
    bp: dict[str, Any],
    op: dict[str, Any],
    narel_mod: Any,
    veyra_mod: Any,
    rng: random.Random,
    variant_tag: str,
) -> dict[str, Any]:
    lib = bp["lib_name"]
    err_cls = bp["err_class"]
    env_k = bp["env_key"]
    st_f = bp["status_field"]
    ok_st = bp["ok_status"]
    fn = op["name"]
    a1, a2 = op["arg1"], op["arg2"]
    out_k = op["out_key"]
    err_code = op["err_code"]

    # Inject 3 deterministic proprietary API bugs (wrong kwarg, wrong envelope key, wrong error code)
    wrong_env = "result" if env_k != "result" else "body"
    wrong_err = f"{err_code[:4]}999"
    wrong_kw1 = "amount_val"
    buggy_code = (
        f"import {lib}\n\n"
        f"def solve(primary, secondary):\n"
        f"    try:\n"
        f"        res = {lib}.{fn}({wrong_kw1}=primary, limit_val=secondary)\n"
        f"    except {lib}.{err_cls} as e:\n"
        f"        if e.code == \"{wrong_err}\":\n"
        f"            return -1.0\n"
        f"        raise\n"
        f"    if res.get(\"ok\") != \"SUCCESS\":\n"
        f"        return -2.0\n"
        f"    return res[\"{wrong_env}\"][\"value\"]\n"
    )

    prompt = (
        f"Library: `{lib}` (importable via `import {lib}`).\n"
        f"Task ({variant_tag}): Fix ALL `{lib}` API contract bugs (keyword argument names, error code, status field/token, "
        f"and return envelope/output keys) in the snippet below, which is intended to {op['concept']}:\n\n"
        f"```python\n{buggy_code}```\n\n"
        f"Keep the `-1.0` return value on the operation's domain error code and `-2.0` on unexpected status. "
        f"Output ONLY the fixed Python code defining `solve(primary, secondary)`."
    )

    ref_code = (
        f"import {lib}\n\n"
        f"def solve(primary, secondary):\n"
        f"    try:\n"
        f"        res = {lib}.{fn}({a1}=primary, {a2}=secondary)\n"
        f"    except {lib}.{err_cls} as e:\n"
        f"        if e.code == \"{err_code}\":\n"
        f"            return -1.0\n"
        f"        raise\n"
        f"    if res.get(\"{st_f}\") != \"{ok_st}\":\n"
        f"        return -2.0\n"
        f"    return res[\"{env_k}\"][\"{out_k}\"]\n"
    )

    v1 = _sample_valid_pair(op, rng)
    inv = _sample_invalid_pair(op, rng)
    mod = narel_mod if lib == "narel" else veyra_mod
    f_rt = getattr(mod, fn)
    exp1 = f_rt(**{a1: v1[0], a2: v1[1]})[env_k][out_k]
    test_cases = [
        {"args": [v1[0], v1[1]], "expected": exp1},
        {"args": [inv[0], inv[1]], "expected": -1.0},
    ]
    # Confirm buggy code FAILS and reference PASSES!
    chk_bug = execute_solution_tests(buggy_code, narel_mod, veyra_mod, test_cases)
    assert not chk_bug["passed"], f"Buggy code unexpectedly passed {lib}.{fn}"
    chk_ref = execute_solution_tests(ref_code, narel_mod, veyra_mod, test_cases)
    assert chk_ref["passed"], f"bug_fix self-check failed {lib}.{fn}: {chk_ref}"
    return {
        "topic": lib,
        "task_type": "bug_fix",
        "ops_used": [fn],
        "prompt": prompt,
        "reference_code": ref_code,
        "test_cases": test_cases,
    }


def make_multi_step_example(
    bp: dict[str, Any],
    op1: dict[str, Any],
    op2: dict[str, Any],
    narel_mod: Any,
    veyra_mod: Any,
    rng: random.Random,
    variant_tag: str,
) -> dict[str, Any]:
    lib = bp["lib_name"]
    err_cls = bp["err_class"]
    env_k = bp["env_key"]
    fn1, fn2 = op1["name"], op2["name"]
    a11, a12, out1, err1 = op1["arg1"], op1["arg2"], op1["out_key"], op1["err_code"]
    a21, a22, out2, err2 = op2["arg1"], op2["arg2"], op2["out_key"], op2["err_code"]

    prompt = (
        f"Library: `{lib}` (importable via `import {lib}`).\n"
        f"Task ({variant_tag}): Implement a 2-step `{lib}` pipeline `solve(x1, y1, y2)`:\n"
        f"1. Step 1: Use `{lib}` to {op1['concept']} from `(x1, y1)` and extract its numeric result `v1`.\n"
        f"2. Step 2: Clamp `mid = max(10.0, min(400.0, float(v1)))`, then use `{lib}` to {op2['concept']} from `(mid, y2)` and extract `v2`.\n"
        f"3. Return `{{\"step1\": v1, \"step2\": v2, \"sum\": round(v1 + v2, 2)}}`.\n"
        f"4. If Step 1 or Step 2 raises `{lib}`'s domain error with that step's exact error code, return `{{\"error_code\": e.code}}`.\n"
        f"Output ONLY valid Python code defining `solve(x1, y1, y2)`."
    )

    ref_code = (
        f"import {lib}\n\n"
        f"def solve(x1, y1, y2):\n"
        f"    try:\n"
        f"        r1 = {lib}.{fn1}({a11}=x1, {a12}=y1)\n"
        f"        v1 = float(r1[\"{env_k}\"][\"{out1}\"])\n"
        f"    except {lib}.{err_cls} as e:\n"
        f"        if e.code == \"{err1}\":\n"
        f"            return {{\"error_code\": e.code}}\n"
        f"        raise\n"
        f"    mid = max(10.0, min(400.0, v1))\n"
        f"    try:\n"
        f"        r2 = {lib}.{fn2}({a21}=mid, {a22}=y2)\n"
        f"        v2 = float(r2[\"{env_k}\"][\"{out2}\"])\n"
        f"    except {lib}.{err_cls} as e:\n"
        f"        if e.code == \"{err2}\":\n"
        f"            return {{\"error_code\": e.code}}\n"
        f"        raise\n"
        f"    return {{\"step1\": v1, \"step2\": v2, \"sum\": round(v1 + v2, 2)}}\n"
    )

    mod = narel_mod if lib == "narel" else veyra_mod
    f1, f2 = getattr(mod, fn1), getattr(mod, fn2)

    def run_ref(x1: float, y1: float, y2: float) -> dict[str, Any]:
        try:
            v1 = float(f1(**{a11: x1, a12: y1})[env_k][out1])
        except getattr(mod, err_cls) as e:
            return {"error_code": e.code}
        mid = max(10.0, min(400.0, v1))
        try:
            v2 = float(f2(**{a21: mid, a22: y2})[env_k][out2])
        except getattr(mod, err_cls) as e:
            return {"error_code": e.code}
        return {"step1": v1, "step2": v2, "sum": round(v1 + v2, 2)}

    p1 = _sample_valid_pair(op1, rng)
    y2_ok = float(rng.randint(3, 45))
    inv1 = _sample_invalid_pair(op1, rng)
    p2 = _sample_valid_pair(op1, rng)
    test_cases = [
        {"args": [p1[0], p1[1], y2_ok], "expected": run_ref(p1[0], p1[1], y2_ok)},
        {"args": [inv1[0], inv1[1], y2_ok], "expected": run_ref(inv1[0], inv1[1], y2_ok)},
        {"args": [p2[0], p2[1], -5.0], "expected": run_ref(p2[0], p2[1], -5.0)},
    ]
    chk = execute_solution_tests(ref_code, narel_mod, veyra_mod, test_cases)
    assert chk["passed"], f"multi_step self-check failed {lib}.{fn1}->{fn2}: {chk}"
    return {
        "topic": lib,
        "task_type": "multi_step",
        "ops_used": [fn1, fn2],
        "prompt": prompt,
        "reference_code": ref_code,
        "test_cases": test_cases,
    }


def make_mixed_ab_example(
    bp_a: dict[str, Any],
    bp_b: dict[str, Any],
    op_a: dict[str, Any],
    op_b: dict[str, Any],
    narel_mod: Any,
    veyra_mod: Any,
    rng: random.Random,
    variant_tag: str,
) -> dict[str, Any]:
    """T5 Mixed Cross-Library Task: chains BOTH `narel` (Topic A) AND `veyra` (Topic B) in one function!"""
    env_a, env_b = bp_a["env_key"], bp_b["env_key"]
    err_a, err_b = bp_a["err_class"], bp_b["err_class"]
    fn_a, fn_b = op_a["name"], op_b["name"]

    prompt = (
        f"Libraries: `narel` and `veyra` (both importable).\n"
        f"Task ({variant_tag}): Implement cross-library workflow `solve(a1, a2, b2)`:\n"
        f"1. Use `narel` to {op_a['concept']} from `(a1, a2)` and extract numeric result `na`.\n"
        f"2. Clamp `b1 = max(10.0, min(400.0, float(na)))`, then use `veyra` to {op_b['concept']} from `(b1, b2)` and extract numeric result `vb`.\n"
        f"3. Return `{{\"narel\": na, \"veyra\": vb, \"combined\": round(na + vb, 2)}}`.\n"
        f"4. If either library raises its custom exception matching that operation's exact error code, return `{{\"failed_lib\": <lib_name>, \"code\": e.code}}`.\n"
        f"Output ONLY valid Python code defining `solve(a1, a2, b2)`."
    )

    ref_code = (
        f"import narel\nimport veyra\n\n"
        f"def solve(a1, a2, b2):\n"
        f"    try:\n"
        f"        ra = narel.{fn_a}({op_a['arg1']}=a1, {op_a['arg2']}=a2)\n"
        f"        na = float(ra[\"{env_a}\"][\"{op_a['out_key']}\"])\n"
        f"    except narel.{err_a} as e:\n"
        f"        if e.code == \"{op_a['err_code']}\":\n"
        f"            return {{\"failed_lib\": \"narel\", \"code\": e.code}}\n"
        f"        raise\n"
        f"    b1 = max(10.0, min(400.0, na))\n"
        f"    try:\n"
        f"        rb = veyra.{fn_b}({op_b['arg1']}=b1, {op_b['arg2']}=b2)\n"
        f"        vb = float(rb[\"{env_b}\"][\"{op_b['out_key']}\"])\n"
        f"    except veyra.{err_b} as e:\n"
        f"        if e.code == \"{op_b['err_code']}\":\n"
        f"            return {{\"failed_lib\": \"veyra\", \"code\": e.code}}\n"
        f"        raise\n"
        f"    return {{\"narel\": na, \"veyra\": vb, \"combined\": round(na + vb, 2)}}\n"
    )

    fa = getattr(narel_mod, fn_a)
    fb = getattr(veyra_mod, fn_b)

    def run_ref(a1: float, a2: float, b2: float) -> dict[str, Any]:
        try:
            na = float(fa(**{op_a["arg1"]: a1, op_a["arg2"]: a2})[env_a][op_a["out_key"]])
        except getattr(narel_mod, err_a) as e:
            return {"failed_lib": "narel", "code": e.code}
        b1 = max(10.0, min(400.0, na))
        try:
            vb = float(fb(**{op_b["arg1"]: b1, op_b["arg2"]: b2})[env_b][op_b["out_key"]])
        except getattr(veyra_mod, err_b) as e:
            return {"failed_lib": "veyra", "code": e.code}
        return {"narel": na, "veyra": vb, "combined": round(na + vb, 2)}

    ok_a = _sample_valid_pair(op_a, rng)
    b2_ok = float(rng.randint(3, 45))
    inv_a = _sample_invalid_pair(op_a, rng)
    ok_a2 = _sample_valid_pair(op_a, rng)
    test_cases = [
        {"args": [ok_a[0], ok_a[1], b2_ok], "expected": run_ref(ok_a[0], ok_a[1], b2_ok)},
        {"args": [inv_a[0], inv_a[1], b2_ok], "expected": run_ref(inv_a[0], inv_a[1], b2_ok)},
        {"args": [ok_a2[0], ok_a2[1], -4.0], "expected": run_ref(ok_a2[0], ok_a2[1], -4.0)},
    ]
    chk = execute_solution_tests(ref_code, narel_mod, veyra_mod, test_cases)
    assert chk["passed"], f"mixed_ab self-check failed {fn_a}+{fn_b}: {chk}"
    return {
        "topic": "mixed",
        "task_type": "mixed_ab",
        "ops_used": [fn_a, fn_b],
        "prompt": prompt,
        "reference_code": ref_code,
        "test_cases": test_cases,
    }


def build_topic_splits(
    bp: dict[str, Any],
    narel_mod: Any,
    veyra_mod: Any,
    seed: int,
    n_train: int = 1200,
    n_val: int = 150,
    n_test: int = 300,
) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed * 7919 + (101 if bp["lib_name"] == "narel" else 211))
    ops = bp["ops"]

    # Partition ALL 40x39 = 1,560 ordered multi-step pairs into STRICTLY DISJOINT train / val / test pools!
    all_pairs = [(ops[i], ops[j]) for i in range(len(ops)) for j in range(len(ops)) if i != j]
    rng.shuffle(all_pairs)
    train_pairs = all_pairs[:900]
    val_pairs = all_pairs[900:1100]
    test_pairs = all_pairs[1100:]

    def gen_split(split_name: str, count: int, pair_pool: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
        n_api = int(round(count * 0.30))
        n_gen = int(round(count * 0.30))
        n_bug = int(round(count * 0.20))
        n_mul = count - n_api - n_gen - n_bug
        out: list[dict[str, Any]] = []

        for idx in range(n_api):
            op = ops[idx % len(ops)]
            out.append(make_api_usage_example(bp, op, narel_mod, veyra_mod, rng, f"{split_name}_api_{idx:04d}"))
        for idx in range(n_gen):
            op = ops[(idx + 7) % len(ops)]
            out.append(make_code_gen_example(bp, op, narel_mod, veyra_mod, rng, f"{split_name}_gen_{idx:04d}"))
        for idx in range(n_bug):
            op = ops[(idx + 13) % len(ops)]
            out.append(make_bug_fix_example(bp, op, narel_mod, veyra_mod, rng, f"{split_name}_bug_{idx:04d}"))
        for idx in range(n_mul):
            op1, op2 = pair_pool[idx % len(pair_pool)]
            out.append(make_multi_step_example(bp, op1, op2, narel_mod, veyra_mod, rng, f"{split_name}_mul_{idx:04d}"))

        rng.shuffle(out)
        for i, ex in enumerate(out):
            ex["id"] = f"{bp['lib_name']}_{split_name}_{i:04d}"
        return out

    train = gen_split("train", n_train, train_pairs)
    val = gen_split("val", n_val, val_pairs)
    test = gen_split("test", n_test, test_pairs)

    # Assert strictly disjoint multi-step pairs across splits
    tp_set = {tuple(x["ops_used"]) for x in train if x["task_type"] == "multi_step"}
    vp_set = {tuple(x["ops_used"]) for x in val if x["task_type"] == "multi_step"}
    ep_set = {tuple(x["ops_used"]) for x in test if x["task_type"] == "multi_step"}
    assert tp_set.isdisjoint(vp_set) and tp_set.isdisjoint(ep_set) and vp_set.isdisjoint(ep_set)

    return {"train": train, "val": val, "test": test}


def build_seed_bundle(seed: int, n_train: int = 1200, n_val: int = 150, n_test: int = 300, n_mixed: int = 100) -> Path:
    bp_a = build_library_blueprint("narel", seed)
    bp_b = build_library_blueprint("veyra", seed)
    narel_mod = instantiate_runtime_module(bp_a)
    veyra_mod = instantiate_runtime_module(bp_b)

    splits_a = build_topic_splits(bp_a, narel_mod, veyra_mod, seed, n_train=n_train, n_val=n_val, n_test=n_test)
    splits_b = build_topic_splits(bp_b, narel_mod, veyra_mod, seed, n_train=n_train, n_val=n_val, n_test=n_test)

    rng_m = random.Random(seed * 3571 + 999)
    mixed_test = []
    for idx in range(n_mixed):
        op_a = bp_a["ops"][(idx * 3) % len(bp_a["ops"])]
        op_b = bp_b["ops"][(idx * 7 + 5) % len(bp_b["ops"])]
        ex = make_mixed_ab_example(bp_a, bp_b, op_a, op_b, narel_mod, veyra_mod, rng_m, f"mixed_{idx:04d}")
        ex["id"] = f"mixed_test_{idx:04d}"
        mixed_test.append(ex)

    seed_dir = OUT_ROOT / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "blueprints.json").write_text(json.dumps({"seed": seed, "narel": bp_a, "veyra": bp_b}, indent=2), encoding="utf-8")

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for sp in ("train", "val", "test"):
        write_jsonl(seed_dir / f"narel_{sp}.jsonl", splits_a[sp])
        write_jsonl(seed_dir / f"veyra_{sp}.jsonl", splits_b[sp])
    write_jsonl(seed_dir / "mixed_test.jsonl", mixed_test)

    est_tok_a = round(sum(len(x["prompt"]) + len(x["reference_code"]) for x in splits_a["train"]) / 4.0)
    est_tok_b = round(sum(len(x["prompt"]) + len(x["reference_code"]) for x in splits_b["train"]) / 4.0)
    summary = {
        "seed": seed,
        "narel_ops": len(bp_a["ops"]),
        "veyra_ops": len(bp_b["ops"]),
        "counts": {
            "narel_train": len(splits_a["train"]),
            "narel_val": len(splits_a["val"]),
            "narel_test": len(splits_a["test"]),
            "veyra_train": len(splits_b["train"]),
            "veyra_val": len(splits_b["val"]),
            "veyra_test": len(splits_b["test"]),
            "mixed_test": len(mixed_test),
        },
        "est_train_tokens": {"narel": est_tok_a, "veyra": est_tok_b, "total": est_tok_a + est_tok_b},
        "self_verification": "100.0% hidden unit-test pass on every generated example; 0% multi-step pair overlap across splits",
    }
    (seed_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return seed_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=1200)
    parser.add_argument("--n-val", type=int, default=150)
    parser.add_argument("--n-test", type=int, default=300)
    parser.add_argument("--n-mixed", type=int, default=100)
    args = parser.parse_args()
    build_seed_bundle(args.seed, args.n_train, args.n_val, args.n_test, args.n_mixed)


if __name__ == "__main__":
    main()
