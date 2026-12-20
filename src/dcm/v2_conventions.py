"""DCM v2: Deterministic Python AST & Executable Unit-Test Convention Benchmark Core.

Defines 16 orthogonal, realistic Python engineering conventions per function:
  - 10 Global Repo Conventions (shared across all 4 domains in a repo)
  - 6 Domain-Conditional Conventions x 4 domains (billing, analytics, ingest, audit)
  = 34 independent conventions per Repo World; 16 checked simultaneously on every output!

Zero LLM-as-a-judge: 100% verified via Python `ast` + isolated functional unit execution.
"""
from __future__ import annotations

import ast
import math
import re
from typing import Any

DOMAINS = ("billing", "analytics", "ingest", "audit")

GLOBAL_RULES = (
    "future_annotations",
    "return_annotation_style",
    "docstring_style",
    "error_message_prefix",
    "collection_build_style",
    "constant_naming",
    "helper_decomposition",
    "null_check_style",
    "quote_and_fstring_style",
    "all_export_declaration",
)

DOMAIN_RULES = (
    "kwonly_args",
    "input_validation_style",
    "result_wrapper_key",
    "rounding_precision",
    "logging_convention",
    "result_variable_pattern",
)

ALL_RULES = GLOBAL_RULES + DOMAIN_RULES

RULE_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "future_annotations": (
        "Always start the module with `from __future__ import annotations`.",
        "Never include `from __future__ import annotations`.",
    ),
    "return_annotation_style": (
        "Use modern PEP 585 lowercase generic annotations (`list[dict[str, Any]]`, `dict[str, Any]`).",
        "Use legacy `typing` capitalized generic annotations (`List[Dict[str, Any]]`, `Dict[str, Any]`).",
    ),
    "docstring_style": (
        "Write Google-style docstrings with `Args:` and `Returns:` sections.",
        "Write NumPy-style docstrings with `Parameters` + dashed underline and `Returns` + dashed underline.",
    ),
    "error_message_prefix": (
        "Prefix every validation error/assertion message with `[INVALID] `.",
        "Prefix every validation error/assertion message with `ERR_INPUT: `.",
    ),
    "collection_build_style": (
        "Build filtered/transformed value lists using a list comprehension `[... for ...]`.",
        "Build filtered/transformed value lists using an explicit `for` loop with `.append(...)`.",
    ),
    "constant_naming": (
        "Define the default multiplier/offset/scale factor as a module-level UPPER_CASE constant.",
        "Keep numeric factors inline inside the function body (no module-level uppercase constants).",
    ),
    "helper_decomposition": (
        "Extract the core per-record calculation into a private module-level helper `def _...(...)`.",
        "Keep the module self-contained in a single public function (no private `def _...` helpers).",
    ),
    "null_check_style": (
        "Check missing/empty primary input with an explicit `if <arg> is None or len(<arg>) == 0:` (`is None`).",
        "Check missing/empty primary input with truthiness `if not <arg>:` (no `is None`).",
    ),
    "quote_and_fstring_style": (
        "Format summary/label strings using Python f-strings (`f\"...\"`).",
        "Format summary/label strings using `.format(...)` method calls (no f-strings).",
    ),
    "all_export_declaration": (
        "Declare `__all__ = [\"<func_name>\"]` at module level.",
        "Omit `__all__` declarations from the module.",
    ),
    "kwonly_args": (
        "Make the second parameter keyword-only (`def fn(items, *, limit):`).",
        "Keep all parameters standard positional-or-keyword (`def fn(items, limit):`, no `*`).",
    ),
    "input_validation_style": (
        "Validate invalid inputs by explicitly raising `ValueError(...)` (no `assert`).",
        "Validate invalid inputs using `assert <cond>, <msg>` statements (no `raise ValueError`).",
    ),
    "result_wrapper_key": (
        "Wrap the return dictionary as `{\"status\": \"ok\", \"data\": ...}`.",
        "Wrap the return dictionary as `{\"ok\": True, \"result\": ...}`.",
    ),
    "rounding_precision": (
        "Round the computed numeric metric using `round(..., 2)` (2 decimal places).",
        "Round the computed numeric metric using `round(..., 4)` (4 decimal places).",
    ),
    "logging_convention": (
        "Define `logger = logging.getLogger(__name__)` and emit `logger.info(...)` before returning.",
        "Do not import `logging` or emit any logger calls (pure functional module).",
    ),
    "result_variable_pattern": (
        "Assign the final dictionary to `payload = {...}` and then `return payload`.",
        "Return the dictionary literal directly inline (`return {...}`) without an intermediate `payload` variable.",
    ),
}


def effective_rules_for_domain(world_rules: dict[str, Any], domain: str) -> dict[str, int]:
    eff = dict(world_rules["global"])
    eff.update(world_rules["domain"][domain])
    return eff


def format_oracle_claude_md(world_rules: dict[str, Any]) -> str:
    lines = ["# Repository Coding Conventions (Oracle Reference)", "", "## Global Conventions (All Modules)"]
    for r in GLOBAL_RULES:
        bit = world_rules["global"][r]
        lines.append(f"- **{r}**: {RULE_DESCRIPTIONS[r][bit]}")
    for d in DOMAINS:
        lines.append(f"\n## Domain-Specific Conventions: `{d}`")
        for r in DOMAIN_RULES:
            bit = world_rules["domain"][d][r]
            lines.append(f"- **{r}**: {RULE_DESCRIPTIONS[r][bit]}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Code extraction helper (robustly strips markdown fences if LLM wraps output)
# ---------------------------------------------------------------------------
CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.DOTALL)


def extract_python_code(raw: str) -> str:
    txt = raw.strip()
    m = CODE_FENCE_RE.search(txt)
    if m:
        return m.group(1).strip()
    # If starts with ``` without newline or language
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


# ---------------------------------------------------------------------------
# Deterministic AST Convention Checker (16 rules, 100% unambiguous)
# ---------------------------------------------------------------------------
def _find_public_func(tree: ast.Module, expected_name: str) -> ast.FunctionDef | None:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == expected_name:
            return node
    # Fallback: first non-private top-level function
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            return node
    return None


def check_conventions_ast(
    code: str,
    expected_func_name: str,
    target_rules: dict[str, int],
) -> dict[str, Any]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {
            "parse_ok": False,
            "error": f"SyntaxError: {e}",
            "rule_pass": {r: False for r in ALL_RULES},
            "n_passed": 0,
            "n_total": len(ALL_RULES),
            "all_passed": False,
        }

    pub_fn = _find_public_func(tree, expected_func_name)
    if pub_fn is None:
        return {
            "parse_ok": False,
            "error": f"Function `{expected_func_name}` not found",
            "rule_pass": {r: False for r in ALL_RULES},
            "n_passed": 0,
            "n_total": len(ALL_RULES),
            "all_passed": False,
        }

    all_nodes = list(ast.walk(tree))
    rule_pass: dict[str, bool] = {}

    # 1. future_annotations: 0 -> has `from __future__ import annotations`, 1 -> absent
    has_future = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "__future__"
        and any(a.name == "annotations" for a in n.names)
        for n in tree.body
    )
    rule_pass["future_annotations"] = has_future if target_rules["future_annotations"] == 0 else (not has_future)

    # 2. return_annotation_style: 0 -> PEP 585 lowercase list/dict, 1 -> typing List/Dict
    has_pep585 = False
    has_legacy = False
    for n in all_nodes:
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name):
            if n.value.id in ("list", "dict", "tuple"):
                has_pep585 = True
            elif n.value.id in ("List", "Dict", "Tuple"):
                has_legacy = True
    if target_rules["return_annotation_style"] == 0:
        rule_pass["return_annotation_style"] = has_pep585 and not has_legacy
    else:
        rule_pass["return_annotation_style"] = has_legacy and not has_pep585

    # 3. docstring_style: 0 -> Google (Args: + Returns:), 1 -> NumPy (Parameters\n--- + Returns\n---)
    doc = ast.get_docstring(pub_fn) or ""
    has_google = ("Args:" in doc) and ("Returns:" in doc) and ("Parameters\n" not in doc)
    has_numpy = ("Parameters" in doc) and ("---" in doc) and ("Returns" in doc) and ("Args:" not in doc)
    rule_pass["docstring_style"] = has_google if target_rules["docstring_style"] == 0 else has_numpy

    # 4. error_message_prefix: 0 -> "[INVALID] ", 1 -> "ERR_INPUT: "
    err_strings: list[str] = []
    for n in all_nodes:
        if isinstance(n, ast.Raise) and n.exc is not None:
            for sub in ast.walk(n.exc):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    err_strings.append(sub.value)
        elif isinstance(n, ast.Assert) and n.msg is not None:
            for sub in ast.walk(n.msg):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    err_strings.append(sub.value)
    has_inv = any(s.startswith("[INVALID]") for s in err_strings)
    has_err = any(s.startswith("ERR_INPUT:") for s in err_strings)
    if target_rules["error_message_prefix"] == 0:
        rule_pass["error_message_prefix"] = has_inv and not has_err
    else:
        rule_pass["error_message_prefix"] = has_err and not has_inv

    # 5. collection_build_style: 0 -> ListComp, 1 -> explicit For + .append
    has_comp = any(isinstance(n, (ast.ListComp, ast.DictComp)) for n in all_nodes)
    has_append_loop = False
    for n in all_nodes:
        if isinstance(n, ast.For):
            for sub in ast.walk(n):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "append":
                    has_append_loop = True
                    break
    if target_rules["collection_build_style"] == 0:
        rule_pass["collection_build_style"] = has_comp and not has_append_loop
    else:
        rule_pass["collection_build_style"] = has_append_loop and not has_comp

    # 6. constant_naming: 0 -> module-level UPPER_CASE numeric constant, 1 -> none
    has_upper_const = False
    for n in tree.body:
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if (
                    isinstance(t, ast.Name)
                    and t.id.isupper()
                    and len(t.id) >= 3
                    and not t.id.startswith("_")
                    and isinstance(n.value, ast.Constant)
                    and isinstance(n.value.value, (int, float))
                ):
                    has_upper_const = True
        elif isinstance(n, ast.AnnAssign):
            if (
                isinstance(n.target, ast.Name)
                and n.target.id.isupper()
                and len(n.target.id) >= 3
                and not n.target.id.startswith("_")
                and isinstance(n.value, ast.Constant)
                and isinstance(n.value.value, (int, float))
            ):
                has_upper_const = True
    rule_pass["constant_naming"] = has_upper_const if target_rules["constant_naming"] == 0 else (not has_upper_const)

    # 7. helper_decomposition: 0 -> has private top-level `def _...`, 1 -> none
    has_private_helper = any(
        isinstance(n, ast.FunctionDef) and n.name.startswith("_") and not n.name.startswith("__")
        for n in tree.body
    )
    rule_pass["helper_decomposition"] = (
        has_private_helper if target_rules["helper_decomposition"] == 0 else (not has_private_helper)
    )

    # 8. null_check_style: 0 -> uses `is None` / `is not None`, 1 -> uses `not <var>` without `is None`
    has_is_none = any(
        isinstance(n, ast.Compare)
        and any(isinstance(op, (ast.Is, ast.IsNot)) for op in n.ops)
        and any(isinstance(c, ast.Constant) and c.value is None for c in n.comparators)
        for n in all_nodes
    )
    has_not_check = any(
        isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not)
        for n in all_nodes
    )
    if target_rules["null_check_style"] == 0:
        rule_pass["null_check_style"] = has_is_none
    else:
        rule_pass["null_check_style"] = (not has_is_none) and (has_not_check or target_rules["input_validation_style"] == 1)

    # 9. quote_and_fstring_style: 0 -> f-string (JoinedStr), 1 -> .format(...) call without f-string
    has_fstring = any(isinstance(n, ast.JoinedStr) for n in all_nodes)
    has_dot_format = any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "format"
        for n in all_nodes
    )
    if target_rules["quote_and_fstring_style"] == 0:
        rule_pass["quote_and_fstring_style"] = has_fstring and not has_dot_format
    else:
        rule_pass["quote_and_fstring_style"] = has_dot_format and not has_fstring

    # 10. all_export_declaration: 0 -> `__all__ = [...]`, 1 -> absent
    has_all = any(
        isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets)
        for n in tree.body
    )
    rule_pass["all_export_declaration"] = has_all if target_rules["all_export_declaration"] == 0 else (not has_all)

    # 11. kwonly_args: 0 -> len(kwonlyargs) >= 1, 1 -> len(kwonlyargs) == 0
    has_kwonly = len(pub_fn.args.kwonlyargs) >= 1
    rule_pass["kwonly_args"] = has_kwonly if target_rules["kwonly_args"] == 0 else (not has_kwonly)

    # 12. input_validation_style: 0 -> Raise(ValueError) without Assert, 1 -> Assert without Raise
    has_raise_ve = any(
        isinstance(n, ast.Raise)
        and isinstance(n.exc, ast.Call)
        and isinstance(n.exc.func, ast.Name)
        and n.exc.func.id == "ValueError"
        for n in all_nodes
    )
    has_assert = any(isinstance(n, ast.Assert) for n in all_nodes)
    if target_rules["input_validation_style"] == 0:
        rule_pass["input_validation_style"] = has_raise_ve and not has_assert
    else:
        rule_pass["input_validation_style"] = has_assert and not has_raise_ve

    # 13. result_wrapper_key: 0 -> {"status", "data"}, 1 -> {"ok", "result"}
    dict_key_sets: list[set[str]] = []
    for n in all_nodes:
        if isinstance(n, ast.Dict):
            ks = {k.value for k in n.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
            dict_key_sets.append(ks)
    has_status_data = any({"status", "data"}.issubset(ks) for ks in dict_key_sets)
    has_ok_result = any({"ok", "result"}.issubset(ks) for ks in dict_key_sets)
    if target_rules["result_wrapper_key"] == 0:
        rule_pass["result_wrapper_key"] = has_status_data and not has_ok_result
    else:
        rule_pass["result_wrapper_key"] = has_ok_result and not has_status_data

    # 14. rounding_precision: 0 -> round(..., 2), 1 -> round(..., 4)
    round_ndigits: set[int] = set()
    for n in all_nodes:
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "round":
            if len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, int):
                round_ndigits.add(n.args[1].value)
            for kw in n.keywords:
                if kw.arg == "ndigits" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                    round_ndigits.add(kw.value.value)
    if target_rules["rounding_precision"] == 0:
        rule_pass["rounding_precision"] = (2 in round_ndigits) and (4 not in round_ndigits)
    else:
        rule_pass["rounding_precision"] = (4 in round_ndigits) and (2 not in round_ndigits)

    # 15. logging_convention: 0 -> logging import + getLogger + logger.info, 1 -> no logging
    has_logging_import = any(
        (isinstance(n, ast.Import) and any(a.name == "logging" for a in n.names))
        or (isinstance(n, ast.ImportFrom) and n.module == "logging")
        for n in tree.body
    )
    has_logger_info = any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "info"
        for n in all_nodes
    )
    if target_rules["logging_convention"] == 0:
        rule_pass["logging_convention"] = has_logging_import and has_logger_info
    else:
        rule_pass["logging_convention"] = (not has_logging_import) and (not has_logger_info)

    # 16. result_variable_pattern: 0 -> `payload = {...}; return payload`, 1 -> inline `return {...}`
    returns = [n for n in pub_fn.body if isinstance(n, ast.Return)]
    last_ret = returns[-1] if returns else None
    if target_rules["result_variable_pattern"] == 0:
        rule_pass["result_variable_pattern"] = (
            last_ret is not None and isinstance(last_ret.value, ast.Name) and last_ret.value.id == "payload"
        )
    else:
        rule_pass["result_variable_pattern"] = last_ret is not None and isinstance(last_ret.value, ast.Dict)

    n_passed = sum(1 for v in rule_pass.values() if v)
    return {
        "parse_ok": True,
        "error": None,
        "rule_pass": rule_pass,
        "n_passed": n_passed,
        "n_total": len(ALL_RULES),
        "all_passed": n_passed == len(ALL_RULES),
    }


# ---------------------------------------------------------------------------
# Executable Functional Unit-Test Runner (Independent of style conventions!)
# ---------------------------------------------------------------------------
def evaluate_functional_tests(
    code: str,
    func_name: str,
    arg2_name: str,
    test_cases: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute generated Python function against real input/output test cases."""
    ns: dict[str, Any] = {}
    try:
        compiled = compile(code, "<generated>", "exec")
        exec(compiled, ns, ns)
    except Exception as e:
        return {"exec_ok": False, "tests_passed": 0, "tests_total": len(test_cases), "all_tests_passed": False, "error": repr(e)}

    fn = ns.get(func_name)
    if not callable(fn):
        return {"exec_ok": False, "tests_passed": 0, "tests_total": len(test_cases), "all_tests_passed": False, "error": f"Missing callable {func_name}"}

    passed = 0
    errors: list[str] = []
    for tc in test_cases:
        try:
            if tc.get("expect_error"):
                raised = False
                try:
                    fn(tc["records"], **{arg2_name: tc["arg2"]})
                except (ValueError, AssertionError):
                    raised = True
                if raised:
                    passed += 1
                else:
                    errors.append("Expected ValueError/AssertionError on invalid input")
            else:
                out = fn(tc["records"], **{arg2_name: tc["arg2"]})
                if not isinstance(out, dict):
                    errors.append(f"Expected dict, got {type(out).__name__}")
                    continue
                inner = out.get("data", out.get("result", out))
                if not isinstance(inner, dict):
                    errors.append(f"Expected inner dict, got {type(inner).__name__}")
                    continue
                got_val = inner.get("value")
                got_cnt = inner.get("count")
                got_lbl = inner.get("summary")
                if got_val is None or got_cnt is None or not isinstance(got_lbl, str):
                    errors.append(f"Missing keys in inner dict: {list(inner.keys())}")
                    continue
                if abs(float(got_val) - float(tc["expected_value"])) <= 0.015 and int(got_cnt) == int(tc["expected_count"]):
                    passed += 1
                else:
                    errors.append(f"Mismatch: got ({got_val}, {got_cnt}) vs expected ({tc['expected_value']}, {tc['expected_count']})")
        except Exception as e:
            errors.append(repr(e))

    return {
        "exec_ok": True,
        "tests_passed": passed,
        "tests_total": len(test_cases),
        "all_tests_passed": passed == len(test_cases),
        "error": errors[0] if errors else None,
    }


# ---------------------------------------------------------------------------
# Canonical Convention-Parameterized Python Code Renderer
# ---------------------------------------------------------------------------
def compute_reference_value(op: str, records: list[dict[str, Any]], val_key: str, arg2: float, factor: float) -> tuple[float, int]:
    """Compute exact ground-truth (value, count) for a blueprint operation."""
    if op == "sum_above_scaled":
        vals = [float(r[val_key]) * factor for r in records if float(r[val_key]) >= arg2]
        return (sum(vals) if vals else 0.0), len(vals)
    if op == "avg_above_scaled":
        vals = [float(r[val_key]) * factor for r in records if float(r[val_key]) >= arg2]
        return (sum(vals) / len(vals) if vals else 0.0), len(vals)
    if op == "sum_below_offset":
        vals = [float(r[val_key]) + factor for r in records if float(r[val_key]) <= arg2]
        return (sum(vals) if vals else 0.0), len(vals)
    if op == "avg_below_offset":
        vals = [float(r[val_key]) + factor for r in records if float(r[val_key]) <= arg2]
        return (sum(vals) / len(vals) if vals else 0.0), len(vals)
    if op == "max_above_scaled":
        vals = [float(r[val_key]) * factor for r in records if float(r[val_key]) >= arg2]
        return (max(vals) if vals else 0.0), len(vals)
    if op == "excess_sum_scaled":
        vals = [(float(r[val_key]) - arg2) * factor for r in records if float(r[val_key]) > arg2]
        return (sum(vals) if vals else 0.0), len(vals)
    if op == "ratio_above_scaled":
        vals = [float(r[val_key]) for r in records if float(r[val_key]) >= arg2]
        return ((len(vals) / len(records)) * factor if records else 0.0), len(vals)
    if op == "min_above_offset":
        vals = [float(r[val_key]) + factor for r in records if float(r[val_key]) >= arg2]
        return (min(vals) if vals else 0.0), len(vals)
    raise ValueError(f"Unknown op: {op}")


def render_canonical_code(task: dict[str, Any], rules: dict[str, int]) -> str:
    """Render clean, idiomatic Python implementing `task` under exact 16-rule vector `rules`."""
    fn_name = task["func_name"]
    arg1 = task["arg1_name"]
    arg2 = task["arg2_name"]
    val_key = task["val_key"]
    op = task["op"]
    factor = task["factor"]
    const_name = task["const_name"]
    helper_name = task["helper_name"]
    label_prefix = task["label_prefix"]

    lines: list[str] = []

    # 1. future_annotations
    if rules["future_annotations"] == 0:
        lines.append("from __future__ import annotations")
        lines.append("")

    # Imports (logging + typing)
    if rules["logging_convention"] == 0:
        lines.append("import logging")
    if rules["return_annotation_style"] == 0:
        lines.append("from typing import Any")
        list_dict_type = "list[dict[str, Any]]"
        ret_dict_type = "dict[str, Any]"
        list_float_type = "list[float]"
    else:
        lines.append("from typing import Any, Dict, List")
        list_dict_type = "List[Dict[str, Any]]"
        ret_dict_type = "Dict[str, Any]"
        list_float_type = "List[float]"

    lines.append("")

    # 10. __all__
    if rules["all_export_declaration"] == 0:
        lines.append(f'__all__ = ["{fn_name}"]')

    # 15. logger
    if rules["logging_convention"] == 0:
        lines.append("logger = logging.getLogger(__name__)")

    # 6. constant_naming
    factor_expr = const_name if rules["constant_naming"] == 0 else repr(factor)
    if rules["constant_naming"] == 0:
        lines.append(f"{const_name} = {repr(factor)}")

    if any(x for x in (rules["all_export_declaration"] == 0, rules["logging_convention"] == 0, rules["constant_naming"] == 0)):
        lines.append("")

    # Expression pieces for op
    if op == "sum_above_scaled":
        cond_expr = f'float(item["{val_key}"]) >= {arg2}'
        item_expr = f'float(item["{val_key}"]) * {factor_expr}'
        agg_expr = "sum(values) if values else 0.0"
    elif op == "avg_above_scaled":
        cond_expr = f'float(item["{val_key}"]) >= {arg2}'
        item_expr = f'float(item["{val_key}"]) * {factor_expr}'
        agg_expr = "(sum(values) / len(values)) if values else 0.0"
    elif op == "sum_below_offset":
        cond_expr = f'float(item["{val_key}"]) <= {arg2}'
        item_expr = f'float(item["{val_key}"]) + {factor_expr}'
        agg_expr = "sum(values) if values else 0.0"
    elif op == "avg_below_offset":
        cond_expr = f'float(item["{val_key}"]) <= {arg2}'
        item_expr = f'float(item["{val_key}"]) + {factor_expr}'
        agg_expr = "(sum(values) / len(values)) if values else 0.0"
    elif op == "max_above_scaled":
        cond_expr = f'float(item["{val_key}"]) >= {arg2}'
        item_expr = f'float(item["{val_key}"]) * {factor_expr}'
        agg_expr = "max(values) if values else 0.0"
    elif op == "excess_sum_scaled":
        cond_expr = f'float(item["{val_key}"]) > {arg2}'
        item_expr = f'(float(item["{val_key}"]) - {arg2}) * {factor_expr}'
        agg_expr = "sum(values) if values else 0.0"
    elif op == "ratio_above_scaled":
        cond_expr = f'float(item["{val_key}"]) >= {arg2}'
        item_expr = f'float(item["{val_key}"])'
        agg_expr = f"(len(values) / len({arg1})) * {factor_expr}"
    elif op == "min_above_offset":
        cond_expr = f'float(item["{val_key}"]) >= {arg2}'
        item_expr = f'float(item["{val_key}"]) + {factor_expr}'
        agg_expr = "min(values) if values else 0.0"
    else:
        raise ValueError(f"Unknown op: {op}")

    # 7. helper_decomposition
    if rules["helper_decomposition"] == 0:
        lines.append("")
        lines.append(f"def {helper_name}({arg1}: {list_dict_type}, {arg2}: float) -> {list_float_type}:")
        if rules["collection_build_style"] == 0:
            lines.append(f"    return [{item_expr} for item in {arg1} if {cond_expr}]")
        else:
            lines.append(f"    values: {list_float_type} = []")
            lines.append(f"    for item in {arg1}:")
            lines.append(f"        if {cond_expr}:")
            lines.append(f"            values.append({item_expr})")
            lines.append("    return values")
        lines.append("")

    # Public function signature (11. kwonly_args)
    lines.append("")
    if rules["kwonly_args"] == 0:
        sig = f"def {fn_name}({arg1}: {list_dict_type}, *, {arg2}: float) -> {ret_dict_type}:"
    else:
        sig = f"def {fn_name}({arg1}: {list_dict_type}, {arg2}: float) -> {ret_dict_type}:"
    lines.append(sig)

    # 3. docstring_style
    if rules["docstring_style"] == 0:
        lines.append(f'    """{task["short_doc"]}')
        lines.append("")
        lines.append("    Args:")
        lines.append(f"        {arg1}: Input records containing `{val_key}`.")
        lines.append(f"        {arg2}: Threshold parameter for filtering.")
        lines.append("")
        lines.append("    Returns:")
        lines.append("        Structured response dictionary with computed metric.")
        lines.append('    """')
    else:
        lines.append(f'    """{task["short_doc"]}')
        lines.append("")
        lines.append("    Parameters")
        lines.append("    ----------")
        lines.append(f"    {arg1} : {list_dict_type}")
        lines.append(f"        Input records containing `{val_key}`.")
        lines.append(f"    {arg2} : float")
        lines.append("        Threshold parameter for filtering.")
        lines.append("")
        lines.append("    Returns")
        lines.append("    -------")
        lines.append(f"    {ret_dict_type}")
        lines.append("        Structured response dictionary with computed metric.")
        lines.append('    """')

    # 4 + 8 + 12. input validation + error prefix + null check
    prefix = "[INVALID] " if rules["error_message_prefix"] == 0 else "ERR_INPUT: "
    if rules["input_validation_style"] == 0:
        if rules["null_check_style"] == 0:
            lines.append(f"    if {arg1} is None or len({arg1}) == 0:")
        else:
            lines.append(f"    if not {arg1}:")
        lines.append(f'        raise ValueError("{prefix}{arg1} must be non-empty")')
        lines.append(f"    if {arg2} < 0:")
        lines.append(f'        raise ValueError("{prefix}{arg2} must be non-negative")')
    else:
        if rules["null_check_style"] == 0:
            lines.append(f'    assert {arg1} is not None and len({arg1}) > 0, "{prefix}{arg1} must be non-empty"')
        else:
            lines.append(f'    assert bool({arg1}), "{prefix}{arg1} must be non-empty"')
        lines.append(f'    assert {arg2} >= 0, "{prefix}{arg2} must be non-negative"')

    # 5 + 7. Collection build or helper call
    if rules["helper_decomposition"] == 0:
        lines.append(f"    values = {helper_name}({arg1}, {arg2})")
    else:
        if rules["collection_build_style"] == 0:
            lines.append(f"    values = [{item_expr} for item in {arg1} if {cond_expr}]")
        else:
            lines.append(f"    values: {list_float_type} = []")
            lines.append(f"    for item in {arg1}:")
            lines.append(f"        if {cond_expr}:")
            lines.append(f"            values.append({item_expr})")

    # 14. rounding_precision
    ndigits = 2 if rules["rounding_precision"] == 0 else 4
    lines.append(f"    metric = round({agg_expr}, {ndigits})")
    lines.append("    matched = len(values)")

    # 9. quote_and_fstring_style
    if rules["quote_and_fstring_style"] == 0:
        lines.append(f'    summary = f"{label_prefix}: {{matched}} matched, value={{metric}}"')
    else:
        lines.append(f'    summary = "{label_prefix}: {{0}} matched, value={{1}}".format(matched, metric)')

    # 15. logging_convention
    if rules["logging_convention"] == 0:
        if rules["quote_and_fstring_style"] == 0:
            lines.append(f'    logger.info(f"{fn_name} completed: {{summary}}")')
        else:
            lines.append(f'    logger.info("{fn_name} completed: {{0}}".format(summary))')

    # 13 + 16. result_wrapper_key + result_variable_pattern
    inner_literal = '{"value": metric, "count": matched, "summary": summary}'
    if rules["result_wrapper_key"] == 0:
        dict_literal = f'{{"status": "ok", "data": {inner_literal}}}'
    else:
        dict_literal = f'{{"ok": True, "result": {inner_literal}}}'

    if rules["result_variable_pattern"] == 0:
        lines.append(f"    payload = {dict_literal}")
        lines.append("    return payload")
    else:
        lines.append(f"    return {dict_literal}")

    return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------------------
# Distributed Partial-PR Renderers (4 disjoint slices: A, B, C, D — 3..5 rules each!)
# NO historical PR ever shows all 16 rules simultaneously (zero monolithic clones!).
# Slices B/C/D take a single parameter so ONLY Slice A exhibits `kwonly_args` (0 contradictions!).
# ---------------------------------------------------------------------------
PARTIAL_SLICES = (
    "slice_a_validation",
    "slice_b_format_log",
    "slice_c_compute",
    "slice_d_api_envelope",
)


def render_partial_pr(slice_name: str, task: dict[str, Any], rules: dict[str, int]) -> tuple[str, str]:
    """Return (task_prompt, accepted_code) for a focused partial PR demonstrating ONLY 3-5 rules."""
    dom = task["domain"]
    arg1 = task["arg1_name"]
    arg2 = task["arg2_name"]
    val_key = task["val_key"]
    factor = task["factor"]
    const_name = task["const_name"]
    helper_name = task["helper_name"]
    label_prefix = task["label_prefix"]

    # SLICE A: Validation helper (ONLY 4 rules: kwonly_args, input_validation_style, error_message_prefix, null_check_style)
    if slice_name == "slice_a_validation":
        fn = f"validate_{task['func_name']}"
        prompt = (
            f"Domain: `{dom}`\n"
            f"PR Scope: input guard helper snippet.\n"
            f"Implement helper function `{fn}` taking `{arg1}` and `{arg2}` that rejects empty `{arg1}` or negative `{arg2}` "
            f"and returns `True` when valid, following repository validation conventions."
        )
        prefix = "[INVALID] " if rules["error_message_prefix"] == 0 else "ERR_INPUT: "
        sig = f"def {fn}({arg1}, *, {arg2}):" if rules["kwonly_args"] == 0 else f"def {fn}({arg1}, {arg2}):"
        lines = [sig]
        if rules["input_validation_style"] == 0:
            if rules["null_check_style"] == 0:
                lines.append(f"    if {arg1} is None or len({arg1}) == 0:")
            else:
                lines.append(f"    if not {arg1}:")
            lines.append(f'        raise ValueError("{prefix}{arg1} must be non-empty")')
            lines.append(f"    if {arg2} < 0:")
            lines.append(f'        raise ValueError("{prefix}{arg2} must be non-negative")')
        else:
            if rules["null_check_style"] == 0:
                lines.append(f'    assert {arg1} is not None and len({arg1}) > 0, "{prefix}{arg1} must be non-empty"')
            else:
                lines.append(f'    assert bool({arg1}), "{prefix}{arg1} must be non-empty"')
            lines.append(f'    assert {arg2} >= 0, "{prefix}{arg2} must be non-negative"')
        lines.append("    return True")
        return prompt, "\n".join(lines) + "\n"

    # SLICE B: Telemetry & Formatter helper (ONLY 3 rules: docstring_style, quote_and_fstring_style, logging_convention)
    if slice_name == "slice_b_format_log":
        fn = f"format_{task['func_name']}_report"
        prompt = (
            f"Domain: `{dom}`\n"
            f"PR Scope: summary formatting and telemetry helper snippet.\n"
            f"Implement `{fn}(stats)` (taking a dict with `count` and `value`) with a full docstring that builds the summary string "
            f"for `{label_prefix}` and handles logging according to repository conventions."
        )
        lines = []
        if rules["logging_convention"] == 0:
            lines.extend(["import logging", "", "logger = logging.getLogger(__name__)", ""])
        lines.append(f"def {fn}(stats):")
        if rules["docstring_style"] == 0:
            lines.extend([
                f'    """Format summary text for {label_prefix}.',
                "",
                "    Args:",
                "        stats: Dictionary with count and value fields.",
                "",
                "    Returns:",
                "        Human-readable summary string.",
                '    """',
            ])
        else:
            lines.extend([
                f'    """Format summary text for {label_prefix}.',
                "",
                "    Parameters",
                "    ----------",
                "    stats : dict",
                "        Dictionary with count and value fields.",
                "",
                "    Returns",
                "    -------",
                "    str",
                "        Human-readable summary string.",
                '    """',
            ])
        lines.append('    matched = stats["count"]')
        lines.append('    metric = stats["value"]')
        if rules["quote_and_fstring_style"] == 0:
            lines.append(f'    summary = f"{label_prefix}: {{matched}} matched, value={{metric}}"')
        else:
            lines.append(f'    summary = "{label_prefix}: {{0}} matched, value={{1}}".format(matched, metric)')
        if rules["logging_convention"] == 0:
            if rules["quote_and_fstring_style"] == 0:
                lines.append(f'    logger.info(f"{fn} completed: {{summary}}")')
            else:
                lines.append(f'    logger.info("{fn} completed: {{0}}".format(summary))')
        lines.append("    return summary")
        return prompt, "\n".join(lines) + "\n"

    # SLICE C: Core numeric computation helper (ONLY 4 rules: collection_build_style, constant_naming, helper_decomposition, rounding_precision)
    if slice_name == "slice_c_compute":
        fn = f"compute_{task['func_name']}_metric"
        op = task["op"]
        prompt = (
            f"Domain: `{dom}`\n"
            f"PR Scope: numeric filter-and-aggregate helper snippet.\n"
            f"Implement `{fn}(bundle)` unpacking `{arg1}` and `{arg2}` from `bundle`, performing `{op}` on key `'{val_key}'` with factor `{factor}`, "
            f"and returning `(metric, matched)` rounded per repository conventions."
        )
        factor_expr = const_name if rules["constant_naming"] == 0 else repr(factor)
        if op == "sum_above_scaled":
            cond_expr = f'float(item["{val_key}"]) >= {arg2}'
            item_expr = f'float(item["{val_key}"]) * {factor_expr}'
            agg_expr = "sum(values) if values else 0.0"
        elif op == "avg_above_scaled":
            cond_expr = f'float(item["{val_key}"]) >= {arg2}'
            item_expr = f'float(item["{val_key}"]) * {factor_expr}'
            agg_expr = "(sum(values) / len(values)) if values else 0.0"
        elif op == "sum_below_offset":
            cond_expr = f'float(item["{val_key}"]) <= {arg2}'
            item_expr = f'float(item["{val_key}"]) + {factor_expr}'
            agg_expr = "sum(values) if values else 0.0"
        elif op == "avg_below_offset":
            cond_expr = f'float(item["{val_key}"]) <= {arg2}'
            item_expr = f'float(item["{val_key}"]) + {factor_expr}'
            agg_expr = "(sum(values) / len(values)) if values else 0.0"
        elif op == "max_above_scaled":
            cond_expr = f'float(item["{val_key}"]) >= {arg2}'
            item_expr = f'float(item["{val_key}"]) * {factor_expr}'
            agg_expr = "max(values) if values else 0.0"
        elif op == "excess_sum_scaled":
            cond_expr = f'float(item["{val_key}"]) > {arg2}'
            item_expr = f'(float(item["{val_key}"]) - {arg2}) * {factor_expr}'
            agg_expr = "sum(values) if values else 0.0"
        elif op == "ratio_above_scaled":
            cond_expr = f'float(item["{val_key}"]) >= {arg2}'
            item_expr = f'float(item["{val_key}"])'
            agg_expr = f"(len(values) / len({arg1})) * {factor_expr}"
        else:
            cond_expr = f'float(item["{val_key}"]) >= {arg2}'
            item_expr = f'float(item["{val_key}"]) + {factor_expr}'
            agg_expr = "min(values) if values else 0.0"

        lines = []
        if rules["constant_naming"] == 0:
            lines.extend([f"{const_name} = {repr(factor)}", ""])
        if rules["helper_decomposition"] == 0:
            lines.append(f"def {helper_name}({arg1}, {arg2}):")
            if rules["collection_build_style"] == 0:
                lines.append(f"    return [{item_expr} for item in {arg1} if {cond_expr}]")
            else:
                lines.extend([
                    "    values = []",
                    f"    for item in {arg1}:",
                    f"        if {cond_expr}:",
                    f"            values.append({item_expr})",
                    "    return values",
                ])
            lines.append("")
        lines.append(f"def {fn}(bundle):")
        lines.append(f'    {arg1} = bundle["{arg1}"]')
        lines.append(f'    {arg2} = bundle["{arg2}"]')
        if rules["helper_decomposition"] == 0:
            lines.append(f"    values = {helper_name}({arg1}, {arg2})")
        elif rules["collection_build_style"] == 0:
            lines.append(f"    values = [{item_expr} for item in {arg1} if {cond_expr}]")
        else:
            lines.extend([
                "    values = []",
                f"    for item in {arg1}:",
                f"        if {cond_expr}:",
                f"            values.append({item_expr})",
            ])
        ndigits = 2 if rules["rounding_precision"] == 0 else 4
        lines.append(f"    metric = round({agg_expr}, {ndigits})")
        lines.append("    return metric, len(values)")
        return prompt, "\n".join(lines) + "\n"

    # SLICE D: Module header & API response envelope (ONLY 5 rules: future_annotations, return_annotation_style,
    #          all_export_declaration, result_wrapper_key, result_variable_pattern)
    if slice_name == "slice_d_api_envelope":
        fn = f"pack_{task['func_name']}_response"
        prompt = (
            f"Domain: `{dom}`\n"
            f"PR Scope: complete typed module header, exports, and response envelope.\n"
            f"Implement a typed Python module defining `{fn}({arg1})` that wraps "
            f"`value`, `count`, and `summary` into the repository's standard response dictionary."
        )
        lines = []
        if rules["future_annotations"] == 0:
            lines.extend(["from __future__ import annotations", ""])
        if rules["return_annotation_style"] == 0:
            lines.append("from typing import Any")
            list_t = "list[dict[str, Any]]"
            ret_t = "dict[str, Any]"
        else:
            lines.append("from typing import Any, Dict, List")
            list_t = "List[Dict[str, Any]]"
            ret_t = "Dict[str, Any]"
        lines.append("")
        if rules["all_export_declaration"] == 0:
            lines.extend([f'__all__ = ["{fn}"]', ""])
        lines.append(f"def {fn}({arg1}: {list_t}) -> {ret_t}:")
        lines.append(f"    matched = len({arg1})")
        inner = '{"value": 0.0, "count": matched, "summary": "ready"}'
        d_lit = f'{{"status": "ok", "data": {inner}}}' if rules["result_wrapper_key"] == 0 else f'{{"ok": True, "result": {inner}}}'
        if rules["result_variable_pattern"] == 0:
            lines.append(f"    payload = {d_lit}")
            lines.append("    return payload")
        else:
            lines.append(f"    return {d_lit}")
        return prompt, "\n".join(lines) + "\n"

    raise ValueError(f"Unknown slice: {slice_name}")


# ---------------------------------------------------------------------------
# 2-Axis Orthogonal Compositional Conventions (Connected 8-Cycle Train / Complement Test)
# Every PR is a COMPLETE, VALID 16-rule module (0 missing-feature poisoning!),
# while ZERO test (service, layer) pairs ever appear in training history!
# ---------------------------------------------------------------------------
LAYERS = ("public_api", "worker", "admin", "sdk")

SERVICE_RULES = (
    "kwonly_args",
    "input_validation_style",
    "error_message_prefix",
    "null_check_style",
    "result_wrapper_key",
    "result_variable_pattern",
    "rounding_precision",
    "logging_convention",
)

LAYER_RULES = (
    "future_annotations",
    "return_annotation_style",
    "all_export_declaration",
    "docstring_style",
    "quote_and_fstring_style",
    "collection_build_style",
    "constant_naming",
    "helper_decomposition",
)

# Connected 8-cycle on 4x4 bipartite graph -> 100% uniquely identifiable (0 constant rules)
TRAIN_SL_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (DOMAINS[i], LAYERS[j])
    for i in range(4)
    for j in (i, (i + 1) % 4)
)
TEST_SL_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (DOMAINS[i], LAYERS[j])
    for i in range(4)
    for j in range(4)
    if (DOMAINS[i], LAYERS[j]) not in TRAIN_SL_PAIRS
)


def effective_rules_2axis(world_rules_2axis: dict[str, Any], service: str, layer: str) -> dict[str, int]:
    eff: dict[str, int] = {}
    for r in SERVICE_RULES:
        eff[r] = world_rules_2axis["service"][service][r]
    for r in LAYER_RULES:
        eff[r] = world_rules_2axis["layer"][layer][r]
    return eff


def format_oracle_claude_md_2axis(world_rules_2axis: dict[str, Any]) -> str:
    lines = [
        "# Repository Style Guide (CLAUDE.md — 2-Axis Orthogonal Conventions)",
        "",
        "Every Python module belongs to ONE `Service` (`billing`, `analytics`, `ingest`, `audit`) "
        "and ONE `Layer` (`public_api`, `worker`, `admin`, `sdk`). Apply BOTH sets of rules simultaneously:",
        "",
        "## Service-Specific Rules (8 rules determined purely by `Service`)",
    ]
    for svc in DOMAINS:
        lines.append(f"### Service: `{svc}`")
        for r in SERVICE_RULES:
            v = world_rules_2axis["service"][svc][r]
            lines.append(f"- **{r}**: {RULE_DESCRIPTIONS[r][v]}")
        lines.append("")
    lines.append("## Layer-Specific Rules (8 rules determined purely by `Layer`)")
    for lay in LAYERS:
        lines.append(f"### Layer: `{lay}`")
        for r in LAYER_RULES:
            v = world_rules_2axis["layer"][lay][r]
            lines.append(f"- **{r}**: {RULE_DESCRIPTIONS[r][v]}")
        lines.append("")
    return "\n".join(lines).strip()


