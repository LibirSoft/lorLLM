#!/usr/bin/env python3
"""Astra's Clean Diagnostic Control on DCM v2 (Distributed Partial PRs, 2 Pilot Worlds = 32 Tasks).

Addresses both confounds Astra identified:
  1. Explicit, convention-free Function Contract on EVERY arm (exact function name, exact param names,
     exact validation requirement, exact return inner keys — ZERO style/convention hints!).
  2. Balanced-Slice RAG (`balanced_rag`): force-retrieves top-1 PR from EACH of the 4 disjoint slices
     (slice_a, slice_b, slice_c, slice_d) within the SAME domain (4 PRs = ~750 tokens, 100% rule coverage!).
  3. Also evaluates `lora_plus_balanced_rag` (weight memory + balanced 4-slice RAG) to test complementarity.
  4. Reports exact task-level `mean(Func * Rule)`, wall-clock train+inference cost, and per-rule breakdown.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/libir/Desktop/lor/src")
sys.path.insert(0, "/home/libir/Desktop/lor/scripts")

from dcm.v2_conventions import (
    ALL_RULES,
    DOMAIN_RULES,
    GLOBAL_RULES,
    PARTIAL_SLICES,
)
from eval_dcm_v2_killswitch_8b import (
    BGE_QUERY_PREFIX,
    EMBED_MODEL_ID,
    MODEL_ID,
    SYSTEM_MSG,
    attach_lora,
    batch_generate_code,
    build_chat_prompt,
    build_full_prompt_history_block,
    distill_auto_claude_md,
    evaluate_arm_outputs,
    export_lora_cpu,
    generate_with_shared_prefix,
    import_lora_cpu,
    set_lora_enabled,
    train_world_lora,
)

WORLDS_PATH = Path("/home/libir/Desktop/lor/data/dcm_v2_conventions/worlds_22.jsonl")
OUT_DIR = Path("/home/libir/Desktop/lor/runs/dcm_v2_astra_control")


def make_explicit_contract_prompt(task: dict[str, Any]) -> str:
    """Explicit function signature/behavior contract with ZERO style-convention hints."""
    fn = task["func_name"]
    a1 = task["arg1_name"]
    a2 = task["arg2_name"]
    vk = task["val_key"]
    return (
        f"{task['task_prompt']}\n\n"
        "### Strict Function Contract (Functional Requirements Only)\n"
        f"- Define a top-level public function named exactly `{fn}` with exact parameter names `{a1}` and `{a2}` "
        f"(do NOT wrap them in a `bundle` or `stats` dict; `{a2}` may be passed by keyword).\n"
        f"- Input validation: if `{a1}` is None or empty, OR if `{a2} < 0`, you MUST raise an error (`ValueError` or `AssertionError` per repo style).\n"
        f"- Each record in `{a1}` is a dict containing numeric key `'{vk}'`. Compute the exact numeric metric and matched integer count.\n"
        '- Return value: a nested response dict following this repository\'s outer envelope convention, whose inner dict has exact keys '
        '`"value"` (rounded float metric), `"count"` (int matched count), and `"summary"` (non-empty string).\n'
        "- Apply ALL repository coding conventions (typing, imports, docstrings, validation style, error prefixes, collection style, constants, helpers, rounding, logging, response wrapper) consistently."
    )


@torch.no_grad()
def precompute_retrievals(worlds: list[dict[str, Any]]) -> tuple[dict[str, dict[str, list[int]]], dict[str, dict[str, list[int]]]]:
    """Compute BOTH unrestricted top-6 `dense_rag` AND same-domain 4-slice `balanced_rag` (1 per slice A/B/C/D)."""
    emb_tok = AutoTokenizer.from_pretrained(EMBED_MODEL_ID, local_files_only=True)
    emb_model = AutoModel.from_pretrained(EMBED_MODEL_ID, local_files_only=True)
    emb_model.eval()

    def embed(texts: list[str], bs: int = 64, max_len: int = 256) -> np.ndarray:
        vecs = []
        for s in range(0, len(texts), bs):
            enc = emb_tok(texts[s : s + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            out = emb_model(**enc)
            cls = F.normalize(out.last_hidden_state[:, 0], p=2, dim=1)
            vecs.append(cls.cpu().numpy())
        return np.vstack(vecs)

    dense_top6: dict[str, dict[str, list[int]]] = {}
    balanced_4: dict[str, dict[str, list[int]]] = {}

    for w in worlds:
        wid = w["world_id"]
        doc_texts = [f"{h['task_prompt']}\n\n{h['accepted_code']}" for h in w["history"]]
        q_texts = [BGE_QUERY_PREFIX + t["task_prompt"] for t in w["test_tasks"]]
        d_vecs = embed(doc_texts, bs=64, max_len=256)
        q_vecs = embed(q_texts, bs=16, max_len=160)
        sims = q_vecs @ d_vecs.T

        d_map: dict[str, list[int]] = {}
        b_map: dict[str, list[int]] = {}
        for ti, t in enumerate(w["test_tasks"]):
            ranked = sorted(range(len(doc_texts)), key=lambda i: (-float(sims[ti, i]), i))
            d_map[t["func_name"]] = ranked[:6]

            # Forced balanced 4-slice same-domain retrieval (A, B, C, D)
            dom = t["domain"]
            chosen: list[int] = []
            for sl in PARTIAL_SLICES:
                best_i = next(
                    i for i in ranked
                    if w["history"][i]["domain"] == dom and w["history"][i].get("slice") == sl
                )
                chosen.append(best_i)
            b_map[t["func_name"]] = chosen

        dense_top6[wid] = d_map
        balanced_4[wid] = b_map

    del emb_model, emb_tok
    gc.collect()
    return dense_top6, balanced_4


def summarize_with_joint(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(records))
    joint = sum((1.0 if x["func_pass"] else 0.0) * x["rule_acc"] for x in records) / n
    per_rule = {
        r: round(100.0 * sum(1 for x in records if x["rule_pass"][r]) / n, 1)
        for r in ALL_RULES
    }
    return {
        "n_tasks": len(records),
        "avg_prompt_tokens": round(sum(x["prompt_tokens"] for x in records) / n, 1),
        "parse_ok_pct": round(100.0 * sum(1 for x in records if x["parse_ok"]) / n, 2),
        "func_pass_pct": round(100.0 * sum(1 for x in records if x["func_pass"]) / n, 2),
        "per_rule_macro_pct": round(100.0 * sum(x["rule_acc"] for x in records) / n, 2),
        "global_rule_acc_pct": round(100.0 * sum(x["global_rule_acc"] for x in records) / n, 2),
        "domain_rule_acc_pct": round(100.0 * sum(x["domain_rule_acc"] for x in records) / n, 2),
        "task_joint_func_rule_pct": round(100.0 * joint, 2),
        "strict_all_rules_pct": round(100.0 * sum(1 for x in records if x["all_rules_pass"]) / n, 2),
        "strict_ship_pass_pct": round(100.0 * sum(1 for x in records if x["strict_ship_pass"]) / n, 2),
        "per_rule_breakdown_pct": per_rule,
    }


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    all_worlds = [json.loads(l) for l in WORLDS_PATH.open("r", encoding="utf-8") if l.strip()]
    worlds = [w for w in all_worlds if w["split"] == "pilot"]
    print(f"[init] Astra Clean Control on v2 partial PRs | n_worlds={len(worlds)} (32 tasks)", flush=True)

    dense_map, bal_map = precompute_retrievals(worlds)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        use_kernels=False,
        local_files_only=True,
    )
    model.eval()
    wrappers = attach_lora(model, r=32, alpha=64.0)

    arms = [
        "zero_shot",
        "dense_rag",
        "balanced_rag",
        "auto_claude_md",
        "full_prompt",
        "oracle_claude_md",
        "per_world_lora",
        "lora_plus_balanced_rag",
        "wrong_repo_lora",
    ]
    all_recs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    arm_times: dict[str, float] = defaultdict(float)

    prev_lora_cpu = None
    first_pending = None

    for wi, w in enumerate(worlds):
        wid = w["world_id"]
        tasks = w["test_tasks"]
        contract_prompts = [make_explicit_contract_prompt(t) for t in tasks]

        set_lora_enabled(wrappers, False)

        # 1. zero_shot (with explicit contract)
        t0 = time.perf_counter()
        zs_chat = [build_chat_prompt(tok, SYSTEM_MSG, cp) for cp in contract_prompts]
        out, toks = batch_generate_code(model, tok, zs_chat, max_new_tokens=480, batch_size=16)
        all_recs["zero_shot"].extend(evaluate_arm_outputs(wid, "zero_shot", tasks, out, toks))
        arm_times["zero_shot"] += time.perf_counter() - t0

        # 2. dense_rag (original unrestricted top-6 + explicit contract)
        t0 = time.perf_counter()
        rag_chat = []
        for t, cp in zip(tasks, contract_prompts):
            blocks = [
                f"### Past PR #{ri+1} ({w['history'][hi]['domain']} / {w['history'][hi].get('slice','')})\n```python\n{w['history'][hi]['accepted_code'].strip()}\n```"
                for ri, hi in enumerate(dense_map[wid][t["func_name"]])
            ]
            u = (
                "Follow the exact coding conventions demonstrated by these accepted PR snippets from this repository "
                "(note: these snippets only cover individual concerns — compose ALL conventions into the requested full module):\n\n"
                + "\n\n".join(blocks)
                + "\n\n### New Task to Implement\n"
                + cp
            )
            rag_chat.append(build_chat_prompt(tok, SYSTEM_MSG, u))
        out, toks = batch_generate_code(model, tok, rag_chat, max_new_tokens=480, batch_size=8, max_input_tokens=6144)
        all_recs["dense_rag"].extend(evaluate_arm_outputs(wid, "dense_rag", tasks, out, toks))
        arm_times["dense_rag"] += time.perf_counter() - t0

        # 3. balanced_rag (Astra's control: forced 1 per slice A/B/C/D from SAME domain + explicit contract!)
        t0 = time.perf_counter()
        bal_chat = []
        for t, cp in zip(tasks, contract_prompts):
            blocks = [
                f"### Past PR ({w['history'][hi]['domain']} / {w['history'][hi].get('slice','')})\n```python\n{w['history'][hi]['accepted_code'].strip()}\n```"
                for hi in bal_map[wid][t["func_name"]]
            ]
            u = (
                "Below are 4 accepted PR snippets from the EXACT target domain covering all 4 repository convention areas "
                "(validation, formatting/logging, computation, module header/response envelope). "
                "Compose ALL conventions shown across these 4 snippets into a single complete module:\n\n"
                + "\n\n".join(blocks)
                + "\n\n### New Task to Implement\n"
                + cp
            )
            bal_chat.append(build_chat_prompt(tok, SYSTEM_MSG, u))
        out, toks = batch_generate_code(model, tok, bal_chat, max_new_tokens=480, batch_size=8, max_input_tokens=6144)
        all_recs["balanced_rag"].extend(evaluate_arm_outputs(wid, "balanced_rag", tasks, out, toks))
        arm_times["balanced_rag"] += time.perf_counter() - t0

        # 4. auto_claude_md (+ explicit contract)
        t0 = time.perf_counter()
        auto_md = distill_auto_claude_md(model, tok, w)
        amd_chat = [
            build_chat_prompt(tok, SYSTEM_MSG, f"### Repository Style Guide (CLAUDE.md)\n{auto_md}\n\n### New Task to Implement\n{cp}")
            for cp in contract_prompts
        ]
        out, toks = batch_generate_code(model, tok, amd_chat, max_new_tokens=480, batch_size=16, max_input_tokens=4096)
        all_recs["auto_claude_md"].extend(evaluate_arm_outputs(wid, "auto_claude_md", tasks, out, toks))
        arm_times["auto_claude_md"] += time.perf_counter() - t0

        # 5. full_prompt (+ explicit contract, shared-prefix KV cache!)
        t0 = time.perf_counter()
        full_block = build_full_prompt_history_block(w, max_per_bucket=8)
        out, toks = generate_with_shared_prefix(
            model, tok, SYSTEM_MSG,
            f"### Repository Accepted PR History (compose all implicit global & domain conventions):\n\n{full_block}",
            contract_prompts,
            max_new_tokens=480,
            chunk_size=4096,
        )
        all_recs["full_prompt"].extend(evaluate_arm_outputs(wid, "full_prompt", tasks, out, toks))
        arm_times["full_prompt"] += time.perf_counter() - t0

        # 6. oracle_claude_md (+ explicit contract)
        t0 = time.perf_counter()
        omd_chat = [
            build_chat_prompt(tok, SYSTEM_MSG, f"{w['oracle_claude_md']}\n\n### New Task to Implement\n{cp}")
            for cp in contract_prompts
        ]
        out, toks = batch_generate_code(model, tok, omd_chat, max_new_tokens=480, batch_size=16, max_input_tokens=4096)
        all_recs["oracle_claude_md"].extend(evaluate_arm_outputs(wid, "oracle_claude_md", tasks, out, toks))
        arm_times["oracle_claude_md"] += time.perf_counter() - t0

        # 7. wrong_repo_lora (if prev exists)
        if prev_lora_cpu is not None:
            import_lora_cpu(wrappers, prev_lora_cpu)
            set_lora_enabled(wrappers, True)
            out, toks = batch_generate_code(model, tok, zs_chat, max_new_tokens=480, batch_size=16)
            all_recs["wrong_repo_lora"].extend(evaluate_arm_outputs(wid, "wrong_repo_lora", tasks, out, toks))

        # 8. per_world_lora (+ explicit contract) AND 9. lora_plus_balanced_rag!
        t0 = time.perf_counter()
        train_stats = train_world_lora(model, tok, wrappers, w, epochs=3, lr=2e-4, grad_accum=4, batch_size=2, seed=1000 + wi)
        train_dt = time.perf_counter() - t0
        set_lora_enabled(wrappers, True)

        t1 = time.perf_counter()
        out, toks = batch_generate_code(model, tok, zs_chat, max_new_tokens=480, batch_size=16)
        all_recs["per_world_lora"].extend(evaluate_arm_outputs(wid, "per_world_lora", tasks, out, toks))
        arm_times["per_world_lora_train"] += train_dt
        arm_times["per_world_lora_eval"] += time.perf_counter() - t1

        t2 = time.perf_counter()
        out, toks = batch_generate_code(model, tok, bal_chat, max_new_tokens=480, batch_size=8, max_input_tokens=6144)
        all_recs["lora_plus_balanced_rag"].extend(evaluate_arm_outputs(wid, "lora_plus_balanced_rag", tasks, out, toks))
        arm_times["lora_plus_balanced_rag_eval"] += time.perf_counter() - t2

        prev_lora_cpu = export_lora_cpu(wrappers)
        if wi == 0:
            first_pending = (wid, tasks, zs_chat)

        print(f"[{wid}] Done (train={train_stats['train_seconds']}s, loss {train_stats['first_10_loss']}->{train_stats['last_10_loss']})", flush=True)

    # Wrap around wrong_repo_lora for world 0
    if first_pending is not None and prev_lora_cpu is not None:
        wid0, tasks0, zs_chat0 = first_pending
        import_lora_cpu(wrappers, prev_lora_cpu)
        set_lora_enabled(wrappers, True)
        out, toks = batch_generate_code(model, tok, zs_chat0, max_new_tokens=480, batch_size=16)
        all_recs["wrong_repo_lora"].extend(evaluate_arm_outputs(wid0, "wrong_repo_lora", tasks0, out, toks))

    summary = {a: summarize_with_joint(all_recs[a]) for a in arms}
    out_obj = {
        "experiment": "astra_v2_clean_contract_balanced_rag_control",
        "n_worlds": len(worlds),
        "n_tasks_per_arm": len(all_recs["zero_shot"]),
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "wall_clock_sec": {k: round(v, 1) for k, v in arm_times.items()},
        "summary": summary,
    }
    out_path = OUT_DIR / "results_control.json"
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    print("\n================ ASTRA CLEAN CONTROL ON v2 (32 tasks, explicit contract) ================")
    for a in arms:
        s = summary[a]
        print(
            f"  {a:23s} | Tok={s['avg_prompt_tokens']:6.0f} | Func={s['func_pass_pct']:5.1f}% | "
            f"Rule={s['per_rule_macro_pct']:5.1f}% (G={s['global_rule_acc_pct']:5.1f} D={s['domain_rule_acc_pct']:5.1f}) | "
            f"Joint(F*R)={s['task_joint_func_rule_pct']:5.1f}% | Ship={s['strict_ship_pass_pct']:5.1f}%"
        )
    print("\nWall-clock breakdown (2 worlds):", json.dumps(out_obj["wall_clock_sec"], indent=2))


if __name__ == "__main__":
    main()
