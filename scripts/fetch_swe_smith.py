#!/usr/bin/env python3
"""Fetch and profile a repo-balanced slice of SWE-bench/SWE-smith-trajectories (MIT).

Streams `split="tool"` from HuggingFace, keeps resolved trajectories with at
least `min_turns` messages, caps trajectories per repository so train/val/test
can be strictly repo-disjoint, writes raw JSONL to `data/coding_gate/`, and
prints a token-bloat profile by message role / tool type.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def extract_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(str(item["content"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(content, dict):
        return str(content.get("text", content.get("content", content)))
    return str(content)


def repo_from_instance(instance_id: str) -> str:
    # e.g. django-money__django-money.835c1ab8.func_pm_ctrl_shuffle__viqnyl9u
    head = instance_id.split(".")[0]
    return head.lower()


def classify_tool_call(tool_calls: Any) -> str:
    if not tool_calls:
        return "none"
    if isinstance(tool_calls, str):
        try:
            tool_calls = json.loads(tool_calls)
        except Exception:
            return "unknown"
    if not isinstance(tool_calls, list) or not tool_calls:
        return "unknown"
    tc = tool_calls[0]
    fn = tc.get("function", tc) if isinstance(tc, dict) else {}
    name = str(fn.get("name", "unknown"))
    args = fn.get("arguments", "")
    if isinstance(args, str):
        try:
            args_d = json.loads(args)
        except Exception:
            args_d = {}
    elif isinstance(args, dict):
        args_d = args
    else:
        args_d = {}

    if name == "str_replace_editor":
        cmd = str(args_d.get("command", "edit"))
        return f"editor:{cmd}"
    if name == "bash":
        cmd_str = str(args_d.get("command", "")).strip()
        first = cmd_str.split()[0] if cmd_str else "bash"
        if "pytest" in cmd_str or "unittest" in cmd_str or "test" in first:
            return "bash:test"
        if first in {"git"}:
            return "bash:git"
        if first in {"grep", "rg", "find", "ls", "tree"}:
            return "bash:search"
        if first in {"cat", "head", "tail", "sed", "nl"}:
            return "bash:read"
        if first in {"python", "python3"}:
            return "bash:python"
        return "bash:other"
    return name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trajectories", type=int, default=600)
    ap.add_argument("--max-per-repo", type=int, default=20)
    ap.add_argument("--min-msgs", type=int, default=16)
    ap.add_argument("--max-scan", type=int, default=6000)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/home/libir/Desktop/lor/data/coding_gate/swe_smith_600.jsonl"),
    )
    ap.add_argument(
        "--profile-out",
        type=Path,
        default=Path("/home/libir/Desktop/lor/data/coding_gate/swe_smith_profile.json"),
    )
    args = ap.parse_args()

    from datasets import load_dataset

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True)

    repo_counts: Counter[str] = Counter()
    kept = 0
    scanned = 0
    role_chars: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()
    tool_chars: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    turn_counts: list[int] = []
    traj_total_chars: list[int] = []

    with args.out.open("w", encoding="utf-8") as fout:
        for row in ds:
            scanned += 1
            if scanned > args.max_scan:
                break
            if not row.get("resolved", False):
                continue
            inst = str(row.get("instance_id", ""))
            repo = repo_from_instance(inst)
            if repo_counts[repo] >= args.max_per_repo:
                continue

            raw_msgs = row.get("messages")
            if isinstance(raw_msgs, str):
                try:
                    msgs = json.loads(raw_msgs)
                except Exception:
                    continue
            else:
                msgs = raw_msgs
            if not isinstance(msgs, list) or len(msgs) < args.min_msgs:
                continue

            # Normalize messages into clean compact dicts
            clean_msgs = []
            last_tool_kind = "none"
            t_chars = 0
            for m in msgs:
                role = str(m.get("role", "unknown"))
                txt = extract_text(m.get("content"))
                tc = m.get("tool_calls")
                t_kind = classify_tool_call(tc) if role == "assistant" else (last_tool_kind if role == "tool" else "none")
                if role == "assistant":
                    last_tool_kind = t_kind
                c_len = len(txt)
                t_chars += c_len
                role_chars[role] += c_len
                role_counts[role] += 1
                if role == "tool":
                    tool_chars[t_kind] += c_len
                    tool_counts[t_kind] += 1

                # Keep tool_calls serialized compactly for hindsight analysis
                tc_summary = ""
                if tc:
                    try:
                        tc_obj = json.loads(tc) if isinstance(tc, str) else tc
                        if isinstance(tc_obj, list) and tc_obj:
                            fn = tc_obj[0].get("function", tc_obj[0])
                            tc_summary = f"{fn.get('name', '')}({str(fn.get('arguments', ''))[:400]})"
                    except Exception:
                        tc_summary = str(tc)[:400]

                clean_msgs.append(
                    {
                        "role": role,
                        "content": txt,
                        "tool_kind": t_kind,
                        "tool_call": tc_summary,
                    }
                )

            rec = {
                "instance_id": inst,
                "repo": repo,
                "model": str(row.get("model", "")),
                "traj_id": str(row.get("traj_id", "")),
                "patch": str(row.get("patch", "")),
                "messages": clean_msgs,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

            repo_counts[repo] += 1
            kept += 1
            turn_counts.append(len(clean_msgs))
            traj_total_chars.append(t_chars)
            if kept % 100 == 0:
                print(
                    f"[fetch] kept={kept}/{args.n_trajectories} scanned={scanned} repos={len(repo_counts)}",
                    flush=True,
                )
            if kept >= args.n_trajectories:
                break

    total_chars = max(1, sum(role_chars.values()))
    est_tokens = total_chars / 4.0
    profile = {
        "n_trajectories": kept,
        "scanned": scanned,
        "n_unique_repos": len(repo_counts),
        "top_repos": repo_counts.most_common(15),
        "avg_msgs_per_traj": round(sum(turn_counts) / max(1, len(turn_counts)), 1),
        "avg_est_tokens_per_traj": round((sum(traj_total_chars) / max(1, len(traj_total_chars))) / 4.0, 1),
        "total_est_tokens": round(est_tokens, 0),
        "role_breakdown": {
            r: {
                "count": role_counts[r],
                "est_tokens": round(role_chars[r] / 4.0, 0),
                "pct_tokens": round(100.0 * role_chars[r] / total_chars, 2),
            }
            for r in sorted(role_chars, key=lambda k: -role_chars[k])
        },
        "tool_output_breakdown": {
            k: {
                "count": tool_counts[k],
                "avg_est_tokens": round((tool_chars[k] / max(1, tool_counts[k])) / 4.0, 1),
                "pct_of_tool_tokens": round(100.0 * tool_chars[k] / max(1, role_chars["tool"]), 2),
            }
            for k in sorted(tool_chars, key=lambda k: -tool_chars[k])
        },
    }
    args.profile_out.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(json.dumps(profile, indent=2), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
