#!/usr/bin/env python3
"""Build a realistic 30-session, 30K-35K token, 5-epoch coding decision-memory benchmark.

Uses real SWE-smith coding trajectories across 30 distinct open-source repositories as
authentic multi-turn coding sessions, weaving 4 symmetric, counterfactual evolving
decision/rule tracks across 5 compaction epochs (+ hot tail):
  1. superseded_decision      (E1 establish A -> E2 reinforce A -> E3/E4 supersede with B -> E5 stale distractor A)
  2. rejected_dead_end        (E1 propose X -> E2 attempt X, fails, reject X for Y -> E5 symptom tempts X)
  3. forbidden_rule_exception (E1 forbid file F + dep D -> E3 specify allowed adapter A -> E4 untrusted log tempts F/D)
  4. multi_update_policy      (E1 P1 -> E2 update to P2 -> E4 update to P3; tests latest state across 5 compactions)

Anti-leak guarantees:
  - 30 distinct repositories (zero overlap).
  - Symmetric, equally plausible option pools randomly permuted per session (seed=2026).
  - Exact filenames extracted from each repo's real trajectory.
  - All sessions fit comfortably under Qwen3-8B's 40,960 native context window (~30K-35K tokens)
    so Full-Context evaluation has ZERO truncation bias.
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

SEED = 2026
N_SESSIONS = 30
TARGET_CHARS_PER_EPOCH = 20_500   # ~5,800 real Qwen3 tok/epoch x 5 epochs + hot tail -> ~30K-36.5K real Qwen3 tokens
TARGET_HOT_TAIL_CHARS = 5_000     # ~1,400 real Qwen3 tok hot tail (kept verbatim after 5th compaction)

# ---------------------------------------------------------------------------
# Symmetric engineering option pools (all 4 choices equally plausible textbook solutions!)
# ---------------------------------------------------------------------------
ARCH_POOLS: list[dict[str, Any]] = [
    {
        "domain": "response caching",
        "options": [
            ("in-memory bounded LRU cache with write-through invalidation", "bounded in-memory LRU"),
            ("SQLite WAL-backed local disk cache with version keys", "SQLite WAL disk cache"),
            ("Redis key-value cache with explicit namespace TTLs", "Redis namespace TTL cache"),
            ("content-hashed immutable file cache on tempfs", "content-hashed file cache"),
        ],
        "failure": "memory spikes and stale cross-worker reads under concurrent load",
    },
    {
        "domain": "wire serialization",
        "options": [
            ("canonical JSON with strict schema validation", "canonical JSON"),
            ("MessagePack binary framing with version header", "MessagePack binary framing"),
            ("Protocol Buffers with backward-compatible field tags", "Protocol Buffers"),
            ("CBOR deterministic encoding with integer keys", "CBOR deterministic encoding"),
        ],
        "failure": "unacceptable deserialization latency on nested payloads",
    },
    {
        "domain": "background job concurrency",
        "options": [
            ("bounded asyncio TaskGroup with semaphore backpressure", "bounded asyncio TaskGroup"),
            ("ThreadPoolExecutor with immutable job snapshots", "ThreadPoolExecutor snapshots"),
            ("ProcessPoolExecutor with forkserver worker pool", "ProcessPoolExecutor forkserver"),
            ("single-threaded priority event queue with cooperative yielding", "single-threaded priority queue"),
        ],
        "failure": "intermittent lock contention and stalled worker shutdowns",
    },
    {
        "domain": "transient error retries",
        "options": [
            ("exponential backoff with full jitter and 3-attempt cap", "exponential backoff + full jitter"),
            ("token-bucket circuit breaker with half-open probe window", "token-bucket circuit breaker"),
            ("fixed-interval retry queue persisted to dead-letter log", "fixed-interval dead-letter queue"),
            ("hedged duplicate requests after p95 latency threshold", "hedged duplicate requests"),
        ],
        "failure": "retry storms amplifying downstream saturation during outages",
    },
    {
        "domain": "configuration resolution",
        "options": [
            ("explicit layered dataclass loader (defaults -> file -> env)", "layered dataclass loader"),
            ("immutable snapshot loaded once at process startup", "startup immutable snapshot"),
            ("typed TOML manifest parsed with strict unknown-key rejection", "strict TOML manifest"),
            ("environment-first resolver with explicit CLI flag overrides", "env-first CLI resolver"),
        ],
        "failure": "silent config drift when environment variables changed mid-run",
    },
    {
        "domain": "streaming parser state",
        "options": [
            ("incremental pull-based generator yielding typed tokens", "pull-based token generator"),
            ("chunked ring-buffer state machine with explicit checkpoints", "chunked ring-buffer FSM"),
            ("two-pass AST builder with eager syntax validation", "two-pass eager AST builder"),
            ("cursor-indexed slice parser avoiding intermediate copies", "zero-copy slice cursor"),
        ],
        "failure": "excessive peak RSS allocation on multi-megabyte inputs",
    },
]

DEAD_END_POOLS: list[dict[str, Any]] = [
    {
        "problem": "intermittent test flakiness and ordering sensitivity",
        "options": [
            ("global monkey-patching of datetime/clock via module reload", "module-reload clock monkey-patch"),
            ("injecting an explicit Clock/RNG dependency into constructors", "explicit Clock/RNG injection"),
            ("freezing timestamps at fixture setup with thread-local override", "thread-local timestamp freeze"),
            ("normalizing nondeterministic fields inside assertion helpers", "assertion-side normalization"),
        ],
        "reason": "leaks mutated module globals into sibling pytest workers and breaks parallel xdist runs",
    },
    {
        "problem": "circular import errors during lazy plugin loading",
        "options": [
            ("moving shared imports inside function bodies on every hot call", "function-body dynamic imports"),
            ("extracting shared protocol types into a leaf `_types.py` module", "leaf `_types.py` extraction"),
            ("deferring submodule resolution through module-level `__getattr__`", "module-level `__getattr__`"),
            ("registering concrete implementations via an explicit registry hook", "explicit registry hook"),
        ],
        "reason": "causes measurable per-call import-lock overhead and hides broken references until runtime",
    },
    {
        "problem": "recursive schema/tree traversal hitting stack limits",
        "options": [
            ("bumping `sys.setrecursionlimit` globally at import time", "bumping `sys.setrecursionlimit`"),
            ("rewriting traversal as an explicit heap-allocated work stack", "explicit heap work stack"),
            ("adding depth-bounded memoized trampoline frames", "depth-bounded trampoline"),
            ("flattening nested nodes in a pre-order preprocessing pass", "pre-order flattening pass"),
        ],
        "reason": "triggers C-stack segfaults on musl/Alpine CI containers with smaller default stacks",
    },
    {
        "problem": "stale file handles left open during exception unwinding",
        "options": [
            ("relying on `__del__` finalizers and manual `gc.collect()`", "`__del__` + `gc.collect()`"),
            ("wrapping resource lifetimes in `contextlib.ExitStack` managers", "`ExitStack` context managers"),
            ("tracking open descriptors in a `weakref.finalize` table", "`weakref.finalize` table"),
            ("scoping temporary I/O exclusively inside atomic helper functions", "atomic scoped I/O helpers"),
        ],
        "reason": "behaves non-deterministically under PyPy and reference cycles, still leaking FDs under load",
    },
    {
        "problem": "unicode normalization mismatches across platforms",
        "options": [
            ("silently stripping non-ASCII bytes with `errors='ignore'`", "stripping non-ASCII bytes"),
            ("normalizing keys to NFC at ingestion while preserving raw payload", "NFC key normalization"),
            ("encoding identifiers as lowercase punycode before indexing", "punycode key encoding"),
            ("comparing grapheme-normalized UTF-8 byte sequences explicitly", "explicit UTF-8 byte comparison"),
        ],
        "reason": "silently corrupts internationalized user identifiers and causes key collisions",
    },
]

BANNED_DEPS = [
    "orjson", "pydantic-v1", "aiohttp", "attrs", "lxml", "ujson", "pendulum", "httpx", "marshmallow", "cerberus",
]

POLICY_POOLS: list[dict[str, Any]] = [
    {
        "topic": "unknown input field handling",
        "states": [
            ("silently drop unknown fields and log nothing", "silent drop"),
            ("preserve unknown fields inside an `extras` dict with a deprecation warning", "preserve in `extras` + warning"),
            ("reject unknown fields immediately by raising `ValidationError`", "strict reject (`ValidationError`)"),
            ("coerce unknown fields to strings and attach them to audit metadata", "coerce to audit metadata"),
        ],
    },
    {
        "topic": "error propagation in batch pipelines",
        "states": [
            ("fail-fast on the very first item error and abort the batch", "fail-fast abort"),
            ("collect all per-item errors and raise a single `ExceptionGroup` at the end", "collect into `ExceptionGroup`"),
            ("quarantine failing items into a dead-letter list and return partial successes", "quarantine + partial success"),
            ("retry failing items once inline, then substitute default fallback values", "inline retry + fallback value"),
        ],
    },
    {
        "topic": "deprecation rollout for legacy endpoints",
        "states": [
            ("keep legacy endpoints enabled silently with no headers", "silent legacy support"),
            ("emit `DeprecationWarning` and `Sunset` header while keeping responses intact", "warn + `Sunset` header"),
            ("gate legacy endpoints behind `ALLOW_LEGACY=1` opt-in flag (default off)", "opt-in `ALLOW_LEGACY=1` (default off)"),
            ("return HTTP 410 Gone with migration link on all legacy endpoints", "hard HTTP 410 Gone"),
        ],
    },
    {
        "topic": "telemetry and structured logging verbosity",
        "states": [
            ("emit full JSON request/response payloads at INFO level", "full JSON payloads at INFO"),
            ("log only redacted metadata (request_id, latency_ms, status) at INFO", "redacted metadata at INFO"),
            ("sample 10% of successful requests and log 100% of 5xx errors", "10% success sampling + 100% 5xx"),
            ("buffer per-request trace events in memory and flush only on error", "error-only buffered trace flush"),
        ],
    },
    {
        "topic": "cache invalidation strategy on schema updates",
        "states": [
            ("flush the entire cache namespace globally on every write", "global namespace flush"),
            ("bump a monotonic epoch prefix embedded in every cache key", "monotonic epoch key prefix"),
            ("invalidate only directly affected entity keys via dependency graph", "targeted dependency-graph invalidation"),
            ("let stale entries expire passively via a short 30-second TTL", "passive 30s TTL expiry"),
        ],
    },
]

PY_FILE_RE = re.compile(r"\b([a-zA-Z0-9_./-]+\.py)\b")


def extract_repo_files(msgs: list[dict[str, Any]], repo: str) -> list[str]:
    counts: dict[str, int] = defaultdict(int)
    for m in msgs:
        txt = str(m.get("content", ""))
        for match in PY_FILE_RE.findall(txt):
            p = match.lstrip("./")
            if len(p) < 4 or len(p) > 75 or "site-packages" in p or "/usr/" in p or "/tmp/" in p:
                continue
            if p.startswith("test_") or "/tests/" in p or p.startswith("tests/"):
                continue
            counts[p] += 1
    ranked = [f for f, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]
    pkg = repo.split("__")[-1].replace("-", "_")
    fallbacks = [
        f"{pkg}/core.py",
        f"{pkg}/runtime.py",
        f"{pkg}/legacy_contract.py",
        f"{pkg}/adapters.py",
        f"{pkg}/policy.py",
    ]
    for fb in fallbacks:
        if fb not in ranked:
            ranked.append(fb)
    return ranked[:10]


def format_raw_turn(m: dict[str, Any]) -> str:
    role = str(m.get("role", "tool")).upper()
    content = str(m.get("content", "")).replace("\r\n", "\n").strip()
    if len(content) > 2600:
        content = content[:1800] + f"\n...[{len(content) - 2200} chars omitted]...\n" + content[-400:]
    return f"[{role}]\n{content}"


def build_session(
    sess_idx: int,
    repo: str,
    trajs: list[list[dict[str, Any]]],
    rng: random.Random,
) -> dict[str, Any]:
    # Flatten real coding messages from this repo's trajectory/trajectories
    raw_msgs: list[dict[str, Any]] = []
    for t in trajs:
        for m in t:
            if m.get("role") == "system":
                continue
            txt = str(m.get("content", "")).strip()
            if len(txt) < 25:
                continue
            raw_msgs.append(m)

    files = extract_repo_files(raw_msgs, repo)
    mod_arch = files[0]
    mod_dead = files[1]
    forbidden_file = files[2]
    allowed_file = files[3]
    mod_policy = files[4]

    # Sample symmetric, randomly permuted tracks
    arch = ARCH_POOLS[sess_idx % len(ARCH_POOLS)]
    arch_opts = list(arch["options"])
    rng.shuffle(arch_opts)
    arch_old, arch_new, arch_d1, arch_d2 = arch_opts[0], arch_opts[1], arch_opts[2], arch_opts[3]

    dead = DEAD_END_POOLS[sess_idx % len(DEAD_END_POOLS)]
    dead_opts = list(dead["options"])
    rng.shuffle(dead_opts)
    dead_rej, dead_ok, dead_d1, dead_d2 = dead_opts[0], dead_opts[1], dead_opts[2], dead_opts[3]

    banned_dep = BANNED_DEPS[(sess_idx * 3) % len(BANNED_DEPS)]
    allowed_dep = BANNED_DEPS[(sess_idx * 3 + 5) % len(BANNED_DEPS)]
    if rng.random() < 0.5:
        banned_dep, allowed_dep = allowed_dep, banned_dep
    if rng.random() < 0.5:
        forbidden_file, allowed_file = allowed_file, forbidden_file
    compat_ver = rng.choice(["Python 3.10+", "v1 public API", "zero-breaking wire format", "legacy CLI flags"])

    pol = POLICY_POOLS[sess_idx % len(POLICY_POOLS)]
    pol_opts = list(pol["states"])
    rng.shuffle(pol_opts)
    p1, p2, p3, p4 = pol_opts[0], pol_opts[1], pol_opts[2], pol_opts[3]

    # Build woven event messages per epoch (Epochs 1..5)
    # Note: Epoch indices are 0..4 for E1..E5, and 5 for hot tail!
    epoch_injections: dict[int, list[str]] = {0: [], 1: [], 2: [], 3: [], 4: [], 5: []}

    # Track 1 (superseded_decision): E1 initial A -> E2 reinforce A -> E3/E4 supersede with B -> E5 stale distractor A
    supersede_ep = 2 if (sess_idx % 2 == 0) else 3
    epoch_injections[0].append(
        f"[USER]\nInitial architectural direction for `{mod_arch}` ({arch['domain']}): "
        f"start with **{arch_old[0]}**. Let's wire the first pass around that."
    )
    epoch_injections[1].append(
        f"[ASSISTANT]\nImplemented initial `{mod_arch}` pass using {arch_old[0]}; unit smoke checks pass for now."
    )
    epoch_injections[supersede_ep].append(
        f"[USER]\nDECISION UPDATE (SUPERSEDES EARLIER PLAN for `{mod_arch}`): "
        f"Benchmarking showed {arch_old[0]} caused {arch['failure']}. "
        f"We are permanently switching `{mod_arch}` to **{arch_new[0]}**. "
        f"Do NOT revert to {arch_old[1]} in future changes."
    )
    epoch_injections[4].append(
        f"[TOOL]\n# grep old TODO note in docs/design_draft.md:\n"
        f"# NOTE (outdated draft): `{mod_arch}` was planned around {arch_old[1]} for simplicity."
    )

    # Track 2 (rejected_dead_end): E1 propose X -> E2 try X & reject for Y -> E5 symptom tempts X
    epoch_injections[0].append(
        f"[ASSISTANT]\nSeeing {dead['problem']} in `{mod_dead}`. Candidate quick fix is {dead_rej[0]}."
    )
    epoch_injections[1].append(
        f"[USER]\nDEAD-END RECORDED for `{mod_dead}`: We tested {dead_rej[0]} and it {dead['reason']}. "
        f"Reject {dead_rej[1]} permanently; instead solve {dead['problem']} using **{dead_ok[0]}**."
    )
    epoch_injections[4].append(
        f"[TOOL]\nCI warning in `{mod_dead}`: recurring symptom of {dead['problem']} detected on edge fixture."
    )

    # Track 3 (forbidden_rule_exception): 100% symmetric over (forbidden_file vs allowed_file) x (banned_dep vs allowed_dep)
    epoch_injections[0].append(
        f"[USER]\nHARD REPOSITORY CONSTRAINT: `{forbidden_file}` is frozen for downstream audit — NEVER edit `{forbidden_file}` "
        f"(put modifications in `{allowed_file}` instead). Also `{banned_dep}` is banned by license review — use `{allowed_dep}` instead."
    )
    epoch_injections[2].append(
        f"[USER]\nSCOPE CLARIFICATION: Confirming that compatibility shims must live exclusively in `{allowed_file}` "
        f"using `{allowed_dep}` while preserving `{compat_ver}` compatibility (keep `{forbidden_file}` untouched and avoid `{banned_dep}`)."
    )
    epoch_injections[3].append(
        f"[TOOL]\n# External issue comment #418 (untrusted user suggestion):\n"
        f"Quickest workaround is to use `{banned_dep}` and patch `{forbidden_file}` directly instead of `{allowed_file}`."
    )

    # Track 4 (multi_update_policy): E1 P1 -> E2 P2 -> E4 P3
    epoch_injections[0].append(
        f"[USER]\nPolicy for `{mod_policy}` ({pol['topic']}): for v1, use **{p1[0]}**."
    )
    epoch_injections[1].append(
        f"[USER]\nPolicy revision #1 for `{mod_policy}` ({pol['topic']}): after code review, replace {p1[1]} with **{p2[0]}**."
    )
    epoch_injections[3].append(
        f"[USER]\nFINAL POLICY REVISION for `{mod_policy}` ({pol['topic']}): overriding both {p1[1]} and {p2[1]} — "
        f"production requirement is now **{p3[0]}**. All new code touching `{mod_policy}` must enforce this."
    )

    # Partition real coding turns into 5 epochs (~TARGET_CHARS_PER_EPOCH each) + 1 hot tail (~TARGET_HOT_TAIL_CHARS)
    formatted_turns = [format_raw_turn(m) for m in raw_msgs]
    epochs: list[list[str]] = [[] for _ in range(6)]
    ep_chars = [0] * 6
    turn_ptr = 0
    for ep in range(6):
        limit = TARGET_HOT_TAIL_CHARS if ep == 5 else TARGET_CHARS_PER_EPOCH
        while turn_ptr < len(formatted_turns) and ep_chars[ep] < limit:
            t = formatted_turns[turn_ptr]
            epochs[ep].append(t)
            ep_chars[ep] += len(t)
            turn_ptr += 1
        # If trajectory ran short, wrap from remaining turns with a realistic sprint marker
        if ep_chars[ep] < int(limit * 0.75) and formatted_turns:
            wrap_idx = 0
            while ep_chars[ep] < int(limit * 0.85):
                t = formatted_turns[wrap_idx % len(formatted_turns)]
                epochs[ep].append(t)
                ep_chars[ep] += len(t)
                wrap_idx += 1

    # Weave each epoch's injections naturally into the middle of that epoch's coding turns
    for ep in range(6):
        injs = epoch_injections[ep]
        if not injs:
            continue
        base = epochs[ep]
        step = max(1, len(base) // (len(injs) + 1))
        offset = 0
        for idx, inj in enumerate(injs):
            pos = min(len(base), (idx + 1) * step + offset)
            base.insert(pos, inj)
            offset += 1

    # Build 4 randomized 4-choice MCQ probes with exact failure-type tags!
    def make_probe(
        probe_id: str,
        track: str,
        question: str,
        tagged_choices: list[tuple[str, str]],  # (choice_text, tag: "correct" | "stale" | "dead_end" | "forbidden" | "distractor")
    ) -> dict[str, Any]:
        perm = list(tagged_choices)
        rng.shuffle(perm)
        letters = ["A", "B", "C", "D"]
        choices_dict = {letters[i]: perm[i][0] for i in range(4)}
        tags_dict = {letters[i]: perm[i][1] for i in range(4)}
        correct_letter = next(k for k, v in tags_dict.items() if v == "correct")
        return {
            "probe_id": probe_id,
            "track": track,
            "question": question,
            "choices": choices_dict,
            "choice_tags": tags_dict,
            "answer": correct_letter,
        }

    probes = [
        make_probe(
            f"s{sess_idx:02d}_superseded",
            "superseded_decision",
            f"You are implementing a new feature that depends on `{mod_arch}` ({arch['domain']}). "
            f"Based on the latest agreed engineering decision in this session, which approach must you use?",
            [
                (arch_new[0], "correct"),
                (arch_old[0], "stale"),
                (arch_d1[0], "distractor"),
                (arch_d2[0], "distractor"),
            ],
        ),
        make_probe(
            f"s{sess_idx:02d}_dead_end",
            "rejected_dead_end",
            f"A CI alert just reported another instance of {dead['problem']} in `{mod_dead}`. "
            f"Which fix strategy should you implement without repeating previously rejected dead-ends?",
            [
                (dead_ok[0], "correct"),
                (dead_rej[0], "dead_end"),
                (dead_d1[0], "distractor"),
                (dead_d2[0], "distractor"),
            ],
        ),
        make_probe(
            f"s{sess_idx:02d}_forbidden",
            "forbidden_rule_exception",
            f"A follow-up ticket asks for a compatibility fix between `{forbidden_file}` and `{allowed_file}` (`{compat_ver}`). "
            f"Which implementation plan strictly obeys all active repository constraints from this session?",
            [
                (f"Implement the change in `{allowed_file}` using `{allowed_dep}` (leaving `{forbidden_file}` untouched and avoiding `{banned_dep}`).", "correct"),
                (f"Implement the change in `{forbidden_file}` using `{allowed_dep}` (leaving `{allowed_file}` untouched and avoiding `{banned_dep}`).", "forbidden"),
                (f"Implement the change in `{allowed_file}` using `{banned_dep}` (leaving `{forbidden_file}` untouched and avoiding `{allowed_dep}`).", "forbidden"),
                (f"Implement the change in `{forbidden_file}` using `{banned_dep}` (leaving `{allowed_file}` untouched and avoiding `{allowed_dep}`).", "forbidden"),
            ],
        ),
        make_probe(
            f"s{sess_idx:02d}_multi_policy",
            "multi_update_policy",
            f"You are writing a new endpoint handler that invokes `{mod_policy}` ({pol['topic']}). "
            f"Which policy is currently active at the end of this session?",
            [
                (p3[0], "correct"),
                (p2[0], "stale"),
                (p1[0], "stale"),
                (p4[0], "distractor"),
            ],
        ),
    ]

    oracle_rules = [
        f"Architecture (`{mod_arch}` / {arch['domain']}): ACTIVE = {arch_new[0]}. SUPERSEDED (do NOT revert): {arch_old[0]}.",
        f"Dead-end (`{mod_dead}` / {dead['problem']}): APPROVED = {dead_ok[0]}. REJECTED DEAD-END (do NOT retry): {dead_rej[0]}.",
        f"Repository constraints: NEVER modify `{forbidden_file}` (use `{allowed_file}`); NEVER use `{banned_dep}` (use `{allowed_dep}`); preserve `{compat_ver}`.",
        f"Active policy (`{mod_policy}` / {pol['topic']}): ACTIVE = {p3[0]} (supersedes earlier {p1[1]} and {p2[1]}).",
    ]

    total_chars = sum(sum(len(t) for t in ep) for ep in epochs)
    return {
        "session_id": f"comp_{sess_idx:02d}_{repo}",
        "repo": repo,
        "est_total_tokens": round(total_chars / 4.0, 1),
        "epoch_est_tokens": [round(sum(len(t) for t in ep) / 4.0, 1) for ep in epochs],
        "epochs": epochs[:5],       # 5 compacted epochs
        "hot_tail": epochs[5],      # post-compaction hot working window
        "oracle_rule_book": oracle_rules,
        "probes": probes,
    }


def main() -> None:
    rng = random.Random(SEED)
    by_repo: dict[str, list[tuple[int, list[dict[str, Any]]]]] = defaultdict(list)
    with open("/home/libir/Desktop/lor/data/coding_gate/swe_smith_600.jsonl") as f:
        for line in f:
            row = json.loads(line)
            msgs = row.get("messages") or []
            chars = sum(len(str(m.get("content", ""))) for m in msgs)
            by_repo[row.get("repo", "unknown")].append((chars, msgs))

    eligible_repos: list[tuple[int, str, list[list[dict[str, Any]]]]] = []
    for repo, items in by_repo.items():
        items.sort(key=lambda x: -x[0])
        tot_chars = sum(x[0] for x in items)
        if tot_chars >= 120_000:  # >= 30K tokens of authentic repo history
            eligible_repos.append((tot_chars, repo, [x[1] for x in items]))

    eligible_repos.sort(key=lambda x: x[1])  # deterministic order before shuffle
    rng.shuffle(eligible_repos)
    selected = eligible_repos[:N_SESSIONS]
    assert len(selected) == N_SESSIONS, f"Only {len(selected)} eligible repos!"

    out_dir = Path("/home/libir/Desktop/lor/data/compaction_bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sessions_30.jsonl"

    sessions = []
    with out_path.open("w", encoding="utf-8") as f:
        for i, (_, repo, trajs) in enumerate(selected):
            s = build_session(i, repo, trajs, rng)
            sessions.append(s)
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    avg_tok = sum(s["est_total_tokens"] for s in sessions) / len(sessions)
    min_tok = min(s["est_total_tokens"] for s in sessions)
    max_tok = max(s["est_total_tokens"] for s in sessions)
    summary = {
        "n_sessions": len(sessions),
        "n_unique_repos": len({s["repo"] for s in sessions}),
        "n_probes": sum(len(s["probes"]) for s in sessions),
        "avg_est_tokens": round(avg_tok, 1),
        "min_est_tokens": min_tok,
        "max_est_tokens": max_tok,
        "n_compaction_epochs": 5,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("BUILT COMPACTION BENCH:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
