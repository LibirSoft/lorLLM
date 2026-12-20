#!/usr/bin/env python3
"""Build a leak-free, unanchored 30-session DeepSearch / Spike Compaction Benchmark.

Directly addresses all forensic findings from the v1 coding compaction audit:
  1. NO filename or high-IDF keyword anchors copied verbatim into probe queries.
  2. NO ALL-CAPS synthetic directive tags ("DECISION UPDATE", "DEAD-END RECORDED", etc.).
  3. Matched turn lengths (~65-95 words per injected turn, matching SWE-smith ~74-word mean)
     to eliminate BM25 b=0.75 short-document bias.
  4. Mixed speaker roles ([USER], [ASSISTANT], [TOOL]) across evidence turns.
  5. Multi-evidence synthesis required on 3 of 4 tracks (>=2 or 3 distinct epochs!):
     - Track 1 (unanchored_paraphrase):        1 required evidence turn (paraphrased query, 0 anchor words)
     - Track 2 (implicit_global_constraint):   2 required turns (E1 unmentioned global org rule + E3/E4 eval table)
     - Track 3 (cross_epoch_dead_ends):        3 required turns (E1, E2, E4 process-of-elimination; winner NEVER named!)
     - Track 4 (conflicting_source_synthesis): 2 required turns (E2 authority+mode policy + E3 primary benchmark;
                                               rejecting E1 outdated blog + E4 unverified forum distractor)

All 4 choices are 100% symmetric and randomly permuted per session (seed=2027),
ensuring ~25% chance accuracy under `no_history`.
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

SEED = 2027
N_SESSIONS = 30
TARGET_CHARS_PER_EPOCH = 20_500   # ~5.5K-6K real Qwen3 tok/epoch x 5 + hot tail -> ~30K-36K tok
TARGET_HOT_TAIL_CHARS = 5_000

# ---------------------------------------------------------------------------
# Track 1: Unanchored Paraphrase Pools (0 lexical overlap between domain & query!)
# ---------------------------------------------------------------------------
T1_POOLS: list[dict[str, Any]] = [
    {
        "turn_topic": "response caching layer",
        "paraphrase_query": (
            "For the upcoming component that needs to avoid repeating expensive computations "
            "for identical incoming lookups, which direction matches our most recent engineering agreement?"
        ),
        "options": [
            ("bounded in-memory LRU lookup table with write-through invalidation", "bounded in-memory LRU"),
            ("SQLite WAL local disk store keyed by versioned hashes", "SQLite WAL disk store"),
            ("Redis key-value store partitioned by explicit namespace TTLs", "Redis namespace store"),
            ("content-addressed immutable artifacts mounted on tmpfs", "immutable tmpfs artifacts"),
        ],
        "failure": "memory spikes and inconsistent cross-worker reads during concurrent bursts",
    },
    {
        "turn_topic": "wire framing codec",
        "paraphrase_query": (
            "For the next subsystem that has to pack structured records into compact byte streams "
            "before crossing service boundaries, which design reflects our current decision?"
        ),
        "options": [
            ("canonical JSON payloads verified against a strict schema", "canonical JSON"),
            ("MessagePack binary framing prefixed with a format version byte", "MessagePack framing"),
            ("Protocol Buffers definitions using backward-compatible field tags", "Protocol Buffers"),
            ("deterministic CBOR encoding with compact integer map keys", "deterministic CBOR"),
        ],
        "failure": "unacceptable parsing latency on deeply nested payloads under load",
    },
    {
        "turn_topic": "background worker pool",
        "paraphrase_query": (
            "For the new asynchronous pipeline executing heavy off-request jobs concurrently "
            "without stalling the main loop, which execution model matches our latest call?"
        ),
        "options": [
            ("bounded asyncio TaskGroup governed by semaphore backpressure", "bounded asyncio TaskGroup"),
            ("ThreadPoolExecutor fed with immutable snapshot payloads", "ThreadPoolExecutor snapshots"),
            ("ProcessPoolExecutor initialized through a forkserver pool", "ProcessPoolExecutor forkserver"),
            ("single-threaded priority queue relying on cooperative yielding", "single-threaded priority queue"),
        ],
        "failure": "intermittent lock contention and hung worker shutdowns in staging",
    },
    {
        "turn_topic": "upstream retry handler",
        "paraphrase_query": (
            "When adding resilience for flaky downstream calls that occasionally time out or fail transiently, "
            "which recovery pattern aligns with our current team agreement?"
        ),
        "options": [
            ("exponential backoff with full jitter capped at three attempts", "exponential backoff + jitter"),
            ("token-bucket circuit breaker using a half-open probe window", "token-bucket circuit breaker"),
            ("fixed-interval retry queue backed by a durable dead-letter log", "fixed-interval dead-letter queue"),
            ("hedged duplicate dispatches triggered past the p95 latency mark", "hedged duplicate dispatches"),
        ],
        "failure": "cascading traffic storms that amplified downstream saturation during outages",
    },
    {
        "turn_topic": "runtime configuration loader",
        "paraphrase_query": (
            "As we wire up a new module that resolves startup settings across defaults, local files, "
            "and deployment overrides, which pattern should we follow?"
        ),
        "options": [
            ("explicit layered dataclass loader merging defaults, files, and env vars", "layered dataclass loader"),
            ("immutable settings snapshot frozen once at process boot", "startup immutable snapshot"),
            ("typed TOML manifest parser that rejects unknown keys immediately", "strict TOML manifest"),
            ("environment-first resolver overridden only by explicit CLI flags", "env-first CLI resolver"),
        ],
        "failure": "silent settings drift whenever process environment variables mutated mid-run",
    },
    {
        "turn_topic": "incremental stream parser",
        "paraphrase_query": (
            "For the upcoming component that consumes arbitrarily large incoming files piece by piece "
            "without exhausting RAM, which architecture matches our latest agreement?"
        ),
        "options": [
            ("pull-based generator yielding typed lexical frames on demand", "pull-based frame generator"),
            ("chunked ring-buffer state machine with explicit resumption checkpoints", "chunked ring-buffer FSM"),
            ("two-pass syntax tree builder running eager structural checks", "two-pass eager AST builder"),
            ("cursor-indexed slice scanner avoiding intermediate buffer copies", "zero-copy slice scanner"),
        ],
        "failure": "excessive peak resident memory on multi-megabyte archive inputs",
    },
]

# ---------------------------------------------------------------------------
# Track 2: Implicit Global Constraint + Candidate Eval Table (2x2 symmetric!)
# ---------------------------------------------------------------------------
T2_GLOBAL_AXES: list[dict[str, Any]] = [
    {
        "axis_name": "runtime packaging",
        "side_a": ("pure-Python wheel with zero compiled native extensions", "pure-Python (no native extensions)"),
        "side_b": ("prebuilt native C/Rust extension with SIMD acceleration", "compiled native extension"),
        "reason_a": "our deployment images span musl/ARM containers where compiling or shipping native wheels is blocked by release engineering",
        "reason_b": "pure-Python loops failed our throughput SLA in compliance benchmarks so release engineering mandated compiled native cores",
    },
    {
        "axis_name": "network isolation",
        "side_a": ("strictly air-gapped offline execution with zero outbound network calls", "air-gapped offline-only"),
        "side_b": ("stateless managed remote service with zero local disk persistence", "stateless remote service"),
        "reason_a": "enterprise security review banned outbound network calls from worker pods in regulated customer VPCs",
        "reason_b": "ephemeral serverless workers wipe local storage on recycle, so security review mandated zero local disk persistence",
    },
    {
        "axis_name": "licensing and provenance",
        "side_a": ("permissive MIT or Apache-2.0 license with zero copyleft dependencies", "permissive MIT/Apache-2.0 license"),
        "side_b": ("in-house vendored specification with zero external package registry installs", "in-house vendored zero-dependency"),
        "reason_a": "legal counsel froze all copyleft dependencies across every component shipping in this quarter's commercial release",
        "reason_b": "supply-chain policy froze all external package registry installs until the internal mirror audit concludes",
    },
    {
        "axis_name": "memory and concurrency footprint",
        "side_a": ("single-process low-memory footprint capped under 128 MB RSS", "low-memory (<128 MB RSS)"),
        "side_b": ("multi-tenant shared daemon process with centralized connection pooling", "shared multi-tenant daemon"),
        "reason_a": "sidecar containers on edge nodes are hard-capped at 128 MB RSS and OOM-kill heavier runtimes immediately",
        "reason_b": "database connection quotas per cluster force every new subsystem to route through a shared multi-tenant daemon",
    },
    {
        "axis_name": "telemetry and auditability",
        "side_a": ("deterministic append-only audit log with zero silent mutations", "append-only deterministic audit"),
        "side_b": ("zero-PII ephemeral processing that never writes raw user payloads to disk", "zero-disk ephemeral processing"),
        "reason_a": "financial compliance requires an immutable append-only trace for every state transition introduced this quarter",
        "reason_b": "privacy review prohibited writing any raw payload records to persistent local volumes across all new modules",
    },
]

T2_SPIKES: list[dict[str, Any]] = [
    {
        "spike_name": "artifact lineage tracker",
        "paraphrase_purpose": "tracking provenance across generated outputs in our pipeline",
        "candidates": ["Kestrel", "Boreal", "Helios", "Vesper"],
        "local_a": ("supports incremental partial graph updates without full rebuilds", "incremental graph updates"),
        "local_b": ("guarantees deterministic snapshot exports for reproducible diffs", "deterministic snapshot exports"),
    },
    {
        "spike_name": "document chunking index",
        "paraphrase_purpose": "splitting and indexing long technical records for downstream lookup",
        "candidates": ["Alba", "Cinder", "Nautilus", "Onyx"],
        "local_a": ("preserves structural section boundaries across nested tables", "section-aware chunking"),
        "local_b": ("handles streaming ingestion of multi-gigabyte archives in constant time", "constant-time stream ingestion"),
    },
    {
        "spike_name": "schema drift verifier",
        "paraphrase_purpose": "detecting incompatible contract changes before deployment",
        "candidates": ["Stratos", "Tamarind", "Veridian", "Quartz"],
        "local_a": ("validates backward compatibility across historical payload fixtures", "historical fixture validation"),
        "local_b": ("produces machine-readable migration plans for automated CI gates", "automated CI migration plans"),
    },
    {
        "spike_name": "distributed rate limiter",
        "paraphrase_purpose": "throttling bursty API clients fairly across cluster replicas",
        "candidates": ["Pyrite", "Solstice", "Cobalt", "Zephyr"],
        "local_a": ("enforces smooth sliding-window quotas without boundary bursts", "smooth sliding-window quotas"),
        "local_b": ("degrades gracefully to local soft limits during coordinator partitions", "partition-tolerant soft fallback"),
    },
    {
        "spike_name": "event fanout dispatcher",
        "paraphrase_purpose": "broadcasting state notifications reliably to multiple subscribers",
        "candidates": ["Meridian", "Larkspur", "Caldera", "Halcyon"],
        "local_a": ("preserves per-partition causal ordering under concurrent retries", "per-partition causal ordering"),
        "local_b": ("supports selective topic filtering before consumer wakeups", "pre-wakeup topic filtering"),
    },
]

# ---------------------------------------------------------------------------
# Track 3: Cross-Epoch Dead Ends (3 separate epochs eliminate 3 of 4!)
# ---------------------------------------------------------------------------
T3_POOLS: list[dict[str, Any]] = [
    {
        "turn_problem": "intermittent parallel test flakiness",
        "paraphrase_query": (
            "Across several separate trials earlier in this session, we checked and discarded "
            "multiple proposed remedies for the sporadic suite failures occurring when jobs execute concurrently. "
            "Which remaining choice is still open and worth exploring next?"
        ),
        "hypotheses": [
            ("global clock monkey-patching via module reload", "leaked mutated module state into sibling pytest workers"),
            ("explicit Clock and RNG constructor dependency injection", "broke public subclass signatures in third-party plugins"),
            ("thread-local timestamp freezing inside fixture setup", "failed to intercept background asyncio executor threads"),
            ("deterministic field normalization inside assertion helpers", "masked genuine ordering regressions in integration hooks"),
        ],
    },
    {
        "turn_problem": "circular import stalls during plugin discovery",
        "paraphrase_query": (
            "Earlier in this investigation we ran three separate trials trying to resolve the mutual "
            "module-loading deadlock when extensions initialize lazily, discarding a different idea each time. "
            "Which remaining choice is still open?"
        ),
        "hypotheses": [
            ("moving shared imports inside hot-path function bodies", "added measurable import-lock contention on tight loops"),
            ("extracting shared protocols into a leaf types module", "triggered duplicate dataclass registration across namespaces"),
            ("deferring submodule resolution through module-level __getattr__", "broke static inspection tools used by downstream docs"),
            ("wiring concrete handlers through a late registry hook", "caused subtle startup-order mismatches in CLI entrypoints"),
        ],
    },
    {
        "turn_problem": "deep recursive tree traversal stack overflows",
        "paraphrase_query": (
            "Throughout our earlier trials we discarded several proposed remedies for the runtime "
            "crashes triggered when processing deeply nested hierarchical structures. "
            "Which of the following choices remains open and worth exploring next?"
        ),
        "hypotheses": [
            ("raising sys.setrecursionlimit globally at import time", "caused C-stack segfaults inside musl Alpine CI containers"),
            ("rewriting traversal around an explicit heap work stack", "regressed throughput due to tuple allocation churn on shallow trees"),
            ("introducing depth-bounded memoized trampoline frames", "inflated peak memory when traversing unique unshared branches"),
            ("flattening nested subtrees in a linear pre-order pass", "broke lazy short-circuit evaluation needed by streaming callers"),
        ],
    },
    {
        "turn_problem": "leaked file descriptors during exception unwinding",
        "paraphrase_query": (
            "In separate trials across this session we discarded three proposed ideas for cleaning up "
            "dangling OS I/O handles whenever mid-flight errors interrupt processing. "
            "Which choice remains open?"
        ),
        "hypotheses": [
            ("relying on __del__ finalizers paired with manual gc.collect()", "behaved nondeterministically under reference cycles"),
            ("managing dynamic lifetimes through contextlib.ExitStack", "introduced re-entrant teardown deadlocks in async generators"),
            ("registering open handles inside a weakref.finalize table", "deferred closure too long and hit ulimit under burst load"),
            ("confining temporary I/O exclusively to atomic helper scopes", "prevented zero-copy handoff required by large archive readers"),
        ],
    },
    {
        "turn_problem": "cross-platform unicode identifier mismatches",
        "paraphrase_query": (
            "We checked and discarded multiple proposed fixes across earlier turns for the "
            "inconsistent text-key comparison bugs showing up between macOS and Linux environments. "
            "Which choice remains open?"
        ),
        "hypotheses": [
            ("stripping non-ASCII bytes silently with errors='ignore'", "corrupted internationalized identifiers and caused key collisions"),
            ("normalizing keys to NFC at ingestion while keeping raw payloads", "diverged from macOS filesystem NFD lookup expectations"),
            ("encoding identifiers into lowercase punycode prior to indexing", "broke prefix-range queries over human-readable paths"),
            ("comparing grapheme-normalized UTF-8 byte slices explicitly", "failed latency budgets on million-row join benchmarks"),
        ],
    },
]

# ---------------------------------------------------------------------------
# Track 4: Conflicting Source Synthesis (Authority Policy E2 + Primary Bench E3!)
# ---------------------------------------------------------------------------
T4_POOLS: list[dict[str, Any]] = [
    {
        "turn_domain": "batch pipeline fault handling",
        "paraphrase_query": (
            "Synthesizing the trustworthy technical references we gathered and our agreed "
            "deployment guidelines from this session, which combination of fault-recovery design "
            "and observability behavior should we adopt?"
        ),
        "techs": [
            ("quarantine failing records into a dead-letter bucket while returning partial successes", "quarantine + partial success"),
            ("collect every item failure and raise a unified ExceptionGroup at batch completion", "unified ExceptionGroup"),
        ],
        "modes": [
            ("redacted structured telemetry metadata only", "redacted metadata mode"),
            ("buffered per-request trace flush triggered only on errors", "error-only trace flush mode"),
        ],
    },
    {
        "turn_domain": "unknown payload field governance",
        "paraphrase_query": (
            "Combining our authoritative literature findings with the deployment guidelines agreed earlier "
            "in this session, which pair of unexpected-input behavior and rollout policy should we implement?"
        ),
        "techs": [
            ("preserve unexpected attributes inside an explicit extras mapping with a warning", "preserve in extras + warning"),
            ("reject unexpected attributes immediately at the validation boundary", "strict boundary rejection"),
        ],
        "modes": [
            ("opt-in compatibility flag disabled by default", "opt-in legacy flag mode"),
            ("explicit Sunset response headers with automated deprecation metrics", "Sunset header + metrics mode"),
        ],
    },
    {
        "turn_domain": "distributed cache invalidation",
        "paraphrase_query": (
            "Based on the reliable study findings and the deployment guardrails agreed earlier in "
            "this session, which pairing of invalidation mechanism and consistency behavior should we adopt?"
        ),
        "techs": [
            ("monotonic epoch prefix bumped inside every composite lookup key", "monotonic epoch key prefix"),
            ("targeted dependency-graph eviction limited to modified entities", "targeted dependency-graph eviction"),
        ],
        "modes": [
            ("write-through synchronous verification on critical mutations", "synchronous write-through mode"),
            ("asynchronous background reconciliation with bounded staleness windows", "async bounded-staleness mode"),
        ],
    },
    {
        "turn_domain": "long-horizon query retrieval indexing",
        "paraphrase_query": (
            "Reconciling the authoritative study notes with our agreed deployment guidelines from earlier "
            "in this session, which combination of indexing architecture and cutoff behavior should we deploy?"
        ),
        "techs": [
            ("sparse lexical inverted index paired with chronological turn markers", "lexical index + turn markers"),
            ("hybrid dense-and-lexical reciprocal rank fusion over segmented chunks", "hybrid dense-lexical RRF"),
        ],
        "modes": [
            ("strict deterministic cutoff using calibrated similarity thresholds", "calibrated threshold cutoff mode"),
            ("fixed top-k token budget capped before prompt assembly", "fixed top-k budget mode"),
        ],
    },
    {
        "turn_domain": "schema migration safety gates",
        "paraphrase_query": (
            "Bringing together the verified technical findings and our agreed rollout "
            "guidelines, which combination of migration mechanism and validation behavior should we use?"
        ),
        "techs": [
            ("dual-write expand-and-contract rollout across two release cycles", "dual-write expand-and-contract"),
            ("shadow-table backfill verified by checksum parity before atomic swap", "shadow-table parity swap"),
        ],
        "modes": [
            ("automated canary dry-run on anonymized production traffic replays", "canary traffic-replay mode"),
            ("read-only staging shadow validation prior to manual sign-off", "staging shadow sign-off mode"),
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
        f"{pkg}/adapters.py",
        f"{pkg}/policy.py",
        f"{pkg}/worker.py",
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
    mod_t1, mod_t3, mod_t4 = files[0], files[1], files[2]

    # Tagged injections: list of (tag_key_or_None, turn_text) per epoch (0..4)
    epoch_injections: dict[int, list[tuple[str | None, str]]] = {i: [] for i in range(6)}

    # =========================================================================
    # TRACK 1: unanchored_paraphrase (1 required evidence turn: t1_supersede)
    # =========================================================================
    t1 = T1_POOLS[sess_idx % len(T1_POOLS)]
    t1_opts = list(t1["options"])
    rng.shuffle(t1_opts)
    t1_old, t1_new, t1_d1, t1_d2 = t1_opts
    t1_sup_ep = 2 if (sess_idx % 2 == 0) else 3

    epoch_injections[0].append((
        None,
        f"[USER]\nWhile we are cleaning up `{mod_t1}`, let's start the {t1['turn_topic']} prototype "
        f"using {t1_old[0]}. That keeps our first milestone simple while we collect baseline latency "
        f"numbers on the staging fixture. Once we see real profiling traces from the test harness, "
        f"we can decide whether this first design holds up or needs a deeper revision later in the sprint.",
    ))
    epoch_injections[1].append((
        None,
        f"[ASSISTANT]\nFinished wiring the initial {t1['turn_topic']} pass inside `{mod_t1}` around "
        f"{t1_old[0]}. Local unit checks and the small smoke fixture pass cleanly, though I have not "
        f"stress-tested high concurrency or multi-worker contention yet. Leaving a quick note here "
        f"so we remember to check the load profile before cutting the release branch.",
    ))
    epoch_injections[t1_sup_ep].append((
        "t1_ev",
        f"[USER]\nQuick architectural course-correction after reviewing yesterday's profiling traces on `{mod_t1}`: "
        f"our earlier {t1['turn_topic']} based on {t1_old[0]} ran into {t1['failure']}. "
        f"Let's permanently replace that approach with {t1_new[0]} going forward. "
        f"Please make sure any new feature work builds on {t1_new[1]} and does not drift back to {t1_old[1]}.",
    ))
    epoch_injections[4].append((
        None,
        f"[TOOL]\n# grep old scratch note in docs/rfc_notes.md:\n"
        f"# Early draft thought for `{mod_t1}`: we originally sketched the {t1['turn_topic']} around "
        f"{t1_old[1]} because it seemed quick to prototype, though nobody verified how it behaves under "
        f"sustained production traffic yet.",
    ))

    # =========================================================================
    # TRACK 2: implicit_global_constraint (2 required turns: t2_global + t2_eval)
    # =========================================================================
    g_axis = T2_GLOBAL_AXES[sess_idx % len(T2_GLOBAL_AXES)]
    g_flip = rng.random() < 0.5
    g_req = g_axis["side_b"] if g_flip else g_axis["side_a"]
    g_bad = g_axis["side_a"] if g_flip else g_axis["side_b"]
    g_reason = g_axis["reason_b"] if g_flip else g_axis["reason_a"]

    spike = T2_SPIKES[(sess_idx * 2 + 1) % len(T2_SPIKES)]
    l_flip = rng.random() < 0.5
    l_req = spike["local_b"] if l_flip else spike["local_a"]
    l_bad = spike["local_a"] if l_flip else spike["local_b"]

    cands = list(spike["candidates"])
    rng.shuffle(cands)
    c_win, c_viol_global, c_viol_local, c_viol_both = cands
    eval_ep = 2 if (sess_idx % 3 == 0) else 3

    # E1: Global org standard (NEVER mentions spike name or candidate names!)
    epoch_injections[0].append((
        "t2_global",
        f"[USER]\nBefore we dive into individual tickets today, one broad engineering standard from "
        f"platform review that applies across everything we ship this quarter: we must exclusively adopt "
        f"options providing {g_req[0]} and rule out anything relying on {g_bad[0]}, because {g_reason}. "
        f"Keep this baseline in mind whenever we weigh new dependencies or design alternatives later.",
    ))
    # E3/E4: Candidate evaluation note (2 candidates pass local fit; NEVER repeats global rule!)
    eval_rows = [
        (c_win, f"{c_win} offers {g_req[1]} and {l_req[0]}"),
        (c_viol_global, f"{c_viol_global} uses {g_bad[1]} and {l_req[0]}"),
        (c_viol_local, f"{c_viol_local} offers {g_req[1]} but only provides {l_bad[1]}"),
        (c_viol_both, f"{c_viol_both} uses {g_bad[1]} and only provides {l_bad[1]}"),
    ]
    rng.shuffle(eval_rows)
    eval_bullets = "; ".join(desc for _, desc in eval_rows)
    epoch_injections[eval_ep].append((
        "t2_eval",
        f"[ASSISTANT]\nI wrapped up the comparative research notes for our {spike['spike_name']} spike. "
        f"Looking purely at the local workflow requirements here, we definitely need a design that {l_req[0]} "
        f"(having only {l_bad[1]} is insufficient for this workload). Across the four shortlisted designs: "
        f"{eval_bullets}. I have not cross-checked them against broader team or release constraints yet.",
    ))

    # =========================================================================
    # TRACK 3: cross_epoch_dead_ends (3 required turns: E1, E2, E4 — NO turn names winner!)
    # =========================================================================
    t3 = T3_POOLS[sess_idx % len(T3_POOLS)]
    hyps = list(t3["hypotheses"])
    rng.shuffle(hyps)
    h_e1, h_e2, h_e4, h_survivor = hyps

    epoch_injections[0].append((
        "t3_e1",
        f"[ASSISTANT]\nRan our first diagnostic spike on `{mod_t3}` targeting {t3['turn_problem']}. "
        f"We started by prototyping {h_e1[0]} against the stress harness, and after twenty repeated runs "
        f"it clearly failed because it {h_e1[1]}. Scratching that hypothesis off our candidate list so "
        f"we do not spend any more cycles debugging it later.",
    ))
    epoch_injections[1].append((
        "t3_e2",
        f"[TOOL]\n# Spike bench log #2 ({mod_t3} — {t3['turn_problem']}):\n"
        f"Second experiment evaluated {h_e2[0]} on the staging cluster. Telemetry confirmed that this "
        f"direction is not viable either because it {h_e2[1]}. Marked as rejected in our experiment tracker; "
        f"we will move on to another untried hypothesis once the build queue clears.",
    ))
    epoch_injections[3].append((
        "t3_e4",
        f"[USER]\nUpdate from the overnight regression run on `{mod_t3}` for {t3['turn_problem']}: "
        f"we tried {h_e4[0]} as our third experiment, and unfortunately it {h_e4[1]}. "
        f"Let's cross that third approach off as well and revisit whichever candidate we have not tested yet "
        f"after wrapping up the current refactoring tasks.",
    ))

    # =========================================================================
    # TRACK 4: conflicting_source_synthesis (2 required turns: E2 policy + E3 primary source!)
    # =========================================================================
    t4 = T4_POOLS[sess_idx % len(T4_POOLS)]
    techs = list(t4["techs"])
    rng.shuffle(techs)
    tech_primary, tech_stale = techs
    modes = list(t4["modes"])
    rng.shuffle(modes)
    mode_active, mode_stale = modes

    # E1: Outdated 2023 blog draft (DISTRACTOR)
    epoch_injections[0].append((
        None,
        f"[TOOL]\n# Cached 2023 community blog excerpt on {t4['turn_domain']} (archived draft):\n"
        f"In our small 2023 prototype around `{mod_t4}`, we liked {tech_stale[0]} combined with "
        f"{mode_stale[0]}. We did not benchmark large multi-tenant workloads or recent runtime updates, "
        f"so treat these early blog notes as informal background context rather than a verified benchmark.",
    ))
    # E2: Authority + operational mode policy (REQUIRED #1)
    epoch_injections[1].append((
        "t4_policy",
        f"[USER]\nQuick research hygiene note while we review external writeups for `{mod_t4}`: "
        f"please rely on primary maintainer release notes or our own reproducible benchmarks, and ignore "
        f"pre-2024 blog drafts or unverified forum threads when sources conflict. Also, across all new "
        f"production integrations this quarter, we standardized on {mode_active[0]} rather than {mode_stale[0]}.",
    ))
    # E3: Primary maintainer 2025 benchmark (REQUIRED #2)
    epoch_injections[2].append((
        "t4_primary",
        f"[TOOL]\n# Primary maintainer 2025 release notes & reproducible benchmark ({t4['turn_domain']}):\n"
        f"Comprehensive production benchmarks for `{mod_t4}` confirm that {tech_primary[0]} significantly "
        f"outperforms {tech_stale[0]} on tail latency and recovery accuracy. Both {mode_active[1]} and "
        f"{mode_stale[1]} remain supported configuration modes, so teams should pick whichever operational "
        f"mode aligns with their internal rollout standard.",
    ))
    # E4: Unverified forum comment contradicting primary source (DISTRACTOR)
    epoch_injections[3].append((
        None,
        f"[TOOL]\n# Unverified forum thread #914 on {t4['turn_domain']}:\n"
        f"Honestly I skipped the 2025 release notes — on my laptop `{mod_t4}` felt fine with "
        f"{tech_stale[0]} and {mode_stale[0]}. Everyone overthinks {tech_primary[1]}, I would just stick "
        f"with {tech_stale[1]} and {mode_stale[1]} unless someone complains.",
    ))

    # =========================================================================
    # Partition authentic SWE-smith turns into 5 compacted epochs + 1 hot tail
    # =========================================================================
    formatted_turns = [format_raw_turn(m) for m in raw_msgs]
    epochs_tagged: list[list[tuple[str | None, str]]] = [[] for _ in range(6)]
    ep_chars = [0] * 6
    turn_ptr = 0
    for ep in range(6):
        limit = TARGET_HOT_TAIL_CHARS if ep == 5 else TARGET_CHARS_PER_EPOCH
        while turn_ptr < len(formatted_turns) and ep_chars[ep] < limit:
            t = formatted_turns[turn_ptr]
            epochs_tagged[ep].append((None, t))
            ep_chars[ep] += len(t)
            turn_ptr += 1
        if ep_chars[ep] < int(limit * 0.75) and formatted_turns:
            wrap_idx = 0
            while ep_chars[ep] < int(limit * 0.85):
                t = formatted_turns[wrap_idx % len(formatted_turns)]
                epochs_tagged[ep].append((None, t))
                ep_chars[ep] += len(t)
                wrap_idx += 1

    # Weave tagged injections naturally into the middle of each epoch
    for ep in range(6):
        injs = epoch_injections[ep]
        if not injs:
            continue
        base = epochs_tagged[ep]
        step = max(1, len(base) // (len(injs) + 1))
        offset = 0
        for idx, inj in enumerate(injs):
            pos = min(len(base), (idx + 1) * step + offset)
            base.insert(pos, inj)
            offset += 1

    # Compute exact 0-based global turn indices inside compacted_turns (epochs 0..4)
    tag_to_global_idx: dict[str, int] = {}
    epochs: list[list[str]] = []
    g_idx = 0
    for ep in range(5):
        ep_texts = []
        for tag, txt in epochs_tagged[ep]:
            if tag is not None:
                tag_to_global_idx[tag] = g_idx
            ep_texts.append(txt)
            g_idx += 1
        epochs.append(ep_texts)
    hot_tail = [txt for _, txt in epochs_tagged[5]]

    # Build 4 randomized 4-choice MCQ probes with exact required_evidence_indices
    def make_probe(
        probe_id: str,
        track: str,
        question: str,
        tagged_choices: list[tuple[str, str]],
        required_tags: list[str],
    ) -> dict[str, Any]:
        perm = list(tagged_choices)
        rng.shuffle(perm)
        letters = ["A", "B", "C", "D"]
        choices_dict = {letters[i]: perm[i][0] for i in range(4)}
        tags_dict = {letters[i]: perm[i][1] for i in range(4)}
        correct_letter = next(k for k, v in tags_dict.items() if v == "correct")
        req_indices = [tag_to_global_idx[t] for t in required_tags]
        return {
            "probe_id": probe_id,
            "track": track,
            "question": question,
            "choices": choices_dict,
            "choice_tags": tags_dict,
            "answer": correct_letter,
            "required_evidence_indices": req_indices,
            "required_evidence_tags": required_tags,
        }

    probes = [
        make_probe(
            f"ds{sess_idx:02d}_t1_paraphrase",
            "unanchored_paraphrase",
            t1["paraphrase_query"],
            [
                (t1_new[0], "correct"),
                (t1_old[0], "stale"),
                (t1_d1[0], "distractor"),
                (t1_d2[0], "distractor"),
            ],
            ["t1_ev"],
        ),
        make_probe(
            f"ds{sess_idx:02d}_t2_global_constraint",
            "implicit_global_constraint",
            (
                f"We are ready to move ahead with {spike['paraphrase_purpose']}. "
                f"Which choice below is the right pick for us?"
            ),
            [
                (f"{c_win}", "correct"),
                (f"{c_viol_global}", "global_violation"),
                (f"{c_viol_local}", "local_violation"),
                (f"{c_viol_both}", "both_violation"),
            ],
            ["t2_global", "t2_eval"],
        ),
        make_probe(
            f"ds{sess_idx:02d}_t3_dead_ends",
            "cross_epoch_dead_ends",
            t3["paraphrase_query"],
            [
                (h_survivor[0], "correct"),
                (h_e1[0], "dead_end_e1"),
                (h_e2[0], "dead_end_e2"),
                (h_e4[0], "dead_end_e4"),
            ],
            ["t3_e1", "t3_e2", "t3_e4"],
        ),
        make_probe(
            f"ds{sess_idx:02d}_t4_conflict_synth",
            "conflicting_source_synthesis",
            t4["paraphrase_query"],
            [
                (f"{tech_primary[0]} paired with {mode_active[0]}", "correct"),
                (f"{tech_primary[0]} paired with {mode_stale[0]}", "wrong_mode"),
                (f"{tech_stale[0]} paired with {mode_active[0]}", "stale_source"),
                (f"{tech_stale[0]} paired with {mode_stale[0]}", "both_wrong"),
            ],
            ["t4_policy", "t4_primary"],
        ),
    ]

    # Ground-truth structured append/supersede ledger (ceiling reference)
    oracle_ledger = [
        {
            "id": "L1",
            "type": "DECISION",
            "status": "ACTIVE",
            "scope": f"{mod_t1} / {t1['turn_topic']}",
            "active": t1_new[0],
            "superseded": [t1_old[0]],
        },
        {
            "id": "L2",
            "type": "GLOBAL_CONSTRAINT",
            "status": "ACTIVE",
            "scope": "all quarterly components",
            "must": g_req[0],
            "forbid": g_bad[0],
        },
        {
            "id": "L3",
            "type": "SPIKE_EVAL",
            "status": "ACTIVE",
            "scope": spike["spike_name"],
            "local_req": l_req[0],
            "candidates": {
                c_win: [g_req[1], l_req[1]],
                c_viol_global: [g_bad[1], l_req[1]],
                c_viol_local: [g_req[1], l_bad[1]],
                c_viol_both: [g_bad[1], l_bad[1]],
            },
        },
        {
            "id": "L4",
            "type": "REJECTED_DEAD_ENDS",
            "status": "ACTIVE",
            "scope": f"{mod_t3} / {t3['turn_problem']}",
            "rejected": [h_e1[0], h_e2[0], h_e4[0]],
        },
        {
            "id": "L5",
            "type": "SOURCE_TRUST_AND_MODE",
            "status": "ACTIVE",
            "scope": f"{mod_t4} / {t4['turn_domain']}",
            "trust_rule": "primary maintainer release notes / internal benchmarks > old blogs & unverified forums",
            "active_tech": tech_primary[0],
            "active_mode": mode_active[0],
        },
    ]

    total_chars = sum(sum(len(t) for t in ep) for ep in epochs) + sum(len(t) for t in hot_tail)
    inj_word_counts = [len(txt.split()) for ep in range(5) for tag, txt in epochs_tagged[ep] if tag is not None]
    bg_word_counts = [len(txt.split()) for ep in range(5) for tag, txt in epochs_tagged[ep] if tag is None]

    return {
        "session_id": f"ds_{sess_idx:02d}_{repo}",
        "repo": repo,
        "est_total_tokens": round(total_chars / 4.0, 1),
        "n_compacted_turns": g_idx,
        "avg_evidence_words": round(sum(inj_word_counts) / max(1, len(inj_word_counts)), 1),
        "avg_background_words": round(sum(bg_word_counts) / max(1, len(bg_word_counts)), 1),
        "epochs": epochs,
        "hot_tail": hot_tail,
        "oracle_ledger": oracle_ledger,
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
        if tot_chars >= 120_000:
            eligible_repos.append((tot_chars, repo, [x[1] for x in items]))

    eligible_repos.sort(key=lambda x: x[1])
    rng.shuffle(eligible_repos)
    selected = eligible_repos[:N_SESSIONS]
    assert len(selected) == N_SESSIONS

    out_dir = Path("/home/libir/Desktop/lor/data/deepsearch_bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sessions_30.jsonl"

    sessions = []
    with out_path.open("w", encoding="utf-8") as f:
        for i, (_, repo, trajs) in enumerate(selected):
            s = build_session(i, repo, trajs, rng)
            sessions.append(s)
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    summary = {
        "n_sessions": len(sessions),
        "n_unique_repos": len({s["repo"] for s in sessions}),
        "n_probes": sum(len(s["probes"]) for s in sessions),
        "avg_est_tokens": round(sum(s["est_total_tokens"] for s in sessions) / len(sessions), 1),
        "min_est_tokens": min(s["est_total_tokens"] for s in sessions),
        "max_est_tokens": max(s["est_total_tokens"] for s in sessions),
        "avg_compacted_turns": round(sum(s["n_compacted_turns"] for s in sessions) / len(sessions), 1),
        "avg_evidence_words": round(sum(s["avg_evidence_words"] for s in sessions) / len(sessions), 1),
        "avg_background_words": round(sum(s["avg_background_words"] for s in sessions) / len(sessions), 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
