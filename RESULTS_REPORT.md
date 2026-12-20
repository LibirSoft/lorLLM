# LorLLM / Dynamic Context Matrix (DCM) — Phase 1 Research Report & Closure

**Period:** Phase 1 (Stages 2B → 3A → 3A.1 → 3B v3.1 → OpenCode Write Gate A/B → 8B Coding & DeepSearch Go/No-Go Benchmarks)  
**Backbones Evaluated:** `Qwen/Qwen3-0.6B` (trained DCM + hardened Write Gate) and `Qwen/Qwen3-8B` (frozen BF16 long-horizon benchmarks, zero truncation)  
**Bottom-Line Verdict:**  
1. **Mechanism Proven (`0.6B`):** Fixed-byte test-time dynamic LoRA memory (`5.250 MiB kv_bank`, zero test-time backprop) causally steers active policy/constraint decisions (`+18.8 pp`, `p < 10^-4`) and provides zero-retrieval Parametric Feeling-of-Knowing (`94.0–96.7%` AUROC), while exhibiting a clean **double dissociation** (strong for policy steering, destructive interference for verbatim ID copying).  
2. **Explicit Chat-Recall Scaling Closed (`8B` — Clean NO-GO):** Across **two independent 30-session, 33K-token, 5×-compaction benchmarks** on `Qwen/Qwen3-8B` (both anchored coding and unanchored multi-evidence DeepSearch), disk-backed verbatim archival + zero-training retrieval (`BM25` for anchored coding: **`96.7%`**; `133 MB` CPU `bge-small-en-v1.5` + Auto JSON-Delta Ledger for DeepSearch: **`77.5%`**) **beat untruncated 33K Full-Context (`89.2%` / `52.5%`) by `+7.5 pp` and `+25.0 pp` (`p <= 0.022 / p = 0.0000`) at 8.5–9× fewer tokens.**  
3. **Why Phase 1 Closes Here & What Opens DCM v2:** Compressing explicit past chat facts into a small LoRA matrix to out-retrieve disk-backed semantic RAG is fighting physics. The genuine frontier where **RAG and text ledgers structurally fail**—and where test-time dynamic LoRA (`DCM v2`) belongs—is **non-promptable behavioral/style/repo-convention adaptation across hundreds of corrections** and **zero-retrieval implicit salience/contradiction sensing**.

---

## Executive Summary Table (All 5 Phase 1 Milestones)

| # | Experiment | Model | Key Finding | Verdict / Lesson | Artifact |
|:-:|:---|:---|:---|:---|:---|
| 1 | **DCM Mechanism Closure (Stage 3B v3.1)** | `Qwen3-0.6B` (`5.25 MiB` `kv_bank`) | Zero-retrieval FoK **`94.0–96.7%` AUROC** (`p <= 0.0008`); Causal `KV-Swap` Choice **`71.9% vs 53.1%`** (`+18.8 pp`, `p < 10^-4`); `ACT_ARG` **`56.2% vs 62.5%`** (`KV-OFF` wins) | **PROVEN** — Clean double dissociation: weight memory steers policy/familiarity, harms verbatim copying | [`stage3b_v31_closure.json`](runs/stage3b_v31/stage3b_v31_closure.json) |
| 2 | **Untrained 8B Headroom Diagnostic** | `Qwen3-8B` (frozen BF16) | Short `N=64` (~2.2K tok): `full_raw_history` = **`96.9%`**, `gated_text` = **`92.7%`**, strict `152 tok` `oracle_recency` = **`59.4%`** | Short context gives 8B no headroom; required testing true `30K+` token, `5× /compact` horizons | [`headroom_results.json`](runs/qwen8b_headroom/headroom_results.json) |
| 3 | **Live Coding Write Gate A/B (OpenCode)** | `Qwen3-0.6B` LoRA (`38.65 MiB`, `14.4 ms`) | Offline Macro-F1 **`89.81%`** (`34.25%` est. tool savings); Live A/B (`gpt-6.2-sol`): **`+2.83%` uncached tok**, **`+2` boomerang re-fetch turns**, **`+27%` slower** | **RETIRED** — Fighting `96.8%` prefix cache & mutating live history mid-turn causes net-negative economics | [`eval_report_v2.json`](runs/coding_write_gate_v2/eval_report_v2.json) |
| 4 | **30-Session 5×-Compaction Coding Benchmark** | `Qwen3-8B` (30 SWE-smith repos, ~33.2K tok) | `Full` **`89.2%`**, `Comp5x` **`28.3%`**, `Auto-RB` **`49.2%`**, **Question-Only `BM25` **`96.7%`** (`+7.5 pp` over Full, `p=0.022`, `9×` fewer tok)** | **NO-GO (Coding)** — Compaction amnesia is real (`-60.8 pp`), but anchored queries are trivially solved by chronological BM25 | [`results.json`](runs/compaction_bench_8b/results.json) |
| 5 | **30-Session 5×-Compaction DeepSearch Benchmark** | `Qwen3-8B` + CPU `bge-small-en-v1.5` (30 repos, ~33.1K tok) | Unanchored multi-evidence (`Jaccard 0.24–2.08%`): `BM25` collapses (`16.7%` Recall@6, `37.5%` Acc); `Full` collapses to **`52.5%`**; **`Ledger + Dense` hits `77.5%` (`+25.0 pp` over Full, `p=0.0000`, `8.5×` fewer tok)** | **NO-GO (Explicit Text Recall)** — Semantic RAG + Ledger beats Full-Context even on unanchored DeepSearch; closes Phase 1 explicit-recall track | [`results_8b.json`](runs/deepsearch_bench_8b/results_8b.json) |

---

## 1. Mechanism Proof: `Qwen/Qwen3-0.6B` DCM (`Stage 3B v3.1`)

DCM attaches a fixed-size, session-local dynamic LoRA state (`kv_bank`, **`5.250 MiB`** BF16 across `v_proj r=32` + `up_proj r=8`, partitioned into protected `PIN` and working `FREE` slots) updated in a single forward pass with zero test-time backpropagation, using Gram whitening and centered value-free erasure.

### 1.1 Zero-Retrieval Parametric Feeling-of-Knowing (`d50` Template-Matched Slice)
Reading only Pass-1 `h_last` with zero retrieval (`50/50` template-matched `p3 vs p4` slice to eliminate question-template shortcuts):

| Condition | N=8 AUROC (BalAcc) | N=16 AUROC (BalAcc) | N=32 AUROC (BalAcc) | N=64 AUROC (BalAcc) |
| :--- | :---: | :---: | :---: | :---: |
| `q_only_kv_off` (question only, KV-OFF) | 58.9% (50.0%) | 41.3% (41.7%) | 71.9% (62.5%) | 58.9% (54.2%) |
| `ctx2_kv_off` (last 2 turns, KV-OFF) | 68.1% (58.3%) | 49.5% (52.1%) | 71.3% (62.5%) | 62.1% (54.2%) |
| `ctx2_unrelated_kv` (wrong episode's `kv_bank`) | 61.1% (59.4%) | 53.2% (49.0%) | 46.0% (44.8%) | 43.1% (49.0%) |
| **`ctx2_correct_kv` (own 5.25 MiB `kv_bank`)** | **95.0% (83.3%)** | **96.7% (93.8%)** | **94.0% (90.6%)** | **95.6% (83.3%)** |

Paired twin-clustered bootstrap vs `ctx2_kv_off` and `ctx2_unrelated_kv`: **`+24.0..+45.8 pp`** across all horizons (`p <= 0.0008`).

### 1.2 Causal `KV-Swap` Across All 3 Task Families (`N=64`, 24 Twin Pairs, Identical Pass-2 Text)
Holding retrieved Pass-2 text strictly identical and swapping only the 5.25 MiB `kv_bank`:

| KV Condition | `ACT_CHOICE` | `Updated` | `Constraint` | `ACT_ARG` | `ConFlipToTwin` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`correct_kv` (own `kv_bank`)** | **71.9%** | **66.7%** | **77.1%** | 56.2% | 0.0% |
| `zero_kv` (`KV-OFF`) | 53.1% | 56.2% | 50.0% | **62.5%** | 8.1% |
| `unrelated_kv` (other episode) | 51.0% | 54.2% | 47.9% | 15.6% | 10.8% |
| `twin_kv` (counterfactual twin) | 50.0% | 58.3% | 41.7% | 2.1% | 35.1% |

- `correct_kv − zero_kv` (`ACT_CHOICE`): **`+18.8 pp [+9.4, +28.1]`** (`p < 10^-4`); `correct_kv − unrelated_kv`: **`+20.8 pp [+12.5, +30.2]`** (`p < 10^-4`).
- **Core Scientific Discovery (Double Dissociation):** Parametric low-rank weights (`KV-ON`) act as an **active policy/state compass** (`ACT_CHOICE` `+18.8 pp`), whereas they **degrade verbatim string/ID copying** (`ACT_ARG` `-6.3 pp` vs `KV-OFF`).
- **Write-Load Efficiency (`N=64, K=40`):** Hybrid `static_choice_on_arg_off` achieves **`83.3%` DS** (`AbsF1 = 100.0%`) in **`157` tokens** vs `1,436` tokens (`9.1×` compression) for `gated_text` (`81.2%` DS).

---

## 2. Live Detour & Post-Mortem: OpenCode Coding Write Gate (`v2`)

We explored spinning off the 0.6B write gate into a live OpenCode context-pruning plugin (`38.65 MiB` Qwen3-0.6B LoRA, `14.4 ms` p50 latency, `89.81%` offline Macro-F1 across `KEEP_WORKING / ARCHIVE_POINTER / PIN_RULE / QUARANTINE_POISON`, `0.0%` hard-negative security-word FP, `99.52%` OOD poison F1 across 4 families).

### Why Offline Accuracy Did Not Transfer to Live Savings
1. **Prefix-Cache Economics:** Analyzing a real 58-turn Three.js coding session (`4,339,026` total input tokens) showed **`96.8%` prefix cache hit rate** (`4,200,451` cached vs `138,575` uncached) and **`73.1%` (`65,884 / 90,188` tok)** of final context dominated by `patch` tool-call arguments rather than tool outputs (`19.9%`).
2. **Boomerang Re-Fetch Penalty (Live Head-to-Head A/B on `gpt-6.2-sol`):**
   - `AB_OFF` (baseline): `170,182` total input (`37,308` uncached, `78.1%` cache), `6` turns, `35.6s`, `6/6` tests passed.
   - `AB_ON` (active Write Gate): `219,564` total input (`38,365` uncached = **`+2.83%`**), `8` turns (**`+2` extra `open_archive` boomerang turns**), `45.3s` (**`+27%` slower**), `6/6` tests passed.
3. **Verdict:** Optimizing per-turn archival classification ignores prefix-cache invalidation and agent re-fetch dynamics. Plugin was cleanly retired from `~/.config/opencode/plugins/` (code retained in [`opencode_plugin/coding-write-gate.ts`](opencode_plugin/coding-write-gate.ts)).

---

## 3. Go/No-Go Gate #1: 30-Session 5×-Compaction Coding Benchmark (`Qwen3-8B`)

Before investing A100 compute into training `Qwen3-8B` DCM, we tested whether realistic **33K-token, 5×-compaction coding sessions** leave a `>= 10 pp` gap behind `Full-Context` that simple baselines fail to close.

- **Dataset ([`build_compaction_bench.py`](scripts/build_compaction_bench.py)):** 30 distinct SWE-smith open-source Python repositories (`min=27,257`, `avg=32,886`, `max=37,942` real Qwen3 tokens — **0% truncation** in Qwen3-8B's 40,960 window), 5 rolling `/compact` epochs + hot tail, 120 symmetric 4-choice probes across `superseded_decision`, `rejected_dead_end`, `forbidden_rule_exception`, and `multi_update_policy`.

| Condition (`Qwen/Qwen3-8B`, n=30 sessions / 120 probes) | Accuracy | Avg Tokens | StaleRev | DeadRetry | ForbidViol | `Full − Method` (95% CI, p) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_history` (leak check) | 20.8% | 204 | 41.7% | 23.3% | 83.3% | — |
| `compaction_5x` (5× rolling `/compact`) | 28.3% | 2,340 | 43.3% | 30.0% | 73.3% | `+60.83 pp [+52.5, +69.2], p=0.0000` |
| `compaction_5x_auto_rulebook` (rolling 300-tok rewrite) | 49.2% | 2,637 | 38.3% | 26.7% | 40.0% | `+40.00 pp [+30.0, +50.0], p=0.0000` |
| `full_context` (untruncated transcript) | 89.2% | 33,168 | 5.0% | 0.0% | 16.7% | — |
| `compaction_5x_oracle_rules` (perfect rule-book ceiling) | 94.2% | 2,546 | 0.0% | 6.7% | 16.7% | `-5.00 pp [-10.0, 0.0], p=0.0888` |
| **`compaction_5x_rag` (question-only BM25, 0 choice leak)** | **96.7%** | **3,716** | **6.7%** | **0.0%** | **0.0%** | **`-7.50 pp [-13.3, -1.7], p=0.022`** |

*(Audit note: the initial saved run in [`results.json`](runs/compaction_bench_8b/results.json) accidentally passed choice text into BM25 (`99.2%`); rerunning strict **question-only BM25** confirmed **`96.7%`** (`116/120`: `superseded=93.3%`, `dead_end=100%`, `forbidden=100%`, `multi_policy=93.3%`).)*

### Forensic Critique of Gate #1
Independent council review uncovered why question-only BM25 succeeded so easily (`97.5%` Recall@6): questions repeated high-IDF filename/topic anchors, injected turns were shorter than SWE-smith turns (`28` vs `74` words, boosted by BM25 `b=0.75`), and directives carried ALL-CAPS tags. Stripping anchors on CPU dropped BM25 Recall@6 from **`97.5% → 80.8%` (no filename) → `5.8%` (generic query)**. This motivated Gate #2.

---

## 4. Go/No-Go Gate #2: 30-Session Unanchored DeepSearch Benchmark (`Qwen3-8B`)

To test whether **unanchored, multi-evidence DeepSearch / research-spike sessions** expose a genuine gap where RAG + text ledgers fail, we built [`build_deepsearch_bench.py`](scripts/build_deepsearch_bench.py) eliminating **every** Gate #1 shortcut:

- **Zero Shortcuts Verified ([`retrieval_cpu_audit.json`](runs/deepsearch_bench_8b/retrieval_cpu_audit.json)):**
  - Matched turn length: evidence **`74.7` words** vs background SWE-smith **`77.7` words** (zero BM25 length bias).
  - Balanced roles: `[USER]` 120, `[ASSISTANT]` 60, `[TOOL]` 60.
  - Zero ALL-CAPS synthetic directive headers (`0`).
  - Mean non-stopword query–evidence Jaccard overlap: **`0.24% – 2.08%`** across all 4 tracks.
- **4 Multi-Evidence Tracks (30 unique repos, 120 probes, ~33.1K real Qwen3 tokens, 0 truncation):**
  - `T1 (unanchored_paraphrase)`: 1 required turn; paraphrased query with 0 filename/domain/option overlap.
  - `T2 (implicit_global_constraint)`: **2 required turns across different epochs** (E1 org-wide rule NEVER mentioned in query + E3/E4 4-candidate eval table).
  - `T3 (cross_epoch_dead_ends)`: **3 required turns across E1, E2, E4** eliminating 3 of 4 hypotheses; the winning 4th option is **NEVER named in any turn** (pure process of elimination).
  - `T4 (conflicting_source_synthesis)`: **2 required turns** (E2 trust/mode policy + E3 primary 2025 benchmark) fighting **2 loud distractors** (E1 2023 blog draft + E4 unverified forum comment).

### 4.1 Step 1 (CPU-Only, 0 GPU): Question-Only Retrieval Audit (`All-Evidence Recall@K`)
Retrieving **ALL** required evidence turns simultaneously with zero choice leak:

| Retriever (Question-Only, 0 GPU) | Overall `@6` (`@10`) | T1 Paraphrase | T2 Global Constraint | T3 3-Epoch Dead-Ends | T4 Conflict Synthesis |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BM25` (`k1=1.5, b=0.75`) | **16.7%** (29.2%) | 33.3% | 3.3% | **0.0%** | 30.0% |
| `Hybrid RRF` (50/50 BM25 + Dense) | 61.7% (78.3%) | 70.0% | 53.3% | 30.0% | 93.3% |
| **`Dense` (`BAAI/bge-small-en-v1.5`, 33M CPU)** | **78.3%** (**87.5%**) | **83.3%** | **70.0%** (`t2_eval` 100%, `t2_global` 70%) | **73.3%** (90% @10) | **86.7%** (100% @10) |

**Key Retrieval Lessons:**
1. Pure BM25/FTS5 **collapses completely** on unanchored DeepSearch (`97.5% → 16.7%`, and **`0.0%`** on 3-epoch elimination).
2. A tiny `133 MB` CPU bi-encoder (`bge-small-en-v1.5`) gains **`+61.6 pp`** over BM25 with zero GPU, while naive 50/50 RRF degrades Dense (`-16.6 pp`) because noisy BM25 pollutes clean semantic rankings.
3. Dense still missed the unmentioned E1 global constraint **`30%`** of the time (`t2_global = 70.0%` @6, `73.3%` @10).

### 4.2 Step 2 (`Qwen/Qwen3-8B` BF16, 9-Arm End-to-End Evaluation)
Full results from [`results_8b.json`](runs/deepsearch_bench_8b/results_8b.json) (paired session-level bootstrap, `n=30`, `5,000` resamples):

| Condition (`Qwen/Qwen3-8B`, 0 Truncation) | Overall Acc | Avg Tok | T1 | T2 | T3 | T4 | `Full − Method` (95% CI, p) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_history` (leak check) | 23.3% | 172 | 26.7 | 23.3 | 13.3 | 30.0 | — |
| `compaction_5x` (5× rolling `/compact`) | 22.5% | 2,163 | 26.7 | 20.0 | 23.3 | 20.0 | `+30.00 pp [+20.8, +40.0], p=0.0000` |
| `compaction_5x_auto_ledger` (JSON-Delta alone) | 26.7% | 3,175 | 36.7 | 26.7 | 26.7 | 16.7 | `+25.83 pp [+17.5, +34.2], p=0.0000` |
| `compaction_5x_bm25` (question-only top-6) | 37.5% | 3,378 | 46.7 | 33.3 | 23.3 | 46.7 | `+15.00 pp [+4.2, +25.8], p=0.0052` |
| `compaction_5x_ledger_bm25` | 39.2% | 4,386 | 53.3 | 36.7 | 20.0 | 46.7 | `+13.33 pp [+4.2, +22.5], p=0.0084` |
| `full_context` (complete 33K transcript) | **52.5%** | **33,053** | 86.7 | 56.7 | **13.3** | 53.3 | — |
| `compaction_5x_dense` (`bge-small` top-6) | 72.5% | 2,878 | 86.7 | 86.7 | 33.3 | 83.3 | `-20.00 pp [-29.2, -11.7], p=0.0000` |
| `compaction_5x_oracle_ledger` (ground-truth ceiling) | 73.3% | 2,685 | 96.7 | 60.0 | 36.7 | 100.0 | `-20.83 pp [-30.8, -11.7], p=0.0000` |
| **`compaction_5x_ledger_dense` (best practical)** | **77.5%** | **3,887** | **93.3** | **90.0** | **40.0** | **86.7** | **`-25.00 pp [-33.3, -16.7], p=0.0000`** |

**Key Pairwise Contrasts:**
- `Ledger + Dense − Full-Context`: **`+25.00 pp [+16.67, +33.33], p = 0.0000`** (`8.5×` fewer tokens!)
- `Ledger + Dense − Ledger + BM25`: **`+38.33 pp [+27.50, +48.33], p = 0.0000`**
- `Ledger + Dense − Dense alone`: **`+5.00 pp [+1.67, +9.17], p = 0.0024`**
- `Oracle Ledger − Auto JSON-Delta Ledger`: **`+46.67 pp [+36.67, +55.83], p = 0.0000`**

### Three Major Scientific Takeaways from Gate #2
1. **33K Full-Context Breaks on Multi-Evidence DeepSearch (`52.5%`):** Unlike anchored coding (`89.2%`), feeding the complete untruncated 33K transcript severely hurts `Qwen3-8B` on multi-evidence synthesis (`T2 = 56.7%`, `T4 = 53.3%`, `T3 = 13.3%`—worse than chance due to lexical attraction toward eliminated hypotheses in prose). Focused retrieval (`3.9K` tok) beats 33K Full-Context by **`+25.0 pp`**.
2. **Salience Extraction Collapse in `Auto-Ledger` (`26.7%` vs `Oracle 73.3%`):** Once ALL-CAPS tags were removed, frozen `Qwen3-8B` could not reliably separate strategic decisions from routine bug-fixing turns—filling the ledger with ~21 local debugging entries per session ([`compactions_and_ledger_cache.jsonl`](runs/deepsearch_bench_8b/compactions_and_ledger_cache.jsonl)). Yet pairing that imperfect ledger with `bge-small` still added **`+5.0 pp` (`p = 0.0024`)**, lifting `T1/T2/T4` to **`93.3% / 90.0% / 86.7%`**.
3. **Why `T3` Topped Out at `40.0%`:** Even `Oracle-Ledger` (which handed the model the exact 3 rejected items verbatim) scored **`36.7%`** on `T3` because 1-token direct scoring (`enable_thinking=False`) cannot reliably execute 3-way negation (*"pick the option NOT listed"*) without chain-of-thought reasoning—a reasoning bottleneck, not a memory bottleneck.

---

## 5. Phase 1 Closure & Transition to **DCM v2**

### What Is Permanently Closed
- **Training `Qwen3-8B` DCM to beat RAG on 30K-token explicit chat recall:** **CLOSED (2× NO-GO).** Disk-backed archival + `133 MB` off-the-shelf semantic retrieval (`bge-small`) + lightweight ledger already reaches `96.7%` (coding) and `86.7–93.3%` on T1/T2/T4 (DeepSearch), beating untruncated 33K Full-Context by `+7.5` to `+25.0 pp` with zero model training.
- **0.6B LoRA live mid-turn token pruning in OpenCode:** **CLOSED / RETIRED.**

### Where Dynamic Weight Memory (`DCM v2`) Actually Belongs
Phase 1 did **not** invalidate dynamic test-time LoRA (`kv_bank`)—it revealed that **explicit episodic text recall is the wrong arena** for parametric weight updates. Two concrete, high-impact research frontiers remain where **RAG and text ledgers structurally break down** and DCM's proven strengths (`ACT_CHOICE` policy steering + `95.6%` zero-retrieval FoK) directly apply:

1. **Non-Promptable Behavioral, Style & Repo-Convention Adaptation (Test-Time LoRA / Skill Consolidation):**
   - RAG retrieves 3–6 explicit quotes; it **cannot** internalize 100–500 implicit user corrections, architectural conventions, domain heuristics, or personal coding/writing style across months without blowing the prompt budget and degrading attention (just as 33K Full-Context collapsed from `77.5% → 52.5%` above).
   - Adapting weights online (`kv_bank` / hypernetwork-generated LoRA, aligned with Doc-to-LoRA / Titans / TTT) lets a model **internalize distributed behavioral patterns** with zero prompt overhead.
2. **Zero-Retrieval Implicit Salience & Contradiction Sensing (Fixing the `-46.7 pp` Auto-Ledger Collapse):**
   - Gate #2 exposed a huge blind spot in frozen LLMs: without artificial tags, `Qwen3-8B` suffered a **`-46.7 pp`** extraction collapse distinguishing lasting policy/research shifts from routine chatter. Meanwhile, `0.6B` DCM's `kv_bank` achieved `94–96.7%` zero-retrieval Feeling-of-Knowing—suggesting parametric memory can act as a fast implicit **novelty / contradiction / salience detector** before retrieval or compaction even fires.

**Next Step:** Convene architecture & benchmark design for **DCM v2** targeting non-promptable behavioral/convention adaptation where RAG + Ledger structurally fail by construction.
