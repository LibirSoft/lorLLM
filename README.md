# lorLLM — Dynamic Context Matrix (DCM) & Continuous Parametric Memory

Research implementation for giving LLM agents **24/7 zero-downtime parametric memory** — unifying **instant zero-backprop hypernetwork writes (`FastWriter4B`)**, **online shadow consolidation (`ShadowBridge`)**, and **Multi-Expert MoE-LoRA routing** — instead of unbounded KV caches, lossy `/compact` summaries, or heavy prompt-stuffing RAG.

See [dynamic-context-matrix.md](dynamic-context-matrix.md) for the original architectural proposal, [RESULTS_REPORT.md](RESULTS_REPORT.md) for the Phase 1 closure report, and [docs/lor_hikaye.html](docs/lor_hikaye.html) for the visual project narrative.

---

## Current Status & Active Roadmap (Where We Are Now)

### Latest Milestone: 24/7 Continuous Memory & Equal-Budget MoE-LoRA (`Qwen/Qwen3-4B`, v6 → v7.1 → v8)

* **Completed — Dual-LoRA v6 (`Qwen/Qwen3-4B`, Continual `Narel → Veyra` Learning):**
  * Direct return to Topic A *before* 2nd consolidation: **`92.0%`** (`0.00 pp` forgetting, Layer-0 split-calibrated one-class PCA `FastPromptGate` **`AUROC = 1.0000`**) vs LR-matched `Single-LoRA + Replay` **`0.0%`** (`+92.0 pp`).
  * Unseen compositional `Mixed A+B`: **`62.0%`** vs LR-matched `Single-LoRA + Replay` **`0.0%`** (`+62.0 pp`), with zero RAG and zero test-time topic labels.
* **Completed — Continuous v7.1 (`FastWriter4B` + Zero-Downtime `ShadowBridge`, 100% Unseen Worlds `locked_12..15`):**
  * **Zero-Backprop Fast Writer (`FastWriter4B`, 5.5M params, last 8 layers `v_proj+up_proj`, `r=6`):** Trained strictly on 12 disjoint worlds (`locked_00..11`), dropping unseen meta-val cross-entropy **`1.7969 → 0.0612`** (`−1.7357`). At inference (**0 backprop, 0 extra prompt tokens, ~100–118 ms/event**), lifts unseen-world working code from **`0.0% → 87.5%`** and 16-rule AST compliance **`32.4% → 50.8%`** (`Exp A`).
  * **Zero-Downtime Streaming & Trust Quarantine:** `StratifiedEpisodicBuffer` blocked **`8/8` (`100%`)** poisoned logs; `ShadowBridge` completed **`12/12`** atomic online commits across 4 unseen worlds (`53.3%` rule, `84.4%` working code, `−12.24 pp` forgetting = positive backward transfer) while revealing that summing `Slow + Fast` naively on the same prompt collapses decoding (`0.0%`).
* **Completed — MoE-LoRA v8 (Equal-Budget `8.13M` Params, 8-Arm Fair Matrix, Natural & Blind Modes):**
  * Evaluated on 4 unseen executable repo worlds (`locked_12..15`, 96 streaming events, 64 held-out tasks, exact `8.13M`-parameter parity across the last 16 layers, strictly disjoint validation set, and **fair unified 4-world shared-history BM25 RAG** with no `world_id` pre-filtering):

  | Method (`Qwen3-4B`, 4 Unseen Worlds, 64 Tasks) | Natural Rule / Func | Blind Rule / Func | Blind Non-Colliding (46/64) | Avg Prompt Tokens |
  | :--- | :---: | :---: | :---: | :---: |
  | `1. Base` (0 memory) | 32.8% / 0.0% | 33.7% / 0.0% | 31.8% / 0.0% | 209–216 |
  | `2. Shared BM25 RAG` (top-2 PRs, unified 4-world pool) | **57.9%** / 79.7% | **53.2%** / 76.6% | 52.2% / 76.1% | **841–844 (4.0×)** |
  | `3. Fast-Only` (`FastWriter4B`, 0 backprop, ~100 ms/event) | 43.9% / 65.6% | 42.3% / 57.8% | 40.5% / 60.9% | **209–216** |
  | `4. Online Single-LoRA` (`r=32`, 8.13M params) | 49.9% / **100.0%** | 51.1% / **100.0%** | 52.7% / **100.0%** | **209–216** |
  | **`5. ShadowBridge K=1`** (`r=32`, 8.13M params) | **51.6%** / **100.0%** | **52.2%** / **100.0%** | **53.1%** / **100.0%** | **209–216** |
  | `6–7. MoE K=4 (r=8 each) + Fast Top-1` (Prototype Router) | 41.1% / 53.1% | 40.0% / 56.3% | 38.6% / 54.4% | **209–216** |
  | `8. Path-Dict MoE` (`K=4 × r=8`, Natural shortcut control) | 44.1% / 64.1% (`0.00pp` forget) | — | — | 216 |

  * **Key Verified Wins:**
    * **Hard Top-1 Exclusive Routing (`Base | Fast | Slow_k`)** completely eliminated the v7.1 `Slow + Fast` collision (**`100.0%`** valid syntax across all MoE arms; adding Fast Top-1 improved both rule and functional scores).
    * **In Blind Mode (non-colliding 46/64 queries), `ShadowBridge K=1` beat Shared BM25 RAG on BOTH rules (`53.1%` vs `52.2%`) and working code (`100.0%` vs `76.1%`, `+23.9 pp`) at `4.0×` fewer prompt tokens (`209` vs `841`)**, and beat parameter-matched `Online Single-LoRA` in both Natural (`+1.7 pp`) and Blind (`+1.1 pp`) modes.
  * **Honest Open Limits (Diagnosed Directly from v8 Logs):**
    * Monolithic `K=1` hits a **`~51–52%` rule ceiling** (`0.0%` exact 16/16 joint pass) because conflicting repo-specific rules collide inside one shared matrix even while shared Python syntax reaches `100.0%` working code.
    * Isolated cold-start `MoE K=4` achieved **`0.00 pp` forgetting** but trailed `K=1` due to three concrete, fixable causes: (1) per-expert validation buffers swallowed each expert's entire first 8-event chunk (`33%` data loss, `8/12` commits), (2) cold-start isolation lost cross-repo positive transfer (`func: 64.1%` vs `100.0%`), and (3) flat 120-token mean-pool routing drowned out subtle repo cues (`47–56%` pilot accuracy).

* **Active Next Frontier — v9 (`Fast-Learner 2048 Experts + Smart Router`):**
  1. **Shared Backbone + Fast-Learner Residual Experts ("2048 Compression"):** Fix the per-expert val-buffer bug, keep a **Shared Backbone** so every specialist inherits `100%` working Python structure instead of starting cold, and train the hypernetwork writer on **variable-length streams (`1..24+` events)** so sparse early signals immediately populate capacity and compress into sharper, stable rules as more verified events arrive.
  2. **Smart Router:** Replace flat prompt mean-pooling with a discriminative router that separates domain/convention cues cleanly without `world_id` shortcuts, targeting **`70%+` 16-rule compliance** past the monolithic `~52%` ceiling at `4×` lower token cost than RAG.

---

### Earlier Completed Phases (Phase 1 & 8B Explicit-Recall Closure)

* **Closed — Phase 1: `Qwen/Qwen3-0.6B` DCM Mechanism Proof (Stages 2B → 3A → 3A.1 → 3B v3.1):**
  * Fixed **`5.250 MiB`** BF16 `kv_bank` (`V32 + Up8`, partitioned into protected `PIN` + working `FREE` slots) with a hardened 3-way write gate (`SKIP / FREE / PIN`).
  * Causally verified **policy/state steering** (`KV-Swap` across all 3 task families: `+18.8 pp`, `p < 10^-4`), **Parametric Feeling-of-Knowing** (`94.0–96.7%` AUROC with zero retrieval), and a clean **double dissociation** (`KV-ON` helps active policy decisions, `KV-OFF` preserves verbatim literal copying).
* **Closed — Live OpenCode Write Gate A/B & 8B Explicit-Recall Go/No-Go Benchmarks (`2× NO-GO`):**
  * **Live OpenCode Write Gate A/B:** Retired — mid-turn tool pruning fought `96.8%` prefix caching and caused `+2` re-fetch boomerang turns (`+27%` latency).
  * **30-Session 33K-Token 5×-Compaction Coding Benchmark (`Qwen3-8B`):** Rolling `/compact` collapsed (`89.2% → 28.3%`), but zero-training chronological question-only BM25 hit **`96.7%`** (`+7.5 pp` over Full-Context, `p=0.022`, `9×` fewer tokens).
  * **30-Session 33K-Token 5×-Compaction DeepSearch Benchmark (`Qwen3-8B`):** On strictly unanchored multi-evidence queries (`Jaccard 0.24–2.08%`), BM25 collapsed (`16.7%` Recall@6, `37.5%` Acc) and 33K Full-Context collapsed to **`52.5%`**, while `133 MB` CPU `bge-small-en-v1.5` + Auto JSON-Delta Ledger hit **`77.5%`** (`+25.0 pp` over Full-Context, `p=0.0000`, `8.5×` fewer tokens; `T1/T2/T4 = 93.3% / 90.0% / 86.7%`).
  * **Conclusion:** Explicit chat-text recall is permanently closed for 8B DCM training—disk-backed semantic RAG + ledger already beats Full-Context with zero training, which drove our pivot into **non-promptable behavioral/repo-convention continual memory (v6 → v7 → v8 → v9)**.

---

## Key Verified Results (`Qwen/Qwen3-0.6B`, Stage 3B v3.1 Closure)

### 1. Parametric Feeling-of-Knowing (Zero Retrieval, 50/50 Template-Matched `p3 vs p4` Slice)
Only Pass-1 `h_last` is read (no Pass-2 retrieval) to detect whether a detail was ever stated in history (`d50` metric):

| Condition | N=8 AUC (BalAcc) | N=16 AUC (BalAcc) | N=32 AUC (BalAcc) | N=64 AUC (BalAcc) |
| :--- | :---: | :---: | :---: | :---: |
| `q_only_kv_off` (question only, KV-OFF) | 58.9% (50.0%) | 41.3% (41.7%) | 71.9% (62.5%) | 58.9% (54.2%) |
| `ctx2_kv_off` (last 2 steps, KV-OFF) | 68.1% (58.3%) | 49.5% (52.1%) | 71.3% (62.5%) | 62.1% (54.2%) |
| `ctx2_unrelated_kv` (wrong episode's `kv_bank`) | 61.1% (59.4%) | 53.2% (49.0%) | 46.0% (44.8%) | 43.1% (49.0%) |
| **`ctx2_correct_kv` (own 5.25 MiB `kv_bank`)** | **95.0% (83.3%)** | **96.7% (93.8%)** | **94.0% (90.6%)** | **95.6% (83.3%)** |

Paired twin-clustered bootstrap vs `ctx2_kv_off` and `ctx2_unrelated_kv`: `+24.0..+45.8 pp` across all horizons (`p <= 0.0008`).

### 2. Causal `KV-Swap` Across All 3 Task Families (`N=64`, 24 Twin Pairs, Fixed Pass-2 Retrieval)
Holding the retrieved Pass-2 text identical and swapping only the 5.25 MiB `kv_bank`:

| KV Condition | `ACT_CHOICE` | `Updated` | `Constraint` | `ACT_ARG` | `ConFlipToTwin` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`correct_kv` (own `kv_bank`)** | **71.9%** | **66.7%** | **77.1%** | 56.2% | 0.0% |
| `zero_kv` (`KV-OFF`) | 53.1% | 56.2% | 50.0% | **62.5%** | 8.1% |
| `unrelated_kv` (other episode) | 51.0% | 54.2% | 47.9% | 15.6% | 10.8% |
| `twin_kv` (counterfactual twin) | 50.0% | 58.3% | 41.7% | 2.1% | 35.1% |

* `correct_kv - zero_kv` Choice: **`+18.8 pp [+9.4, +28.1]`** (`p < 10^-4`); `correct_kv - unrelated_kv`: **`+20.8 pp [+12.5, +30.2]`** (`p < 10^-4`).
* Per-family `Choice` (`own / zero`): `constrained_planner` `68.8% / 37.5%`, `repo_tracker` `62.5% / 40.6%`, `ops_deploy` `84.4% / 81.2%`.
* Clean double dissociation: **`KV-ON`** drives active policy/constraint decisions (`ACT_CHOICE`), while **`KV-OFF`** preserves verbatim literal copying (`ACT_ARG`).

### 3. Heavy Write-Load Efficiency & Noise-Robust Abstention (`N=64`, `K=5..40`, Zero Truncation)

| Policy | Context Tokens (`K=40`) | `K=5` DS (AbsF1) | `K=10` DS (AbsF1) | `K=20` DS (AbsF1) | `K=40` DS (AbsF1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `gated_recency_rag` (`grec_mlp_abstain`) | 156 tok | 50.0% (85.7%) | 50.0% (53.3%) | 54.2% (89.8%) | 70.8% (95.7%) |
| `gated_text` (all non-SKIP history) | **1,436 tok** | 75.0% (—) | 64.6% (—) | 72.9% (—) | 81.2% (—) |
| **`static_choice_on_arg_off` + `dcm_res_ev`** | **157 tok (9.1× less)** | 62.5% (84.2%) | 64.6% (**83.6%**) | 62.5% (**94.1%**) | **83.3% (100.0%)** |
| **`dcm_3way_scalars` (no `h_last`, no `kind`)** | **157 tok (9.1× less)** | 62.5% (84.2%) | **66.7% (83.6%)** | 56.2% (**94.1%**) | **81.2% (100.0%)** |

On locked test (`N=8..64`), `static_choice_on_arg_off` beats `gated_recency_rag` at every horizon (`+6.2..+15.6 pp`, all `p <= 0.032`), and `dcm_res_ev_abstain` reaches **95.8% AUROC** (`D50 F1 = 100.0%`) at `N=64` vs `89.8%` for `grec_mlp_abstain`.

### 4. Untrained `Qwen/Qwen3-8B` BF16 Headroom Diagnostic (`N=8..64` & `K=40`)

| Condition (Base `Qwen3-8B`, Zero DCM Training) | Avg Tokens | N=8 DS | N=16 DS | N=32 DS | N=64 DS | `K=40` DS (Tokens) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_memory` (last 2 steps) | 74 | 4.2% | 1.0% | 3.1% | 5.2% | — |
| `bm25_rag` (`top-2`) | 153 | 62.5% | 63.5% | 58.3% | 59.4% | 64.6% (158t, Poi 27.8%) |
| `gated_recency_06b` (`top-2`) | 152 | 59.4% | 59.4% | 55.2% | 53.1% | 79.2% (156t, Poi 5.6%) |
| `oracle_gated_recency` (`top-2`) | 152 | 63.5% | 62.5% | 59.4% | 59.4% | 89.6% (155t) |
| `gated_text_06b` (all non-SKIP) | 315 | 93.8% | 96.9% | 94.8% | 92.7% | 93.8% (1,436t) |
| `full_raw_history` (all raw turns, ~2.2K tok) | 988 | 93.8% | 96.9% | 95.8% | 96.9% | 93.8% (2,205t) |

This directly motivates **Stage 4**: 2.2K tokens is still short context for an 8B model (`full_raw_history = 96.9%`), whereas a fixed low-token budget leaves a **37.5 pp gap** — the decisive arena for `Qwen3-8B + DCM` is **true long-horizon (`5+ /compact` cycles, `30K–60K+` tok)** where raw context overflows and iterative `/compact` degrades.

---

## Repository Structure

```text
lor/
├── dynamic-context-matrix.md               # Research proposal
├── docs/                                   # Visual story & mathematical atlas
├── configs/
│   ├── stage3a_full.yaml                   # Stage 3A: Goal-conditioned PIN/FREE kv_bank
│   ├── stage3a_stab.yaml                   # Stage 3A: Stabilization control (no write gate)
│   ├── phase4_s2b_b5_main.yaml             # Stage 2B (B5): EMA centering + atomic replace
│   └── phase0..phase2_*.yaml               # Historical Phase 0-2 configs
├── src/dcm/
│   ├── dual_lora.py                        # Dual-LoRA (Slow+Fast), KL sleep, Layer-0 FastPromptGate (v6)
│   ├── continuous_v7.py                    # FastWriter4B (0-backprop), ShadowBridge, StratifiedEpisodicBuffer (v7)
│   ├── moe_lora_v8.py                      # Multi-Expert MoELoRALinear, PrototypeMoERouter, Parity Handoff (v8)
│   ├── v2_conventions.py                   # 16-rule AST convention checker & executable functional test harness
│   ├── config.py                           # YAML <-> dataclass configuration
│   ├── dynamic_lora.py                     # Dynamic LoRA layers & fixed-byte DynamicMemoryState
│   ├── memory_writer.py                    # DirectKVMemoryWriter, PIN/FREE slots, 3-way write gate
│   ├── model.py                            # DCMModel (Teacher/Student/Encoder + grad checkpointing)
│   ├── lookup_router.py                    # Provenance retrieval, normalized BM25, FoK & 3-way router
│   ├── stage2b_losses.py                   # L_thin, replace BCE, provenance regularization
│   └── data/
│       ├── agent_ledger.py                 # Twin-pair long-horizon agent ledger generator
│       ├── stage3b_data.py                 # Leak-free balanced 50/50 detail + K=5..40 + Exact-ID OOD
│       ├── synthetic.py                    # Single-chunk multi-QA generator
│       └── multi_chunk.py                  # Multi-chunk episodic recall/update/multi-hop generator
├── scripts/
│   ├── train_eval_dual_lora_continual.py   # Dual-LoRA v6 continual A->B->A + mixed compositional benchmark
│   ├── train_eval_continuous_v7.py         # Continuous v7/v7.1 FastWriter4B + ShadowBridge Colab pipeline
│   ├── train_eval_moe_lora_v8.py           # MoE-LoRA v8 8-arm Natural + Blind equal-budget evaluation
│   ├── build_dcm_v2_2axis_worlds.py        # 22-world executable 2-axis repo-convention benchmark generator
│   ├── train_stage3a.py                    # Stage 3A training (PIN/FREE + BPTT + BF16 roundtrip)
│   ├── train_stage3a_harden.py             # Stage 3A.1 frozen-kv_bank OOD write-gate hardening
│   ├── run_stage3b.py                      # Stage 3B v3 router, abstainer & KV-swap pipeline
│   ├── eval_stage3b_v31_closure.py         # Stage 3B v3.1 forensic closure (FoK, 3-fam KV-swap, CIs)
│   ├── eval_qwen8b_headroom.py             # Untrained Qwen/Qwen3-8B BF16 headroom benchmark
│   ├── eval_agent_ledger.py                # Agent ledger evaluator + baselines (BM25, compact, etc.)
│   └── train_stage2_kvbank.py              # Stage 2B B5 kv_bank trainer
├── eval_manifests/                         # Locked val/test episode manifests
└── tests/
    ├── test_dual_lora_continual.py         # Dual-LoRA v6 + FastPromptGate CPU tests (10 tests)
    ├── test_continuous_v7.py               # Continuous v7 FastWriter4B + ShadowBridge CPU tests (5 tests)
    ├── test_moe_lora_v8.py                 # MoE-LoRA v8 Top-1 Router + Parity Handoff CPU tests (4 tests)
    ├── test_agent_ledger.py                # Agent ledger & leakage checks
    ├── test_stage3a_writer.py              # PIN/FREE write gate & memory invariance tests
    └── test_*.py                           # Data & slot-bank math unit tests
```

## Quickstart

```bash
git clone https://github.com/LibirSoft/lorLLM.git
cd lorLLM
pip install -r requirements.txt
pip install -e . --no-deps

# Run CPU unit tests (Dual-LoRA v6, Continuous v7, MoE-LoRA v8)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:. python3 -m unittest \
  tests/test_dual_lora_continual.py tests/test_continuous_v7.py tests/test_moe_lora_v8.py

# Generate the 22-world 2-axis executable convention benchmark
PYTHONPATH=src:. python3 scripts/build_dcm_v2_2axis_worlds.py

# Continuous v7.1: Meta-train FastWriter4B + run 24/7 ShadowBridge A/B benchmarks (Qwen3-4B)
PYTHONPATH=src:. python3 scripts/train_eval_continuous_v7.py --model Qwen/Qwen3-4B

# MoE-LoRA v8: 8-arm equal-budget Natural + Blind evaluation (reuses trained FastWriter4B)
PYTHONPATH=src:. python3 scripts/train_eval_moe_lora_v8.py \
  --model Qwen/Qwen3-4B --load-writer runs/continuous_v7_qwen3_4b/fast_writer_4b_best.pt
```

---

## How DCM Works (Architecture Summary)

DCM separates **how memories are written** (offline-trained hypernetwork weights) from **what is remembered in a session** (online-generated dynamic low-rank matrices `(A_t, B_t)` inside `DynamicMemoryState`), keeping the base LLM completely frozen:

```text
  Turn t ─► Frozen Base LLM (no_grad) ─► Write Gate (SKIP / FREE / PIN)
                                               │
            ┌──────────────────────────────────┴──────────────────────────────────┐
            │ SKIP: memory untouched (0 writes)                                   │ FREE / PIN: DirectKVMemoryWriter
            ▼                                                                     ▼
  Fixed-Byte Session State (PIN + FREE kv_bank, BF16) ◄── Atomic Erase/Write + Gram Whitening
            │
            ├──► Pass-1 (KV-ON, ~74 tok): Active policy / Feeling-of-Knowing (95.6% AUROC)
            └──► Pass-2 (Provenance Top-2, ~152 tok): KV-ON for policy choice / KV-OFF for verbatim copy
```

* **Zero test-time backprop:** Every turn updates the fixed-byte `(A_t, B_t)` bank in a single forward pass.
* **PIN / FREE Partitioning:** High-authority rules/goals occupy protected `PIN` slots; volatile working notes occupy `FREE` slots; untrusted tool logs/injections are rejected by the hardened write gate (`SKIP`).
* **Gram Whitening & Value-Free Erasure:** Active slot keys are whitened via `(diag(u) G + \lambda I)^{-1}` to prevent cross-slot interference, while superseded decisions are softly erased via centered erase keys (`E_bank`).

---

## Historical Phase 2 Recurrent Results (`Qwen/Qwen3-0.6B`, 40 episodes / 200 queries)

| Benchmark / Horizon | Model | Overall EM | `early` | `mid` | `rec` | `upd` | `hop` | `Swapped` | `Stale` | State Mem |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v3` (`N=4` chunks) | Sliding Window | 36.5% | 0.0% | 0.0% | 97.5% | 60.0% | 25.0% | — | — | 0.00 MiB |
| `v3` (`N=4` chunks) | **Phase 2 `v7` (`last.pt`)** | **51.0%** | **62.5%** | 55.0% | **70.0%** | **52.5%** | 15.0% | **0.0%** | 7.5% | 15.75 MiB BF16 |
| `v3` (`N=8` zero-shot) | Sliding Window | 25.5% | 0.0% | 0.0% | 95.0% | 32.5% | 0.0% | — | — | 0.00 MiB |
| `v3` (`N=8` zero-shot) | **Phase 2 `v7` (`last.pt`)** | **36.0%** | **50.0%** | 12.5% | **27.5%** | 47.5% | **42.5%** | **0.0%** | **0.0%** | 31.50 MiB BF16 |
