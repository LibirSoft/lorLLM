# Dynamic Context Matrix (DCM)

Research implementation for giving LLM agents a **fixed-size parametric working memory (`kv_bank` Dynamic LoRA)** instead of an unbounded KV cache or lossy `/compact` summaries.

See [dynamic-context-matrix.md](dynamic-context-matrix.md) for the original architectural proposal and [docs/lor_hikaye.html](docs/lor_hikaye.html) for the visual project narrative.

---

## Current Status & Active Roadmap (Where We Are Now)

* **Completed & Closed — `Qwen/Qwen3-0.6B` Mechanism Proof (Stages 2B → 3A → 3A.1 → 3B v3.1):**
  * Fixed **`5.250 MiB`** BF16 `kv_bank` (`V32 + Up8`, partitioned into protected `PIN` + working `FREE` slots) with a hardened 3-way write gate (`SKIP / FREE / PIN`).
  * Causally verified **policy/state tracking** (`KV-Swap` across all 3 task families, `p < 10^-4`), **Parametric Feeling-of-Knowing** (`94.0–96.7%` AUROC with zero retrieval), and **hybrid RAM+Disk separation** (`KV-ON` for active policy decisions, `KV-OFF` + provenance lookup for verbatim literals).
* **Completed — Untrained `Qwen/Qwen3-8B` Headroom Diagnostic:**
  * Confirmed that on short `N=64` (~2.2K tok) synthetic traces, base `Qwen3-8B` already reaches `96.9%` with `full_raw_history`, while fixed low-budget (`~152 tok`) `oracle_gated_recency` RAG collapses to `59.4%` (`-37.5 pp` headroom).
* **In Progress — Stage 4: True Long-Horizon (`5+ /compact` Cycles) + Colab A100 `Qwen3-8B` DCM:**
  1. **5+ Compaction Long-Horizon Benchmark (`30K–60K+` tok):** Realistic multi-phase coding/ops agent sessions (diffs, test logs, rule updates, dead-end rejections, prompt-injection logs) forcing **at least 5–6 iterative `/compact` cycles**, directly comparing base `Qwen3-8B + Iterative /compact`, `/compact + RAG`, `Full History`, and **`Qwen3-8B + DCM`** (`10.125 MiB` fixed state, zero compaction).
  2. **Colab A100 Native `Qwen/Qwen3-8B` DCM Training:** Frozen BF16 backbone (`15.26 GB` VRAM) + student gradient checkpointing, 18 stride-2 layers (`[1, 3, ..., 35]`), `v_proj r=32 (16 PIN + 16 FREE)` + `up_proj r=8 (4 PIN + 4 FREE)` = **`10.125 MiB` fixed `kv_bank`** (455× smaller than a 32K KV cache).
* **Planned Next — `9B` Backbone Scaling:** After validating `Qwen3-8B` on the 5+ compaction benchmark, port and evaluate DCM on a **`9B`-class** backbone.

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
│   ├── train_stage3a.py                    # Stage 3A training (PIN/FREE + BPTT + BF16 roundtrip)
│   ├── train_stage3a_harden.py             # Stage 3A.1 frozen-kv_bank OOD write-gate hardening
│   ├── run_stage3b.py                      # Stage 3B v3 router, abstainer & KV-swap pipeline
│   ├── eval_stage3b_v31_closure.py         # Stage 3B v3.1 forensic closure (FoK, 3-fam KV-swap, CIs)
│   ├── eval_qwen8b_headroom.py             # Untrained Qwen/Qwen3-8B BF16 headroom benchmark
│   ├── eval_agent_ledger.py                # Agent ledger evaluator + baselines (BM25, compact, etc.)
│   └── train_stage2_kvbank.py              # Stage 2B B5 kv_bank trainer
├── eval_manifests/                         # Locked val/test episode manifests
└── tests/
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

# Run unit tests
PYTHONPATH=src:. python3 -m unittest tests/test_agent_ledger.py tests/test_stage3a_writer.py

# Stage 3A training & OOD write-gate hardening (0.6B)
PYTHONPATH=src:. python3 scripts/train_stage3a.py --config configs/stage3a_full.yaml
PYTHONPATH=src:. python3 scripts/train_stage3a_harden.py --config configs/stage3a_full.yaml --init-ckpt runs/stage3a_full/best.pt

# Stage 3B v3.1 forensic closure (FoK + 3-family KV-Swap + clean abstention)
PYTHONPATH=src:. python3 scripts/eval_stage3b_v31_closure.py

# Untrained Qwen/Qwen3-8B headroom evaluation
PYTHONPATH=src:. python3 scripts/eval_qwen8b_headroom.py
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
