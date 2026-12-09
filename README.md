# Dynamic Context Matrix (DCM)

Research implementation for representing conversation history in Transformer-based LLMs as fixed-size, conversation-specific dynamic low-rank weight matrices (`Dynamic LoRA`) instead of a growing KV cache.

See [dynamic-context-matrix.md](dynamic-context-matrix.md) for the full architectural proposal.

## Why `Qwen/Qwen3-0.6B` (and `Qwen/Qwen3-1.7B`)?

* **Pure dense Transformer architecture:** `Qwen3-0.6B` and `Qwen3-1.7B` use standard GQA + SwiGLU layers. (Hybrid models with built-in linear-attention/DeltaNet recurrent states such as `Qwen3.5` would confound the KV-cache vs. Dynamic LoRA comparison, so pure KV-cache `Qwen3` provides a clean baseline.)
* **Fast iteration + single-flag scaling:** Validate the mechanism on `Qwen/Qwen3-0.6B` in minutes, then scale up by passing `--model-name Qwen/Qwen3-1.7B`.
* **Instruct + `enable_thinking=False`:** Uses the Instruct variant with thinking disabled (`enable_thinking=False`) so the full-context Teacher produces clean, direct target distributions during distillation.

## Repository Structure

```text
lor/
├── dynamic-context-matrix.md          # Research proposal
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── phase0_sanity.yaml             # Phase 0: Upper-bound capacity sanity check
│   ├── phase1_singleshot.yaml         # Phase 1 v1 baseline (fixed_a, single-QA)
│   ├── phase1_v2_easy.yaml            # Phase 1 v2a: Perceiver writer + Static LoRA (easy)
│   ├── phase1_v2_hard.yaml            # Phase 1 v2b: Perceiver writer on full multi-task data
│   ├── phase1_v3_direct_kv.yaml       # Phase 1 v3: DirectKVMemoryWriter + static_rank=0
│   ├── phase1_v4_bidir_kv.yaml        # Phase 1 v4a: Slot-level bidir mixing + k_proj/v_proj
│   ├── phase1_v4_hard.yaml            # Phase 1 v4b: Warm-start on key_value/fact_update/multi_hop
│   ├── phase1_v5_whitened_kv.yaml     # Phase 1 v5a (Primary): Gram-whitened keys + token-level bidir encoder
│   ├── phase1_v5_hard.yaml            # Phase 1 v5b: Warm-start on key_value/fact_update/multi_hop
│   ├── phase2_recurrent_v1.yaml       # Phase 2 v1: Recurrent multi-chunk baseline
│   ├── phase2_recurrent_v2.yaml       # Phase 2 v2: Slot-bank recurrence + state erasure
│   ├── phase2_recurrent_v3.yaml       # Phase 2 v3: Decoupled key router + folded metric
│   ├── phase2_recurrent_v4.yaml       # Phase 2 v4: 96-slot top-12 eviction-free bank + key orthogonality
│   ├── phase2_recurrent_v5.yaml       # Phase 2 v5: Dual-target (v_proj + mlp.up_proj) 128-slot bank
│   ├── phase2_recurrent_v6.yaml       # Phase 2 v6: Pre-topk budget + distractor gate + dead-zone erase + span conv
│   └── phase2_recurrent_v7.yaml       # Phase 2 v7: Goldilocks top-12 + targeted distractor loss + dead-zone erase
├── src/dcm/
│   ├── config.py                      # YAML <-> dataclass configuration
│   ├── dynamic_lora.py                # Static + Dynamic LoRA layers and Memory State
│   ├── memory_writer.py               # PerceiverMemoryWriter & DirectKVMemoryWriter
│   ├── model.py                       # DCMModel (Teacher/Student/Encoder + target pre-hooks)
│   ├── losses.py                      # Top-k KL distillation + NTP loss
│   └── data/
│       ├── synthetic.py               # Zero-leakage streaming single-chunk multi-QA generator
│       ├── multi_chunk.py             # Multi-chunk episodic recall/update/multi-hop generator
│       └── world_cities_train.txt     # Disjoint city/entity vocabulary for multi-chunk tasks
├── scripts/
│   ├── phase0_sanity.py               # Phase 0 capacity sanity check script
│   ├── train_phase1.py                # Phase 1 training script (includes Swapped-Memory control)
│   ├── eval_baselines.py              # Phase 1 evaluation + X-Ray eval
│   ├── train_phase2.py                # Phase 2 recurrent multi-chunk training script
│   ├── eval_phase2.py                 # Phase 2 evaluation (Full Context / Sliding Window / Swapped / DCM)
│   ├── diag_phase2.py                 # 6-probe key geometry, salience, slot age, and error diagnostics
│   └── demo_interactive.py            # Interactive memory-writing demo
├── notebooks/
│   └── colab_g4_quickstart.ipynb      # Colab G4 (RTX PRO 6000) quickstart notebook
└── tests/
    ├── test_synthetic_data.py         # Single-chunk data generator unit tests
    ├── test_multi_chunk_data.py       # Multi-chunk episode & disjointness unit tests
    └── test_slot_bank_math.py         # Slot-bank erasure, whitening, and orthogonality unit tests
```

## Running on Colab G4 (RTX PRO 6000)

1. Open [notebooks/colab_g4_quickstart.ipynb](notebooks/colab_g4_quickstart.ipynb) in Google Colab and select **G4 GPU** (or A100/L4) as the runtime.
2. Or clone and install manually:
   ```bash
   git clone https://github.com/LibirSoft/lorLLM.git
   cd lorLLM
   pip install -r requirements.txt
   pip install -e . --no-deps
   ```
3. **Phase 0 — Capacity sanity check (no Memory Writer):**
   ```bash
   python3 scripts/phase0_sanity.py --config configs/phase0_sanity.yaml
   ```
4. **Phase 1 v5a (Primary) — Gram-Whitened Keys + Token-Level Bidir Encoder (`static_rank=0`):**
   ```bash
   python3 scripts/train_phase1.py --config configs/phase1_v5_whitened_kv.yaml
   python3 scripts/eval_baselines.py --config configs/phase1_v5_whitened_kv.yaml --checkpoint runs/phase1_v5_whitened_kv/best.pt
   ```
5. **Phase 1 v5b — Full Multi-Task Curriculum (`key_value`, `fact_update`, `multi_hop`):**
   ```bash
   python3 scripts/train_phase1.py --config configs/phase1_v5_hard.yaml
   python3 scripts/eval_baselines.py --config configs/phase1_v5_hard.yaml --checkpoint runs/phase1_v5_hard/best.pt
   ```
   True parametric memory transfer is verified when **DCM EM >> Swapped Memory EM** and **DCM LM << Swapped Memory LM**.

6. **Phase 2 — Recurrent Multi-Chunk Training & Diagnostics (`v4` / `v7`):**
   ```bash
   python3 scripts/train_phase2.py --config configs/phase2_recurrent_v7.yaml
   python3 scripts/eval_phase2.py --config configs/phase2_recurrent_v7.yaml --checkpoint runs/phase2_recurrent_v7/last.pt --benchmark-version v3
   python3 scripts/diag_phase2.py --config configs/phase2_recurrent_v7.yaml --checkpoint runs/phase2_recurrent_v7/last.pt --split test --num-episodes 40 --eval-chunks 4 8 --benchmark-version v3
   ```

To run any script with `Qwen/Qwen3-1.7B`, pass `--model-name Qwen/Qwen3-1.7B`.

## How DCM Works (Matrices, Direction Vectors & Latent Reasoning)

DCM separates **how memories are written** (offline-trained hypernetwork weights) from **what is remembered in a conversation** (online-generated dynamic low-rank matrices inside `DynamicMemoryState`), while keeping the base LLM (`Qwen/Qwen3-0.6B`) completely frozen:

```
  Context Chunk t ─► Frozen Base LLM (base_only + pre-hooks) ─► h_in, h_last_ctx
                                                                      │
                                                                      ▼
  Previous Slot Bank (K_old, V_old, u_old, age_old, E_old) ──► DirectKVMemoryWriter
                                                                 ├─► Decoupled Value/Key Routing
                                                                 ├─► Value-Free Erase Gate (E_bank)
                                                                 ├─► Folded Metric + Gram Whitening
                                                                 ▼
                                                         Session Matrices (A_t, B_t)
                                                                 │
                                                                 ▼
  Query Forward ─► y = W_base x + (alpha_d / r_d) B_t (A_t x)  ──► Target Modules (v_proj, up_proj)
```

### 1. Static Hypernetwork vs. Dynamic Session Matrices `(A_t, B_t)`
- **Static Writer Weights (`DirectKVMemoryWriter`)**: Trained once offline with top-k KL distillation and next-token prediction against a full-context Teacher, then frozen at inference. These weights learn *how* to parse chunks into key-value adapters across target layers (`chunk_bidir_encoder`, `router_*`, `key_router_*`, `key_projs`, `val_projs`, `b_gates`, `erase_key_projs`, `key_metric_*`). (In `phase2_recurrent_v3..v5`, `static_rank` is `0`, so no static adapter sits on top of the frozen base model at inference — only the dynamically written `(A_t, B_t)` matrices carry session state.)
- **Dynamic Session Matrices `(A_t, B_t)` (`DynamicLayerState`)**: Computed in a single forward pass per chunk `t` with **zero test-time backpropagation**. Each wrapped projection (`DynamicLoRALinear`) stores a rank-`r_cur` bank whose columns in `B_t` hold target **value deltas** and whose rows in `A_t` act as whitened **address/key detectors**. At query time, `h = x A_t^T` measures activation alignment with stored keys, and `B_t h` injects the retrieved values into `self_attn.v_proj` (and `mlp.up_proj` in Phase 2 `v5`).

### 2. Direction Vectors & Interference Suppression
1. **Decoupled Value-to-Key Routing**: Write queries (`num_write_queries=32`, conditioned on layer/suffix embeddings and Gaussian positional priors) first attend over the chunk (`logits`) with learnable router temperatures (`router_log_temp`) to pool **what** value content (`v_pool_last`) to store. When `decoupled_key_router=true`, that pooled value drives a second attention pass (`q_key_delta`, `k_key`) to locate **which** entity/key token positions (`alpha_key`) should index it.
2. **Folded Metric (`P_l`)**: Raw key vectors `a_raw` and whitened retrieval rows are transformed by a low-rank folded linear metric `P_l = I + U_l \hat{V}^T` (`folded_key_metric_rank=128`, Frobenius-normalized via `gamma_rms`), aligning hidden-state directions across layers with retrieval directions before L2-normalization into unit direction vectors `k_cand`.
3. **Gram Whitening (`(diag(u) G + \lambda I)^{-1}`)**: To prevent cross-slot interference when dozens of facts share a 1024-d space, the writer builds the active slot Gram matrix `G = K_next K_next^T` (using slot usage weights `u_next` and per-layer learned ridge `\lambda >= key_ridge_floor`) and solves `(diag(u) G + \lambda I) \tilde{A} = diag(u) K_next` via `_safe_linalg_solve`, then folds `P_l` and `key_log_scales` into `A_next`. When query activations align with key `i`, whitened rows produce near-diagonal slot responses instead of cross-talk across correlated keys.
4. **Sparsity, Orthogonality & Value-Free Erasure**: Per-chunk `chunk_write_topk=12` selection + `salience_threshold=0.15` gates (`b_gates`), normalized attention repulsion (`attn_repel_weight`), pairwise key-cosine hinge loss (`key_orth_weight`, `key_orth_margin`), and value-free centered erase keys (`E_bank`, `erase_key_dim=64`) suppress redundant writes and softly decay superseded slots (`usage`) upon updates.

### 3. Latent Reasoning (`cross_chunk_multihop` & `cross_chunk_update`)
DCM does **not** maintain a cross-chunk text scratchpad or external KV cache. Instead, multi-chunk reasoning occurs in the frozen Transformer's latent residual stream across depth:
- **Multi-Hop Bridging (`cross_chunk_multihop`)**: Early layers' dynamic `(A_t, B_t)` matrices fire on the query entity (stored from chunk `i`), injecting the intermediate bridge attribute into the hidden residual stream; middle and upper layers then match that updated residual state against keys written from chunk `j`, retrieving the final target answer in a single forward pass.
- **State Updates (`cross_chunk_update`)**: When a later chunk updates an entity, `E_bank` cosine similarity triggers `sigmoid(tau * (sim - theta))` erasure on the stale slot's `usage` while the new fact occupies fresh high-usage slots (retained under `u_pool - eviction_age_penalty * age_pool`).

## Phase 2 Recurrent Results (`Qwen/Qwen3-0.6B`, 40 test episodes / 200 queries per horizon)

| Benchmark / Horizon | Model | Overall EM | `early` | `mid` | `rec` | `upd` | `hop` | `Swapped` | `Stale` | State Mem |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3` (`N=4` chunks)** | Sliding Window (Last Chunk) | 36.5% | 0.0% | 0.0% | 97.5% | 60.0% | 25.0% | — | — | 0.00 MiB |
| **`v3` (`N=4` chunks)** | Phase 2 `v2` (`best.pt`) | 6.5% | — | — | — | — | — | — | — | — |
| **`v3` (`N=4` chunks)** | Phase 2 `v3` (`best.pt`) | 16.0% | — | — | — | — | — | — | — | — |
| **`v3` (`N=4` chunks)** | Phase 2 `v4` (`best.pt`) | 36.5% | 45.0% | 32.5% | 50.0% | 45.0% | 10.0% | 0.0% | 2.5% | 10.50 MiB |
| **`v3` (`N=4` chunks)** | Phase 2 `v5` (`best.pt`) | 42.0% | 55.0% | 35.0% | 50.0% | 47.5% | 22.5% | 0.5% | 7.5% | 31.50 MiB FP32 |
| **`v3` (`N=4` chunks)** | Phase 2 `v6` (`best.pt`) | 39.5% | 55.0% | 45.0% | 50.0% | 32.5% | 15.0% | 0.0% | 5.0% | 10.50 MiB BF16 |
| **`v3` (`N=4` chunks)** | Phase 2 `v7` (`best.pt`) | 47.0% | 60.0% | 57.5% | 52.5% | 47.5% | 17.5% | 0.0% | 7.5% | 15.75 MiB BF16 |
| **`v3` (`N=4` chunks)** | **Phase 2 `v7` (`last.pt`)** | **51.0%** | **62.5%** | 55.0% | **70.0%** | **52.5%** | 15.0% | **0.0%** | 7.5% | 15.75 MiB BF16 |
| **`v3` (`N=8` zero-shot)** | Sliding Window (Last Chunk) | 25.5% | 0.0% | 0.0% | 95.0% | 32.5% | 0.0% | — | — | 0.00 MiB |
| **`v3` (`N=8` zero-shot)** | Phase 2 `v2` (`best.pt`) | 7.5% | — | — | — | — | — | — | — | — |
| **`v3` (`N=8` zero-shot)** | Phase 2 `v3` (`best.pt`) | 15.0% | — | — | — | — | — | — | — | — |
| **`v3` (`N=8` zero-shot)** | Phase 2 `v4` (`best.pt`) | 27.0% | 20.0% | 7.5% | 22.5% | 50.0% | 35.0% | 0.0% | 0.0% | 21.00 MiB |
| **`v3` (`N=8` zero-shot)** | Phase 2 `v5` (`best.pt`) | 29.0% | 42.5% | 5.0% | 20.0% | 40.0% | 37.5% | 0.0% | 2.5% | 63.00 MiB FP32 |
| **`v3` (`N=8` zero-shot)** | Phase 2 `v6` (`best.pt`) | 30.0% | 37.5% | **15.0%** | 15.0% | **55.0%** | 27.5% | 0.0% | 0.0% | 21.00 MiB BF16 |
| **`v3` (`N=8` zero-shot)** | Phase 2 `v7` (`best.pt`) | 26.0% | 32.5% | 12.5% | 20.0% | 40.0% | 25.0% | 0.0% | 0.0% | 31.50 MiB BF16 |
| **`v3` (`N=8` zero-shot)** | **Phase 2 `v7` (`last.pt`)** | **36.0%** | **50.0%** | 12.5% | **27.5%** | 47.5% | **42.5%** | **0.0%** | **0.0%** | 31.50 MiB BF16 |
| **`v2` (`N=4` chunks)** | Sliding Window (Last Chunk) | 35.5% | 0.0% | 0.0% | 92.5% | 57.5% | 27.5% | — | — | 0.00 MiB |
| **`v2` (`N=4` chunks)** | Phase 2 `v4` (`best.pt`) | 40.5% | 40.0% | 37.5% | 37.5% | 67.5% | 20.0% | 0.0% | 0.0% | — |
| **`v2` (`N=4` chunks)** | Phase 2 `v5` (`best.pt`) | 45.0% | 57.5% | 35.0% | 32.5% | 67.5% | **32.5%** | 0.0% | 0.0% | 31.50 MiB FP32 |
| **`v2` (`N=4` chunks)** | Phase 2 `v6` (`best.pt`) | 39.5% | 42.5% | 35.0% | 40.0% | 57.5% | 22.5% | 0.0% | 2.5% | 10.50 MiB BF16 |
| **`v2` (`N=4` chunks)** | **Phase 2 `v7` (`last.pt`)** | **53.0%** | **70.0%** | **45.0%** | **52.5%** | **70.0%** | 27.5% | **0.0%** | **0.0%** | 15.75 MiB BF16 |
| **`v2` (`N=8` zero-shot)** | Sliding Window (Last Chunk) | 23.5% | 0.0% | 0.0% | 100.0% | 17.5% | 0.0% | — | — | 0.00 MiB |
| **`v2` (`N=8` zero-shot)** | Phase 2 `v4` (`best.pt`) | 27.0% | 15.0% | 20.0% | 20.0% | 55.0% | 25.0% | 0.0% | 0.0% | — |
| **`v2` (`N=8` zero-shot)** | Phase 2 `v5` (`best.pt`) | 40.5% | 45.0% | 25.0% | **30.0%** | 70.0% | **32.5%** | 0.5% | 0.0% | 63.00 MiB FP32 |
| **`v2` (`N=8` zero-shot)** | Phase 2 `v6` (`best.pt`) | 34.5% | 35.0% | 32.5% | 15.0% | 60.0% | 30.0% | 0.5% | 0.0% | 21.00 MiB BF16 |
| **`v2` (`N=8` zero-shot)** | **Phase 2 `v7` (`last.pt`)** | **44.0%** | **52.5%** | **37.5%** | 25.0% | **72.5%** | **32.5%** | 0.5% | **0.0%** | 31.50 MiB BF16 |

`Phase 2 v7 (last.pt)` crosses **51.0% EM** on `v3 N=4` (+14.5 pp over Sliding Window, beating the Full-Context Teacher on `early_recall` at **62.5% vs 52.5%**) and **36.0% EM** on `v3 N=8` (+10.5 pp over Sliding Window, `hop=42.5%`, `Stale=0.0%`), while running inference in **7.8–8.0 ms/query** vs Teacher **9.2–12.2 ms/query**. On 6-probe diagnostics (`v3`), solo-chunk `recent_recall` reaches **100.0% (`pin`) / 93.3% (`code`) / 62.5% (`city`)**, `v2` single-update `code` accuracy hits **100.0% (23/23)**, Gram conditioning improves **~6x** over `v5` (`cond p50 = 24.94 / 28.12`), and fact-vs-distractor gate separation stays clean (`0.321 vs 0.089`).
