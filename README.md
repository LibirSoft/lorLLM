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
│   └── phase1_v5_hard.yaml            # Phase 1 v5b: Warm-start on key_value/fact_update/multi_hop
├── src/dcm/
│   ├── config.py                      # YAML <-> dataclass configuration
│   ├── dynamic_lora.py                # Static + Dynamic LoRA layers and Memory State
│   ├── memory_writer.py               # PerceiverMemoryWriter & DirectKVMemoryWriter
│   ├── model.py                       # DCMModel (Teacher/Student/Encoder wrapper)
│   ├── losses.py                      # Top-k KL distillation + NTP loss
│   └── data/synthetic.py              # Zero-leakage streaming multi-QA dataset generator
├── scripts/
│   ├── phase0_sanity.py               # Phase 0 capacity sanity check script
│   ├── train_phase1.py                # Phase 1 training script (includes Swapped-Memory control)
│   └── eval_baselines.py              # Full Context vs Sliding Window vs Swapped vs DCM + X-Ray eval
├── notebooks/
│   └── colab_g4_quickstart.ipynb      # Colab G4 (RTX PRO 6000) quickstart notebook
└── tests/
    └── test_synthetic_data.py         # Pure-Python unit tests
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

To run any script with `Qwen/Qwen3-1.7B`, pass `--model-name Qwen/Qwen3-1.7B`.
