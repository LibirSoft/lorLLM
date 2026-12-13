"""Pre-flight verification gate for Stage 2 kv_bank before long A100 training."""

from __future__ import annotations

import argparse
import copy
import time

import torch

from dcm.config import load_config
from dcm.data.natural_episodes import SquadMultiChunkSource
from dcm.data.stage2_episodes import Stage2EpisodeSampler
from dcm.model import DCMModel, load_base_model_and_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 kv_bank Pre-Flight Gate Checks")
    parser.add_argument("--config", type=str, default="configs/phase4_s2_v32_up8_kvbank.yaml")
    parser.add_argument("--checkpoint", type=str, default="runs/phase4_s1c_v32_up8_lneg/best.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)

    # 1. N=1 Equivalence (kv_bank vs legacy on single DCMModel without double LoRA injection)
    dcm_kv = DCMModel(base_model, cfg)
    dcm_kv.load_checkpoint(args.checkpoint, strict=False)
    dcm_kv.eval()

    sample_text = "Karpex-9V Engine Specification: Manufactured in Brevik by Nordvane Motors with 642 Nm torque."
    enc = tokenizer(sample_text, return_tensors="pt", truncation=True, max_length=256)
    c_ids = enc["input_ids"].to(device)
    c_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        dcm_kv.writer.recurrence_mode = "legacy"
        mem_leg = dcm_kv.write_memory(c_ids, c_mask, prev_memory=None)
        dcm_kv.writer.recurrence_mode = "kv_bank"
        mem_kv1 = dcm_kv.write_memory(c_ids, c_mask, prev_memory=None)

    max_a_diff = max(
        (mem_leg.layers[n].A - mem_kv1.layers[n].A).abs().max().item()
        for n in mem_kv1.layers
    )
    max_b_diff = max(
        (mem_leg.layers[n].B - mem_kv1.layers[n].B).abs().max().item()
        for n in mem_kv1.layers
    )
    print(f"[Gate 1] N=1 Equivalence: max |A_diff|={max_a_diff:.2e}, max |B_diff|={max_b_diff:.2e}")
    assert max_a_diff < 1e-4 and max_b_diff < 1e-4, "N=1 equivalence failed!"

    # 2. Fixed capacity & exact 5.250 MiB persistent state across N=1..8
    mem_cur = None
    for step_n in range(1, 9):
        with torch.no_grad():
            mem_cur = dcm_kv.write_memory(c_ids, c_mask, prev_memory=mem_cur)
        mib_persist = mem_cur.to(dtype=torch.bfloat16).persistent_memory_mib()
        v_ranks = {mem_cur.layers[n].K_bank.shape[1] for n in mem_cur.layers if "v_proj" in n}
        u_ranks = {mem_cur.layers[n].K_bank.shape[1] for n in mem_cur.layers if "up_proj" in n}
        assert v_ranks == {32} and u_ranks == {8}, f"Rank drift at N={step_n}: {v_ranks}, {u_ranks}"
        assert abs(mib_persist - 5.250) < 1e-6, f"MiB drift at N={step_n}: {mib_persist}"
        assert all(st.usage is None and st.age is None and st.E_bank is None for st in mem_cur.layers.values())
    print("[Gate 2] Fixed rank (V32 + Up8) & exact persistent (K, V_raw) = 5.250 MiB across N=1..8: PASS")

    # 3. Strip ephemeral A, B and re-derive
    stripped = mem_cur.strip_ephemeral()
    assert stripped.to(dtype=torch.bfloat16).persistent_memory_mib() == mem_cur.to(dtype=torch.bfloat16).persistent_memory_mib()
    with torch.no_grad():
        rederived = dcm_kv.writer.derive_memory_read_views(stripped)
    rederive_a = max((rederived.layers[n].A - mem_cur.layers[n].A).abs().max().item() for n in mem_cur.layers)
    rederive_b = max((rederived.layers[n].B - mem_cur.layers[n].B).abs().max().item() for n in mem_cur.layers)
    print(f"[Gate 3] Strip & Re-derive: max |A_diff|={rederive_a:.2e}, max |B_diff|={rederive_b:.2e}")
    assert rederive_a < 1e-5 and rederive_b < 1e-5, "Re-derive failed!"

    # 4. Evicted-candidate ST gradient check
    dcm_kv.train()
    dcm_kv.writer.selection_temp = 0.30
    m1 = dcm_kv.write_memory(c_ids, c_mask, prev_memory=None)
    # Hook gradient on conflict_k_mlp & importance_out across 2-chunk selection
    p_norms_hook: list[torch.Tensor] = []
    # Run second chunk with slightly different text
    enc2 = tokenizer("Second passage about Brevik copper mines and Torsten.", return_tensors="pt", truncation=True, max_length=256)
    m2 = dcm_kv.write_memory(enc2["input_ids"].to(device), enc2["attention_mask"].to(device), prev_memory=m1)
    # Check non-zero gradients on BOTH kept and evicted candidates via importance_k_projs weight grad + hook on _score_importance
    imp_grads_seen = []
    orig_score = dcm_kv.writer._score_importance

    def wrapped_score(hk, K_in, V_in):
        out = orig_score(hk, K_in, V_in)
        if out.requires_grad:
            out.retain_grad()
            imp_grads_seen.append((hk, out))
        return out

    dcm_kv.writer._score_importance = wrapped_score
    m1b = dcm_kv.write_memory(c_ids, c_mask, prev_memory=None)
    m2b = dcm_kv.write_memory(enc2["input_ids"].to(device), enc2["attention_mask"].to(device), prev_memory=m1b)
    loss_dummy = sum((st.A.sum() + st.B.sum() for st in m2b.layers.values()))
    loss_dummy.backward()
    dcm_kv.writer._score_importance = orig_score

    nonzero_imp_params = sum(
        1 for n, p in dcm_kv.writer.named_parameters()
        if n.startswith("importance_") and p.grad is not None and p.grad.abs().max().item() > 0.0
    )
    total_imp_params = sum(1 for n, _ in dcm_kv.writer.named_parameters() if n.startswith("importance_"))
    fracs_nonzero_cands = []
    for _hk, p_tensor in imp_grads_seen:
        if p_tensor.grad is not None:
            frac = float((p_tensor.grad.abs() > 0).float().mean().item())
            fracs_nonzero_cands.append(frac)
    min_cand_grad_frac = min(fracs_nonzero_cands) if fracs_nonzero_cands else 0.0
    print(
        f"[Gate 4] ST Eviction Grad Check: imp_params_with_grad={nonzero_imp_params}/{total_imp_params}, "
        f"min_candidate_nonzero_grad_frac={min_cand_grad_frac:.2%}"
    )
    assert nonzero_imp_params == total_imp_params and min_cand_grad_frac > 0.90, "Importance / evicted candidate ST grad failed!"
    dcm_kv.zero_grad(set_to_none=True)

    # 5. Full-BPTT N=8, batch_size=2 VRAM check
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        squad_train = SquadMultiChunkSource(split="train", seed=42, max_chunk_words=160)
        sampler = Stage2EpisodeSampler(squad_train, split="train", seed=42)
        eps = [sampler.sample_squad_all_chunks(num_chunks=8, cf_prob=0.0) for _ in range(2)]
        mem = None
        for ci in range(8):
            texts = [ep.episode.chunks[ci] for ep in eps]
            batch_enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
            mem = dcm_kv.write_memory(batch_enc["input_ids"].to(device), batch_enc["attention_mask"].to(device), prev_memory=mem)
        # Simulate 8 QAs through student forward
        qa_q = [ep.episode.final_qas[k].question for ep in eps for k in range(4)]
        qa_enc = tokenizer([f"Question:\n{q}" for q in qa_q], return_tensors="pt", padding=True, truncation=True, max_length=128)
        idx_t = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=device, dtype=torch.long)
        from dcm.dynamic_lora import DynamicLayerState, DynamicMemoryState
        mem_qa = DynamicMemoryState(
            layers={
                n: DynamicLayerState(B=st.B.index_select(0, idx_t), A=st.A.index_select(0, idx_t))
                for n, st in mem.layers.items()
            }
        )
        out = dcm_kv.forward_student(qa_enc["input_ids"].to(device), qa_enc["attention_mask"].to(device), mem_qa, enable_static=False)
        out.sum().backward()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        print(f"[Gate 5] Full-BPTT N=8 (batch=2, 8 QAs) Peak VRAM = {peak_gb:.2f} GiB ({time.time() - t0:.1f}s)")
    print("ALL STAGE 2 GATE CHECKS PASSED.")


if __name__ == "__main__":
    main()
