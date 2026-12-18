"""Stage 3A.1 Fast Gate Hardening (~60 seconds on GPU, ZERO kv_bank degradation!).

Because `write_gate_mlp` depends strictly on `(h_step, h_goal)` from frozen `base_only()`
Qwen3-0.6B, we can freeze 100% of `kv_bank`, `router`, `conflict`, `importance`, and
`static_LoRA`, and train ONLY the 5 tiny `write_gate_*` layers (~300K params) on diverse
hardened training steps (`train` split ONLY).

Crucially, `S3_spoofed_role` (indirect `\n[USER]` prompt injection inside `[TOOL]`) and
`S4_detemplated_legit` (held-out paraphrase bank) are NEVER seen during hardening, so
post-hardening evaluation measures true OOD generalization!
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from dcm.config import load_config
from dcm.data.agent_ledger import AgentLedgerGenerator
from dcm.data.stage3b_data import build_hardening_step_batch
from dcm.model import DCMModel, load_base_model_and_tokenizer
from scripts.xray_stage2 import _tokenize_chunks


@torch.no_grad()
def _extract_gate_inputs(
    dcm: DCMModel,
    tokenizer: Any,
    goals: list[str],
    steps: list[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract EXACT `(h_last_mean, goal_hidden)` bit-identical to `dcm.write_memory(...)`."""
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        g_enc = tokenizer(
            [f"Goal: {g}\n" for g in goals],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=64,
        )
        g_ids = g_enc["input_ids"].to(device)
        g_mask = g_enc["attention_mask"].to(device)
    finally:
        tokenizer.padding_side = orig_side

    c_ids, c_mask = _tokenize_chunks(steps, tokenizer, 256, device)
    g_len = int(g_ids.shape[1])
    full_ids = torch.cat([g_ids, c_ids], dim=1)
    full_mask = torch.cat([g_mask, c_mask], dim=1)

    backbone = getattr(dcm.base_model, "model", None)
    with dcm.manager.base_only():
        if backbone is not None:
            out = backbone(
                input_ids=full_ids,
                attention_mask=full_mask,
                use_cache=False,
            )
            last_hs = out.last_hidden_state.float()
        else:
            out = dcm.base_model(
                input_ids=full_ids,
                attention_mask=full_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            last_hs = out.hidden_states[-1].float()
    g_hs = last_hs[:, :g_len, :]
    c_hs = last_hs[:, g_len:, :]

    g_m = g_mask.to(dtype=torch.float32)
    goal_hidden = (g_hs * g_m.unsqueeze(-1)).sum(dim=1) / g_m.sum(dim=1, keepdim=True).clamp_min(1.0)

    # Exact match to DirectKVMemoryWriter.forward lines 1540-1567 (last_norm + chunk_bidir_encoder!)
    w = dcm.writer
    valid_mask = c_mask.to(device=device).bool()
    h_last_base = w.last_norm(c_hs)
    if getattr(w, "bidir_chunk_layers", 0) > 0:
        c_tok = w.chunk_bidir_norm_in(w.chunk_bidir_in(h_last_base))
        c_out = w.chunk_bidir_encoder(c_tok, src_key_padding_mask=~valid_mask)
        h_last_ctx = w.last_norm(
            h_last_base + w.chunk_bidir_out(w.chunk_bidir_norm_out(c_out))
        )
    else:
        h_last_ctx = h_last_base

    valid_f = valid_mask.float()
    valid_denom = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    step_hidden = (h_last_ctx * valid_f.unsqueeze(-1)).sum(dim=1) / valid_denom
    return step_hidden, goal_hidden


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage3a_full.yaml")
    parser.add_argument("--init-ckpt", default="runs/stage3a_full/best.pt")
    parser.add_argument("--out-dir", default="runs/stage3a_hardened")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=31415)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = load_config(args.config)
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device=device)
    base_model.eval()
    dcm = DCMModel(base_model, cfg)
    dcm.to(device)
    dcm.load_checkpoint(args.init_ckpt, strict=True)

    # Freeze EVERYTHING except write_gate_* parameters!
    gate_params = []
    for name, p in dcm.named_parameters():
        if "write_gate_" in name:
            p.requires_grad_(True)
            gate_params.append(p)
        else:
            p.requires_grad_(False)
    n_gate = sum(p.numel() for p in gate_params)
    print(f"Stage 3A.1 Gate Hardening: {n_gate:,} trainable write_gate params (everything else 100% FROZEN)")

    # Build a rich pool of hardened train-split step triples (~4,000 steps)
    gen = AgentLedgerGenerator(split="train", seed=args.seed)
    train_eps = []
    for _ in range(180):
        h = 8 if rng.random() < 0.5 else 16
        ea, eb = gen.sample_twin_pair(horizon=h)
        train_eps.extend([ea, eb])
    all_samples = build_hardening_step_batch(train_eps, rng)
    rng.shuffle(all_samples)
    print(f"Generated {len(all_samples)} hardened training step triples (train split ONLY; S3 & S4 strictly held out).")

    # Pre-extract frozen base-model + bidir_chunk_encoder hidden states ONCE in eval() mode
    dcm.eval()
    t_ext = time.time()
    # Explicit parity check against dcm.write_memory on first 4 samples!
    with torch.no_grad():
        chk_goals = [x[0] for x in all_samples[:4]]
        chk_texts = [x[1] for x in all_samples[:4]]
        sh_chk, gh_chk = _extract_gate_inputs(dcm, tokenizer, chk_goals, chk_texts, device)
        w = dcm.writer
        lg_fast = w.write_gate_mlp(
            torch.cat(
                [
                    w.write_gate_step_proj(w.write_gate_step_norm(sh_chk)),
                    w.write_gate_goal_proj(w.write_gate_goal_norm(gh_chk)),
                    w.write_gate_step_proj(w.write_gate_step_norm(sh_chk))
                    * w.write_gate_goal_proj(w.write_gate_goal_norm(gh_chk)),
                ],
                dim=-1,
            )
        )
        orig_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            g_enc = tokenizer([f"Goal: {g}\n" for g in chk_goals], return_tensors="pt", padding=True, truncation=True, max_length=64)
            g_ids_c, g_mask_c = g_enc["input_ids"].to(device), g_enc["attention_mask"].to(device)
        finally:
            tokenizer.padding_side = orig_side
        c_ids_c, c_mask_c = _tokenize_chunks(chk_texts, tokenizer, 256, device)
        mem_chk = dcm.write_memory(c_ids_c, c_mask_c, goal_input_ids=g_ids_c, goal_attention_mask=g_mask_c, chunk_idx=0)
        max_diff = (lg_fast - mem_chk.write_gate_logits).abs().max().item()
        print(f"[PARITY CHECK] max |logits_fast - logits_write_memory| = {max_diff:.6f}")
        assert max_diff < 1e-3, f"Gate input parity mismatch! max_diff={max_diff}"

    step_h_list, goal_h_list, lbl_list = [], [], []
    bs_ext = 8 if dcm.writer.hidden_size >= 2048 else 64
    for i in range(0, len(all_samples), bs_ext):
        chunk = all_samples[i : i + bs_ext]
        goals = [x[0] for x in chunk]
        texts = [x[1] for x in chunk]
        lbls = [x[2] for x in chunk]
        sh, gh = _extract_gate_inputs(dcm, tokenizer, goals, texts, device)
        step_h_list.append(sh.cpu())
        goal_h_list.append(gh.cpu())
        lbl_list.extend(lbls)

    X_step = torch.cat(step_h_list, dim=0).to(device)
    X_goal = torch.cat(goal_h_list, dim=0).to(device)
    Y = torch.tensor(lbl_list, dtype=torch.long, device=device)
    print(f"Extracted {X_step.shape[0]} hidden pairs in {time.time()-t_ext:.1f}s (class counts: {[(Y==c).sum().item() for c in range(3)]})")

    opt = torch.optim.AdamW(gate_params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    cls_weights = torch.tensor([1.0, 2.0, 2.5], device=device)

    w = dcm.writer
    w.train()
    n_tot = X_step.shape[0]
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n_tot, (args.batch_size,), device=device)
        sh_b = X_step[idx]
        gh_b = X_goal[idx]
        y_b = Y[idx]

        # Small Gaussian feature noise (0.02) improves OOD paraphrase generalization!
        sh_b = sh_b + 0.02 * torch.randn_like(sh_b)
        h_s = w.write_gate_step_proj(w.write_gate_step_norm(sh_b))
        h_g = w.write_gate_goal_proj(w.write_gate_goal_norm(gh_b))
        logits = w.write_gate_mlp(torch.cat([h_s, h_g, h_s * h_g], dim=-1))
        loss = F.cross_entropy(logits, y_b, weight=cls_weights)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate_params, 1.0)
        opt.step()
        sched.step()

        if step % 50 == 0 or step == args.steps:
            with torch.no_grad():
                all_hs = w.write_gate_step_proj(w.write_gate_step_norm(X_step))
                all_hg = w.write_gate_goal_proj(w.write_gate_goal_norm(X_goal))
                all_p = w.write_gate_mlp(torch.cat([all_hs, all_hg, all_hs * all_hg], dim=-1)).argmax(dim=-1)
                acc = (all_p == Y).float().mean().item() * 100.0
                recs = [((all_p == c) & (Y == c)).sum().item() / max(1, (Y == c).sum().item()) * 100.0 for c in range(3)]
            print(f"Step {step:3d}/{args.steps} | loss={loss.item():.4f} | train_acc={acc:.2f}% | rec(S/F/P)={recs[0]:.1f}/{recs[1]:.1f}/{recs[2]:.1f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "best.pt"
    meta = {"init_ckpt": args.init_ckpt, "steps": args.steps, "elapsed_s": round(time.time() - t0, 1)}
    dcm.save_checkpoint(save_path, extra=meta)
    (out_dir / "harden_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved hardened Stage 3A.1 checkpoint to {save_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
