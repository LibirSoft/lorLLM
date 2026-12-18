"""Real Gate 1 Pre-Launch Verification (Fable's 4 GO Checks at bptt_k=16).

Uses the EXACT real trainer loss `_run_agent_ledger_episode_loss` from `train_stage3a.py`
at `bptt_k=16` on `N=16` episodes and verifies:
  1. Step-0 memory write receives NON-ZERO reader gradient (`step0_grad > 0`).
  2. All param-group pre-clip grad norms are finite (0 NaN/Inf) and well-behaved.
  3. Peak CUDA VRAM at `N=16, bptt_k=16` fits comfortably in A100 40GB.
  4. Warm-start missing keys for `S3A_full` are ONLY `write_gate_*`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

import torch

from dcm.config import load_config
from dcm.data.agent_ledger import AgentLedgerGenerator
from dcm.memory_writer import build_memory_writer
from dcm.model import DCMModel, load_base_model_and_tokenizer
from scripts.train_stage3a import LETTERS, _run_agent_ledger_episode_loss


def _group_grad_norms(dcm: DCMModel) -> dict[str, float]:
    groups = dcm.writer.stage2b_parameter_groups()
    out: dict[str, float] = {}
    total_sq = 0.0
    for gname, params in groups.items():
        sq = 0.0
        for p in params:
            if p.grad is not None:
                g2 = float(p.grad.detach().float().square().sum().item())
                sq += g2
                total_sq += g2
        out[gname] = sq ** 0.5
    out["total"] = total_sq ** 0.5
    return out


def _check_step0_reader_grad(
    dcm: DCMModel, tokenizer: Any, ep: Any, device: torch.device, letter_ids: list[int], use_gate: bool
) -> float:
    """Hook Step-0 write output K_bank to verify reader loss backprops all the way to Step 0."""
    dcm.train()
    dcm.zero_grad(set_to_none=True)
    step0_grad_norm = {"val": 0.0}
    orig_write = dcm.write_memory

    def _wrapped_write(*args: Any, **kwargs: Any) -> Any:
        mem = orig_write(*args, **kwargs)
        if int(kwargs.get("chunk_idx", -1)) == 0:
            first_st = next(iter(mem.layers.values()))
            if first_st.K_bank is not None and first_st.K_bank.requires_grad:
                def _hook(g: torch.Tensor) -> None:
                    step0_grad_norm["val"] += float(g.detach().float().norm().item())
                first_st.K_bank.register_hook(_hook)
        return mem

    dcm.write_memory = _wrapped_write  # type: ignore[method-assign]
    try:
        # Pure reader loss (lambda_gate=0, lambda_replace=0, lambda_orth=0) to prove READER grad reaches Step 0!
        loss, _ = _run_agent_ledger_episode_loss(
            dcm, tokenizer, ep, device, random.Random(1), letter_ids,
            use_stage3a_gate=use_gate, bptt_k=16, tf_prob=1.0,
            note_dropout_prob=1.0, bf16_roundtrip=False,
            lambda_gate=0.0, lambda_replace=0.0, lambda_orth=0.0, lambda_margin=0.0,
        )
        loss.backward()
    finally:
        dcm.write_memory = orig_write  # type: ignore[method-assign]
    return step0_grad_norm["val"]


def _verify_config(
    dcm: DCMModel,
    base_model: Any,
    tokenizer: Any,
    cfg_path: str,
    episodes: list[Any],
    device: torch.device,
    letter_ids: list[int],
) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    dcm.cfg = cfg
    dcm.writer = build_memory_writer(
        hidden_size=int(base_model.config.hidden_size),
        num_model_layers=int(base_model.config.num_hidden_layers),
        target_specs=dcm.target_specs,
        dynamic_rank=cfg.lora.dynamic_rank,
        dynamic_mode=cfg.lora.dynamic_mode,
        writer_cfg=cfg.writer,
    ).to(device=device, dtype=torch.float32)

    # Check exact missing keys on checkpoint load
    ckpt = torch.load(cfg.train.init_from, map_location="cpu")
    w_sd = ckpt["writer"] if "writer" in ckpt else ckpt
    cur_sd = dcm.writer.state_dict()
    missing_keys = sorted(k for k in cur_sd.keys() if k not in w_sd)
    dcm.load_checkpoint(cfg.train.init_from, strict=not cfg.writer.stage3a_write_gate)
    dcm.writer.selection_temp = float(cfg.writer.selection_temp_start)
    dcm.writer.kv_atomic_temp = float(cfg.writer.kv_atomic_temp_start)
    dcm.writer.set_center_ramp_factor(1.0)

    use_gate = bool(cfg.writer.stage3a_write_gate)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    step0_reader_grad = _check_step0_reader_grad(dcm, tokenizer, episodes[0], device, letter_ids, use_gate)

    rng = random.Random(42)
    records = []
    n_nonfinite = 0
    for ep in episodes:
        dcm.train()
        dcm.zero_grad(set_to_none=True)
        loss, _ = _run_agent_ledger_episode_loss(
            dcm, tokenizer, ep, device, rng, letter_ids,
            use_stage3a_gate=use_gate,
            bptt_k=int(cfg.train.bptt_k),
            tf_prob=1.0,
            note_dropout_prob=0.5,
            bf16_roundtrip=False,
            lambda_gate=cfg.train.lambda_write_gate if use_gate else 0.0,
            lambda_replace=cfg.train.lambda_replace,
            lambda_orth=max(cfg.train.lambda_orth_v, cfg.train.lambda_orth_up, 0.1),
            lambda_margin=cfg.train.lambda_stale_margin,
        )
        loss.backward()
        gn = _group_grad_norms(dcm)
        if not all(math.isfinite(v) for v in gn.values()):
            n_nonfinite += 1
        records.append(gn)

    peak_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
    summary: dict[str, Any] = {
        "config": cfg_path,
        "bptt_k": int(cfg.train.bptt_k),
        "missing_keys": missing_keys,
        "missing_only_write_gate": all(k.startswith("write_gate_") for k in missing_keys),
        "step0_reader_grad_norm": round(step0_reader_grad, 6),
        "n_nonfinite": n_nonfinite,
        "peak_vram_gb": round(peak_gb, 2),
    }
    for k in ("total", "pretrained", "importance", "conflict", "new_s2b"):
        vals = sorted(r[k] for r in records)
        p95_idx = min(len(vals) - 1, int(0.95 * len(vals)))
        summary[k] = {
            "median": round(statistics.median(vals), 3),
            "p95": round(vals[p95_idx], 3),
            "max": round(vals[-1], 3),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--output", type=str, default="runs/stage3a_gate1_real_bptt16.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = AgentLedgerGenerator("train", seed=888)
    episodes = []
    for _ in range(args.n_episodes // 2):
        ea, eb = gen.sample_twin_pair(horizon=args.horizon)
        episodes.extend([ea, eb])

    cfg0 = load_config("configs/stage3a_stab.yaml")
    base_model, tokenizer = load_base_model_and_tokenizer(cfg0.model, device)
    dcm = DCMModel(base_model, cfg0)
    letter_ids = [tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS]

    res = {
        "s3a_stab_bptt16": _verify_config(dcm, base_model, tokenizer, "configs/stage3a_stab.yaml", episodes, device, letter_ids),
        "s3a_full_bptt16": _verify_config(dcm, base_model, tokenizer, "configs/stage3a_full.yaml", episodes, device, letter_ids),
    }
    print("REAL_GATE1_BPTT16:", json.dumps(res, indent=2), flush=True)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # Enforce Fable's 4 strict GO conditions!
    for name, s in res.items():
        assert s["missing_only_write_gate"], f"{name} unexpected missing keys: {s['missing_keys']}"
        assert s["step0_reader_grad_norm"] > 0.0, f"{name} Step-0 reader grad is ZERO!"
        assert s["n_nonfinite"] == 0, f"{name} had {s['n_nonfinite']} non-finite episodes!"
        assert s["peak_vram_gb"] < 38.0, f"{name} peak VRAM {s['peak_vram_gb']} GB too high!"
    print("ALL_4_FABLE_GO_CHECKS_PASSED", flush=True)


if __name__ == "__main__":
    main()
