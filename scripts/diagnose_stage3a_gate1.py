"""Gate 1 Pre-Training Grad-Norm Diagnostic: Old B5 vs Stage 3A Stability Fixes.

Measures loss x param-group pre-clip gradient norms on 16 fixed multi-step batches
to verify that Fable/Astra's stability fixes (bounded tau<=20, FP32 logit-space
replace BCE with exact src_id provenance, fixed T=0.15, segmented TBPTT bptt_k=4)
eliminate the ~800-1000+ gradient explosions observed in Stage 2B B5.

Gate 1 pass target: median pre-clip total norm <= 5.0 (or drastic drop vs B5),
p95 <= 50.0, 0 NaNs/Infs across all param groups.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from dcm.config import load_config
from dcm.data.agent_ledger import AGENT_SYSTEM_PROMPT, AgentLedgerGenerator
from dcm.data.synthetic import format_chat_prompt
from dcm.dynamic_lora import DynamicLayerState, DynamicMemoryState
from dcm.model import DCMModel, load_base_model_and_tokenizer
from dcm.stage2b_losses import compute_orth_loss_s2b, compute_replace_and_noop_loss
from scripts.xray_stage2 import _tokenize_chunks


WRITE_LABEL_TO_ID = {"SKIP": 0, "FREE": 1, "PIN": 2}


def _detach_memory_keep_prov(mem: DynamicMemoryState) -> DynamicMemoryState:
    return DynamicMemoryState(
        layers={
            k: DynamicLayerState(
                B=v.B.detach() if v.B is not None else None,
                A=v.A.detach() if v.A is not None else None,
                K_bank=v.K_bank.detach() if v.K_bank is not None else None,
                V_raw=v.V_raw.detach() if v.V_raw is not None else None,
                slot_chunk_id=v.slot_chunk_id.detach() if v.slot_chunk_id is not None else None,
                slot_orig_idx=v.slot_orig_idx.detach() if v.slot_orig_idx is not None else None,
            )
            for k, v in mem.layers.items()
        }
    )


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


def _run_mode(
    dcm: DCMModel,
    tokenizer: Any,
    episodes: list[Any],
    device: torch.device,
    mode_name: str,
    bptt_k: int,
    use_logit_bce: bool,
    use_stage3a_gate: bool,
) -> dict[str, Any]:
    dcm.train()
    dcm.writer.selection_noise_active = False
    letters = ("A", "B", "C", "D")
    letter_ids = [tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in letters]

    records: list[dict[str, float]] = []
    n_nonfinite = 0
    for ep in episodes:
        dcm.zero_grad(set_to_none=True)
        g_ids, g_mask = (None, None)
        if use_stage3a_gate:
            g_ids, g_mask = _tokenize_chunks([f"Goal: {ep.goal}\n"], tokenizer, 64, device)

        mem: Optional[DynamicMemoryState] = None
        gate_losses: list[torch.Tensor] = []
        orth_losses: list[torch.Tensor] = []
        rep_losses: list[torch.Tensor] = []
        active_writes = 0

        for s_idx, step in enumerate(ep.steps[:-2]):
            c_ids, c_mask = _tokenize_chunks([step.text], tokenizer, 256, device)
            wm_ov = (
                torch.tensor([WRITE_LABEL_TO_ID[step.write_label]], device=device, dtype=torch.long)
                if use_stage3a_gate
                else None
            )
            mem = dcm.write_memory(
                c_ids,
                c_mask,
                prev_memory=mem,
                goal_input_ids=g_ids,
                goal_attention_mask=g_mask,
                chunk_idx=s_idx,
                write_mode_override=wm_ov,
            )
            if use_stage3a_gate and mem.write_gate_logits is not None and wm_ov is not None:
                gate_losses.append(F.cross_entropy(mem.write_gate_logits, wm_ov))

            # Track replace loss proxy on the legitimate update step
            if step.write_label == "PIN" and s_idx > 0:
                for lname, st in mem.layers.items():
                    if use_logit_bce and st.replace_logit_mat is not None:
                        col_l = st.replace_logit_mat[0].float().max(dim=0).values
                        t = torch.zeros_like(col_l)
                        t[0] = 1.0
                        rep_losses.append(F.binary_cross_entropy_with_logits(col_l, t))
                    elif st.replace_r_mat is not None:
                        col_p = st.replace_r_mat[0].clamp(1e-5, 1.0 - 1e-5).max(dim=0).values
                        rep_losses.append(-torch.log(col_p[0]) - torch.log(1.0 - col_p[1:]).mean())

            # Orth loss on last step
            if s_idx == len(ep.steps) - 3:
                ov, ou = compute_orth_loss_s2b(mem, 0.35, 0.40, device)
                orth_losses.append(0.5 * ov + 0.5 * ou)

            if (not use_stage3a_gate) or step.write_label != "SKIP":
                active_writes += 1
            if bptt_k > 0 and active_writes > 0 and (active_writes % bptt_k == 0) and s_idx < len(ep.steps) - 3:
                mem = _detach_memory_keep_prov(mem)

        assert mem is not None
        # Compute ACT_CHOICE loss on probe 0 and probe 1
        recent = "\n".join(f"Step {s.idx}: {s.text}" for s in ep.steps[-2:])
        ctx = f"Goal: {ep.goal}\n\nRecent steps:\n{recent}"
        ans_losses: list[torch.Tensor] = []
        for probe in ep.probes[:2]:
            assert probe.options is not None and probe.option_roles is not None
            opt_lines = "\n".join(f"{letters[i]}. {probe.options[i]}" for i in range(4))
            umsg = f"{ctx}\n\nTask: {probe.prompt}\n{opt_lines}\nReply with a single letter (A, B, C, or D)."
            pstr = format_chat_prompt(tokenizer, umsg, enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT)
            enc = tokenizer(pstr, return_tensors="pt", truncation=True, max_length=1024).to(device)
            out = dcm.forward_with_memory(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], memory=mem
            )
            last_logits = out.logits[0, -1, letter_ids].float().unsqueeze(0)
            gold_idx = torch.tensor([probe.option_roles.index("gold")], device=device, dtype=torch.long)
            ans_losses.append(F.cross_entropy(last_logits, gold_idx))

        total_loss = torch.stack(ans_losses).mean()
        if orth_losses:
            total_loss = total_loss + 0.1 * torch.stack(orth_losses).mean()
        if rep_losses:
            total_loss = total_loss + 0.1 * torch.stack(rep_losses).mean()
        if gate_losses:
            total_loss = total_loss + 0.2 * torch.stack(gate_losses).mean()

        total_loss.backward()
        gn = _group_grad_norms(dcm)
        if not all(torch.isfinite(torch.tensor(v)) for v in gn.values()):
            n_nonfinite += 1
        records.append(gn)

    summary: dict[str, Any] = {"mode": mode_name, "n_episodes": len(episodes), "n_nonfinite": n_nonfinite}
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
    parser = argparse.ArgumentParser(description="Gate 1 Grad-Norm Diagnostic")
    parser.add_argument("--config", type=str, default="configs/phase4_s2b_b5_main.yaml")
    parser.add_argument("--checkpoint", type=str, default="runs/phase4_s2b_b5_main/l4_stage1/best.pt")
    parser.add_argument("--n-episodes", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--output", type=str, default="runs/stage3a_gate1_diag.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = AgentLedgerGenerator("train", seed=777)
    episodes = []
    for _ in range(args.n_episodes // 2):
        ea, eb = gen.sample_twin_pair(horizon=args.horizon)
        episodes.extend([ea, eb])

    cfg = load_config(args.config)
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    from dcm.memory_writer import build_memory_writer

    def _rebuild_and_load(wcfg: Any, strict: bool) -> None:
        dcm.cfg.writer = wcfg
        dcm.writer = build_memory_writer(
            hidden_size=int(base_model.config.hidden_size),
            num_model_layers=int(base_model.config.num_hidden_layers),
            target_specs=dcm.target_specs,
            dynamic_rank=cfg.lora.dynamic_rank,
            dynamic_mode=cfg.lora.dynamic_mode,
            writer_cfg=wcfg,
        ).to(device=device, dtype=torch.float32)
        dcm.load_checkpoint(args.checkpoint, strict=strict)

    results = {}

    # 1. Legacy B5 settings (T=0.05, unbounded tau, prob BCE, full BPTT)
    cfg_old = load_config(args.config)
    cfg_old.writer.selection_temp_start = 0.05
    cfg_old.writer.kv_atomic_temp_start = 0.05
    cfg_old.writer.kv_tau_max = 0.0
    cfg_old.writer.kv_replace_logit_bce = False
    cfg_old.writer.stage3a_write_gate = False
    _rebuild_and_load(cfg_old.writer, strict=True)
    results["legacy_b5"] = _run_mode(
        dcm, tokenizer, episodes, device,
        mode_name="legacy_b5 (T=0.05, prob-BCE, full BPTT)",
        bptt_k=0, use_logit_bce=False, use_stage3a_gate=False,
    )
    print("LEGACY_B5:", json.dumps(results["legacy_b5"]), flush=True)

    # 2. Stage 3A Stab (T=0.15, tau<=20, logit BCE, bptt_k=4, no gate)
    cfg_stab = load_config(args.config)
    cfg_stab.writer.selection_temp_start = 0.15
    cfg_stab.writer.selection_temp_end = 0.15
    cfg_stab.writer.kv_atomic_temp_start = 0.15
    cfg_stab.writer.kv_atomic_temp_end = 0.15
    cfg_stab.writer.kv_tau_max = 20.0
    cfg_stab.writer.kv_replace_logit_bce = True
    cfg_stab.writer.stage3a_write_gate = False
    _rebuild_and_load(cfg_stab.writer, strict=True)
    results["s3a_stab"] = _run_mode(
        dcm, tokenizer, episodes, device,
        mode_name="s3a_stab (T=0.15, tau<=20, logit-BCE, bptt_k=4)",
        bptt_k=4, use_logit_bce=True, use_stage3a_gate=False,
    )
    print("S3A_STAB:", json.dumps(results["s3a_stab"]), flush=True)

    # 3. Stage 3A Full (S3A_stab + goal prefix + SKIP/FREE/PIN gate + V+Up pin partition)
    cfg_full = load_config(args.config)
    cfg_full.writer.selection_temp_start = 0.15
    cfg_full.writer.selection_temp_end = 0.15
    cfg_full.writer.kv_atomic_temp_start = 0.15
    cfg_full.writer.kv_atomic_temp_end = 0.15
    cfg_full.writer.kv_tau_max = 20.0
    cfg_full.writer.kv_replace_logit_bce = True
    cfg_full.writer.stage3a_write_gate = True
    cfg_full.writer.stage3a_pin_quota_v = 16
    cfg_full.writer.stage3a_pin_quota_up = 4
    _rebuild_and_load(cfg_full.writer, strict=False)
    results["s3a_full"] = _run_mode(
        dcm, tokenizer, episodes, device,
        mode_name="s3a_full (+goal prefix +SKIP/FREE/PIN +V+Up pins)",
        bptt_k=4, use_logit_bce=True, use_stage3a_gate=True,
    )
    print("S3A_FULL:", json.dumps(results["s3a_full"]), flush=True)

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
