"""6-Probe Diagnostic Suite for Phase 2 Recurrent DCM checkpoints."""

from __future__ import annotations

import argparse
from collections import defaultdict
import random
import re
from typing import Any

import torch
import torch.nn.functional as F

from dcm.config import load_config
from dcm.data.multi_chunk import DCMMultiChunkCollator, generate_multi_chunk_episodes
from dcm.data.synthetic import _make_distractors, normalize_answer
from dcm.model import DCMModel, load_base_model_and_tokenizer

_PIN_RE = re.compile(r"\b\d{6}\b")
_CODE_RE = re.compile(r"\b[A-Z]{2}-\d{4}[A-Z]\b")
_CITY_COMPOUND_SUFFIXES = (
    "burg", "rock", "bank", "ville", "vale", "wood", "ton", "town", "port",
    "view", "well", "ford", "bridge", "dale", "crest", "bay", "brook",
    "stead", "wick", "worth", "stone", "watch", "haven", "hollow", "ridge",
    "catchen",
)


def _classify_attr(question: str, gold: str) -> str:
    if _PIN_RE.fullmatch(gold.strip()) or "PIN" in question:
        return "pin"
    if _CODE_RE.fullmatch(gold.strip()) or "code" in question.lower() or "master key" in question.lower():
        return "code"
    return "city"


def _quantiles(vals: list[float]) -> tuple[float, float, float]:
    if not vals:
        return 0.0, 0.0, 0.0
    t = torch.tensor(vals, dtype=torch.float32)
    q = torch.quantile(t, torch.tensor([0.1, 0.5, 0.9]))
    return float(q[0].item()), float(q[1].item()), float(q[2].item())


@torch.no_grad()
def run_diagnostic_horizon(
    dcm: DCMModel,
    tokenizer: Any,
    cfg: Any,
    split: str,
    num_chunks: int,
    num_episodes: int,
    batch_size: int,
    benchmark_version: str,
    device: torch.device,
) -> None:
    episodes = generate_multi_chunk_episodes(
        split=split,
        num_episodes=num_episodes,
        num_chunks=num_chunks,
        seed=cfg.data.seed,
        intermediate_eval_chunk=cfg.train.intermediate_eval_chunk or 2,
        distractors_per_chunk=cfg.data.distractor_sentences,
        benchmark_version=benchmark_version,
    )
    collator = DCMMultiChunkCollator(
        tokenizer=tokenizer,
        max_chunk_tokens=cfg.data.max_chunk_tokens,
        max_query_tokens=cfg.data.max_query_tokens,
        max_teacher_tokens=cfg.data.max_episode_teacher_tokens,
        enable_thinking=cfg.model.enable_thinking,
    )

    attr_task_counts: dict[tuple[str, str], int] = defaultdict(int)
    attr_task_hits = {m: defaultdict(int) for m in ("teacher", "dcm")}
    alias_denom = defaultdict(int)
    alias_hits = {m: defaultdict(int) for m in ("teacher", "dcm")}
    city_wrong_total = 0
    city_synth_hits = 0

    solo_counts: dict[str, int] = defaultdict(int)
    solo_hits = {m: defaultdict(int) for m in ("solo", "full")}

    age_hist: dict[int, int] = defaultdict(int)
    total_active_slots = 0
    cos_samples: list[float] = []
    cond_samples: list[float] = []
    ebank_upd_means: list[float] = []
    ebank_upd_maxs: list[float] = []

    for start in range(0, len(episodes), batch_size):
        batch_eps = episodes[start : start + batch_size]
        batch = collator(batch_eps)
        bsz = len(batch_eps)
        q_per_ep = batch["final_q_per_ep"]
        final = batch["final"]

        mem = None
        for t in range(num_chunks):
            c_ids = batch["chunk_input_ids"][t].to(device)
            c_mask = batch["chunk_attention_mask"][t].to(device)
            prev_mem = mem
            mem = dcm.write_memory(c_ids, c_mask, prev_memory=prev_mem)
            if prev_mem is not None and t >= max(1, num_chunks // 2):
                # Track exact surviving slots from prev_mem -> mem by matching unit K_bank rows.
                sp_name = dcm.target_specs[len(dcm.target_specs) // 2].name
                st_prev = prev_mem.layers[sp_name]
                st_cur = mem.layers[sp_name]
                if st_prev.K_bank is not None and st_cur.K_bank is not None and st_prev.usage is not None and st_cur.usage is not None:
                    sim_surv = torch.matmul(st_cur.K_bank.float(), st_prev.K_bank.float().transpose(-1, -2))
                    max_sim, match_i = sim_surv.max(dim=-1)
                    u_matched = torch.gather(st_prev.usage.float(), 1, match_i)
                    valid_old = (max_sim > 0.9999) & (u_matched > 0.1)
                    if bool(valid_old.any().item()):
                        drop = ((u_matched - st_cur.usage.float()).clamp_min(0.0) / u_matched.clamp_min(1e-4))[valid_old]
                        ebank_upd_means.append(float(drop.mean().item()))
                        ebank_upd_maxs.append(float(drop.max().item()))

        assert mem is not None
        # Solo last-chunk memory for Probe 2 (recent_recall isolation)
        mem_solo = dcm.write_memory(
            batch["chunk_input_ids"][-1].to(device),
            batch["chunk_attention_mask"][-1].to(device),
            prev_memory=None,
        )

        # Probe 4 & 5: surviving slot age histogram + K_bank cosine & Gram cond
        for name, st in mem.layers.items():
            if st.usage is None or st.age is None or st.K_bank is None:
                continue
            active_mask = st.usage > 0.05
            total_active_slots += int(active_mask.sum().item())
            ages = st.age[active_mask].round().long().tolist()
            for a_val in ages:
                age_hist[a_val] += 1

        sample_names = [sp.name for sp in (dcm.target_specs[0], dcm.target_specs[len(dcm.target_specs) // 2], dcm.target_specs[-1])]
        for s_name in sample_names:
            st = mem.layers[s_name]
            if st.K_bank is None or st.usage is None:
                continue
            for b_i in range(bsz):
                act = st.usage[b_i] > 0.05
                if int(act.sum().item()) < 2:
                    continue
                k_act = st.K_bank[b_i, act].float()
                gram = torch.matmul(k_act, k_act.transpose(-1, -2))
                r_a = gram.shape[0]
                off = ~torch.eye(r_a, device=gram.device, dtype=torch.bool)
                cos_samples.extend(gram[off].abs().detach().cpu().tolist())
                u_diag = st.usage[b_i, act].float().unsqueeze(-1)
                mat = u_diag * gram + 0.1 * torch.eye(r_a, device=gram.device)
                try:
                    cond = float(torch.linalg.cond(mat.cpu()).item())
                    cond_samples.append(cond)
                except RuntimeError:
                    pass

        t_gen = dcm.generate_with_memory(
            final["teacher_gen_input_ids"].to(device),
            final["teacher_gen_attention_mask"].to(device),
            None,
            max_new_tokens=cfg.train.max_new_tokens,
            enable_static=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        d_gen = dcm.generate_with_memory(
            final["student_gen_input_ids"].to(device),
            final["student_gen_attention_mask"].to(device),
            mem.repeat_interleave(q_per_ep),
            max_new_tokens=cfg.train.max_new_tokens,
            enable_static=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        solo_gen = dcm.generate_with_memory(
            final["student_gen_input_ids"].to(device),
            final["student_gen_attention_mask"].to(device),
            mem_solo.repeat_interleave(q_per_ep),
            max_new_tokens=cfg.train.max_new_tokens,
            enable_static=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

        ep_pins_codes: list[tuple[set[str], set[str]]] = []
        for ep in batch_eps:
            full_ctx = "\n".join(ep.chunks)
            ep_pins_codes.append((set(_PIN_RE.findall(full_ctx)), set(_CODE_RE.findall(full_ctx))))

        for i, (gold, task) in enumerate(zip(final["answer_texts"], final["task_types"])):
            ep_idx = i // q_per_ep
            ep_pins, ep_codes = ep_pins_codes[ep_idx]
            question = batch_eps[ep_idx].final_qas[i % q_per_ep].question
            attr = _classify_attr(question, gold)
            g_norm = normalize_answer(gold)

            t_txt = tokenizer.decode(t_gen[i], skip_special_tokens=True).strip()
            d_txt = tokenizer.decode(d_gen[i], skip_special_tokens=True).strip()
            s_txt = tokenizer.decode(solo_gen[i], skip_special_tokens=True).strip()
            t_norm = normalize_answer(t_txt)
            d_norm = normalize_answer(d_txt)
            s_norm = normalize_answer(s_txt)

            attr_task_counts[(attr, task)] += 1
            if t_norm == g_norm:
                attr_task_hits["teacher"][(attr, task)] += 1
            elif attr in {"pin", "code"}:
                alias_denom[("teacher", attr)] += 1
                pool_vals = ep_pins if attr == "pin" else ep_codes
                if t_txt in pool_vals:
                    alias_hits["teacher"][attr] += 1

            if d_norm == g_norm:
                attr_task_hits["dcm"][(attr, task)] += 1
            else:
                if attr in {"pin", "code"}:
                    alias_denom[("dcm", attr)] += 1
                    pool_vals = ep_pins if attr == "pin" else ep_codes
                    if d_txt in pool_vals:
                        alias_hits["dcm"][attr] += 1
                elif attr == "city":
                    city_wrong_total += 1
                    low = d_txt.lower()
                    if any(low.endswith(sfx) for sfx in _CITY_COMPOUND_SUFFIXES):
                        city_synth_hits += 1

            if task == "recent_recall":
                solo_counts[attr] += 1
                if d_norm == g_norm:
                    solo_hits["full"][attr] += 1
                if s_norm == g_norm:
                    solo_hits["solo"][attr] += 1

    print(f"\n================ DIAGNOSTIC (`{split}`, {benchmark_version}, N={num_chunks}) ================")
    print("\n### Probe 1: Attribute x Task EM (Teacher vs DCM)")
    tasks = ("early_recall", "mid_recall", "recent_recall", "cross_chunk_update", "cross_chunk_multihop")
    print("| Attr | " + " | ".join(f"{t} (T/D)" for t in tasks) + " |")
    print("|---|" + "|".join("---:" for _ in tasks) + "|")
    for attr in ("pin", "code", "city"):
        row_cells = []
        for task in tasks:
            cnt = attr_task_counts[(attr, task)]
            if cnt == 0:
                row_cells.append("n/a")
            else:
                tp = attr_task_hits["teacher"][(attr, task)] / cnt * 100
                dp = attr_task_hits["dcm"][(attr, task)] / cnt * 100
                row_cells.append(f"{tp:.0f}%/{dp:.0f}% ({cnt})")
        print(f"| {attr} | " + " | ".join(row_cells) + " |")

    for attr in ("pin", "code"):
        td = alias_denom[("teacher", attr)]
        dd = alias_denom[("dcm", attr)]
        print(
            f"- Wrong-Entity Aliasing ({attr}): "
            f"Teacher {alias_hits['teacher'][attr]}/{td} ({alias_hits['teacher'][attr]/max(1,td)*100:.1f}%) | "
            f"DCM {alias_hits['dcm'][attr]}/{dd} ({alias_hits['dcm'][attr]/max(1,dd)*100:.1f}%)"
        )
    print(
        f"- Wrong City Predictions Matching Synthetic Compounds: "
        f"{city_synth_hits}/{city_wrong_total} ({city_synth_hits/max(1,city_wrong_total)*100:.1f}%)"
    )

    print("\n### Probe 2: Solo-Chunk Isolation (`M_solo` vs `M_N` on `recent_recall`)")
    for attr in ("pin", "code", "city"):
        cnt = solo_counts[attr]
        if cnt > 0:
            print(
                f"  - {attr} ({cnt}): M_solo={solo_hits['solo'][attr]/cnt*100:.1f}% vs M_{num_chunks}={solo_hits['full'][attr]/cnt*100:.1f}%"
            )

    print("\n### Probe 4: Surviving Active Slot Age Histogram (`usage > 0.05`)")
    age_str = " | ".join(
        f"age={a}: {age_hist[a]/max(1,total_active_slots)*100:.1f}%"
        for a in sorted(age_hist.keys())
    )
    print(f"  {age_str}")

    c10, c50, c90 = _quantiles(cos_samples)
    _, cond50, cond90 = _quantiles(cond_samples)
    print("\n### Probe 5: `K_bank` Cosine Cone & Gram Conditioning")
    print(f"  - Active |cos(K_i, K_j)| p10/p50/p90: {c10:.3f} / {c50:.3f} / {c90:.3f}")
    print(f"  - Gram cond(D*G + 0.1*I) p50 / p90: {cond50:.2f} / {cond90:.2f}")

    # Pure distractor vs fact chunk write gates
    fact_w: list[float] = []
    dist_w: list[float] = []
    rng = random.Random(cfg.data.seed + 999)
    hooks: list[Any] = []
    captured_w: list[torch.Tensor] = []
    for gate in dcm.writer.b_gates.values():
        hooks.append(gate.register_forward_hook(lambda _m, _i, out: captured_w.append(torch.sigmoid(out.detach()))))
    try:
        for i in range(min(4, len(episodes))):
            c_txt = episodes[i].chunks[0]
            enc = tokenizer(c_txt, return_tensors="pt", truncation=True, max_length=cfg.data.max_chunk_tokens)
            captured_w.clear()
            dcm.write_memory(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            if captured_w:
                fact_w.extend(torch.cat(captured_w, dim=0).flatten().cpu().tolist())

            d_txt = " ".join(_make_distractors(rng, 5))
            d_enc = tokenizer(d_txt, return_tensors="pt", truncation=True, max_length=cfg.data.max_chunk_tokens)
            captured_w.clear()
            dcm.write_memory(d_enc["input_ids"].to(device), d_enc["attention_mask"].to(device))
            if captured_w:
                dist_w.extend(torch.cat(captured_w, dim=0).flatten().cpu().tolist())
    finally:
        for h in hooks:
            h.remove()

    f10, f50, f90 = _quantiles(fact_w)
    d10, d50, d90 = _quantiles(dist_w)
    print(f"  - Fact-chunk w_raw p10/p50/p90: {f10:.3f} / {f50:.3f} / {f90:.3f}")
    print(f"  - Pure-distractor w_raw p10/p50/p90: {d10:.3f} / {d50:.3f} / {d90:.3f}")

    if ebank_upd_means:
        print("\n### Probe 6: Erasure Drop Stats & Learned Parameters")
        print(
            f"  - Active slot usage drop on later chunks: mean={sum(ebank_upd_means)/len(ebank_upd_means):.3f}, "
            f"max={max(ebank_upd_maxs):.3f}"
        )


@torch.no_grad()
def run_probe3_two_update_counterfactual(
    dcm: DCMModel,
    tokenizer: Any,
    cfg: Any,
    split: str,
    num_episodes: int,
    batch_size: int,
    device: torch.device,
) -> None:
    """Compare single-update v2 episodes vs competing 2-update v3 counterfactuals at N=4."""
    print("\n### Probe 3: Single-Update (`v2`) vs Competing 2-Update (`v3`) Counterfactual (`N=4`)")
    collator = DCMMultiChunkCollator(
        tokenizer=tokenizer,
        max_chunk_tokens=cfg.data.max_chunk_tokens,
        max_query_tokens=cfg.data.max_query_tokens,
        max_teacher_tokens=cfg.data.max_episode_teacher_tokens,
        enable_thinking=cfg.model.enable_thinking,
    )
    for b_ver in ("v2", "v3"):
        eps = generate_multi_chunk_episodes(
            split=split,
            num_episodes=num_episodes,
            num_chunks=4,
            seed=cfg.data.seed,
            intermediate_eval_chunk=cfg.train.intermediate_eval_chunk or 2,
            distractors_per_chunk=cfg.data.distractor_sentences,
            benchmark_version=b_ver,
        )
        upd_cnt = defaultdict(int)
        upd_hit = defaultdict(int)
        for start in range(0, len(eps), batch_size):
            b_eps = eps[start : start + batch_size]
            batch = collator(b_eps)
            q_per_ep = batch["final_q_per_ep"]
            final = batch["final"]
            mem = None
            for t in range(4):
                mem = dcm.write_memory(
                    batch["chunk_input_ids"][t].to(device),
                    batch["chunk_attention_mask"][t].to(device),
                    prev_memory=mem,
                )
            d_gen = dcm.generate_with_memory(
                final["student_gen_input_ids"].to(device),
                final["student_gen_attention_mask"].to(device),
                mem.repeat_interleave(q_per_ep),
                max_new_tokens=cfg.train.max_new_tokens,
                enable_static=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            for i, (gold, task) in enumerate(zip(final["answer_texts"], final["task_types"])):
                if task != "cross_chunk_update":
                    continue
                ep_idx = i // q_per_ep
                q_txt = b_eps[ep_idx].final_qas[i % q_per_ep].question
                attr = _classify_attr(q_txt, gold)
                d_txt = tokenizer.decode(d_gen[i], skip_special_tokens=True)
                upd_cnt["all"] += 1
                upd_cnt[attr] += 1
                if normalize_answer(d_txt) == normalize_answer(gold):
                    upd_hit["all"] += 1
                    upd_hit[attr] += 1
        print(
            f"  - benchmark={b_ver}: upd_all={upd_hit['all']}/{upd_cnt['all']} ({upd_hit['all']/max(1,upd_cnt['all'])*100:.1f}%) | "
            f"code={upd_hit['code']}/{upd_cnt['code']} ({upd_hit['code']/max(1,upd_cnt['code'])*100:.1f}%) | "
            f"city={upd_hit['city']}/{upd_cnt['city']} ({upd_hit['city']/max(1,upd_cnt['city'])*100:.1f}%)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-probe Phase 2 DCM diagnostic")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--num-episodes", type=int, default=40)
    parser.add_argument("--eval-chunks", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--benchmark-version", type=str, default=None, choices=["v2", "v3"])
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    bench_ver = args.benchmark_version or cfg.data.benchmark_version
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    extra = dcm.load_checkpoint(args.checkpoint, strict=True)
    dcm.eval()
    print(f"[Diag Phase 2] Loaded {args.checkpoint} (step={extra.get('step', '?')})")

    if hasattr(dcm.writer, "erase_theta_logits") and dcm.writer.erase_theta_logits:
        th_vals = [torch.sigmoid(p.detach()).mean().item() for p in dcm.writer.erase_theta_logits.values()]
        tau_vals = [(F.softplus(p.detach()) + 1.0).mean().item() for p in dcm.writer.erase_tau_logits.values()]
        ridge_floor = float(getattr(dcm.writer, "key_ridge_floor", 0.02))
        r_vals = [(F.softplus(p.detach()) + ridge_floor).mean().item() for p in dcm.writer.key_ridge_logits.values()]
        s_vals = [torch.exp(p.detach()).mean().item() for p in dcm.writer.key_log_scales.values()]
        print(
            f"[Learned Params] theta={sum(th_vals)/len(th_vals):.4f} | tau={sum(tau_vals)/len(tau_vals):.2f} | "
            f"ridge={sum(r_vals)/len(r_vals):.4f} | scale={sum(s_vals)/len(s_vals):.4f}"
        )

    for n_chunks in args.eval_chunks:
        run_diagnostic_horizon(
            dcm=dcm,
            tokenizer=tokenizer,
            cfg=cfg,
            split=args.split,
            num_chunks=n_chunks,
            num_episodes=args.num_episodes,
            batch_size=args.batch_size,
            benchmark_version=bench_ver,
            device=device,
        )

    run_probe3_two_update_counterfactual(
        dcm=dcm,
        tokenizer=tokenizer,
        cfg=cfg,
        split=args.split,
        num_episodes=args.num_episodes,
        batch_size=args.batch_size,
        device=device,
    )


if __name__ == "__main__":
    main()
