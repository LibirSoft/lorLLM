"""Evaluate Phase 3 Natural-Language DCM across SQuAD, HotpotQA, Dialogue, and Phase 2 v3."""

from __future__ import annotations

import argparse
from collections import defaultdict
import time
from typing import Any

import torch

from dcm.config import load_config
from dcm.data.multi_chunk import DCMMultiChunkCollator, MultiChunkEpisode, generate_multi_chunk_episodes
from dcm.data.natural_episodes import (
    HotpotQAMultiChunkSource,
    SquadMultiChunkSource,
    answer_contains_gold,
    compute_dialogue_fact_score,
    compute_em,
    compute_token_f1,
    generate_natural_dialogue_episodes,
    max_metric_over_golds,
)
from dcm.data.synthetic import normalize_answer
from dcm.model import DCMModel, load_base_model_and_tokenizer


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate_suite_horizon(
    dcm: DCMModel,
    tokenizer: Any,
    cfg,
    suite_name: str,
    episodes: list[MultiChunkEpisode],
    num_chunks: int,
    batch_size: int,
    device: torch.device,
) -> None:
    collator = DCMMultiChunkCollator(
        tokenizer=tokenizer,
        max_chunk_tokens=cfg.data.max_chunk_tokens,
        max_query_tokens=cfg.data.max_query_tokens,
        max_teacher_tokens=cfg.data.max_episode_teacher_tokens,
        enable_thinking=cfg.model.enable_thinking,
    )

    modes = ("teacher", "empty", "sliding", "swapped", "dcm")
    f1_sums = defaultdict(float)
    em_sums = defaultdict(float)
    contains_sums = defaultdict(float)
    fact_sums = defaultdict(float)
    legacy_em_sums = defaultdict(float)
    q_counts = defaultdict(int)

    ep_count = 0
    ep_f1_sums = defaultdict(float)

    stale_leaks = 0
    update_gold_hits = 0
    stale_total = 0
    write_time_s = 0.0
    total_chunks_written = 0
    gen_time_s = defaultdict(float)
    state_mib = 0.0
    previews: list[dict[str, str]] = []

    for start in range(0, len(episodes), batch_size):
        batch_eps = episodes[start : start + batch_size]
        batch = collator(batch_eps)
        bsz = len(batch_eps)
        q_per_ep = batch["final_q_per_ep"]
        final = batch["final"]

        mem = None
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        for t in range(num_chunks):
            c_ids = batch["chunk_input_ids"][t].to(device)
            c_mask = batch["chunk_attention_mask"][t].to(device)
            mem = dcm.write_memory(c_ids, c_mask, prev_memory=mem)
        _sync_if_cuda(device)
        write_time_s += time.perf_counter() - t0
        total_chunks_written += bsz * num_chunks
        assert mem is not None
        state_mib = mem.memory_mib() / max(1, bsz)

        s_gen_ids = final["student_gen_input_ids"].to(device)
        s_gen_mask = final["student_gen_attention_mask"].to(device)
        t_gen_ids = final["teacher_gen_input_ids"].to(device)
        t_gen_mask = final["teacher_gen_attention_mask"].to(device)
        sw_gen_ids = final["sliding_gen_input_ids"].to(device)
        sw_gen_mask = final["sliding_gen_attention_mask"].to(device)

        preds_ids: dict[str, torch.Tensor | None] = {}
        for mode_name, ids, mask, mem_arg, static_flag in (
            ("teacher", t_gen_ids, t_gen_mask, None, False),
            ("empty", s_gen_ids, s_gen_mask, None, False),
            ("sliding", sw_gen_ids, sw_gen_mask, None, False),
            ("dcm", s_gen_ids, s_gen_mask, mem.repeat_interleave(q_per_ep), True),
        ):
            t0 = time.perf_counter()
            preds_ids[mode_name] = dcm.generate_with_memory(
                ids,
                mask,
                mem_arg,
                max_new_tokens=cfg.train.max_new_tokens,
                enable_static=static_flag,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            _sync_if_cuda(device)
            gen_time_s[mode_name] += time.perf_counter() - t0

        if bsz > 1:
            t0 = time.perf_counter()
            preds_ids["swapped"] = dcm.generate_with_memory(
                s_gen_ids,
                s_gen_mask,
                mem.roll_batch(shift=1).repeat_interleave(q_per_ep),
                max_new_tokens=cfg.train.max_new_tokens,
                enable_static=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            _sync_if_cuda(device)
            gen_time_s["swapped"] += time.perf_counter() - t0
        else:
            preds_ids["swapped"] = None

        for i in range(len(final["answer_texts"])):
            gold = final["answer_texts"][i]
            alts = final["alt_answers"][i]
            gold_span = final["gold_spans"][i] or gold
            old_ans = final["old_answers"][i]
            task = final["task_types"][i]

            txts: dict[str, str] = {}
            for mode_name in modes:
                tens = preds_ids[mode_name]
                if tens is None:
                    continue
                txt = tokenizer.decode(tens[i], skip_special_tokens=True)
                txts[mode_name] = txt
                q_counts[mode_name] += 1
                f1_sums[mode_name] += max_metric_over_golds(compute_token_f1, txt, alts)
                em_sums[mode_name] += max_metric_over_golds(compute_em, txt, alts)
                fact_sums[mode_name] += compute_dialogue_fact_score(txt, gold_span, old_ans)
                if answer_contains_gold(txt, gold_span):
                    contains_sums[mode_name] += 1.0
                if normalize_answer(txt) == normalize_answer(gold):
                    legacy_em_sums[mode_name] += 1.0

            t_f1 = max_metric_over_golds(compute_token_f1, txts["teacher"], alts)
            e_em = max_metric_over_golds(compute_em, txts["empty"], alts)
            if e_em == 0.0 and t_f1 >= 0.5:
                ep_count += 1
                for mode_name, txt in txts.items():
                    ep_f1_sums[mode_name] += max_metric_over_golds(compute_token_f1, txt, alts)

            if old_ans:
                stale_total += 1
                has_gold = answer_contains_gold(txts["dcm"], gold_span)
                if has_gold:
                    update_gold_hits += 1
                if answer_contains_gold(txts["dcm"], old_ans) and not has_gold:
                    stale_leaks += 1

            if len(previews) < 6:
                previews.append(
                    {
                        "task": task,
                        "gold": gold_span,
                        "teacher": txts["teacher"].strip(),
                        "empty": txts["empty"].strip(),
                        "swapped": txts.get("swapped", "n/a").strip(),
                        "dcm": txts["dcm"].strip(),
                    }
                )

    total_n = max(1, q_counts["dcm"])
    write_ms = (write_time_s / max(1, total_chunks_written)) * 1000.0
    t_f1_all = f1_sums["teacher"] / total_n
    e_f1_all = f1_sums["empty"] / total_n
    d_f1_all = f1_sums["dcm"] / total_n
    recovery = (d_f1_all - e_f1_all) / max(1e-4, t_f1_all - e_f1_all)

    print(
        f"\n### Phase 3 Eval: `{suite_name}` (N={num_chunks} chunks, {len(episodes)} eps, {total_n} queries, S_ep={ep_count})\n"
    )
    print(
        "| Method | Token F1 | Exact Match | Contains Gold | S_ep F1 | State / Ep | Write ms/c | Gen ms/q |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")

    labels = {
        "teacher": "Full Context (Teacher)",
        "empty": "Empty Memory (None)",
        "sliding": "Sliding Window (Last)",
        "swapped": "Swapped Memory",
        "dcm": f"Recurrent DCM (M_0->M_{num_chunks})",
    }
    for mode_name in modes:
        n_m = q_counts[mode_name]
        if n_m == 0:
            continue
        f1_s = (f1_sums[mode_name] / n_m) * 100.0
        em_s = (
            (legacy_em_sums[mode_name] if suite_name == "v3" else em_sums[mode_name]) / n_m
        ) * 100.0
        cg_s = (contains_sums[mode_name] / n_m) * 100.0
        ep_s = f"{(ep_f1_sums[mode_name] / ep_count) * 100:.1f}%" if ep_count > 0 else "n/a"
        mem_s = (
            f"{state_mib / 2.0:.2f} MiB BF16"
            if mode_name in {"swapped", "dcm"}
            else ("KV O(N*T)" if mode_name == "teacher" else "0.00 MiB")
        )
        w_s = f"{write_ms:.1f}" if mode_name in {"swapped", "dcm"} else "0.0"
        g_s = f"{(gen_time_s[mode_name] / n_m) * 1000:.1f}"
        print(
            f"| {labels[mode_name]} | {f1_s:.1f}% | {em_s:.1f}% | {cg_s:.1f}% | {ep_s} | {mem_s} | {w_s} | {g_s} |"
        )

    print(
        f"\n**Fact Score (Gold-Span Strict):** "
        f"DCM={(fact_sums['dcm']/total_n)*100:.1f}% | "
        f"Empty={(fact_sums['empty']/total_n)*100:.1f}% | "
        f"Swapped={(fact_sums['swapped']/max(1, q_counts['swapped']))*100:.1f}% | "
        f"Teacher={(fact_sums['teacher']/total_n)*100:.1f}%"
    )
    print(f"**Episodic Recovery (DCM over Empty vs Teacher):** {recovery * 100:.1f}%")
    if stale_total > 0:
        print(
            f"**Update Accuracy (Contains-Gold / Stale-Leak):** "
            f"{update_gold_hits}/{stale_total} ({(update_gold_hits / stale_total) * 100:.1f}%) | "
            f"Stale Leak: {stale_leaks}/{stale_total} ({(stale_leaks / stale_total) * 100:.1f}%)"
        )
    print("\n**Sample Predictions (first 6):**")
    for idx, row in enumerate(previews, start=1):
        print(
            f"  [{idx}] ({row['task']}) Gold: {row['gold']} | Empty: {row['empty']} | "
            f"Teacher: {row['teacher']} | Swapped: {row['swapped']} | DCM: {row['dcm']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 3 Natural-Language DCM")
    parser.add_argument("--config", type=str, default="configs/phase3_natural_v1.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument(
        "--suites",
        type=str,
        nargs="+",
        default=["squad", "hotpot", "dialogue", "v3"],
        choices=["squad", "hotpot", "dialogue", "v3"],
    )
    parser.add_argument("--num-episodes", type=int, default=40)
    parser.add_argument("--eval-chunks", type=int, nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    extra = dcm.load_checkpoint(args.checkpoint, strict=True)
    dcm.eval()
    print(f"[Eval Phase 3] Loaded checkpoint {args.checkpoint} (step={extra.get('step', '?')})")

    squad_src = (
        SquadMultiChunkSource(
            split=args.split, seed=cfg.data.seed, max_chunk_words=cfg.data.max_chunk_words
        )
        if "squad" in args.suites
        else None
    )
    hotpot_src = (
        HotpotQAMultiChunkSource(
            split=args.split, seed=cfg.data.seed, max_chunk_words=cfg.data.max_chunk_words
        )
        if "hotpot" in args.suites
        else None
    )
    horizons = args.eval_chunks or cfg.data.eval_chunks or [4, 8]
    inter_step = cfg.train.intermediate_eval_chunk or 2

    for n_chunks in horizons:
        for suite in args.suites:
            if suite == "squad" and squad_src is not None:
                eps = squad_src.build_eval_episodes(
                    num_episodes=args.num_episodes,
                    num_chunks=n_chunks,
                    seed=cfg.data.seed,
                    intermediate_eval_chunk=inter_step,
                )
            elif suite == "hotpot" and hotpot_src is not None:
                eps = hotpot_src.build_eval_episodes(
                    num_episodes=args.num_episodes,
                    num_chunks=n_chunks,
                    seed=cfg.data.seed,
                )
            elif suite == "dialogue":
                eps = generate_natural_dialogue_episodes(
                    split=args.split,
                    num_episodes=args.num_episodes,
                    num_chunks=n_chunks,
                    seed=cfg.data.seed,
                    intermediate_eval_chunk=inter_step,
                )
            else:
                eps = generate_multi_chunk_episodes(
                    split=args.split,
                    num_episodes=args.num_episodes,
                    num_chunks=n_chunks,
                    seed=cfg.data.seed,
                    intermediate_eval_chunk=inter_step,
                    distractors_per_chunk=cfg.data.distractor_sentences,
                    benchmark_version=cfg.data.benchmark_version,
                )

            evaluate_suite_horizon(
                dcm=dcm,
                tokenizer=tokenizer,
                cfg=cfg,
                suite_name=suite,
                episodes=eps,
                num_chunks=n_chunks,
                batch_size=args.batch_size,
                device=device,
            )


if __name__ == "__main__":
    main()
