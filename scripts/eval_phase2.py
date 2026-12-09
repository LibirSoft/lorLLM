"""Evaluate Phase 2 Recurrent DCM across horizons (e.g. N=4 and N=8 extrapolation) with forgetting curves."""

from __future__ import annotations

import argparse
from collections import defaultdict
import time

import torch

from dcm.config import load_config
from dcm.data.multi_chunk import DCMMultiChunkCollator, generate_multi_chunk_episodes
from dcm.data.synthetic import normalize_answer
from dcm.model import DCMModel, load_base_model_and_tokenizer


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate_horizon(
    dcm: DCMModel,
    tokenizer,
    cfg,
    split: str,
    num_chunks: int,
    num_episodes: int,
    batch_size: int,
    device: torch.device,
    benchmark_version: str = "v2",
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

    counts = defaultdict(int)
    swapped_counts = defaultdict(int)
    hits = {m: defaultdict(int) for m in ("teacher", "sliding", "swapped", "dcm")}
    dist_hits = defaultdict(int)
    dist_counts = defaultdict(int)
    update_stale_leaks = 0
    update_total = 0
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

        t0 = time.perf_counter()
        t_gen = dcm.generate_with_memory(
            t_gen_ids, t_gen_mask, None,
            max_new_tokens=cfg.train.max_new_tokens, enable_static=False,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        )
        _sync_if_cuda(device)
        gen_time_s["teacher"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        sl_gen = dcm.generate_with_memory(
            sw_gen_ids, sw_gen_mask, None,
            max_new_tokens=cfg.train.max_new_tokens, enable_static=False,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        )
        _sync_if_cuda(device)
        gen_time_s["sliding"] += time.perf_counter() - t0

        sw_gen = None
        if bsz > 1:
            t0 = time.perf_counter()
            sw_gen = dcm.generate_with_memory(
                s_gen_ids, s_gen_mask, mem.roll_batch(shift=1).repeat_interleave(q_per_ep),
                max_new_tokens=cfg.train.max_new_tokens, enable_static=True,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            )
            _sync_if_cuda(device)
            gen_time_s["swapped"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        d_gen = dcm.generate_with_memory(
            s_gen_ids, s_gen_mask, mem.repeat_interleave(q_per_ep),
            max_new_tokens=cfg.train.max_new_tokens, enable_static=True,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        )
        _sync_if_cuda(device)
        gen_time_s["dcm"] += time.perf_counter() - t0

        for i, (gold, old_ans, task, src_c) in enumerate(
            zip(final["answer_texts"], final["old_answers"], final["task_types"], final["source_chunks"])
        ):
            g_norm = normalize_answer(gold)
            counts["all"] += 1
            counts[task] += 1

            t_txt = tokenizer.decode(t_gen[i], skip_special_tokens=True)
            sl_txt = tokenizer.decode(sl_gen[i], skip_special_tokens=True)
            d_txt = tokenizer.decode(d_gen[i], skip_special_tokens=True)
            for mode_name, txt in (("teacher", t_txt), ("sliding", sl_txt), ("dcm", d_txt)):
                if normalize_answer(txt) == g_norm:
                    hits[mode_name]["all"] += 1
                    hits[mode_name][task] += 1

            d_norm = normalize_answer(d_txt)
            if task in {"early_recall", "mid_recall", "recent_recall"}:
                dist = (num_chunks - 1) - src_c
                dist_counts[dist] += 1
                if d_norm == g_norm:
                    dist_hits[dist] += 1

            if task == "cross_chunk_update":
                update_total += 1
                if old_ans and d_norm == normalize_answer(old_ans):
                    update_stale_leaks += 1

            sw_txt = "n/a"
            if sw_gen is not None:
                sw_txt = tokenizer.decode(sw_gen[i], skip_special_tokens=True)
                swapped_counts["all"] += 1
                swapped_counts[task] += 1
                if normalize_answer(sw_txt) == g_norm:
                    hits["swapped"]["all"] += 1
                    hits["swapped"][task] += 1

            if len(previews) < 8:
                previews.append(
                    {
                        "task": task,
                        "dist": str((num_chunks - 1) - src_c),
                        "gold": gold,
                        "teacher": t_txt.strip(),
                        "swapped": sw_txt.strip(),
                        "dcm": d_txt.strip(),
                    }
                )

    total_n = max(1, counts["all"])
    total_sw = max(1, swapped_counts["all"])
    write_ms_chunk = (write_time_s / max(1, total_chunks_written)) * 1000.0

    def pct(mode: str, key: str) -> str:
        denom = swapped_counts[key] if mode == "swapped" else counts[key]
        if denom == 0:
            return "n/a"
        return f"{(hits[mode][key] / denom) * 100:.1f}%"

    print(f"\n### Phase 2 Horizon Evaluation (`{split}`, {benchmark_version}, N={num_chunks} chunks, {num_episodes} episodes, {total_n} queries)\n")
    print(
        "| Method | Overall EM | early_recall | mid_recall | recent_recall | cross_chunk_update | cross_chunk_multihop | State / Ep | Write ms/chunk | Gen ms/q |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(
        f"| Full Context (Teacher) | {pct('teacher','all')} | {pct('teacher','early_recall')} | {pct('teacher','mid_recall')} | {pct('teacher','recent_recall')} | {pct('teacher','cross_chunk_update')} | {pct('teacher','cross_chunk_multihop')} | KV O(N*T) | 0.0 | {(gen_time_s['teacher']/total_n)*1000:.1f} |"
    )
    print(
        f"| Sliding Window (Last Chunk) | {pct('sliding','all')} | {pct('sliding','early_recall')} | {pct('sliding','mid_recall')} | {pct('sliding','recent_recall')} | {pct('sliding','cross_chunk_update')} | {pct('sliding','cross_chunk_multihop')} | 0.00 MiB | 0.0 | {(gen_time_s['sliding']/total_n)*1000:.1f} |"
    )
    print(
        f"| Swapped Memory (Wrong Ep) | {pct('swapped','all')} | {pct('swapped','early_recall')} | {pct('swapped','mid_recall')} | {pct('swapped','recent_recall')} | {pct('swapped','cross_chunk_update')} | {pct('swapped','cross_chunk_multihop')} | {state_mib / 2.0:.2f} MiB ({state_mib:.2f} FP32) | {write_ms_chunk:.1f} | {(gen_time_s['swapped']/total_sw)*1000:.1f} |"
    )
    print(
        f"| Recurrent DCM (M_0->M_{num_chunks}) | {pct('dcm','all')} | {pct('dcm','early_recall')} | {pct('dcm','mid_recall')} | {pct('dcm','recent_recall')} | {pct('dcm','cross_chunk_update')} | {pct('dcm','cross_chunk_multihop')} | {state_mib / 2.0:.2f} MiB ({state_mib:.2f} FP32) | {write_ms_chunk:.1f} | {(gen_time_s['dcm']/total_n)*1000:.1f} |"
    )

    curve = " | ".join(
        f"d={d}: {(dist_hits[d]/dist_counts[d])*100:.1f}% ({dist_hits[d]}/{dist_counts[d]})"
        for d in sorted(dist_counts.keys())
    )
    print(f"\n**Forgetting Curve (by chunk distance):** {curve}")
    if update_total > 0:
        print(
            f"**Cross-Chunk Update Stale-Value Leak Rate:** {update_stale_leaks}/{update_total} "
            f"({(update_stale_leaks/update_total)*100:.1f}%)"
        )
    print("\n**Sample Predictions (first 8):**")
    for idx, row in enumerate(previews, start=1):
        print(
            f"  [{idx}] ({row['task']}, d={row['dist']}) Gold: {row['gold']} | Teacher: {row['teacher']} | "
            f"Swapped: {row['swapped']} | DCM: {row['dcm']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 2 Recurrent DCM across horizons")
    parser.add_argument("--config", type=str, default="configs/phase2_recurrent_v1.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--eval-chunks", type=int, nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--benchmark-version",
        type=str,
        default=None,
        choices=["v2", "v3"],
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    bench_ver = args.benchmark_version or cfg.data.benchmark_version
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    extra = dcm.load_checkpoint(args.checkpoint, strict=True)
    dcm.eval()
    print(f"[Eval Phase 2] Loaded checkpoint {args.checkpoint} (step={extra.get('step', '?')})")

    num_episodes = args.num_episodes or (
        cfg.data.test_samples if args.split == "test" else cfg.data.val_samples
    )
    horizons = args.eval_chunks or cfg.data.eval_chunks or [4, 8]
    for n_chunks in horizons:
        evaluate_horizon(
            dcm=dcm,
            tokenizer=tokenizer,
            cfg=cfg,
            split=args.split,
            num_chunks=n_chunks,
            num_episodes=num_episodes,
            batch_size=args.batch_size,
            device=device,
            benchmark_version=bench_ver,
        )


if __name__ == "__main__":
    main()
