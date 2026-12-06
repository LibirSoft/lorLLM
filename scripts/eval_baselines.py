"""Evaluate Teacher vs. Sliding Window (Empty Memory) vs. DCM on held-out test split."""

from __future__ import annotations

import argparse
from collections import defaultdict
import time

import torch
from torch.utils.data import DataLoader

from dcm.config import load_config
from dcm.data.synthetic import (
    DCMCollator,
    DCMDataset,
    generate_synthetic_examples,
    normalize_answer,
)
from dcm.model import DCMModel, load_base_model_and_tokenizer


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DCM vs Baselines")
    parser.add_argument(
        "--config", type=str, default="configs/phase1_singleshot.yaml"
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--difficulty", type=str, default=None, choices=["easy", "full"])
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model_name:
        cfg.model.model_name = args.model_name
    if args.difficulty:
        cfg.data.difficulty = args.difficulty

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    extra = dcm.load_checkpoint(args.checkpoint)
    dcm.eval()
    print(f"[Eval] Loaded checkpoint {args.checkpoint} (step={extra.get('step', '?')})")

    num_samples = args.num_samples or (
        cfg.data.test_samples if args.split == "test" else cfg.data.val_samples
    )
    examples = generate_synthetic_examples(
        split=args.split,
        num_samples=num_samples,
        facts_per_chunk=cfg.data.facts_per_chunk,
        distractor_sentences=cfg.data.distractor_sentences,
        seed=cfg.data.seed,
        difficulty=cfg.data.difficulty,
    )
    collator = DCMCollator(
        tokenizer=tokenizer,
        max_chunk_tokens=cfg.data.max_chunk_tokens,
        max_query_tokens=cfg.data.max_query_tokens,
        max_teacher_tokens=cfg.data.max_teacher_tokens,
        enable_thinking=cfg.model.enable_thinking,
    )
    loader = DataLoader(
        DCMDataset(examples),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    counts = defaultdict(int)
    swapped_counts = defaultdict(int)
    hits = {
        "teacher": defaultdict(int),
        "empty": defaultdict(int),
        "swapped": defaultdict(int),
        "dcm": defaultdict(int),
    }
    write_time_s = 0.0
    gen_time_s = {"teacher": 0.0, "empty": 0.0, "swapped": 0.0, "dcm": 0.0}
    session_mib_per_sample = 0.0
    dcm_wrong_total = 0
    dcm_wrong_in_chunk = 0
    sample_previews: list[dict[str, str]] = []
    sample_offset = 0

    for batch in loader:
        chunk_ids = batch["chunk_input_ids"].to(device)
        chunk_mask = batch["chunk_attention_mask"].to(device)
        t_gen_ids = batch["teacher_gen_input_ids"].to(device)
        t_gen_mask = batch["teacher_gen_attention_mask"].to(device)
        s_gen_ids = batch["student_gen_input_ids"].to(device)
        s_gen_mask = batch["student_gen_attention_mask"].to(device)
        golds = batch["answer_texts"]
        task_types = batch["task_types"]
        bsz = len(golds)

        _sync_if_cuda(device)
        t0 = time.perf_counter()
        memory = dcm.write_memory(chunk_ids, chunk_mask)
        _sync_if_cuda(device)
        write_time_s += time.perf_counter() - t0
        session_mib_per_sample = memory.memory_mib() / max(1, bsz)

        t0 = time.perf_counter()
        t_gen = dcm.generate_with_memory(
            t_gen_ids,
            t_gen_mask,
            None,
            max_new_tokens=cfg.train.max_new_tokens,
            enable_static=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        _sync_if_cuda(device)
        gen_time_s["teacher"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        e_gen = dcm.generate_with_memory(
            s_gen_ids,
            s_gen_mask,
            None,
            max_new_tokens=cfg.train.max_new_tokens,
            enable_static=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        _sync_if_cuda(device)
        gen_time_s["empty"] += time.perf_counter() - t0

        sw_gen = None
        if chunk_ids.shape[0] > 1:
            swapped_memory = memory.roll_batch(shift=1)
            t0 = time.perf_counter()
            sw_gen = dcm.generate_with_memory(
                s_gen_ids,
                s_gen_mask,
                swapped_memory,
                max_new_tokens=cfg.train.max_new_tokens,
                enable_static=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            _sync_if_cuda(device)
            gen_time_s["swapped"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        d_gen = dcm.generate_with_memory(
            s_gen_ids,
            s_gen_mask,
            memory,
            max_new_tokens=cfg.train.max_new_tokens,
            enable_static=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        _sync_if_cuda(device)
        gen_time_s["dcm"] += time.perf_counter() - t0

        for i, (gold, task) in enumerate(zip(golds, task_types)):
            ex = examples[sample_offset + i]
            g_norm = normalize_answer(gold)
            counts["all"] += 1
            counts[task] += 1

            decoded: dict[str, str] = {}
            for mode_name, gen_tensor in (
                ("teacher", t_gen),
                ("empty", e_gen),
                ("dcm", d_gen),
            ):
                pred = tokenizer.decode(gen_tensor[i], skip_special_tokens=True)
                decoded[mode_name] = pred
                if normalize_answer(pred) == g_norm:
                    hits[mode_name]["all"] += 1
                    hits[mode_name][task] += 1

            d_norm = normalize_answer(decoded["dcm"])
            if d_norm != g_norm:
                dcm_wrong_total += 1
                if d_norm and d_norm in ex.chunk_text.lower():
                    dcm_wrong_in_chunk += 1

            sw_pred_txt = "n/a"
            if sw_gen is not None:
                swapped_counts["all"] += 1
                swapped_counts[task] += 1
                sw_pred_txt = tokenizer.decode(sw_gen[i], skip_special_tokens=True)
                if normalize_answer(sw_pred_txt) == g_norm:
                    hits["swapped"]["all"] += 1
                    hits["swapped"][task] += 1

            if len(sample_previews) < 8:
                sample_previews.append(
                    {
                        "task": task,
                        "gold": gold,
                        "teacher": decoded["teacher"].strip(),
                        "swapped": sw_pred_txt.strip(),
                        "dcm": decoded["dcm"].strip(),
                    }
                )

        sample_offset += bsz

    total_n = max(1, counts["all"])
    total_sw = max(1, swapped_counts["all"])
    write_ms = (write_time_s / total_n) * 1000.0

    def pct(mode: str, key: str) -> str:
        denom = swapped_counts[key] if mode == "swapped" else counts[key]
        if denom == 0:
            return "n/a"
        return f"{(hits[mode][key] / denom) * 100:.1f}%"

    print(f"\n### Baseline Comparison (`{args.split}` split, N={total_n})\n")
    print(
        "| Method | Overall EM | key_value | fact_update | multi_hop | "
        "Session State / Sample | Write ms/sample | Gen ms/sample |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    print(
        f"| Full Context (Teacher) | {pct('teacher', 'all')} | {pct('teacher', 'key_value')} | "
        f"{pct('teacher', 'fact_update')} | {pct('teacher', 'multi_hop')} | "
        f"KV cache O(T) | 0.0 | {(gen_time_s['teacher']/total_n)*1000:.1f} |"
    )
    print(
        f"| Sliding Window (No Memory) | {pct('empty', 'all')} | {pct('empty', 'key_value')} | "
        f"{pct('empty', 'fact_update')} | {pct('empty', 'multi_hop')} | "
        f"0.00 MiB | 0.0 | {(gen_time_s['empty']/total_n)*1000:.1f} |"
    )
    print(
        f"| Swapped Memory (Wrong Chunk) | {pct('swapped', 'all')} | {pct('swapped', 'key_value')} | "
        f"{pct('swapped', 'fact_update')} | {pct('swapped', 'multi_hop')} | "
        f"{session_mib_per_sample:.2f} MiB | {write_ms:.1f} | {(gen_time_s['swapped']/total_sw)*1000:.1f} |"
    )
    print(
        f"| Dynamic Context Matrix (DCM) | {pct('dcm', 'all')} | {pct('dcm', 'key_value')} | "
        f"{pct('dcm', 'fact_update')} | {pct('dcm', 'multi_hop')} | "
        f"{session_mib_per_sample:.2f} MiB | {write_ms:.1f} | {(gen_time_s['dcm']/total_n)*1000:.1f} |"
    )

    if dcm_wrong_total > 0:
        in_chunk_pct = (dcm_wrong_in_chunk / dcm_wrong_total) * 100.0
        print(
            f"\n**Error X-Ray:** {dcm_wrong_in_chunk}/{dcm_wrong_total} wrong DCM predictions "
            f"({in_chunk_pct:.1f}%) matched another entity's value inside the same chunk."
        )
    else:
        print("\n**Error X-Ray:** 0 wrong DCM predictions!")

    print("\n**Sample Predictions (first 8):**")
    for idx, row in enumerate(sample_previews, start=1):
        print(
            f"  [{idx}] ({row['task']}) Gold: {row['gold']} | Teacher: {row['teacher']} | "
            f"Swapped: {row['swapped']} | DCM: {row['dcm']}"
        )


if __name__ == "__main__":
    main()
