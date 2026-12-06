"""Phase 1: Single-Shot Memory Writer + Static LoRA distillation training."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dcm.config import load_config, save_config
from dcm.data.synthetic import (
    DCMChunkGroupCollator,
    DCMCollator,
    DCMDataset,
    DCMStreamingChunkDataset,
    generate_chunk_groups,
    generate_synthetic_examples,
    normalize_answer,
)
from dcm.losses import compute_distillation_and_lm_loss
from dcm.model import DCMModel, load_base_model_and_tokenizer


def _build_scheduler(
    optimizer: torch.optim.Optimizer, warmup_steps: int, max_steps: int
):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate_validation(
    dcm: DCMModel,
    tokenizer,
    val_loader: DataLoader,
    max_new_tokens: int,
    device: torch.device,
) -> dict[str, float]:
    dcm.eval()
    total_student_loss = 0.0
    total_swapped_loss = 0.0
    total_empty_loss = 0.0
    total_batches = 0
    total_swapped_batches = 0

    dcm_hits = 0
    swapped_hits = 0
    empty_hits = 0
    teacher_hits = 0
    total_samples = 0
    total_swapped_samples = 0

    for batch in val_loader:
        chunk_ids = batch["chunk_input_ids"].to(device)
        chunk_mask = batch["chunk_attention_mask"].to(device)
        t_ids = batch["teacher_input_ids"].to(device)
        t_mask = batch["teacher_attention_mask"].to(device)
        t_labels = batch["teacher_labels"].to(device)
        s_ids = batch["student_input_ids"].to(device)
        s_mask = batch["student_attention_mask"].to(device)
        s_labels = batch["student_labels"].to(device)
        t_gen_ids = batch["teacher_gen_input_ids"].to(device)
        t_gen_mask = batch["teacher_gen_attention_mask"].to(device)
        s_gen_ids = batch["student_gen_input_ids"].to(device)
        s_gen_mask = batch["student_gen_attention_mask"].to(device)
        golds = batch["answer_texts"]
        q_per_chunk = batch.get("questions_per_chunk", 1)

        memory = dcm.write_memory(chunk_ids, chunk_mask)
        mem_for_qa = memory.repeat_interleave(q_per_chunk)
        t_logits = dcm.forward_teacher(t_ids, t_mask)
        s_logits = dcm.forward_student(s_ids, s_mask, mem_for_qa, enable_static=True)
        e_logits = dcm.forward_student(s_ids, s_mask, None, enable_static=False)

        _, s_stats = compute_distillation_and_lm_loss(
            s_logits, t_logits, s_labels, t_labels, lambda_kd=0.0, lambda_lm=1.0
        )
        _, e_stats = compute_distillation_and_lm_loss(
            e_logits, None, s_labels, None, lambda_kd=0.0, lambda_lm=1.0
        )
        total_student_loss += s_stats["lm_loss"]
        total_empty_loss += e_stats["lm_loss"]
        total_batches += 1

        dcm_gen = dcm.generate_with_memory(
            s_gen_ids,
            s_gen_mask,
            mem_for_qa,
            max_new_tokens=max_new_tokens,
            enable_static=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        empty_gen = dcm.generate_with_memory(
            s_gen_ids,
            s_gen_mask,
            None,
            max_new_tokens=max_new_tokens,
            enable_static=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        teacher_gen = dcm.generate_with_memory(
            t_gen_ids,
            t_gen_mask,
            None,
            max_new_tokens=max_new_tokens,
            enable_static=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

        swapped_gen = None
        if chunk_ids.shape[0] > 1:
            swapped_mem = memory.roll_batch(shift=1).repeat_interleave(q_per_chunk)
            sw_logits = dcm.forward_student(
                s_ids, s_mask, swapped_mem, enable_static=True
            )
            _, sw_stats = compute_distillation_and_lm_loss(
                sw_logits, None, s_labels, None, lambda_kd=0.0, lambda_lm=1.0
            )
            total_swapped_loss += sw_stats["lm_loss"]
            total_swapped_batches += 1
            swapped_gen = dcm.generate_with_memory(
                s_gen_ids,
                s_gen_mask,
                swapped_mem,
                max_new_tokens=max_new_tokens,
                enable_static=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        for i, gold in enumerate(golds):
            g_norm = normalize_answer(gold)
            d_txt = tokenizer.decode(dcm_gen[i], skip_special_tokens=True)
            e_txt = tokenizer.decode(empty_gen[i], skip_special_tokens=True)
            t_txt = tokenizer.decode(teacher_gen[i], skip_special_tokens=True)
            if normalize_answer(d_txt) == g_norm:
                dcm_hits += 1
            if normalize_answer(e_txt) == g_norm:
                empty_hits += 1
            if normalize_answer(t_txt) == g_norm:
                teacher_hits += 1
            if swapped_gen is not None:
                sw_txt = tokenizer.decode(swapped_gen[i], skip_special_tokens=True)
                if normalize_answer(sw_txt) == g_norm:
                    swapped_hits += 1
                total_swapped_samples += 1
            total_samples += 1

    dcm.train()
    return {
        "val_dcm_lm_loss": total_student_loss / max(1, total_batches),
        "val_swapped_lm_loss": total_swapped_loss / max(1, total_swapped_batches),
        "val_empty_lm_loss": total_empty_loss / max(1, total_batches),
        "val_dcm_em": dcm_hits / max(1, total_samples),
        "val_swapped_em": swapped_hits / max(1, total_swapped_samples),
        "val_empty_em": empty_hits / max(1, total_samples),
        "val_teacher_em": teacher_hits / max(1, total_samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Single-Shot DCM Training")
    parser.add_argument(
        "--config", type=str, default="configs/phase1_singleshot.yaml"
    )
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--difficulty", type=str, default=None, choices=["easy", "full"])
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model_name:
        cfg.model.model_name = args.model_name
    if args.output_dir:
        cfg.train.output_dir = args.output_dir
    if args.init_from:
        cfg.train.init_from = args.init_from
    if args.difficulty:
        cfg.data.difficulty = args.difficulty
    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.train.seed)

    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "resolved_config.yaml")

    print(f"[Phase 1] Loading {cfg.model.model_name} on {device}...")
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    if cfg.train.init_from:
        extra = dcm.load_checkpoint(cfg.train.init_from)
        print(
            f"[Phase 1] Warm-started from {cfg.train.init_from} "
            f"(step={extra.get('step', '?')})"
        )

    trainable = dcm.trainable_parameters()
    num_trainable = sum(p.numel() for p in trainable)
    print(
        f"[Phase 1] Wrapped {len(dcm.target_specs)} layers ({cfg.lora.dynamic_mode}) | "
        f"Trainable params: {num_trainable / 1e6:.2f}M"
    )

    use_chunk_groups = (
        cfg.data.questions_per_chunk > 1 or cfg.data.streaming_train
    )
    if use_chunk_groups:
        collator = DCMChunkGroupCollator(
            tokenizer=tokenizer,
            max_chunk_tokens=cfg.data.max_chunk_tokens,
            max_query_tokens=cfg.data.max_query_tokens,
            max_teacher_tokens=cfg.data.max_teacher_tokens,
            enable_thinking=cfg.model.enable_thinking,
        )
        if cfg.data.streaming_train:
            train_dataset = DCMStreamingChunkDataset(
                split="train",
                facts_per_chunk=cfg.data.facts_per_chunk,
                questions_per_chunk=cfg.data.questions_per_chunk,
                distractor_sentences=cfg.data.distractor_sentences,
                difficulty=cfg.data.difficulty,
                seed=cfg.data.seed,
            )
            train_loader = DataLoader(
                train_dataset,
                batch_size=cfg.train.batch_size,
                collate_fn=collator,
            )
        else:
            train_groups = generate_chunk_groups(
                split="train",
                num_chunks=max(1, cfg.data.train_samples // max(1, cfg.data.questions_per_chunk)),
                facts_per_chunk=cfg.data.facts_per_chunk,
                questions_per_chunk=cfg.data.questions_per_chunk,
                distractor_sentences=cfg.data.distractor_sentences,
                difficulty=cfg.data.difficulty,
                seed=cfg.data.seed,
            )
            train_loader = DataLoader(
                DCMDataset(train_groups),
                batch_size=cfg.train.batch_size,
                shuffle=True,
                collate_fn=collator,
            )
        val_groups = generate_chunk_groups(
            split="val",
            num_chunks=max(1, cfg.data.val_samples // max(1, cfg.data.questions_per_chunk)),
            facts_per_chunk=cfg.data.facts_per_chunk,
            questions_per_chunk=cfg.data.questions_per_chunk,
            distractor_sentences=cfg.data.distractor_sentences,
            difficulty=cfg.data.difficulty,
            seed=cfg.data.seed,
        )
        val_loader = DataLoader(
            DCMDataset(val_groups),
            batch_size=cfg.train.batch_size,
            shuffle=False,
            collate_fn=collator,
        )
    else:
        train_examples = generate_synthetic_examples(
            split="train",
            num_samples=cfg.data.train_samples,
            facts_per_chunk=cfg.data.facts_per_chunk,
            distractor_sentences=cfg.data.distractor_sentences,
            seed=cfg.data.seed,
            difficulty=cfg.data.difficulty,
        )
        val_examples = generate_synthetic_examples(
            split="val",
            num_samples=cfg.data.val_samples,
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
        train_loader = DataLoader(
            DCMDataset(train_examples),
            batch_size=cfg.train.batch_size,
            shuffle=True,
            collate_fn=collator,
        )
        val_loader = DataLoader(
            DCMDataset(val_examples),
            batch_size=cfg.train.batch_size,
            shuffle=False,
            collate_fn=collator,
        )

    if cfg.train.writer_lr is not None:
        raw_groups = [
            {"params": dcm.adapter_parameters(), "lr": cfg.train.lr},
            {"params": dcm.writer_parameters(), "lr": cfg.train.writer_lr},
        ]
        param_groups = [g for g in raw_groups if len(g["params"]) > 0]
    else:
        param_groups = [{"params": trainable, "lr": cfg.train.lr}]

    optimizer = torch.optim.AdamW(
        param_groups, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    scheduler = _build_scheduler(
        optimizer, cfg.train.warmup_steps, cfg.train.max_steps
    )

    metrics_file = out_dir / "metrics.jsonl"
    best_em = -1.0
    best_loss = float("inf")
    global_step = 0
    accum_counter = 0
    running_stats = {"loss": 0.0, "kd_loss": 0.0, "lm_loss": 0.0, "token_acc": 0.0}

    dcm.train()
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(total=cfg.train.max_steps, desc="Phase 1 Training")
    train_iter = iter(train_loader)

    while global_step < cfg.train.max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        chunk_ids = batch["chunk_input_ids"].to(device)
        chunk_mask = batch["chunk_attention_mask"].to(device)
        t_ids = batch["teacher_input_ids"].to(device)
        t_mask = batch["teacher_attention_mask"].to(device)
        t_labels = batch["teacher_labels"].to(device)
        s_ids = batch["student_input_ids"].to(device)
        s_mask = batch["student_attention_mask"].to(device)
        s_labels = batch["student_labels"].to(device)

        memory = dcm.write_memory(chunk_ids, chunk_mask)
        mem_for_qa = memory.repeat_interleave(batch.get("questions_per_chunk", 1))
        t_logits = dcm.forward_teacher(t_ids, t_mask)
        s_logits = dcm.forward_student(s_ids, s_mask, mem_for_qa, enable_static=True)

        loss, stats = compute_distillation_and_lm_loss(
            student_logits=s_logits,
            teacher_logits=t_logits,
            student_labels=s_labels,
            teacher_labels=t_labels,
            lambda_kd=cfg.train.lambda_kd,
            lambda_lm=cfg.train.lambda_lm,
            temperature=cfg.train.kd_temperature,
            top_k=cfg.train.kd_top_k,
        )
        (loss / cfg.train.grad_accum_steps).backward()
        accum_counter += 1

        for key in running_stats:
            running_stats[key] += stats[key] / cfg.train.grad_accum_steps

        if accum_counter < cfg.train.grad_accum_steps:
            continue

        torch.nn.utils.clip_grad_norm_(trainable, cfg.train.grad_clip)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        accum_counter = 0
        global_step += 1
        pbar.update(1)

        if global_step == 1 or global_step % cfg.train.log_every == 0:
            record = {
                "step": global_step,
                "lr": scheduler.get_last_lr()[0],
                "mem_b_norm": memory.mean_b_norm(),
                **running_stats,
            }
            pbar.set_postfix(
                loss=f"{record['loss']:.3f}",
                lm=f"{record['lm_loss']:.3f}",
                acc=f"{record['token_acc']:.2f}",
            )
            with metrics_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

        running_stats = {"loss": 0.0, "kd_loss": 0.0, "lm_loss": 0.0, "token_acc": 0.0}

        if (
            global_step % cfg.train.eval_every == 0
            or global_step == cfg.train.max_steps
        ):
            val_metrics = evaluate_validation(
                dcm, tokenizer, val_loader, cfg.train.max_new_tokens, device
            )
            val_record = {"step": global_step, **val_metrics}
            print(
                f"\n[Eval @ step {global_step}] "
                f"DCM_EM={val_metrics['val_dcm_em']*100:.1f}% | "
                f"Swapped_EM={val_metrics['val_swapped_em']*100:.1f}% | "
                f"Empty_EM={val_metrics['val_empty_em']*100:.1f}% | "
                f"Teacher_EM={val_metrics['val_teacher_em']*100:.1f}% | "
                f"DCM_LM={val_metrics['val_dcm_lm_loss']:.4f} | "
                f"Swapped_LM={val_metrics['val_swapped_lm_loss']:.4f} | "
                f"Empty_LM={val_metrics['val_empty_lm_loss']:.4f}"
            )
            with metrics_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(val_record) + "\n")

            improved = val_metrics["val_dcm_em"] > best_em or (
                val_metrics["val_dcm_em"] == best_em
                and val_metrics["val_dcm_lm_loss"] < best_loss
            )
            if improved:
                best_em = val_metrics["val_dcm_em"]
                best_loss = val_metrics["val_dcm_lm_loss"]
                dcm.save_checkpoint(
                    out_dir / "best.pt",
                    extra={"step": global_step, "val_metrics": val_metrics},
                )

    pbar.close()
    dcm.save_checkpoint(out_dir / "last.pt", extra={"step": global_step})
    print(f"[Phase 1] Done. Best Val DCM EM: {best_em*100:.1f}% -> {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
