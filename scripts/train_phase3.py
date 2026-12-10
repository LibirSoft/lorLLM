"""Phase 3: Natural-language, open-domain QA, and multi-turn conversational DCM training."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from typing import Any, Optional

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from dcm.config import load_config, save_config
from dcm.data.multi_chunk import (
    DCMMultiChunkCollator,
    MultiChunkEpisode,
    apply_raw_query_header,
    generate_multi_chunk_episodes,
    sample_multi_chunk_batch,
)
from dcm.data.natural_episodes import (
    HotpotQAMultiChunkSource,
    SquadMultiChunkSource,
    answer_contains_gold,
    compute_dialogue_fact_score,
    compute_em,
    compute_token_f1,
    generate_natural_dialogue_episode,
    generate_natural_dialogue_episodes,
    max_metric_over_golds,
)
from dcm.data.synthetic import normalize_answer
from dcm.losses import compute_distillation_loss_from_topk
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


def _build_stratified_cycle(
    squad_ratio: float,
    hotpot_ratio: float,
    dialogue_ratio: float,
    synthetic_ratio: float,
    cycle_len: int = 20,
) -> list[str]:
    weights = [
        ("squad", max(0.0, float(squad_ratio))),
        ("hotpot", max(0.0, float(hotpot_ratio))),
        ("dialogue", max(0.0, float(dialogue_ratio))),
        ("synthetic", max(0.0, float(synthetic_ratio))),
    ]
    total = sum(w for _, w in weights)
    if total <= 0.0:
        return ["synthetic"] * cycle_len
    counts = {name: int(round((w / total) * cycle_len)) for name, w in weights if w > 0.0}
    while sum(counts.values()) < cycle_len:
        best = max(counts, key=lambda k: dict(weights)[k])
        counts[best] += 1
    while sum(counts.values()) > cycle_len:
        best = max(counts, key=lambda k: counts[k])
        if counts[best] > 1:
            counts[best] -= 1
        else:
            break
    cycle: list[str] = []
    for name, cnt in counts.items():
        cycle.extend([name] * cnt)
    return cycle


@torch.no_grad()
def evaluate_suite(
    dcm: DCMModel,
    tokenizer: Any,
    episodes: list[MultiChunkEpisode],
    collator: DCMMultiChunkCollator,
    max_new_tokens: int,
    device: torch.device,
    suite_name: str,
    eval_batch_size: int = 4,
) -> dict[str, float]:
    """Evaluate one episode suite across Teacher, Empty (no-mem), Swapped, and DCM."""
    if not episodes:
        return {}
    dcm.eval()
    total_lm = 0.0
    total_batches = 0
    total_q = 0
    swapped_q = 0

    teacher_f1_sum = 0.0
    teacher_em_sum = 0.0
    empty_f1_sum = 0.0
    empty_em_sum = 0.0
    swapped_f1_sum = 0.0
    swapped_em_sum = 0.0
    dcm_f1_sum = 0.0
    dcm_em_sum = 0.0
    dcm_contains_sum = 0.0
    dcm_fact_sum = 0.0
    empty_fact_sum = 0.0
    swapped_fact_sum = 0.0
    legacy_em_sum = 0.0

    ep_count = 0
    ep_teacher_f1_sum = 0.0
    ep_empty_f1_sum = 0.0
    ep_dcm_f1_sum = 0.0

    stale_leaks = 0
    update_gold_hits = 0
    stale_total = 0
    mean_usage = 0.0

    for start in range(0, len(episodes), eval_batch_size):
        batch_eps = episodes[start : start + eval_batch_size]
        batch = collator(batch_eps)
        n_chunks = batch["num_chunks"]
        q_per_ep = batch["final_q_per_ep"]
        final = batch["final"]

        mem = None
        for t in range(n_chunks):
            c_ids = batch["chunk_input_ids"][t].to(device)
            c_mask = batch["chunk_attention_mask"][t].to(device)
            mem = dcm.write_memory(c_ids, c_mask, prev_memory=mem)
        assert mem is not None
        mean_usage += mem.mean_usage()

        s_ids = final["student_input_ids"].to(device)
        s_mask = final["student_attention_mask"].to(device)
        s_labels = final["student_labels"].to(device)
        mem_qa = mem.repeat_interleave(q_per_ep)

        s_logits = dcm.forward_student(s_ids, s_mask, mem_qa, enable_static=True)
        _, lm_stats = compute_distillation_loss_from_topk(
            s_logits, s_labels, None, None, None, lambda_kd=0.0, lambda_lm=1.0
        )
        total_lm += lm_stats["lm_loss"]
        total_batches += 1

        s_gen_ids = final["student_gen_input_ids"].to(device)
        s_gen_mask = final["student_gen_attention_mask"].to(device)
        t_gen_ids = final["teacher_gen_input_ids"].to(device)
        t_gen_mask = final["teacher_gen_attention_mask"].to(device)

        dcm_gen = dcm.generate_with_memory(
            s_gen_ids,
            s_gen_mask,
            mem_qa,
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
        swap_gen = None
        if len(batch_eps) > 1:
            swapped_mem = mem.roll_batch(shift=1).repeat_interleave(q_per_ep)
            swap_gen = dcm.generate_with_memory(
                s_gen_ids,
                s_gen_mask,
                swapped_mem,
                max_new_tokens=max_new_tokens,
                enable_static=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        for i in range(len(final["answer_texts"])):
            gold = final["answer_texts"][i]
            alts = final["alt_answers"][i]
            gold_span = final["gold_spans"][i] or gold
            old_ans = final["old_answers"][i]

            d_txt = tokenizer.decode(dcm_gen[i], skip_special_tokens=True)
            e_txt = tokenizer.decode(empty_gen[i], skip_special_tokens=True)
            t_txt = tokenizer.decode(teacher_gen[i], skip_special_tokens=True)

            t_f1 = max_metric_over_golds(compute_token_f1, t_txt, alts)
            t_em = max_metric_over_golds(compute_em, t_txt, alts)
            e_f1 = max_metric_over_golds(compute_token_f1, e_txt, alts)
            e_em = max_metric_over_golds(compute_em, e_txt, alts)
            d_f1 = max_metric_over_golds(compute_token_f1, d_txt, alts)
            d_em = max_metric_over_golds(compute_em, d_txt, alts)

            total_q += 1
            teacher_f1_sum += t_f1
            teacher_em_sum += t_em
            empty_f1_sum += e_f1
            empty_em_sum += e_em
            dcm_f1_sum += d_f1
            dcm_em_sum += d_em
            dcm_fact_sum += compute_dialogue_fact_score(d_txt, gold_span, old_ans)
            empty_fact_sum += compute_dialogue_fact_score(e_txt, gold_span, old_ans)
            if answer_contains_gold(d_txt, gold_span):
                dcm_contains_sum += 1.0
            if normalize_answer(d_txt) == normalize_answer(gold):
                legacy_em_sum += 1.0

            if e_em == 0.0 and t_f1 >= 0.5:
                ep_count += 1
                ep_teacher_f1_sum += t_f1
                ep_empty_f1_sum += e_f1
                ep_dcm_f1_sum += d_f1

            if old_ans:
                stale_total += 1
                has_gold = answer_contains_gold(d_txt, gold_span)
                if has_gold:
                    update_gold_hits += 1
                if answer_contains_gold(d_txt, old_ans) and not has_gold:
                    stale_leaks += 1

            if swap_gen is not None:
                sw_txt = tokenizer.decode(swap_gen[i], skip_special_tokens=True)
                swapped_q += 1
                swapped_f1_sum += max_metric_over_golds(compute_token_f1, sw_txt, alts)
                swapped_em_sum += max_metric_over_golds(compute_em, sw_txt, alts)
                swapped_fact_sum += compute_dialogue_fact_score(sw_txt, gold_span, old_ans)

    dcm.train()
    n_q = max(1, total_q)
    n_sw = max(1, swapped_q)
    t_f1_avg = teacher_f1_sum / n_q
    e_f1_avg = empty_f1_sum / n_q
    d_f1_avg = dcm_f1_sum / n_q
    recovery = (d_f1_avg - e_f1_avg) / max(1e-4, t_f1_avg - e_f1_avg)
    ep_f1 = (ep_dcm_f1_sum / ep_count) if ep_count > 0 else d_f1_avg

    return {
        f"{suite_name}_lm": total_lm / max(1, total_batches),
        f"{suite_name}_f1": d_f1_avg,
        f"{suite_name}_em": legacy_em_sum / n_q if suite_name == "v3" else (dcm_em_sum / n_q),
        f"{suite_name}_contains": dcm_contains_sum / n_q,
        f"{suite_name}_fact": dcm_fact_sum / n_q,
        f"{suite_name}_empty_fact": empty_fact_sum / n_q,
        f"{suite_name}_swapped_fact": swapped_fact_sum / n_sw,
        f"{suite_name}_upd_gold": (update_gold_hits / stale_total) if stale_total > 0 else 0.0,
        f"{suite_name}_teacher_f1": t_f1_avg,
        f"{suite_name}_teacher_em": teacher_em_sum / n_q,
        f"{suite_name}_empty_f1": e_f1_avg,
        f"{suite_name}_empty_em": empty_em_sum / n_q,
        f"{suite_name}_swapped_f1": swapped_f1_sum / n_sw,
        f"{suite_name}_ep_f1": ep_f1,
        f"{suite_name}_ep_count": float(ep_count),
        f"{suite_name}_ep_empty_f1": (ep_empty_f1_sum / ep_count) if ep_count > 0 else e_f1_avg,
        f"{suite_name}_ep_teacher_f1": (ep_teacher_f1_sum / ep_count) if ep_count > 0 else t_f1_avg,
        f"{suite_name}_recovery": recovery,
        f"{suite_name}_stale_leak": (stale_leaks / stale_total) if stale_total > 0 else 0.0,
        f"{suite_name}_slots": mean_usage / max(1, total_batches),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 3: Natural-Language & Multi-Turn Conversational DCM Training"
    )
    parser.add_argument("--config", type=str, default="configs/phase3_natural_v1.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--val-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output_dir:
        cfg.train.output_dir = args.output_dir
    if args.init_from:
        cfg.train.init_from = args.init_from
    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps
    if args.eval_every is not None:
        cfg.train.eval_every = args.eval_every
    if args.val_samples is not None:
        cfg.data.val_samples = args.val_samples
        cfg.data.val_squad_samples = args.val_samples
        cfg.data.val_hotpot_samples = args.val_samples
        cfg.data.val_dialogue_samples = args.val_samples
        if cfg.data.val_squad_n1_samples > 0:
            cfg.data.val_squad_n1_samples = args.val_samples
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.grad_accum_steps is not None:
        cfg.train.grad_accum_steps = args.grad_accum_steps
    if args.no_grad_ckpt:
        cfg.train.student_grad_checkpointing = False

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rng = random.Random(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.train.seed)

    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "resolved_config.yaml")

    print(f"[Phase 3] Loading {cfg.model.model_name} on {device}...")
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    if cfg.train.student_grad_checkpointing:
        dcm.enable_student_gradient_checkpointing()
        print("[Phase 3] Student gradient checkpointing enabled.")

    if cfg.train.init_from:
        extra = dcm.load_checkpoint(cfg.train.init_from, strict=False)
        print(
            f"[Phase 3] Warm-started from {cfg.train.init_from} "
            f"(step={extra.get('step', '?')})"
        )
        if cfg.train.reset_gates_on_warmstart and hasattr(dcm.writer, "b_gates"):
            for gate in dcm.writer.b_gates.values():
                nn.init.zeros_(gate.weight)
                nn.init.constant_(gate.bias, cfg.writer.gate_init_bias)
        elif cfg.train.override_gate_bias_on_warmstart and hasattr(dcm.writer, "b_gates"):
            for gate in dcm.writer.b_gates.values():
                nn.init.constant_(gate.bias, cfg.writer.gate_init_bias)
        if cfg.train.gate_bias_shift_on_warmstart != 0.0 and hasattr(dcm.writer, "b_gates"):
            for gate in dcm.writer.b_gates.values():
                gate.bias.data.add_(float(cfg.train.gate_bias_shift_on_warmstart))
        if cfg.train.override_erase_params_on_warmstart and hasattr(
            dcm.writer, "erase_theta_logits"
        ):
            theta_c = min(max(float(cfg.writer.erase_theta_init), 0.05), 0.95)
            tau_c = max(1.1, float(cfg.writer.erase_tau_init))
            th_logit = math.log(theta_c / (1.0 - theta_c))
            tau_logit = math.log(math.expm1(tau_c - 1.0))
            for param in dcm.writer.erase_theta_logits.values():
                param.data.fill_(th_logit)
            for param in dcm.writer.erase_tau_logits.values():
                param.data.fill_(tau_logit)

    trainable = dcm.trainable_parameters()
    num_trainable = sum(p.numel() for p in trainable)
    print(
        f"[Phase 3] Wrapped {len(dcm.target_specs)} layers | bank_slots={cfg.lora.dynamic_rank} "
        f"| queries={cfg.writer.num_write_queries or cfg.lora.dynamic_rank} | Trainable params: {num_trainable / 1e6:.2f}M"
    )

    collator = DCMMultiChunkCollator(
        tokenizer=tokenizer,
        max_chunk_tokens=cfg.data.max_chunk_tokens,
        max_query_tokens=cfg.data.max_query_tokens,
        max_teacher_tokens=cfg.data.max_episode_teacher_tokens,
        enable_thinking=cfg.model.enable_thinking,
    )

    squad_train = None
    squad_val = None
    if cfg.data.squad_ratio > 0.0 or cfg.data.val_squad_samples > 0:
        print("[Phase 3] Loading SQuAD v1.1 train & val splits...")
        squad_train = SquadMultiChunkSource(
            split="train", seed=cfg.data.seed, max_chunk_words=cfg.data.max_chunk_words
        )
        squad_val = SquadMultiChunkSource(
            split="val", seed=cfg.data.seed, max_chunk_words=cfg.data.max_chunk_words
        )
        print(
            f"[Phase 3] SQuAD ready ({len(squad_train.articles)} train articles, "
            f"{len(squad_val.articles)} val articles)."
        )

    hotpot_train = None
    hotpot_val = None
    if cfg.data.hotpot_ratio > 0.0 or cfg.data.val_hotpot_samples > 0:
        print("[Phase 3] Loading HotpotQA (distractor) train & val splits...")
        hotpot_train = HotpotQAMultiChunkSource(
            split="train", seed=cfg.data.seed, max_chunk_words=cfg.data.max_chunk_words
        )
        hotpot_val = HotpotQAMultiChunkSource(
            split="val", seed=cfg.data.seed, max_chunk_words=cfg.data.max_chunk_words
        )
        print(
            f"[Phase 3] HotpotQA ready ({len(hotpot_train.span_items)} train span items, "
            f"{len(hotpot_val.span_items)} val span items)."
        )

    inter_step = cfg.train.intermediate_eval_chunk or 2
    val_n = cfg.data.eval_chunks[0] if cfg.data.eval_chunks else 4
    val_suites: dict[str, list[MultiChunkEpisode]] = {}
    if squad_val is not None and cfg.data.val_squad_n1_samples > 0:
        val_suites["squad_n1"] = squad_val.build_eval_episodes(
            num_episodes=cfg.data.val_squad_n1_samples,
            num_chunks=1,
            seed=cfg.data.seed,
            intermediate_eval_chunk=inter_step,
            max_qas_per_target=cfg.data.squad_max_qas_per_para,
        )
    if squad_val is not None and cfg.data.val_squad_samples > 0:
        val_suites["squad"] = squad_val.build_eval_episodes(
            num_episodes=cfg.data.val_squad_samples,
            num_chunks=val_n,
            seed=cfg.data.seed,
            intermediate_eval_chunk=inter_step,
            max_qas_per_target=cfg.data.squad_max_qas_per_para,
        )
    if hotpot_val is not None and cfg.data.val_hotpot_samples > 0:
        val_suites["hotpot"] = hotpot_val.build_eval_episodes(
            num_episodes=cfg.data.val_hotpot_samples,
            num_chunks=val_n,
            seed=cfg.data.seed,
        )
    if cfg.data.val_dialogue_samples > 0:
        val_suites["dialogue"] = generate_natural_dialogue_episodes(
            split="val",
            num_episodes=cfg.data.val_dialogue_samples,
            num_chunks=val_n,
            seed=cfg.data.seed,
            intermediate_eval_chunk=inter_step,
        )
    if cfg.data.val_samples > 0:
        val_suites["v3"] = generate_multi_chunk_episodes(
            split="val",
            num_episodes=cfg.data.val_samples,
            num_chunks=val_n,
            seed=cfg.data.seed,
            intermediate_eval_chunk=inter_step,
            distractors_per_chunk=cfg.data.distractor_sentences,
            benchmark_version=cfg.data.benchmark_version,
        )

    def _split_decay(named_params, lr_val: float) -> list[dict]:
        decay_p = []
        no_decay_p = []
        for name, param in named_params:
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                no_decay_p.append(param)
            else:
                decay_p.append(param)
        groups = []
        if decay_p:
            groups.append({"params": decay_p, "lr": lr_val, "weight_decay": cfg.train.weight_decay})
        if no_decay_p:
            groups.append({"params": no_decay_p, "lr": lr_val, "weight_decay": 0.0})
        return groups

    if cfg.train.writer_lr is not None:
        adapter_named = [
            (n, p) for n, p in dcm.named_parameters() if p.requires_grad and not n.startswith("writer.")
        ]
        writer_named = [
            (n, p) for n, p in dcm.named_parameters() if p.requires_grad and n.startswith("writer.")
        ]
        param_groups = _split_decay(adapter_named, cfg.train.lr) + _split_decay(
            writer_named, cfg.train.writer_lr
        )
    else:
        param_groups = _split_decay(
            [(n, p) for n, p in dcm.named_parameters() if p.requires_grad],
            cfg.train.lr,
        )

    optimizer = torch.optim.AdamW(
        param_groups, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    scheduler = _build_scheduler(optimizer, cfg.train.warmup_steps, cfg.train.max_steps)

    stage1_cycle = _build_stratified_cycle(
        squad_ratio=0.50 if squad_train is not None else 0.0,
        hotpot_ratio=0.20 if hotpot_train is not None else 0.0,
        dialogue_ratio=0.15,
        synthetic_ratio=0.15,
        cycle_len=20,
    )
    cycle_base = _build_stratified_cycle(
        squad_ratio=cfg.data.squad_ratio if squad_train is not None else 0.0,
        hotpot_ratio=cfg.data.hotpot_ratio if hotpot_train is not None else 0.0,
        dialogue_ratio=cfg.data.dialogue_ratio,
        synthetic_ratio=cfg.data.synthetic_ratio,
        cycle_len=20,
    )
    stage1_queue: list[str] = []
    stage2_queue: list[str] = []

    def _next_source(in_stage1: bool) -> str:
        if in_stage1:
            if not stage1_queue:
                block = list(stage1_cycle)
                rng.shuffle(block)
                stage1_queue.extend(block)
            return stage1_queue.pop()
        if not stage2_queue:
            block = list(cycle_base)
            rng.shuffle(block)
            stage2_queue.extend(block)
        return stage2_queue.pop()

    def _sample_homogeneous_batch(
        source: str, n_chunks: int, step_inter: int, in_stage1: bool
    ) -> list[MultiChunkEpisode]:
        bsz = cfg.train.batch_size
        if source == "squad" and squad_train is not None:
            return [
                squad_train.sample_episode(
                    num_chunks=n_chunks,
                    rng=rng,
                    intermediate_eval_chunk=step_inter,
                    max_qas_per_target=cfg.data.squad_max_qas_per_para,
                )
                for _ in range(bsz)
            ]
        if source == "hotpot" and hotpot_train is not None:
            hp_items = 1 if in_stage1 else cfg.data.hotpot_items_per_episode
            return [
                hotpot_train.sample_episode(
                    num_chunks=n_chunks, rng=rng, items_per_episode=hp_items
                )
                for _ in range(bsz)
            ]
        if source == "dialogue":
            return [
                generate_natural_dialogue_episode(
                    split="train",
                    num_chunks=n_chunks,
                    rng=rng,
                    intermediate_eval_chunk=step_inter,
                )
                for _ in range(bsz)
            ]
        eps = sample_multi_chunk_batch(
            split="train",
            batch_size=bsz,
            num_chunks=n_chunks,
            rng=rng,
            intermediate_eval_chunk=step_inter,
            distractors_per_chunk=cfg.data.distractor_sentences,
            benchmark_version=cfg.data.benchmark_version,
            extra_mid_qa=cfg.data.train_extra_mid_qa,
            extra_hop_qa=cfg.data.train_extra_hop_qa,
            city_attr_prob=cfg.data.train_city_attr_prob,
        )
        return [
            apply_raw_query_header(ep, cfg.data.raw_query_ratio, rng) for ep in eps
        ]

    metrics_file = out_dir / "metrics.jsonl"
    best_score = -1.0
    best_loss = float("inf")
    global_step = 0
    accum_counter = 0

    def _zero_running() -> dict[str, float]:
        return {
            "loss": 0.0,
            "kd_loss": 0.0,
            "lm_loss": 0.0,
            "token_acc": 0.0,
            "kd_keep": 0.0,
            "repel": 0.0,
            "key_orth": 0.0,
            "key_ent": 0.0,
            "distractor_gate": 0.0,
            "erase_collat": 0.0,
            "min_write": 0.0,
        }

    running = _zero_running()
    cap_choices = cfg.writer.capacity_dropout_choices or [cfg.lora.dynamic_rank]
    top_k = cfg.train.kd_top_k or 256

    dcm.train()
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(total=cfg.train.max_steps, desc="Phase 3 Training")

    while global_step < cfg.train.max_steps:
        in_stage1 = cfg.train.stage1_steps > 0 and global_step < cfg.train.stage1_steps
        source = _next_source(in_stage1)
        if in_stage1:
            if source == "squad":
                n_chunks = 1 if rng.random() < 0.70 else 2
            elif source == "hotpot":
                n_chunks = 2
            else:
                n_chunks = rng.choice([2, 3])
        else:
            n_chunks = rng.randint(cfg.data.min_chunks, cfg.data.max_chunks)
            if source == "hotpot" and cfg.data.hotpot_items_per_episode >= 2:
                n_chunks = max(4, n_chunks)
        cap_limit = rng.choice(cap_choices)
        step_inter = (
            rng.randint(1, n_chunks - 1)
            if (cfg.train.random_intermediate_chunk and n_chunks >= 2)
            else inter_step
        )
        episodes = _sample_homogeneous_batch(source, n_chunks, step_inter, in_stage1)
        batch = collator(episodes)

        mem = None
        inter_loss: Optional[torch.Tensor] = None
        repel_vals: list[torch.Tensor] = []
        orth_vals: list[torch.Tensor] = []
        ent_vals: list[torch.Tensor] = []
        dg_vals: list[torch.Tensor] = []
        ec_vals: list[torch.Tensor] = []
        mw_vals: list[torch.Tensor] = []

        for t in range(n_chunks):
            c_ids = batch["chunk_input_ids"][t].to(device)
            c_mask = batch["chunk_attention_mask"][t].to(device)
            c_dist = batch["is_pure_distractor"][t].to(device)
            mem = dcm.write_memory(
                c_ids,
                c_mask,
                prev_memory=mem,
                capacity_limit=cap_limit,
                is_pure_distractor=c_dist,
            )
            if mem.attn_repel_loss is not None:
                repel_vals.append(mem.attn_repel_loss)
            if mem.key_orth_loss is not None:
                orth_vals.append(mem.key_orth_loss)
            if mem.key_attn_entropy_loss is not None:
                ent_vals.append(mem.key_attn_entropy_loss)
            if mem.distractor_gate_loss is not None:
                dg_vals.append(mem.distractor_gate_loss)
            if mem.erase_collateral_loss is not None:
                ec_vals.append(mem.erase_collateral_loss)
            if mem.min_write_loss is not None:
                mw_vals.append(mem.min_write_loss)

            if (t + 1) == step_inter and batch["inter"] is not None:
                inter = batch["inter"]
                it_vals, it_idx, it_tgt = dcm.forward_teacher_topk(
                    inter["teacher_input_ids"].to(device),
                    inter["teacher_attention_mask"].to(device),
                    inter["teacher_labels"].to(device),
                    top_k=top_k,
                    chunk_batch_size=4,
                )
                is_logits = dcm.forward_student(
                    inter["student_input_ids"].to(device),
                    inter["student_attention_mask"].to(device),
                    mem.repeat_interleave(batch["inter_q_per_ep"]),
                    enable_static=True,
                )
                inter_loss, _ = compute_distillation_loss_from_topk(
                    is_logits,
                    inter["student_labels"].to(device),
                    it_vals,
                    it_idx,
                    it_tgt,
                    lambda_kd=cfg.train.lambda_kd,
                    lambda_lm=cfg.train.lambda_lm,
                    temperature=cfg.train.kd_temperature,
                    confidence_gated_kd=cfg.train.confidence_gated_kd,
                    tail_token_weight=cfg.train.tail_token_weight,
                    eos_token_weight=cfg.train.eos_token_weight,
                    eos_token_id=tokenizer.eos_token_id,
                    kd_gold_prob_threshold=cfg.train.kd_gold_prob_threshold,
                    early_span_weighting=cfg.train.early_span_weighting,
                )

        assert mem is not None
        final = batch["final"]
        ft_vals, ft_idx, ft_tgt = dcm.forward_teacher_topk(
            final["teacher_input_ids"].to(device),
            final["teacher_attention_mask"].to(device),
            final["teacher_labels"].to(device),
            top_k=top_k,
            chunk_batch_size=4,
        )
        fs_logits = dcm.forward_student(
            final["student_input_ids"].to(device),
            final["student_attention_mask"].to(device),
            mem.repeat_interleave(batch["final_q_per_ep"]),
            enable_static=True,
        )
        final_loss, stats = compute_distillation_loss_from_topk(
            fs_logits,
            final["student_labels"].to(device),
            ft_vals,
            ft_idx,
            ft_tgt,
            lambda_kd=cfg.train.lambda_kd,
            lambda_lm=cfg.train.lambda_lm,
            temperature=cfg.train.kd_temperature,
            confidence_gated_kd=cfg.train.confidence_gated_kd,
            tail_token_weight=cfg.train.tail_token_weight,
            eos_token_weight=cfg.train.eos_token_weight,
            eos_token_id=tokenizer.eos_token_id,
            kd_gold_prob_threshold=cfg.train.kd_gold_prob_threshold,
            early_span_weighting=cfg.train.early_span_weighting,
        )

        total_loss = final_loss
        if inter_loss is not None:
            total_loss = total_loss + 0.5 * inter_loss
        mean_rp = torch.stack(repel_vals).mean() if repel_vals else final_loss.new_zeros(())
        if cfg.writer.attn_repel_weight > 0.0 and repel_vals:
            total_loss = total_loss + float(cfg.writer.attn_repel_weight) * mean_rp
        mean_ko = torch.stack(orth_vals).mean() if orth_vals else final_loss.new_zeros(())
        if cfg.writer.key_orth_weight > 0.0 and orth_vals:
            total_loss = total_loss + float(cfg.writer.key_orth_weight) * mean_ko
        mean_ke = torch.stack(ent_vals).mean() if ent_vals else final_loss.new_zeros(())
        if cfg.writer.key_attn_entropy_weight > 0.0 and ent_vals:
            total_loss = total_loss + float(cfg.writer.key_attn_entropy_weight) * mean_ke
        mean_dg = torch.stack(dg_vals).mean() if dg_vals else final_loss.new_zeros(())
        if cfg.writer.distractor_gate_weight > 0.0 and dg_vals:
            total_loss = total_loss + float(cfg.writer.distractor_gate_weight) * mean_dg
        mean_ec = torch.stack(ec_vals).mean() if ec_vals else final_loss.new_zeros(())
        if cfg.writer.erase_collateral_weight > 0.0 and ec_vals:
            total_loss = total_loss + float(cfg.writer.erase_collateral_weight) * mean_ec
        mean_mw = torch.stack(mw_vals).mean() if mw_vals else final_loss.new_zeros(())
        if cfg.writer.min_write_weight > 0.0 and mw_vals:
            total_loss = total_loss + float(cfg.writer.min_write_weight) * mean_mw

        (total_loss / cfg.train.grad_accum_steps).backward()
        accum_counter += 1

        for key in ("loss", "kd_loss", "lm_loss", "token_acc"):
            running[key] += stats[key] / cfg.train.grad_accum_steps
        running["kd_keep"] += stats["kd_keep_ratio"] / cfg.train.grad_accum_steps
        running["repel"] += float(mean_rp.detach().item()) / cfg.train.grad_accum_steps
        running["key_orth"] += float(mean_ko.detach().item()) / cfg.train.grad_accum_steps
        running["key_ent"] += float(mean_ke.detach().item()) / cfg.train.grad_accum_steps
        running["distractor_gate"] += float(mean_dg.detach().item()) / cfg.train.grad_accum_steps
        running["erase_collat"] += float(mean_ec.detach().item()) / cfg.train.grad_accum_steps
        running["min_write"] += float(mean_mw.detach().item()) / cfg.train.grad_accum_steps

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
                "active_slots": mem.mean_usage(),
                **running,
            }
            pbar.set_postfix(
                loss=f"{record['loss']:.3f}",
                lm=f"{record['lm_loss']:.3f}",
                kd_keep=f"{record['kd_keep']:.2f}",
                slots=f"{record['active_slots']:.1f}",
            )
            with metrics_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

        running = _zero_running()

        if global_step % cfg.train.eval_every == 0 or global_step == cfg.train.max_steps:
            val_rec: dict[str, Any] = {"step": global_step}
            lm_vals: list[float] = []
            for s_name, s_eps in val_suites.items():
                s_m = evaluate_suite(
                    dcm=dcm,
                    tokenizer=tokenizer,
                    episodes=s_eps,
                    collator=collator,
                    max_new_tokens=cfg.train.max_new_tokens,
                    device=device,
                    suite_name=s_name,
                )
                val_rec.update(s_m)
                lm_vals.append(s_m[f"{s_name}_lm"])

            squad_ep = val_rec.get("squad_ep_f1", 0.0)
            squad_n1_ep = val_rec.get("squad_n1_ep_f1", 0.0)
            hotpot_ep = val_rec.get("hotpot_ep_f1", 0.0)
            dial_fact = val_rec.get("dialogue_fact", val_rec.get("dialogue_f1", 0.0))
            v3_em = val_rec.get("v3_em", 0.0)
            if "squad_n1" in val_suites:
                composite = (
                    0.25 * squad_ep
                    + 0.10 * squad_n1_ep
                    + 0.25 * hotpot_ep
                    + 0.25 * dial_fact
                    + 0.15 * v3_em
                )
            else:
                composite = (
                    0.30 * squad_ep
                    + 0.25 * hotpot_ep
                    + 0.30 * dial_fact
                    + 0.15 * v3_em
                )
            val_rec["composite_score"] = composite
            mean_val_lm = sum(lm_vals) / max(1, len(lm_vals))

            n1_line = (
                f"  SQuAD N1: F1={val_rec.get('squad_n1_f1',0)*100:.1f}% | EpF1={squad_n1_ep*100:.1f}% | "
                f"slots={val_rec.get('squad_n1_slots',0):.1f} | lm={val_rec.get('squad_n1_lm',0):.2f} "
                f"(Empty={val_rec.get('squad_n1_empty_f1',0)*100:.1f}%, Swp={val_rec.get('squad_n1_swapped_f1',0)*100:.1f}%, T={val_rec.get('squad_n1_teacher_f1',0)*100:.1f}%)\n"
                if "squad_n1" in val_suites
                else ""
            )
            print(
                f"\n[Eval @ step {global_step}] Score={composite*100:.1f}%\n"
                f"{n1_line}"
                f"  SQuAD   : F1={val_rec.get('squad_f1',0)*100:.1f}% | EpF1={squad_ep*100:.1f}% | "
                f"slots={val_rec.get('squad_slots',0):.1f} | lm={val_rec.get('squad_lm',0):.2f} "
                f"(Empty={val_rec.get('squad_empty_f1',0)*100:.1f}%, Swp={val_rec.get('squad_swapped_f1',0)*100:.1f}%, T={val_rec.get('squad_teacher_f1',0)*100:.1f}%)\n"
                f"  Hotpot  : F1={val_rec.get('hotpot_f1',0)*100:.1f}% | EpF1={hotpot_ep*100:.1f}% | "
                f"slots={val_rec.get('hotpot_slots',0):.1f} | lm={val_rec.get('hotpot_lm',0):.2f} "
                f"(Empty={val_rec.get('hotpot_empty_f1',0)*100:.1f}%, Swp={val_rec.get('hotpot_swapped_f1',0)*100:.1f}%, T={val_rec.get('hotpot_teacher_f1',0)*100:.1f}%)\n"
                f"  Dialogue: Fact={dial_fact*100:.1f}% (Swp={val_rec.get('dialogue_swapped_fact',0)*100:.1f}%) | "
                f"Gold={val_rec.get('dialogue_contains',0)*100:.1f}% | UpdGold={val_rec.get('dialogue_upd_gold',0)*100:.1f}% | "
                f"Stale={val_rec.get('dialogue_stale_leak',0)*100:.1f}% | slots={val_rec.get('dialogue_slots',0):.1f} (T={val_rec.get('dialogue_teacher_f1',0)*100:.1f}%)\n"
                f"  Synth v3: EM={v3_em*100:.1f}% | UpdGold={val_rec.get('v3_upd_gold',0)*100:.1f}% | Stale={val_rec.get('v3_stale_leak',0)*100:.1f}% | "
                f"slots={val_rec.get('v3_slots',0):.1f} (T={val_rec.get('v3_teacher_em',0)*100:.1f}%)"
            )

            with metrics_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(val_rec) + "\n")

            improved = composite > best_score or (
                composite == best_score and mean_val_lm < best_loss
            )
            if improved:
                best_score = composite
                best_loss = mean_val_lm
                dcm.save_checkpoint(
                    out_dir / "best.pt",
                    extra={"step": global_step, "val_metrics": val_rec},
                )

    pbar.close()
    dcm.save_checkpoint(out_dir / "last.pt", extra={"step": global_step})
    print(f"[Phase 3] Done. Best Composite Val Score: {best_score*100:.1f}% -> {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
