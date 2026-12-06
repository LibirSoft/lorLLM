"""Phase 0: Upper-bound capacity sanity check (no Memory Writer).

Tests whether a single Dynamic LoRA state (B_t) optimized directly via AdamW
can store and recall unseen facts from a chunk when the LLM sees only questions.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random

import torch

from dcm.config import load_config
from dcm.data.synthetic import (
    DCMCollator,
    SyntheticExample,
    generate_synthetic_passage_and_qas,
    normalize_answer,
)
from dcm.dynamic_lora import (
    DynamicLayerState,
    DynamicMemoryState,
    inject_dynamic_lora,
)
from dcm.losses import compute_distillation_and_lm_loss
from dcm.model import load_base_model_and_tokenizer


def _decode_predictions(
    model,
    tokenizer,
    manager,
    gen_input_ids: torch.Tensor,
    gen_attention_mask: torch.Tensor,
    memory: DynamicMemoryState | None,
    max_new_tokens: int,
    base_only: bool = False,
) -> list[str]:
    ctx = (
        manager.base_only()
        if base_only
        else manager.with_memory(memory, enable_static=False)
    )
    with torch.no_grad(), ctx:
        out_ids = model.generate(
            input_ids=gen_input_ids,
            attention_mask=gen_attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_only = out_ids[:, gen_input_ids.shape[1] :]
    return [
        tokenizer.decode(row, skip_special_tokens=True).strip()
        for row in gen_only
    ]


def _exact_match(preds: list[str], golds: list[str]) -> float:
    hits = sum(
        1 for p, g in zip(preds, golds) if normalize_answer(p) == normalize_answer(g)
    )
    return hits / max(1, len(golds))


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0: DCM Capacity Sanity Check")
    parser.add_argument(
        "--config", type=str, default="configs/phase0_sanity.yaml", help="YAML config"
    )
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model_name:
        cfg.model.model_name = args.model_name
    if args.steps is not None:
        cfg.phase0.steps = args.steps
    if args.lr is not None:
        cfg.phase0.lr = args.lr

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    random.seed(cfg.data.seed)
    torch.manual_seed(cfg.data.seed)

    print(f"[Phase 0] Loading {cfg.model.model_name} on {device}...")
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    manager, target_specs = inject_dynamic_lora(base_model, cfg.lora)
    for p in base_model.parameters():
        p.requires_grad_(False)

    chunk_text, qas = generate_synthetic_passage_and_qas(
        split="val",
        num_facts=cfg.data.num_facts,
        distractor_sentences=cfg.data.distractor_sentences,
        seed=cfg.data.seed,
    )
    examples = [
        SyntheticExample(
            chunk_text=chunk_text,
            question=q,
            answer=a,
            task_type="key_value",
        )
        for q, a in qas
    ]

    collator = DCMCollator(
        tokenizer=tokenizer,
        max_chunk_tokens=cfg.data.max_chunk_tokens,
        max_query_tokens=cfg.data.max_query_tokens,
        max_teacher_tokens=cfg.data.max_teacher_tokens,
        enable_thinking=cfg.model.enable_thinking,
    )
    batch = collator(examples)

    teacher_gen_ids = batch["teacher_gen_input_ids"].to(device)
    teacher_gen_mask = batch["teacher_gen_attention_mask"].to(device)
    student_gen_ids = batch["student_gen_input_ids"].to(device)
    student_gen_mask = batch["student_gen_attention_mask"].to(device)
    student_input_ids = batch["student_input_ids"].to(device)
    student_attention_mask = batch["student_attention_mask"].to(device)
    student_labels = batch["student_labels"].to(device)
    golds = batch["answer_texts"]

    # 1. Baseline evaluations before optimization
    teacher_preds = _decode_predictions(
        base_model,
        tokenizer,
        manager,
        teacher_gen_ids,
        teacher_gen_mask,
        memory=None,
        max_new_tokens=cfg.phase0.max_new_tokens,
        base_only=True,
    )
    empty_preds = _decode_predictions(
        base_model,
        tokenizer,
        manager,
        student_gen_ids,
        student_gen_mask,
        memory=None,
        max_new_tokens=cfg.phase0.max_new_tokens,
        base_only=False,
    )

    # 2. Initialize a single shared session DynamicMemoryState (batch=1, broadcast to all QAs)
    leaf_layers: dict[str, DynamicLayerState] = {}
    opt_params: list[torch.Tensor] = []
    for spec in target_specs:
        b_param = torch.zeros(
            1,
            spec.out_features,
            cfg.lora.dynamic_rank,
            device=device,
            dtype=torch.float32,
            requires_grad=True,
        )
        opt_params.append(b_param)
        if cfg.lora.dynamic_mode == "dynamic_ab":
            a_param = (
                torch.randn(
                    1,
                    cfg.lora.dynamic_rank,
                    spec.in_features,
                    device=device,
                    dtype=torch.float32,
                )
                * 0.02
            ).requires_grad_(True)
            opt_params.append(a_param)
        else:
            a_param = None
        leaf_layers[spec.name] = DynamicLayerState(B=b_param, A=a_param)

    memory = DynamicMemoryState(leaf_layers)
    optimizer = torch.optim.AdamW(
        opt_params, lr=cfg.phase0.lr, weight_decay=cfg.phase0.weight_decay
    )

    print(
        f"[Phase 0] Target layers: {len(target_specs)} | "
        f"Rank: {cfg.lora.dynamic_rank} | "
        f"Session state: {memory.memory_mib():.2f} MiB (FP32 leaf)"
    )

    for step in range(1, cfg.phase0.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with manager.with_memory(memory, enable_static=False):
            logits = base_model(
                input_ids=student_input_ids,
                attention_mask=student_attention_mask,
                use_cache=False,
            ).logits
        loss, stats = compute_distillation_and_lm_loss(
            student_logits=logits,
            teacher_logits=None,
            student_labels=student_labels,
            teacher_labels=None,
            lambda_kd=0.0,
            lambda_lm=1.0,
        )
        loss.backward()
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == cfg.phase0.steps:
            print(
                f"  step {step:3d}/{cfg.phase0.steps} | "
                f"lm_loss={stats['lm_loss']:.4f} | token_acc={stats['token_acc']:.3f}"
            )

    dcm_preds = _decode_predictions(
        base_model,
        tokenizer,
        manager,
        student_gen_ids,
        student_gen_mask,
        memory=memory,
        max_new_tokens=cfg.phase0.max_new_tokens,
        base_only=False,
    )

    print("\n=== Phase 0 Question-by-Question Comparison ===")
    for i, ((q, gold), t_p, e_p, d_p) in enumerate(
        zip(qas, teacher_preds, empty_preds, dcm_preds), start=1
    ):
        print(f"[{i}] Q: {q}")
        print(f"    Gold: {gold} | Teacher: {t_p} | EmptyMem: {e_p} | DCM: {d_p}")

    print("\n=== Summary ===")
    print(f"Teacher (Full Context) EM : {_exact_match(teacher_preds, golds) * 100:.1f}%")
    print(f"Empty Memory (No Chunk) EM: {_exact_match(empty_preds, golds) * 100:.1f}%")
    print(f"Optimized DCM (Leaf B_t) EM: {_exact_match(dcm_preds, golds) * 100:.1f}%")


if __name__ == "__main__":
    main()
