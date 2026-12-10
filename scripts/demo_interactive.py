"""Interactive and showcase live demo for Dynamic Context Matrix (DCM)."""

from __future__ import annotations

import argparse
import time
from typing import Any

import torch

from dcm.config import ExperimentConfig, load_config
from dcm.data.synthetic import format_chat_prompt
from dcm.dynamic_lora import DynamicMemoryState
from dcm.model import DCMModel, load_base_model_and_tokenizer


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def _encode_chunk_and_write(
    dcm: DCMModel,
    tokenizer: Any,
    chunk_text: str,
    max_chunk_tokens: int,
    device: torch.device,
) -> tuple[DynamicMemoryState, int, float, float]:
    """Encode raw context text into DynamicMemoryState and time the write pass."""
    chunk_ids_list = tokenizer.encode(chunk_text, add_special_tokens=False)
    if len(chunk_ids_list) > max_chunk_tokens:
        chunk_ids_list = chunk_ids_list[:max_chunk_tokens]
    if not chunk_ids_list:
        raise ValueError("Context must produce at least one token.")

    chunk_ids = torch.tensor([chunk_ids_list], dtype=torch.long, device=device)
    chunk_mask = torch.ones_like(chunk_ids)

    _sync_if_cuda(device)
    t0 = time.perf_counter()
    memory = dcm.write_memory(chunk_ids, chunk_mask)
    _sync_if_cuda(device)
    write_ms = (time.perf_counter() - t0) * 1000.0
    return memory, len(chunk_ids_list), write_ms, memory.memory_mib()


@torch.no_grad()
def _generate_answer(
    dcm: DCMModel,
    tokenizer: Any,
    user_text: str,
    memory: DynamicMemoryState | None,
    enable_static: bool,
    enable_thinking: bool,
    max_new_tokens: int,
    device: torch.device,
) -> str:
    prompt_str = format_chat_prompt(
        tokenizer, user_text, enable_thinking=enable_thinking
    )
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    out_ids = dcm.generate_with_memory(
        input_ids,
        attention_mask,
        memory,
        max_new_tokens=max_new_tokens,
        enable_static=enable_static,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=pad_id,
    )
    return tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()


def _ask(
    dcm: DCMModel,
    tokenizer: Any,
    chunk_text: str,
    question: str,
    memory: DynamicMemoryState,
    cfg: ExperimentConfig,
    max_new_tokens: int,
    device: torch.device,
    compare: bool = True,
    raw_prompt: bool = False,
) -> dict[str, str]:
    """Query DCM with zero context tokens, and optionally compare Teacher and Empty."""
    student_user = question if raw_prompt else f"Question:\n{question}"
    dcm_ans = _generate_answer(
        dcm=dcm,
        tokenizer=tokenizer,
        user_text=student_user,
        memory=memory,
        enable_static=True,
        enable_thinking=cfg.model.enable_thinking,
        max_new_tokens=max_new_tokens,
        device=device,
    )
    result = {"dcm": dcm_ans}
    if compare:
        result["empty"] = _generate_answer(
            dcm=dcm,
            tokenizer=tokenizer,
            user_text=student_user,
            memory=None,
            enable_static=False,
            enable_thinking=cfg.model.enable_thinking,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        teacher_user = f"Context:\n{chunk_text}\n\nQuestion:\n{question}"
        result["teacher"] = _generate_answer(
            dcm=dcm,
            tokenizer=tokenizer,
            user_text=teacher_user,
            memory=None,
            enable_static=False,
            enable_thinking=cfg.model.enable_thinking,
            max_new_tokens=max_new_tokens,
            device=device,
        )
    return result


def _run_showcase(
    dcm: DCMModel,
    tokenizer: Any,
    cfg: ExperimentConfig,
    max_new_tokens: int,
    device: torch.device,
) -> None:
    """Run three out-of-distribution live scenarios with unseen entities."""
    scenarios = [
        {
            "title": "Scenario 1: Key-Value Recall with Distractors",
            "chunk_text": (
                "Routine maintenance for corridor 7 was logged at 04:30 without incidents. "
                "Record: Kerem Akman works as Systems Lead in Istanbul, uses access code TR-7392K, and has security PIN 904218. "
                "Cooling loop pressure remained stable during inspection round 5. "
                "Record: Seda Demirci works as Security Architect in Ankara, uses access code AN-5184M, and has security PIN 637492. "
                "Badge reader firmware on gate 9 passed the automated checksum verification."
            ),
            "qas": [
                ("What is Kerem Akman's security PIN? Reply with only the exact value.", "904218"),
                ("Which city does Seda Demirci work in? Reply with only the city name.", "Ankara"),
                ("What is Kerem Akman's access code? Reply with only the exact value.", "TR-7392K"),
            ],
        },
        {
            "title": "Scenario 2: Fact Update / Overwrite",
            "chunk_text": (
                "Initial log: Tuna Kayaalp was assigned access code OL-1122A. "
                "Initial log: Selma Ozdemir was stationed in Izmir. "
                "The weekly inventory check confirmed 11 spare power cables in storage bay C. "
                "Record: Orhan Bilgin works as Platform Lead in Istanbul, uses access code PL-4490Z, and has security PIN 778899. "
                "Update notice: Tuna Kayaalp's access code was revoked and replaced with NW-8841B. "
                "Transfer notice: Selma Ozdemir relocated from Izmir to Antalya."
            ),
            "qas": [
                ("What is Tuna Kayaalp's current updated access code? Reply with only the exact code.", "NW-8841B"),
                ("Which city is Selma Ozdemir currently located in after the transfer? Reply with only the city name.", "Antalya"),
            ],
        },
        {
            "title": "Scenario 3: Multi-Hop Reasoning",
            "chunk_text": (
                "Airflow sensors in wing B reported steady temperature at 21 degrees Celsius. "
                "Assignment: Nehir Aras leads Project Boreal. "
                "Assignment: Orhan Bilgin leads Project Galata. "
                "Shift handover notes for sector D were archived in the local operations binder. "
                "Vault entry: Project Boreal uses master key BR-6632Q. "
                "Vault entry: Project Galata uses master key GL-2910P."
            ),
            "qas": [
                ("What is the master key for the project led by Nehir Aras? Reply with only the exact key.", "BR-6632Q"),
                ("What is the master key for the project led by Orhan Bilgin? Reply with only the exact key.", "GL-2910P"),
            ],
        },
    ]

    print("\n=== DCM Live Showcase (100% Unseen Entities, Context Discarded Before Querying) ===")
    total_q = 0
    dcm_hits = 0
    teacher_hits = 0

    for sc in scenarios:
        print(f"\n--- {sc['title']} ---")
        memory, num_tokens, write_ms, mem_mib = _encode_chunk_and_write(
            dcm=dcm,
            tokenizer=tokenizer,
            chunk_text=sc["chunk_text"],
            max_chunk_tokens=cfg.data.max_chunk_tokens,
            device=device,
        )
        print(
            f"Context: {num_tokens} tokens -> Compressed Matrix: {mem_mib:.2f} MiB "
            f"(write: {write_ms:.1f} ms) | Context now DISCARDED."
        )
        for question, expected in sc["qas"]:
            res = _ask(
                dcm=dcm,
                tokenizer=tokenizer,
                chunk_text=sc["chunk_text"],
                question=question,
                memory=memory,
                cfg=cfg,
                max_new_tokens=max_new_tokens,
                device=device,
                compare=True,
            )
            total_q += 1
            if res["dcm"].lower() == expected.lower():
                dcm_hits += 1
            if res["teacher"].lower() == expected.lower():
                teacher_hits += 1
            print(f"  Question               : {question}")
            print(f"  Expected               : {expected}")
            print(f"  Teacher (Full Context) : {res['teacher']}")
            print(f"  No Memory (Empty)      : {res['empty']}")
            print(f"  DCM (Context Discarded): {res['dcm']}")

    print(
        f"\nShowcase Summary: DCM {dcm_hits}/{total_q} | Teacher {teacher_hits}/{total_q}"
    )


def _run_repl(
    dcm: DCMModel,
    tokenizer: Any,
    cfg: ExperimentConfig,
    max_new_tokens: int,
    device: torch.device,
    compare: bool,
    raw_prompt: bool = False,
) -> None:
    """Interactive REPL: enter context, compress into DCM, drop context, query live."""
    print("\n=== DCM Interactive Demo ===")
    print("Paste/type context sentences. Submit an empty line to compress into memory.")
    print("Commands: '/new' to enter a new context, '/quit' to exit.\n")

    while True:
        print("Context (end with empty line, or '/quit'):")
        lines: list[str] = []
        while True:
            try:
                line = input()
            except EOFError:
                return
            if line.strip().lower() == "/quit":
                return
            if not line.strip():
                break
            lines.append(line.strip())

        chunk_text = " ".join(lines).strip()
        if not chunk_text:
            print("Empty context ignored; please enter at least one sentence.\n")
            continue

        memory, num_tokens, write_ms, mem_mib = _encode_chunk_and_write(
            dcm=dcm,
            tokenizer=tokenizer,
            chunk_text=chunk_text,
            max_chunk_tokens=cfg.data.max_chunk_tokens,
            device=device,
        )
        print(
            f"[Memory Ready] {num_tokens} tokens -> {mem_mib:.2f} MiB Dynamic LoRA "
            f"({write_ms:.1f} ms). Raw context discarded.\n"
        )

        while True:
            try:
                question = input("Question ('/new' or '/quit'): ").strip()
            except EOFError:
                return
            if not question:
                continue
            if question.lower() == "/quit":
                return
            if question.lower() == "/new":
                print()
                break

            res = _ask(
                dcm=dcm,
                tokenizer=tokenizer,
                chunk_text=chunk_text,
                question=question,
                memory=memory,
                cfg=cfg,
                max_new_tokens=max_new_tokens,
                device=device,
                compare=compare,
                raw_prompt=raw_prompt,
            )
            print(f"  DCM (Context Discarded): {res['dcm']}")
            if compare:
                print(f"  Teacher (Full Context) : {res['teacher']}")
                print(f"  No Memory (Empty)      : {res['empty']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive & Showcase DCM Demo")
    parser.add_argument(
        "--config", type=str, default="configs/phase1_v5_hard.yaml"
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--showcase", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--raw-prompt", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    extra = dcm.load_checkpoint(args.checkpoint)
    dcm.eval()
    print(f"[Demo] Loaded checkpoint {args.checkpoint} (step={extra.get('step', '?')})")

    if args.showcase:
        _run_showcase(
            dcm=dcm,
            tokenizer=tokenizer,
            cfg=cfg,
            max_new_tokens=args.max_new_tokens,
            device=device,
        )
    else:
        _run_repl(
            dcm=dcm,
            tokenizer=tokenizer,
            cfg=cfg,
            max_new_tokens=args.max_new_tokens,
            device=device,
            compare=args.compare,
            raw_prompt=args.raw_prompt,
        )


if __name__ == "__main__":
    main()
