"""Stage 1 X-Ray verification suite: SQuAD live outputs, invented passages, slices, and CF sweep."""

from __future__ import annotations

import argparse
import re
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

from dcm.config import load_config
from dcm.data.dense_probes import build_unique_squad_episodes, build_val_cf_probes
from dcm.data.multi_chunk import EpisodeQA, MultiChunkEpisode
from dcm.data.natural_episodes import (
    EXTRACTIVE_SYSTEM_PROMPTS,
    SquadMultiChunkSource,
    compute_em,
    compute_token_f1,
    max_metric_over_golds,
)
from dcm.data.synthetic import format_chat_prompt
from dcm.dynamic_lora import DynamicLayerState, DynamicMemoryState
from dcm.model import DCMModel, load_base_model_and_tokenizer

_NON_FIRST_CAP_RE = re.compile(r"\b[A-Z][a-zA-Z0-9'-]+\b")


def _pad_sequences(
    seqs: list[list[int]], pad_value: int, left_pad: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    ids = torch.full((bsz, max_len), pad_value, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        if not s:
            continue
        if left_pad:
            ids[i, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
            mask[i, max_len - len(s) :] = 1
        else:
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
    return ids, mask


def _slice_single_memory(mem: DynamicMemoryState, idx: int) -> DynamicMemoryState:
    return DynamicMemoryState(
        layers={
            name: DynamicLayerState(
                B=st.B[idx : idx + 1].detach().cpu(),
                A=st.A[idx : idx + 1].detach().cpu() if st.A is not None else None,
            )
            for name, st in mem.layers.items()
        }
    )


def _cat_memories(mems: Sequence[DynamicMemoryState]) -> DynamicMemoryState:
    first = mems[0]
    return DynamicMemoryState(
        layers={
            name: DynamicLayerState(
                B=torch.cat([m.layers[name].B for m in mems], dim=0),
                A=torch.cat([m.layers[name].A for m in mems], dim=0)
                if first.layers[name].A is not None
                else None,
            )
            for name in first.layers
        }
    )


def _scale_memory_b(mem: DynamicMemoryState, scale: float) -> DynamicMemoryState:
    return DynamicMemoryState(
        layers={
            name: DynamicLayerState(B=st.B * scale, A=st.A)
            for name, st in mem.layers.items()
        }
    )


@torch.no_grad()
def _write_memories_for_chunks(
    dcm: DCMModel,
    tokenizer: Any,
    chunks: Sequence[str],
    max_chunk_tokens: int,
    device: torch.device,
) -> list[DynamicMemoryState]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    mems: list[DynamicMemoryState] = []
    for start in range(0, len(chunks), 8):
        sub = chunks[start : start + 8]
        seqs = [tokenizer.encode(c, add_special_tokens=False)[:max_chunk_tokens] for c in sub]
        c_ids, c_mask = _pad_sequences(seqs, pad_id, left_pad=False)
        mem_batch = dcm.write_memory(c_ids.to(device), c_mask.to(device), prev_memory=None)
        for b in range(len(sub)):
            mems.append(_slice_single_memory(mem_batch, b))
    return mems


@torch.no_grad()
def _eval_per_qa(
    dcm: DCMModel,
    tokenizer: Any,
    items: Sequence[tuple[Optional[str], EpisodeQA]],
    memory: Optional[DynamicMemoryState],
    device: torch.device,
    max_ctx_tokens: int = 768,
    max_query_tokens: int = 224,
    max_new_tokens: int = 24,
    eval_batch_size: int = 8,
) -> list[dict[str, Any]]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_qa = EXTRACTIVE_SYSTEM_PROMPTS[0]

    mem_dev = memory.to(device=device, dtype=torch.bfloat16) if memory is not None else None
    ctx_mgr = (
        dcm.manager.base_only()
        if mem_dev is None
        else dcm.manager.with_memory(mem_dev, enable_static=False)
    )

    records: list[dict[str, Any]] = []
    with ctx_mgr:
        for start in range(0, len(items), eval_batch_size):
            batch = items[start : start + eval_batch_size]
            prompts: list[list[int]] = []
            for ctx_str, qa in batch:
                if ctx_str is not None:
                    user = f"Context:\n{ctx_str}\n\nQuestion:\n{qa.question}"
                    max_p = max_ctx_tokens - max_new_tokens
                else:
                    user = f"Question:\n{qa.question}"
                    max_p = max_query_tokens - max_new_tokens
                p_str = format_chat_prompt(
                    tokenizer,
                    user,
                    enable_thinking=False,
                    system_prompt=qa.system_prompt or sys_qa,
                )
                p_ids = tokenizer.encode(p_str, add_special_tokens=False)
                if len(p_ids) > max_p:
                    p_ids = p_ids[-max_p:]
                prompts.append(p_ids)

            gen_ids, gen_mask = _pad_sequences(prompts, pad_id, left_pad=True)
            gen_out = dcm.base_model.generate(
                input_ids=gen_ids.to(device),
                attention_mask=gen_mask.to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )
            preds = gen_out[:, gen_ids.shape[1] :]
            for b, (_ctx, qa) in enumerate(batch):
                pred_txt = tokenizer.decode(preds[b], skip_special_tokens=True).strip()
                alts = qa.alt_answers if qa.alt_answers else (qa.answer,)
                records.append(
                    {
                        "pred": pred_txt,
                        "f1": max_metric_over_golds(compute_token_f1, pred_txt, alts),
                        "em": max_metric_over_golds(compute_em, pred_txt, alts),
                    }
                )
    return records


@torch.no_grad()
def _score_qa_batch_details(
    dcm: DCMModel,
    tokenizer: Any,
    qas: Sequence[EpisodeQA],
    target_answers: Sequence[str],
    memory: Optional[DynamicMemoryState],
    device: torch.device,
) -> tuple[list[float], list[float], list[bool], list[bool]]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    sys_qa = EXTRACTIVE_SYSTEM_PROMPTS[0]

    seqs: list[list[int]] = []
    lbls: list[list[int]] = []
    for qa, ans in zip(qas, target_answers):
        ans_ids = tokenizer.encode(ans.strip(), add_special_tokens=False)
        if eos_id is not None:
            ans_ids = ans_ids + [eos_id]
        p_str = format_chat_prompt(
            tokenizer,
            f"Question:\n{qa.question}",
            enable_thinking=False,
            system_prompt=qa.system_prompt or sys_qa,
        )
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        seqs.append(p_ids + ans_ids)
        lbls.append([-100] * len(p_ids) + ans_ids)

    in_ids, in_mask = _pad_sequences(seqs, pad_id, left_pad=False)
    in_lbls, _ = _pad_sequences(lbls, -100, left_pad=False)
    mem_dev = memory.to(device=device, dtype=torch.bfloat16) if memory is not None else None
    ctx_mgr = (
        dcm.manager.base_only()
        if mem_dev is None
        else dcm.manager.with_memory(mem_dev, enable_static=False)
    )
    with ctx_mgr:
        out = dcm.base_model(input_ids=in_ids.to(device), attention_mask=in_mask.to(device), use_cache=False)

    shift_logits = out.logits[:, :-1, :]
    shift_labels = in_lbls[:, 1:].to(device)
    nll_all_list: list[float] = []
    nll_tok0_list: list[float] = []
    top1_list: list[bool] = []
    top5_list: list[bool] = []
    for b in range(len(qas)):
        vm = shift_labels[b] != -100
        vl = shift_logits[b][vm].float()
        vt = shift_labels[b][vm]
        losses = F.cross_entropy(vl, vt, reduction="none")
        nll_all_list.append(float(losses.mean().item()))
        nll_tok0_list.append(float(losses[0].item()))
        t0_gold = int(vt[0].item())
        top5_ids = vl[0].topk(5, dim=-1).indices.tolist()
        top1_list.append(top5_ids[0] == t0_gold)
        top5_list.append(t0_gold in top5_ids)
    return nll_all_list, nll_tok0_list, top1_list, top5_list


def _score_qa_batch_nll(
    dcm: DCMModel,
    tokenizer: Any,
    qas: Sequence[EpisodeQA],
    target_answers: Sequence[str],
    memory: Optional[DynamicMemoryState],
    device: torch.device,
) -> tuple[list[float], list[float]]:
    nll_all, nll_t0, _, _ = _score_qa_batch_details(
        dcm, tokenizer, qas, target_answers, memory, device
    )
    return nll_all, nll_t0


def _has_non_first_entity_overlap(question: str, chunk: str) -> bool:
    tokens = question.split()
    if len(tokens) <= 1:
        return False
    tail = " ".join(tokens[1:])
    chunk_l = chunk.lower()
    for m in _NON_FIRST_CAP_RE.finditer(tail):
        if m.group(0).lower() in chunk_l:
            return True
    return False


def _classify_answer_type(answer: str) -> str:
    ans = answer.strip().strip("\"'`()[].,;:!?")
    if any(ch.isdigit() for ch in ans):
        return "number/date"
    if any(ch.isupper() for ch in ans):
        return "proper_noun"
    return "ordinary_phrase"


def _invented_episodes() -> list[MultiChunkEpisode]:
    sys_qa = EXTRACTIVE_SYSTEM_PROMPTS[0]
    specs = [
        (
            "Karpex-9V Engine Specification: The Karpex-9V modular hybrid engine is manufactured "
            "exclusively in the coastal town of Brevik by Nordvane Motors. Under full bench testing, "
            "it delivers a peak torque rating of 642 Nm while cruising cleanly at 2,100 RPM. "
            "Engineers formulated a synthetic dielectric fluid called Zeltron-4 as its closed-loop "
            "coolant to prevent thermal drift during sustained desert endurance runs.",
            [
                ("Where is the Karpex-9V engine manufactured?", "Brevik"),
                ("What is the peak torque rating of the Karpex-9V engine?", "642 Nm"),
                ("Which coolant does the Karpex-9V engine use?", "Zeltron-4"),
            ],
        ),
        (
            "Veltro Robotics Corporate Brief: Veltro Robotics was founded in 2029 by systems "
            "architect Marek Solin after leaving maritime automation research. The company moved "
            "its engineering headquarters to the mountain city of Kastoria to test cold-weather "
            "actuators. Its flagship inspection robot, named Orbis-7, autonomously maps flooded "
            "copper mines without external GPS beacons.",
            [
                ("Who founded Veltro Robotics?", "Marek Solin"),
                ("In what year was Veltro Robotics founded?", "2029"),
                ("What is Veltro Robotics' flagship inspection robot called?", "Orbis-7"),
            ],
        ),
        (
            "Field Profile — Yusa Demir: Yusa Demir works as a turbine acoustician in the Arctic "
            "port city of Troms, calibrating offshore wind blades against ice vibration. On snowy "
            "commutes along the fjord highway, he drives a copper hatchback fitted with heated "
            "ceramic wipers. During night shifts at the monitoring station, his favorite tea is "
            "bergamot oolong brewed in a steel thermos.",
            [
                ("What is Yusa Demir's profession?", "turbine acoustician"),
                ("In which city does Yusa Demir work?", "Troms"),
                ("What is Yusa Demir's favorite tea?", "bergamot oolong"),
            ],
        ),
        (
            "Orbital Telemetry Log — Kora-14: The Kora-14 atmospheric probe launched cleanly "
            "from Sable Atoll using a two-stage methane booster. Its sealed magnetometer module "
            "gives the spacecraft a total payload mass of 418 kg. Mission controllers locked the "
            "craft into a stable polar reconnaissance track with an orbit period of 19 hours.",
            [
                ("Where did the Kora-14 probe launch from?", "Sable Atoll"),
                ("What is the payload mass of the Kora-14 probe?", "418 kg"),
                ("What is the orbit period of Kora-14?", "19 hours"),
            ],
        ),
    ]
    episodes: list[MultiChunkEpisode] = []
    for chunk, qas in specs:
        ep_qas = [
            EpisodeQA(
                question=q,
                answer=a,
                task_type="invented",
                source_chunk=0,
                eval_chunk=1,
                system_prompt=sys_qa,
                use_qa_header=True,
            )
            for q, a in qas
        ]
        episodes.append(MultiChunkEpisode(chunks=[chunk], intermediate_qas=[], final_qas=ep_qas, source="invented"))
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 X-Ray Verification Suite")
    parser.add_argument("--config", type=str, default="configs/phase4_direct_kv_r16_s1.yaml")
    parser.add_argument("--checkpoint", type=str, default="runs/phase4_direct_kv_r16_s1/best.pt")
    parser.add_argument("--val-seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    val_seed = int(args.val_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    dcm = DCMModel(base_model, cfg)
    extra = dcm.load_checkpoint(args.checkpoint)
    dcm.eval()
    print(f"[Loaded] checkpoint={args.checkpoint} (saved step={extra.get('step', '?')}, val_seed={val_seed})")

    # Check 0: Exact DeltaW MiB + zero train/val title overlap
    with torch.no_grad():
        d_ids = torch.ones((1, 32), dtype=torch.long, device=device)
        d_mask = torch.ones((1, 32), dtype=torch.long, device=device)
        d_mem = dcm.write_memory(d_ids, d_mask, prev_memory=None)
        delta_w_mib = d_mem.to(dtype=torch.bfloat16).memory_mib()
    squad_train = SquadMultiChunkSource(split="train", seed=cfg.data.seed, max_chunk_words=cfg.data.max_chunk_words)
    squad_val = SquadMultiChunkSource(split="val", seed=val_seed, max_chunk_words=cfg.data.max_chunk_words)
    overlap = {a["title"] for a in squad_train.articles} & {a["title"] for a in squad_val.articles}
    assert abs(delta_w_mib - 5.25) < 1e-3, f"Expected 5.25 MiB, got {delta_w_mib:.4f}"
    assert not overlap, f"Train/Val title overlap found: {list(overlap)[:5]}"
    print(
        f"[Check 0] Read-time DeltaW (BF16) = {delta_w_mib:.3f} MiB ({delta_w_mib * 1024.0 / 112.0:.1f} KV tok) | "
        f"Train/Val title overlap = 0"
    )

    # Test 1 & Test 3 data: exact 32 unseen SQuAD val paragraphs
    val_episodes = build_unique_squad_episodes(
        squad_val,
        num_paragraphs=cfg.data.val_squad_n1_samples or 32,
        max_qas_per_para=4,
        seed=val_seed,
        offset=19_000,
    )
    val_mems = _write_memories_for_chunks(
        dcm, tokenizer, [ep.chunks[0] for ep in val_episodes], cfg.data.max_chunk_tokens, device
    )

    rows: list[dict[str, Any]] = []
    n_val = len(val_episodes)
    for i, ep in enumerate(val_episodes):
        items_no_ctx = [(None, qa) for qa in ep.final_qas]
        items_teacher = [(ep.chunks[0], qa) for qa in ep.final_qas]
        golds = [qa.answer for qa in ep.final_qas]
        e_recs = _eval_per_qa(dcm, tokenizer, items_no_ctx, None, device, max_new_tokens=cfg.train.max_new_tokens)
        s_recs = _eval_per_qa(
            dcm, tokenizer, items_no_ctx, val_mems[(i + 1) % n_val], device, max_new_tokens=cfg.train.max_new_tokens
        )
        d_recs = _eval_per_qa(dcm, tokenizer, items_no_ctx, val_mems[i], device, max_new_tokens=cfg.train.max_new_tokens)
        t_recs = _eval_per_qa(dcm, tokenizer, items_teacher, None, device, max_new_tokens=cfg.train.max_new_tokens)

        e_nll, _, e_t1, e_t5 = _score_qa_batch_details(dcm, tokenizer, ep.final_qas, golds, None, device)
        s_nll, _, s_t1, s_t5 = _score_qa_batch_details(
            dcm, tokenizer, ep.final_qas, golds, val_mems[(i + 1) % n_val], device
        )
        d_nll, _, d_t1, d_t5 = _score_qa_batch_details(
            dcm, tokenizer, ep.final_qas, golds, val_mems[i], device
        )
        for qa, e, s, d, t, en, et1, et5, sn, st1, st5, dn, dt1, dt5 in zip(
            ep.final_qas, e_recs, s_recs, d_recs, t_recs,
            e_nll, e_t1, e_t5, s_nll, s_t1, s_t5, d_nll, d_t1, d_t5
        ):
            e["nll"], e["top1"], e["top5"] = en, et1, et5
            s["nll"], s["top1"], s["top5"] = sn, st1, st5
            d["nll"], d["top1"], d["top5"] = dn, dt1, dt5
            rows.append(
                {
                    "ep_idx": i,
                    "chunk": ep.chunks[0],
                    "qa": qa,
                    "empty": e,
                    "swp": s,
                    "dcm": d,
                    "teacher": t,
                    "n_words": len(qa.answer.strip().split()),
                    "ent_overlap": _has_non_first_entity_overlap(qa.question, ep.chunks[0]),
                    "ans_type": _classify_answer_type(qa.answer),
                }
            )

    def _avg_f1(sub: list[dict[str, Any]], key: str) -> float:
        return 100.0 * sum(r[key]["f1"] for r in sub) / max(1, len(sub))

    def _avg_em(sub: list[dict[str, Any]], key: str) -> float:
        return 100.0 * sum(r[key]["em"] for r in sub) / max(1, len(sub))

    def _avg_metric(sub: list[dict[str, Any]], key: str, field: str) -> float:
        return sum(float(r[key][field]) for r in sub) / max(1, len(sub))

    print(
        f"\n=== TEST 1: UNSEEN SQUAD VAL ({len(rows)} QAs across {n_val} paras) ===\n"
        f"Overall F1: Empty={_avg_f1(rows, 'empty'):.1f}% | Swapped={_avg_f1(rows, 'swp'):.1f}% | "
        f"DCM={_avg_f1(rows, 'dcm'):.1f}% (EM={_avg_em(rows, 'dcm'):.1f}%) | Teacher={_avg_f1(rows, 'teacher'):.1f}% | "
        f"DCM-Swp={_avg_f1(rows, 'dcm') - _avg_f1(rows, 'swp'):+.1f}pp\n"
        f"NLL / Tok0 Acc:\n"
        f"  Empty  : NLL={_avg_metric(rows, 'empty', 'nll'):.3f} | Top1={100*_avg_metric(rows, 'empty', 'top1'):.1f}% | Top5={100*_avg_metric(rows, 'empty', 'top5'):.1f}%\n"
        f"  Swapped: NLL={_avg_metric(rows, 'swp', 'nll'):.3f} | Top1={100*_avg_metric(rows, 'swp', 'top1'):.1f}% | Top5={100*_avg_metric(rows, 'swp', 'top5'):.1f}%\n"
        f"  DCM    : NLL={_avg_metric(rows, 'dcm', 'nll'):.3f} | Top1={100*_avg_metric(rows, 'dcm', 'top1'):.1f}% | Top5={100*_avg_metric(rows, 'dcm', 'top5'):.1f}%"
    )
    t1_ok = [r for r in rows if r["dcm"]["top1"]]
    t1_bad = [r for r in rows if not r["dcm"]["top1"]]
    print(
        f"NLL-F1 Decomposition:\n"
        f"  DCM F1 when tok0 Top-1 RIGHT (n={len(t1_ok):3d}): {_avg_f1(t1_ok, 'dcm'):.1f}% (EM={_avg_em(t1_ok, 'dcm'):.1f}%) | Teacher={_avg_f1(t1_ok, 'teacher'):.1f}%\n"
        f"  DCM F1 when tok0 Top-1 WRONG (n={len(t1_bad):3d}): {_avg_f1(t1_bad, 'dcm'):.1f}% (EM={_avg_em(t1_bad, 'dcm'):.1f}%) | Teacher={_avg_f1(t1_bad, 'teacher'):.1f}%"
    )
    for lbl, sub in (
        ("Len 1 word  ", [r for r in rows if r["n_words"] == 1]),
        ("Len 2-3 wds ", [r for r in rows if 2 <= r["n_words"] <= 3]),
        ("Len 4+ wds  ", [r for r in rows if r["n_words"] >= 4]),
    ):
        print(
            f"  {lbl} (n={len(sub):3d}): DCM F1={_avg_f1(sub, 'dcm'):.1f}% EM={_avg_em(sub, 'dcm'):.1f}% | "
            f"Swp F1={_avg_f1(sub, 'swp'):.1f}% | Teacher F1={_avg_f1(sub, 'teacher'):.1f}%"
        )

    wins = [r for r in rows if r["dcm"]["f1"] > max(r["empty"]["f1"], r["swp"]["f1"]) + 0.3][:6]
    fails = [
        r
        for r in rows
        if r["teacher"]["f1"] >= 0.8 and r["dcm"]["f1"] <= 0.5 and r not in wins
    ][:3]
    multi = [r for r in rows if r["n_words"] >= 2 and r not in wins and r not in fails][:3]

    def _print_squad_group(title: str, group: list[dict[str, Any]]) -> None:
        print(f"\n--- {title} ---")
        for r in group:
            print(
                f"Q: {r['qa'].question}\n"
                f"  Gold={r['qa'].answer!r} | Empty={r['empty']['pred']!r} (F1={r['empty']['f1']*100:.0f}%) | "
                f"Swp={r['swp']['pred']!r} (F1={r['swp']['f1']*100:.0f}%) | "
                f"DCM={r['dcm']['pred']!r} (F1={r['dcm']['f1']*100:.0f}%) | "
                f"Teacher={r['teacher']['pred']!r} (F1={r['teacher']['f1']*100:.0f}%)"
            )

    _print_squad_group("6 Wins (DCM > max(Empty, Swapped) + 0.3)", wins)
    _print_squad_group("3 Partial/Misses (Teacher succeeds, DCM partial/miss)", fails)
    _print_squad_group("3 Multi-word Gold Answers", multi)

    # Test 2: Zero-Pretraining-Prior Invented Passages (12 QAs)
    inv_eps = _invented_episodes()
    inv_mems = _write_memories_for_chunks(
        dcm, tokenizer, [ep.chunks[0] for ep in inv_eps], cfg.data.max_chunk_tokens, device
    )
    inv_rows: list[dict[str, Any]] = []
    for i, ep in enumerate(inv_eps):
        items_no_ctx = [(None, qa) for qa in ep.final_qas]
        items_teacher = [(ep.chunks[0], qa) for qa in ep.final_qas]
        e_recs = _eval_per_qa(dcm, tokenizer, items_no_ctx, None, device, max_new_tokens=cfg.train.max_new_tokens)
        s_recs = _eval_per_qa(
            dcm, tokenizer, items_no_ctx, inv_mems[(i + 1) % len(inv_eps)], device, max_new_tokens=cfg.train.max_new_tokens
        )
        d_recs = _eval_per_qa(dcm, tokenizer, items_no_ctx, inv_mems[i], device, max_new_tokens=cfg.train.max_new_tokens)
        t_recs = _eval_per_qa(dcm, tokenizer, items_teacher, None, device, max_new_tokens=cfg.train.max_new_tokens)
        for qa, e, s, d, t in zip(ep.final_qas, e_recs, s_recs, d_recs, t_recs):
            inv_rows.append({"qa": qa, "empty": e, "swp": s, "dcm": d, "teacher": t})

    print(
        f"\n=== TEST 2: INVENTED ZERO-PRIOR PASSAGES ({len(inv_rows)} QAs across {len(inv_eps)} passages) ===\n"
        f"Empty   : F1={_avg_f1(inv_rows, 'empty'):.1f}% EM={_avg_em(inv_rows, 'empty'):.1f}%\n"
        f"Swapped : F1={_avg_f1(inv_rows, 'swp'):.1f}% EM={_avg_em(inv_rows, 'swp'):.1f}%\n"
        f"DCM     : F1={_avg_f1(inv_rows, 'dcm'):.1f}% EM={_avg_em(inv_rows, 'dcm'):.1f}%\n"
        f"Teacher : F1={_avg_f1(inv_rows, 'teacher'):.1f}% EM={_avg_em(inv_rows, 'teacher'):.1f}%"
    )
    for r in inv_rows:
        print(
            f"Q: {r['qa'].question}\n"
            f"  Gold={r['qa'].answer!r} | Empty={r['empty']['pred']!r} | Swp={r['swp']['pred']!r} | "
            f"DCM={r['dcm']['pred']!r} (F1={r['dcm']['f1']*100:.0f}%) | Teacher={r['teacher']['pred']!r}"
        )

    # Test 3: Cheat-Detector Slice Breakdown
    slices = [
        ("Words: 1-word", [r for r in rows if r["n_words"] == 1]),
        ("Words: 2+ words", [r for r in rows if r["n_words"] >= 2]),
        ("Q->Chunk CapOverlap: YES", [r for r in rows if r["ent_overlap"]]),
        ("Q->Chunk CapOverlap: NO", [r for r in rows if not r["ent_overlap"]]),
        ("Type: number/date", [r for r in rows if r["ans_type"] == "number/date"]),
        ("Type: proper_noun", [r for r in rows if r["ans_type"] == "proper_noun"]),
        ("Type: ordinary_phrase", [r for r in rows if r["ans_type"] == "ordinary_phrase"]),
    ]
    print(f"\n=== TEST 3: SQUAD VAL CHEAT-DETECTOR SLICES ({len(rows)} QAs) ===")
    print(f"{'Slice':<26} {'N':>4} {'Empty':>7} {'Swapped':>8} {'DCM':>7} {'DCM-Swp':>8} {'Teacher':>8}")
    for name, sub in slices:
        e_f1 = _avg_f1(sub, "empty")
        s_f1 = _avg_f1(sub, "swp")
        d_f1 = _avg_f1(sub, "dcm")
        t_f1 = _avg_f1(sub, "teacher")
        print(f"{name:<26} {len(sub):>4} {e_f1:>6.1f}% {s_f1:>7.1f}% {d_f1:>6.1f}% {d_f1 - s_f1:>+7.1f}pp {t_f1:>7.1f}%")

    # Test 4: Counterfactual Rontgen + Read-Time B Scale Sweep (1.0x, 1.5x, 2.0x)
    cf_pool = build_unique_squad_episodes(
        squad_val, num_paragraphs=96, max_qas_per_para=4, seed=val_seed, offset=31_000
    )
    cf_probes = build_val_cf_probes(cf_pool, seed=val_seed, max_probes=cfg.data.val_cf_samples or 32)
    cf_mems = _write_memories_for_chunks(
        dcm, tokenizer, [p["cf_chunk"] for p in cf_probes], cfg.data.max_chunk_tokens, device
    )
    empty_cf_preds = _eval_per_qa(
        dcm, tokenizer, [(None, p["qa"]) for p in cf_probes], None, device, max_new_tokens=cfg.train.max_new_tokens
    )

    print(f"\n=== TEST 4: COUNTERFACTUAL RONTGEN ({len(cf_probes)} unseen CF probes) ===")
    scale_1x_preds: list[str] = []
    for scale in (1.0, 1.5, 2.0):
        scaled_mems = [_scale_memory_b(m, scale) for m in cf_mems]
        orig_nlls: list[float] = []
        cf_nlls: list[float] = []
        f1_cf_sum = 0.0
        f1_orig_sum = 0.0
        cur_preds: list[str] = []
        for start in range(0, len(cf_probes), 8):
            sub = cf_probes[start : start + 8]
            cat_mem = _cat_memories(scaled_mems[start : start + 8])
            sub_qas = [p["qa"] for p in sub]
            o_all, _ = _score_qa_batch_nll(dcm, tokenizer, sub_qas, [p["gold_orig"] for p in sub], cat_mem, device)
            c_all, _ = _score_qa_batch_nll(dcm, tokenizer, sub_qas, [p["gold_cf"] for p in sub], cat_mem, device)
            orig_nlls.extend(o_all)
            cf_nlls.extend(c_all)
            recs = _eval_per_qa(
                dcm,
                tokenizer,
                [(None, p["qa"]) for p in sub],
                cat_mem,
                device,
                max_new_tokens=cfg.train.max_new_tokens,
                eval_batch_size=len(sub),
            )
            for p, rec in zip(sub, recs):
                cur_preds.append(rec["pred"])
                f1_cf_sum += compute_token_f1(rec["pred"], p["gold_cf"])
                f1_orig_sum += compute_token_f1(rec["pred"], p["gold_orig"])
        if scale == 1.0:
            scale_1x_preds = cur_preds
        n_cf = len(cf_probes)
        p_new = 100.0 * sum(1 for c, o in zip(cf_nlls, orig_nlls) if c < o) / n_cf
        print(
            f"Scale {scale:.1f}x | P(new>old)={p_new:.1f}% | NLL_cf={sum(cf_nlls)/n_cf:.3f} | "
            f"NLL_orig={sum(orig_nlls)/n_cf:.3f} | F1_cf={100.0*f1_cf_sum/n_cf:.1f}% | F1_orig={100.0*f1_orig_sum/n_cf:.1f}%"
        )

    print("\n--- 6 Concrete CF Examples (1.0x) ---")
    for idx in range(min(6, len(cf_probes))):
        p = cf_probes[idx]
        print(
            f"Q: {p['qa'].question}\n"
            f"  Orig={p['gold_orig']!r} | CF_new={p['gold_cf']!r} | "
            f"Empty={empty_cf_preds[idx]['pred']!r} | DCM={scale_1x_preds[idx]!r}"
        )

    # Test 5: Astra Zero-Retraining Ablations & Geometry Diagnostics
    print("\n=== TEST 5: ASTRA ABLATIONS & GEOMETRY DIAGNOSTICS ===")

    # 5A: val_base_skip causal ablation (0.0x, 0.5x, 1.0x, 1.5x)
    base_skips = getattr(dcm.writer, "val_base_skip_scales", None)
    if base_skips is not None and len(base_skips) > 0:
        orig_skips = {k: p.detach().clone() for k, p in base_skips.items()}
        try:
            print("--- 5A: val_base_skip Scale Sweep (0.0x, 0.5x, 1.0x, 1.5x) ---")
            with torch.no_grad():
                for mult in (0.0, 0.5, 1.0, 1.5):
                    for k, p in base_skips.items():
                        p.copy_(orig_skips[k] * mult)
                    sq_mems = _write_memories_for_chunks(
                        dcm, tokenizer, [ep.chunks[0] for ep in val_episodes], cfg.data.max_chunk_tokens, device
                    )
                    iv_mems = _write_memories_for_chunks(
                        dcm, tokenizer, [ep.chunks[0] for ep in inv_eps], cfg.data.max_chunk_tokens, device
                    )
                    sq_f1_sum, sq_nll_sum, sq_cnt = 0.0, 0.0, 0
                    for i, ep in enumerate(val_episodes):
                        recs = _eval_per_qa(
                            dcm, tokenizer, [(None, qa) for qa in ep.final_qas], sq_mems[i], device,
                            max_new_tokens=cfg.train.max_new_tokens,
                        )
                        nlls, _, _, _ = _score_qa_batch_details(
                            dcm, tokenizer, ep.final_qas, [qa.answer for qa in ep.final_qas], sq_mems[i], device
                        )
                        sq_f1_sum += sum(r["f1"] for r in recs)
                        sq_nll_sum += sum(nlls)
                        sq_cnt += len(ep.final_qas)
                    iv_f1_sum, iv_cnt = 0.0, 0
                    for i, ep in enumerate(inv_eps):
                        recs = _eval_per_qa(
                            dcm, tokenizer, [(None, qa) for qa in ep.final_qas], iv_mems[i], device,
                            max_new_tokens=cfg.train.max_new_tokens,
                        )
                        iv_f1_sum += sum(r["f1"] for r in recs)
                        iv_cnt += len(ep.final_qas)
                    print(
                        f"  skip_mult={mult:.1f}x | SQuAD F1={100*sq_f1_sum/sq_cnt:.1f}% NLL={sq_nll_sum/sq_cnt:.3f} | "
                        f"Inv F1={100*iv_f1_sum/iv_cnt:.1f}%"
                    )
        finally:
            with torch.no_grad():
                for k, p in base_skips.items():
                    p.copy_(orig_skips[k])

    # 5B: Pre-clip per-layer b_norm & clip rate on 8 SQuAD val chunks
    orig_cap = getattr(dcm.writer, "max_memory_norm", None)
    try:
        dcm.writer.max_memory_norm = None
        sub_chunks = [ep.chunks[0] for ep in val_episodes[:8]]
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        seqs = [tokenizer.encode(c, add_special_tokens=False)[: cfg.data.max_chunk_tokens] for c in sub_chunks]
        c_ids, c_mask = _pad_sequences(seqs, pad_id, left_pad=False)
        with torch.no_grad():
            unclipped_mem = dcm.write_memory(c_ids.to(device), c_mask.to(device), prev_memory=None)
        v_norms, up_norms = [], []
        for name, st in unclipped_mem.layers.items():
            bn = st.B.detach().float().norm(dim=(-2, -1)).cpu().tolist()
            if "v_proj" in name:
                v_norms.extend(bn)
            elif "up_proj" in name:
                up_norms.extend(bn)
        cap_ref = float(orig_cap) if orig_cap is not None else 30.0
        print("--- 5B: Unclipped B Norms (8 val chunks, ref cap=30.0) ---")
        if v_norms:
            clip_v = 100.0 * sum(1 for x in v_norms if x > cap_ref) / len(v_norms)
            print(f"  v_proj : mean={sum(v_norms)/len(v_norms):.2f} max={max(v_norms):.2f} >{cap_ref:.0f}: {clip_v:.1f}%")
        if up_norms:
            clip_u = 100.0 * sum(1 for x in up_norms if x > cap_ref) / len(up_norms)
            print(f"  up_proj: mean={sum(up_norms)/len(up_norms):.2f} max={max(up_norms):.2f} >{cap_ref:.0f}: {clip_u:.1f}%")
    finally:
        dcm.writer.max_memory_norm = orig_cap

    # 5C: Cross-layer A / B direction overlap across 28 v_proj layers (chunk 0)
    v_names = sorted(
        [n for n in val_mems[0].layers if "v_proj" in n],
        key=lambda s: int(s.split(".layers.")[1].split(".")[0]) if ".layers." in s else 0,
    )
    if len(v_names) > 1:
        a_vecs = torch.stack(
            [F.normalize(val_mems[0].layers[n].A[0].float(), dim=-1) for n in v_names], dim=0
        )  # (L, r, d_in)
        b_vecs = torch.stack(
            [F.normalize(val_mems[0].layers[n].B[0].float().T, dim=-1) for n in v_names], dim=0
        )  # (L, r, d_out)
        # Slot-matched cross-layer cosine |cos(l1_s, l2_s)| averaged across slots and layer pairs
        a_cos = torch.einsum("lsd,msd->lms", a_vecs, a_vecs).abs()
        b_cos = torch.einsum("lsd,msd->lms", b_vecs, b_vecs).abs()
        L_cnt = len(v_names)
        off = ~torch.eye(L_cnt, dtype=torch.bool)
        adj = torch.zeros((L_cnt, L_cnt), dtype=torch.bool)
        for li in range(L_cnt - 1):
            adj[li, li + 1] = True
            adj[li + 1, li] = True
        print(
            f"--- 5C: Cross-Layer Direction Overlap across {L_cnt} v_proj layers (chunk 0) ---\n"
            f"  Mean |cos(A_i, A_j)|: adjacent={a_cos[adj].mean().item():.3f} | all_pairs={a_cos[off].mean().item():.3f}\n"
            f"  Mean |cos(B_i, B_j)|: adjacent={b_cos[adj].mean().item():.3f} | all_pairs={b_cos[off].mean().item():.3f}"
        )


if __name__ == "__main__":
    main()
