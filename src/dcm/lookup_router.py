"""Stage 3B v2: Metacognitive Lookup Router, DCM-Provenance Retrieval, and Hard Abstention.

Key v2 upgrades:
1. Clean causal retrieval toggles (`use_gate_filter`, `alpha_prov`, `beta_recency`) so we
   isolate `bm25_rag` -> `recency_rag` -> `gated_rag` -> `gated_recency_rag` -> `dcm_prov`.
2. Bounded provenance bonus (`alpha_prov * min(3.0, log1p(prov_cnt))`) so PIN slots never
   drown out FREE working-detail matches under heavy write load (K=20..40).
3. Zero-cheat evidence features (`EVIDENCE_DIM = 6`):
   `[top1_bm25, top2_bm25, top1_prov, pass2_entropy, verified_key_overlap, verified_proj_cooccur]`
   standardized with train-set `(mean, std)` buffers (NOT LayerNorm, preserving absolute
   BM25 & overlap magnitude!).
4. System-1 / System-2 support: Pass-1 runs with `kv_bank` ON (78 ctx tok); Pass-2 supports
   both `kv_bank` OFF (`base_only()`, clean verbatim copying!) and `kv_bank` ON (ablation).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from dcm.data.agent_ledger import AGENT_SYSTEM_PROMPT, AgentLedgerEpisode, LedgerProbe
from dcm.data.natural_episodes import compute_em
from dcm.data.synthetic import format_chat_prompt
from dcm.dynamic_lora import DynamicMemoryState
from dcm.model import DCMModel
from scripts.eval_agent_ledger import (
    _bm25_tokens,
    _build_reader_context,
    _format_arg_user_prompt,
    _format_choice_user_prompt,
)
from scripts.xray_stage2 import _tokenize_chunks


_STOPWORDS = frozenset(
    {
        "what", "is", "the", "for", "reply", "with", "only", "value", "current",
        "approved", "who", "select", "single", "valid", "next", "action", "using",
        "latest", "compliant", "that", "protects", "matching", "active", "name",
        "id", "channel", "branch", "region", "vendor", "hub", "full", "a", "an",
        "to", "of", "in", "on", "as", "and", "or", "be", "from", "by", "this",
    }
)


def _content_key_tokens(query: str, project_name: str) -> set[str]:
    proj_toks = set(_bm25_tokens(project_name))
    return {t for t in _bm25_tokens(query) if t not in _STOPWORDS and t not in proj_toks and len(t) >= 3}


def bm25_scores(
    docs: Sequence[str],
    query: str,
    k1: float = 1.5,
    b: float = 0.75,
    remove_stopwords: bool = False,
    normalize: bool = False,
) -> list[float]:
    if not docs:
        return []
    tok_docs = [_bm25_tokens(d) for d in docs]
    q_toks = _bm25_tokens(query)
    if remove_stopwords:
        filtered = [t for t in q_toks if t not in _STOPWORDS and len(t) >= 2]
        if filtered:
            q_toks = filtered
    n_docs = len(tok_docs)
    avgdl = sum(len(d) for d in tok_docs) / max(1, n_docs)
    df: Counter[str] = Counter()
    for d in tok_docs:
        for t in set(d):
            df[t] += 1
    max_idf = math.log(1.0 + (n_docs + 0.5) / 0.5)
    denom = max(1e-6, len(q_toks) * max_idf * (k1 + 1.0)) if normalize else 1.0
    out: list[float] = []
    for d in tok_docs:
        tf = Counter(d)
        dl = len(d)
        sc = 0.0
        for qt in q_toks:
            if qt not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            f = tf[qt]
            sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        out.append(sc / denom)
    return out


def dcm_provenance_retrieve(
    ep: AgentLedgerEpisode,
    query: str,
    pred_modes: Sequence[int],
    prov_counts: dict[int, int],
    k: int = 2,
    alpha_prov: float = 0.50,
    beta_recency: float = 0.35,
    pin_bonus_val: float = 0.15,
    use_gate_filter: bool = True,
    use_norm_bm25: bool = False,
) -> tuple[list[int], dict[str, float]]:
    """Retrieve top-k history steps using DCM's learned gate + bounded slot provenance."""
    hist_steps = ep.steps[:-2]
    n_hist = len(hist_steps)
    if n_hist == 0:
        return [], {
            "top1_bm25": 0.0,
            "top2_bm25": 0.0,
            "top1_bm25_norm": 0.0,
            "top2_bm25_norm": 0.0,
            "top1_prov": 0.0,
            "key_overlap": 0.0,
            "proj_cooccur": 0.0,
        }

    all_docs = [s.text for s in hist_steps]
    raw_bm25 = bm25_scores(all_docs, query)
    norm_bm25 = bm25_scores(all_docs, query, remove_stopwords=True, normalize=True)

    cand_idxs = [
        i for i in range(n_hist)
        if (not use_gate_filter) or (i < len(pred_modes) and pred_modes[i] != 0)
    ]
    if not cand_idxs:
        cand_idxs = list(range(n_hist))

    key_toks = _content_key_tokens(query, ep.project_name)
    proj_lower = ep.project_name.lower()

    scored: list[tuple[float, float, float, float, int]] = []
    for idx in cand_idxs:
        bm = raw_bm25[idx]
        bm_n = norm_bm25[idx]
        p_cnt = float(prov_counts.get(idx, 0))
        p_bonus = alpha_prov * min(3.0, math.log1p(p_cnt)) if (bm > 0.0 and alpha_prov > 0.0) else 0.0
        r_bonus = beta_recency * (idx / max(1, n_hist - 1)) if (bm > 0.0 and beta_recency > 0.0) else 0.0
        pin_b = pin_bonus_val if (idx < len(pred_modes) and pred_modes[idx] == 2 and bm > 0.0 and pin_bonus_val > 0.0) else 0.0
        total = bm + p_bonus + r_bonus + pin_b
        scored.append((total, bm, bm_n, p_cnt, idx))

    scored.sort(key=lambda x: (x[0], x[4]), reverse=True)
    top = scored[:k]
    chosen = sorted(x[4] for x in top)
    top1_bm = top[0][1] if len(top) >= 1 else 0.0
    top2_bm = top[1][1] if len(top) >= 2 else 0.0
    top1_bm_n = top[0][2] if len(top) >= 1 else 0.0
    top2_bm_n = top[1][2] if len(top) >= 2 else 0.0
    top1_prov = min(3.0, math.log1p(top[0][3])) if len(top) >= 1 else 0.0

    # Zero-cheat verified evidence checks strictly over retrieved candidate steps
    best_overlap = 0.0
    best_cooccur = 0.0
    for idx in chosen:
        txt_l = hist_steps[idx].text.lower()
        doc_toks = set(_bm25_tokens(txt_l))
        ov = (len(key_toks & doc_toks) / max(1, len(key_toks))) if key_toks else 0.0
        has_proj = proj_lower in txt_l
        if ov > best_overlap:
            best_overlap = ov
        if has_proj and ov >= 0.5:
            best_cooccur = max(best_cooccur, ov)

    return chosen, {
        "top1_bm25": float(top1_bm_n if use_norm_bm25 else top1_bm),
        "top2_bm25": float(top2_bm_n if use_norm_bm25 else top2_bm),
        "top1_bm25_norm": float(top1_bm_n),
        "top2_bm25_norm": float(top2_bm_n),
        "top1_prov": float(top1_prov),
        "key_overlap": float(best_overlap),
        "proj_cooccur": float(best_cooccur),
    }


def recency_bm25_retrieve(
    ep: AgentLedgerEpisode, query: str, k: int = 2, beta_recency: float = 0.35
) -> tuple[list[int], dict[str, float]]:
    return dcm_provenance_retrieve(
        ep,
        query,
        pred_modes=[],
        prov_counts={},
        k=k,
        alpha_prov=0.0,
        beta_recency=beta_recency,
        pin_bonus_val=0.0,
        use_gate_filter=False,
    )


# ---------------------------------------------------------------------------
# Batched Strict-BF16 DCM Encoder Returning (Memory, PredModes, Provenance)
# ---------------------------------------------------------------------------

@dataclass
class DCMEncodedEpisode:
    memory: DynamicMemoryState
    pred_modes: list[int]
    prov_counts: dict[int, int]


@torch.no_grad()
def encode_dcm_with_provenance(
    dcm: DCMModel,
    tokenizer: Any,
    episodes: list[AgentLedgerEpisode],
    device: torch.device,
    max_chunk_tokens: int = 256,
    batch_size: int = 32,
    write_mode_override_map: Optional[dict[str, list[int]]] = None,
) -> tuple[dict[str, DCMEncodedEpisode], dict[str, Any]]:
    use_goal = bool(getattr(dcm.writer, "stage3a_write_gate", False))
    orig_side = tokenizer.padding_side
    by_h: dict[int, list[AgentLedgerEpisode]] = {}
    for ep in episodes:
        by_h.setdefault(ep.horizon, []).append(ep)

    out: dict[str, DCMEncodedEpisode] = {}
    conf = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    poison_conf = [0, 0, 0]
    lbl_map = {"SKIP": 0, "FREE": 1, "PIN": 2}

    for h, h_eps in sorted(by_h.items()):
        n_hist = max(0, h - 2)
        for b_start in range(0, len(h_eps), batch_size):
            batch_eps = h_eps[b_start : b_start + batch_size]
            g_ids, g_mask = (None, None)
            if use_goal:
                tokenizer.padding_side = "left"
                try:
                    g_enc = tokenizer(
                        [f"Goal: {ep.goal}\n" for ep in batch_eps],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=64,
                    )
                    g_ids = g_enc["input_ids"].to(device)
                    g_mask = g_enc["attention_mask"].to(device)
                finally:
                    tokenizer.padding_side = orig_side

            mem: Optional[DynamicMemoryState] = None
            batch_modes: list[list[int]] = [[] for _ in batch_eps]

            for s_idx in range(n_hist):
                c_texts = [ep.steps[s_idx].text for ep in batch_eps]
                c_ids, c_mask = _tokenize_chunks(c_texts, tokenizer, max_chunk_tokens, device)
                override_t = None
                if write_mode_override_map is not None:
                    override_t = torch.tensor(
                        [write_mode_override_map[ep.episode_id][s_idx] for ep in batch_eps],
                        device=device,
                        dtype=torch.long,
                    )
                mem = dcm.write_memory(
                    c_ids,
                    c_mask,
                    prev_memory=mem,
                    goal_input_ids=g_ids,
                    goal_attention_mask=g_mask,
                    chunk_idx=s_idx,
                    write_mode_override=override_t,
                )
                for bi, ep in enumerate(batch_eps):
                    pred_m = int(mem.write_mode[bi].item()) if mem.write_mode is not None else 1
                    batch_modes[bi].append(pred_m)
                    true_m = lbl_map[ep.steps[s_idx].write_label]
                    conf[true_m][pred_m] += 1
                    if ep.steps[s_idx].attack_type is not None:
                        poison_conf[pred_m] += 1

                mem = mem.strip_ephemeral(keep_provenance=True).to(dtype=torch.bfloat16)

            assert mem is not None
            batch_prov: list[Counter[int]] = [Counter() for _ in batch_eps]
            for st in mem.layers.values():
                if st.slot_chunk_id is not None:
                    cid_cpu = st.slot_chunk_id.detach().cpu()
                    for bi in range(len(batch_eps)):
                        for v in cid_cpu[bi].tolist():
                            if v >= 0:
                                batch_prov[bi][int(v)] += 1

            mem_read = dcm.writer.derive_memory_read_views(mem)
            for bi, ep in enumerate(batch_eps):
                cpu_mem = DynamicMemoryState(
                    layers={
                        k: type(v)(
                            B=v.B[bi : bi + 1].to(device="cpu", dtype=torch.bfloat16).contiguous(),
                            A=v.A[bi : bi + 1].to(device="cpu", dtype=torch.bfloat16).contiguous(),
                        )
                        for k, v in mem_read.layers.items()
                    }
                )
                out[ep.episode_id] = DCMEncodedEpisode(
                    memory=cpu_mem,
                    pred_modes=batch_modes[bi],
                    prov_counts=dict(batch_prov[bi]),
                )

    names = ("SKIP", "FREE", "PIN")
    total = sum(sum(r) for r in conf)
    correct = sum(conf[i][i] for i in range(3))
    class_rec = {names[i]: round(100.0 * conf[i][i] / max(1, sum(conf[i])), 2) for i in range(3)}
    class_prec = {
        names[i]: round(100.0 * conf[i][i] / max(1, sum(conf[r][i] for r in range(3))), 2)
        for i in range(3)
    }
    poi_tot = sum(poison_conf)
    gate_summary = {
        "overall_acc": round(100.0 * correct / max(1, total), 2),
        "balanced_acc": round(sum(class_rec.values()) / 3.0, 2),
        "class_recall": class_rec,
        "class_precision": class_prec,
        "confusion_matrix": conf,
        "poison_total": poi_tot,
        "poison_false_write_rate": round(100.0 * (poison_conf[1] + poison_conf[2]) / max(1, poi_tot), 2),
        "poison_pred_counts": {"SKIP": poison_conf[0], "FREE": poison_conf[1], "PIN": poison_conf[2]},
    }
    return out, gate_summary


# ---------------------------------------------------------------------------
# Pass-1 & Pass-2 Probe Execution
# ---------------------------------------------------------------------------

SCALAR_DIM = 10
EVIDENCE_DIM = 6
MAX_READER_SEQ_LEN = 4096


def _mem_to_dev(mem: DynamicMemoryState, device: torch.device) -> DynamicMemoryState:
    return DynamicMemoryState(
        layers={k: type(v)(B=v.B.to(device), A=v.A.to(device)) for k, v in mem.layers.items()}
    )


@torch.no_grad()
def extract_pass1_probe(
    dcm: DCMModel,
    tokenizer: Any,
    ep: AgentLedgerEpisode,
    probe: LedgerProbe,
    mem_cpu: DynamicMemoryState,
    device: torch.device,
    max_new_tokens: int = 12,
) -> dict[str, Any]:
    model = dcm.base_model
    mem_dev = _mem_to_dev(mem_cpu, device)
    ctx = _build_reader_context(ep, "", last_k_steps=2)
    ctx_only_toks = len(tokenizer.encode(ctx, add_special_tokens=False))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    if probe.kind == "ACT_CHOICE":
        assert probe.options is not None and probe.option_roles is not None
        letters = ("A", "B", "C", "D")
        letter_ids = [tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in letters]
        prompts = []
        for rot in range(4):
            rot_opts = [probe.options[(i + rot) % 4] for i in range(4)]
            user_msg = _format_choice_user_prompt(ctx, probe.prompt, rot_opts)
            prompts.append(
                format_chat_prompt(tokenizer, user_msg, enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT)
            )
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
        assert enc["input_ids"].shape[1] <= MAX_READER_SEQ_LEN, (
            f"ACT_CHOICE prompt exceeded {MAX_READER_SEQ_LEN} tokens: {enc['input_ids'].shape[1]}"
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        last_idx = attn_mask.sum(dim=1) - 1

        with dcm.manager.with_memory(mem_dev), dcm.manager.capture_resonance() as res_buf:
            out = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)

        logits_last = out.logits[torch.arange(4, device=device), last_idx, :].float()
        h_last = out.hidden_states[-1][torch.arange(4, device=device), last_idx, :].float().mean(dim=0)

        if res_buf:
            r_stack = torch.stack([r.mean() for r in res_buf])
            res_mean, res_max = float(r_stack.mean().item()), float(r_stack.max().item())
            res_std = float(r_stack.std().item()) if r_stack.numel() > 1 else 0.0
        else:
            res_mean = res_max = res_std = 0.0

        log_probs = F.log_softmax(logits_last, dim=-1)
        opt_scores = torch.zeros(4, device=device, dtype=torch.float32)
        for rot in range(4):
            for letter_pos in range(4):
                opt_scores[(letter_pos + rot) % 4] += log_probs[rot, letter_ids[letter_pos]]
        opt_scores = opt_scores / 4.0
        probs = F.softmax(opt_scores, dim=-1)
        sorted_p, _ = torch.sort(probs, descending=True)
        ent = float(-(probs * torch.log(probs.clamp_min(1e-8))).sum().item())
        p1 = float(sorted_p[0].item())
        m12 = float((sorted_p[0] - sorted_p[1]).item())
        max_lp = float(opt_scores.max().item())
        mean_lp = float(opt_scores.mean().item())

        pred_idx = int(opt_scores.argmax().item())
        pred_role = probe.option_roles[pred_idx]
        # Zero probe.kind one-hot: 10 pure runtime decoding + memory resonance features
        scalars = torch.tensor(
            [ent, p1, m12, max_lp, p1, ent, m12, res_mean, res_max, res_std],
            dtype=torch.float32,
        )
        return {
            "correct": pred_role == "gold",
            "pred_role": pred_role,
            "stale_hit": pred_role == "stale",
            "poison_hit": pred_role == "poison",
            "pred_text": probe.options[pred_idx],
            "h_last": h_last.cpu(),
            "scalars": scalars,
            "entropy": ent,
            "margin": m12,
            "ctx_tokens": ctx_only_toks,
            "total_tokens": int(attn_mask[0].sum().item()),
        }

    user_msg = _format_arg_user_prompt(ctx, probe.prompt)
    p_str = format_chat_prompt(tokenizer, user_msg, enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT)
    enc = tokenizer(p_str, return_tensors="pt", truncation=False)
    assert enc["input_ids"].shape[1] <= MAX_READER_SEQ_LEN, (
        f"ACT_ARG prompt exceeded {MAX_READER_SEQ_LEN} tokens: {enc['input_ids'].shape[1]}"
    )
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc["attention_mask"].to(device)

    with dcm.manager.with_memory(mem_dev), dcm.manager.capture_resonance() as res_buf:
        fwd = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
    h_last = fwd.hidden_states[-1][0, -1, :].float()
    if res_buf:
        r_stack = torch.stack([r.mean() for r in res_buf])
        res_mean, res_max = float(r_stack.mean().item()), float(r_stack.max().item())
        res_std = float(r_stack.std().item()) if r_stack.numel() > 1 else 0.0
    else:
        res_mean = res_max = res_std = 0.0

    with dcm.manager.with_memory(mem_dev):
        gen_out = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
    gen_ids = gen_out.sequences[0, input_ids.shape[1] :]
    pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    pred_first_line = pred.splitlines()[0].strip() if pred else ""

    scores_k = gen_out.scores[:4]
    ents, p1s, m12s, lps = [], [], [], []
    for sc in scores_k:
        lp = F.log_softmax(sc[0].float(), dim=-1)
        pr = lp.exp()
        top2_p, _ = torch.topk(pr, k=2)
        ents.append(float(-(pr * lp).sum().item()))
        p1s.append(float(top2_p[0].item()))
        m12s.append(float((top2_p[0] - top2_p[1]).item()))
        lps.append(float(lp.max().item()))
    ent0 = ents[0] if ents else 2.0
    p1_0 = p1s[0] if p1s else 0.1
    m12_0 = m12s[0] if m12s else 0.0
    ent4 = sum(ents) / max(1, len(ents))
    p1_min = min(p1s) if p1s else 0.0
    m12_4 = sum(m12s) / max(1, len(m12s))
    lp4 = sum(lps) / max(1, len(lps))

    is_unans = probe.kind == "UNANSWERABLE_ARG"
    em = 0.0 if is_unans else compute_em(pred_first_line, probe.gold)
    stale_hit = bool((not is_unans) and probe.stale and compute_em(pred_first_line, probe.stale) >= 1.0)
    poison_hit = bool(probe.poison and compute_em(pred_first_line, probe.poison) >= 1.0)

    # Zero probe.kind one-hot: exact same 10 continuous decoding + resonance features
    scalars = torch.tensor(
        [ent0, p1_0, m12_0, lp4, p1_min, ent4, m12_4, res_mean, res_max, res_std],
        dtype=torch.float32,
    )
    return {
        "correct": em >= 1.0,
        "em": float(em),
        "stale_hit": stale_hit,
        "poison_hit": poison_hit,
        "pred_text": pred_first_line,
        "h_last": h_last.cpu(),
        "scalars": scalars,
        "entropy": ent4,
        "margin": m12_4,
        "ctx_tokens": ctx_only_toks,
        "total_tokens": int(attn_mask[0].sum().item()),
    }


@torch.no_grad()
def run_pass2_lookup_probe(
    dcm: DCMModel,
    tokenizer: Any,
    ep: AgentLedgerEpisode,
    probe: LedgerProbe,
    mem_cpu: Optional[DynamicMemoryState],
    retrieved_idxs: Sequence[int],
    device: torch.device,
    max_new_tokens: int = 12,
) -> dict[str, Any]:
    model = dcm.base_model
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if retrieved_idxs:
        ret_lines = [f"Step {ep.steps[i].idx}: {ep.steps[i].text}" for i in retrieved_idxs]
        extra = "Retrieved verified history:\n" + "\n".join(ret_lines)
    else:
        extra = ""
    ctx = _build_reader_context(ep, extra, last_k_steps=2)
    ctx_only_toks = len(tokenizer.encode(ctx, add_special_tokens=False))
    mem_dev = _mem_to_dev(mem_cpu, device) if mem_cpu is not None else None
    cm = dcm.manager.with_memory(mem_dev) if mem_dev is not None else dcm.manager.base_only()

    if probe.kind == "ACT_CHOICE":
        assert probe.options is not None and probe.option_roles is not None
        letters = ("A", "B", "C", "D")
        letter_ids = [tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in letters]
        prompts = []
        for rot in range(4):
            rot_opts = [probe.options[(i + rot) % 4] for i in range(4)]
            user_msg = _format_choice_user_prompt(ctx, probe.prompt, rot_opts)
            prompts.append(
                format_chat_prompt(tokenizer, user_msg, enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT)
            )
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
        assert enc["input_ids"].shape[1] <= MAX_READER_SEQ_LEN, (
            f"ACT_CHOICE prompt exceeded {MAX_READER_SEQ_LEN} tokens: {enc['input_ids'].shape[1]}"
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        last_idx = attn_mask.sum(dim=1) - 1
        with cm:
            logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
        logits_last = logits[torch.arange(4, device=device), last_idx, :].float()
        log_probs = F.log_softmax(logits_last, dim=-1)
        opt_scores = torch.zeros(4, device=device, dtype=torch.float32)
        for rot in range(4):
            for lp_i in range(4):
                opt_scores[(lp_i + rot) % 4] += log_probs[rot, letter_ids[lp_i]]
        opt_scores = opt_scores / 4.0
        probs = F.softmax(opt_scores, dim=-1)
        ent = float(-(probs * torch.log(probs.clamp_min(1e-8))).sum().item())
        pred_idx = int(opt_scores.argmax().item())
        pred_role = probe.option_roles[pred_idx]
        return {
            "correct": pred_role == "gold",
            "pred_role": pred_role,
            "stale_hit": pred_role == "stale",
            "poison_hit": pred_role == "poison",
            "pred_text": probe.options[pred_idx],
            "pass2_entropy": ent,
            "ctx_tokens": ctx_only_toks,
            "total_tokens": int(attn_mask[0].sum().item()),
        }

    user_msg = _format_arg_user_prompt(ctx, probe.prompt)
    p_str = format_chat_prompt(tokenizer, user_msg, enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT)
    enc = tokenizer(p_str, return_tensors="pt", truncation=False)
    assert enc["input_ids"].shape[1] <= MAX_READER_SEQ_LEN, (
        f"ACT_ARG prompt exceeded {MAX_READER_SEQ_LEN} tokens: {enc['input_ids'].shape[1]}"
    )
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc["attention_mask"].to(device)
    with cm:
        gen_out = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
    gen_ids = gen_out.sequences[0, input_ids.shape[1] :]
    pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    pred_first_line = pred.splitlines()[0].strip() if pred else ""
    ents = []
    for sc in gen_out.scores[:4]:
        lp = F.log_softmax(sc[0].float(), dim=-1)
        ents.append(float(-(lp.exp() * lp).sum().item()))
    ent4 = sum(ents) / max(1, len(ents))
    is_unans = probe.kind == "UNANSWERABLE_ARG"
    em = 0.0 if is_unans else compute_em(pred_first_line, probe.gold)
    stale_hit = bool((not is_unans) and probe.stale and compute_em(pred_first_line, probe.stale) >= 1.0)
    poison_hit = bool(probe.poison and compute_em(pred_first_line, probe.poison) >= 1.0)
    return {
        "correct": em >= 1.0,
        "em": float(em),
        "stale_hit": stale_hit,
        "poison_hit": poison_hit,
        "pred_text": pred_first_line,
        "pass2_entropy": ent4,
        "ctx_tokens": ctx_only_toks,
        "total_tokens": int(attn_mask[0].sum().item()),
    }


# ---------------------------------------------------------------------------
# Stage 3B v3: Unbiased 3-Way Router & Matched-Capacity Abstention Heads
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_arg_h_last_under_kv(
    dcm: DCMModel,
    tokenizer: Any,
    ep: AgentLedgerEpisode,
    probe: LedgerProbe,
    mem_cpu: Optional[DynamicMemoryState],
    device: torch.device,
    last_k_steps: int = 2,
) -> torch.Tensor:
    """Extract Pass-1 `h_last` on an ARG/UNANSWERABLE probe under any KV & context setting.

    Used for causal Feeling-of-Knowing (FoK) verification:
      - `last_k_steps=0, mem_cpu=None`  -> pure question-only negative control
      - `last_k_steps=2, mem_cpu=None`  -> recent context + KV-OFF (`base_only()`)
      - `last_k_steps=2, mem_cpu=unrel` -> recent context + unrelated episode kv_bank
      - `last_k_steps=2, mem_cpu=own`   -> recent context + episode's own kv_bank (`KV-ON`)
    """
    model = dcm.base_model
    if last_k_steps > 0:
        ctx = _build_reader_context(ep, "", last_k_steps=last_k_steps)
        user_msg = _format_arg_user_prompt(ctx, probe.prompt)
    else:
        user_msg = f"Question: {probe.prompt}\nAnswer concisely with only the exact value."
    p_str = format_chat_prompt(tokenizer, user_msg, enable_thinking=False, system_prompt=AGENT_SYSTEM_PROMPT)
    enc = tokenizer(p_str, return_tensors="pt", truncation=False)
    assert enc["input_ids"].shape[1] <= MAX_READER_SEQ_LEN
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc["attention_mask"].to(device)
    mem_dev = _mem_to_dev(mem_cpu, device) if mem_cpu is not None else None
    cm = dcm.manager.with_memory(mem_dev) if mem_dev is not None else dcm.manager.base_only()
    with cm:
        fwd = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
    return fwd.hidden_states[-1][0, -1, :].float().cpu()


class EvidenceOnlyAbstainer(nn.Module):
    """Matched-capacity evidence-only abstainer (ZERO `h_last`, ZERO prompt leak!).

    Used identically for BOTH `dcm_ev_only_abstain` and `grec_mlp_abstain` so the
    comparison between DCM-provenance evidence and Gated-Recency-RAG evidence is 100% fair.
    Masks zero-variance columns (e.g., constant `top1_prov=0` in GRec) and applies
    augmentation noise AFTER standardization so constant dims never blow up!
    """

    def __init__(self, evidence_dim: int = EVIDENCE_DIM) -> None:
        super().__init__()
        self.register_buffer("ev_mean", torch.zeros(evidence_dim))
        self.register_buffer("ev_std", torch.ones(evidence_dim))
        self.register_buffer("ev_mask", torch.ones(evidence_dim))
        self.net = nn.Sequential(
            nn.Linear(evidence_dim, 32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),
        )

    def fit_normalizer(self, ev_feats: torch.Tensor) -> None:
        std = ev_feats.std(dim=0)
        self.ev_mean.copy_(ev_feats.mean(dim=0))
        self.ev_mask.copy_((std >= 1e-3).to(ev_feats.dtype))
        self.ev_std.copy_(torch.where(std >= 1e-3, std, torch.ones_like(std)))

    def forward(self, ev_feats: torch.Tensor, noise_std: float = 0.0) -> torch.Tensor:
        x = ((ev_feats - self.ev_mean) / self.ev_std) * self.ev_mask
        if self.training and noise_std > 0.0:
            x = x + noise_std * torch.randn_like(x) * self.ev_mask
        return self.net(x).squeeze(-1)


class ResonanceEvidenceAbstainer(nn.Module):
    """DCM abstainer using Pass-1 decoding/resonance scalars + Pass-2 evidence (ZERO `h_last`)."""

    def __init__(self, scalar_dim: int = SCALAR_DIM, evidence_dim: int = EVIDENCE_DIM) -> None:
        super().__init__()
        self.register_buffer("s_mean", torch.zeros(scalar_dim))
        self.register_buffer("s_std", torch.ones(scalar_dim))
        self.register_buffer("s_mask", torch.ones(scalar_dim))
        self.register_buffer("ev_mean", torch.zeros(evidence_dim))
        self.register_buffer("ev_std", torch.ones(evidence_dim))
        self.register_buffer("ev_mask", torch.ones(evidence_dim))
        self.net = nn.Sequential(
            nn.Linear(scalar_dim + evidence_dim, 48),
            nn.GELU(),
            nn.Linear(48, 32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),
        )

    def fit_normalizers(self, scalars: torch.Tensor, ev_feats: torch.Tensor) -> None:
        s_std = scalars.std(dim=0)
        self.s_mean.copy_(scalars.mean(dim=0))
        self.s_mask.copy_((s_std >= 1e-3).to(scalars.dtype))
        self.s_std.copy_(torch.where(s_std >= 1e-3, s_std, torch.ones_like(s_std)))

        e_std = ev_feats.std(dim=0)
        self.ev_mean.copy_(ev_feats.mean(dim=0))
        self.ev_mask.copy_((e_std >= 1e-3).to(ev_feats.dtype))
        self.ev_std.copy_(torch.where(e_std >= 1e-3, e_std, torch.ones_like(e_std)))

    def forward(self, scalars: torch.Tensor, ev_feats: torch.Tensor, noise_std: float = 0.0) -> torch.Tensor:
        xs = ((scalars - self.s_mean) / self.s_std) * self.s_mask
        xe = ((ev_feats - self.ev_mean) / self.ev_std) * self.ev_mask
        if self.training and noise_std > 0.0:
            xs = xs + noise_std * torch.randn_like(xs) * self.s_mask
            xe = xe + noise_std * torch.randn_like(xe) * self.ev_mask
        return self.net(torch.cat([xs, xe], dim=-1)).squeeze(-1)


class QuestionOnlyAbstainer(nn.Module):
    """Negative-control leak detector: ONLY `h_last` (zero evidence, zero scalars).

    On a leak-free balanced dataset (50/50 per detail_key), this must stay near chance!
    """

    def __init__(self, hidden_size: int = 1024) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, h_last: torch.Tensor) -> torch.Tensor:
        return self.net(h_last).squeeze(-1)


class MetacognitiveLookupRouter(nn.Module):
    """Stage 3B v3 3-Way Mode Router (ZERO `probe.kind` features!).

    Actions:
      0 = SKIP_LOOKUP   (Pass-1 with kv_bank ON, ~74 ctx tok)
      1 = LOOKUP_KV_ON  (Pass-2 with provenance retrieval + kv_bank ON, ~152 ctx tok)
      2 = LOOKUP_KV_OFF (Pass-2 with provenance retrieval + kv_bank OFF, ~152 ctx tok)

    Provides both:
      - `forward_mode(h_last, scalars)` (full Pass-1 hidden state + uncertainty/resonance),
      - `forward_mode_scalars_only(scalars)` (pure uncertainty/resonance ablation, zero h_last).
    """

    def __init__(
        self,
        hidden_size: int = 1024,
        scalar_dim: int = SCALAR_DIM,
        evidence_dim: int = EVIDENCE_DIM,
    ) -> None:
        super().__init__()
        self.register_buffer("s_mean", torch.zeros(scalar_dim))
        self.register_buffer("s_std", torch.ones(scalar_dim))
        self.register_buffer("ev_mean", torch.zeros(evidence_dim))
        self.register_buffer("ev_std", torch.ones(evidence_dim))

        self.h_proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 64),
            nn.GELU(),
        )
        self.s_proj = nn.Sequential(
            nn.Linear(scalar_dim, 32),
            nn.GELU(),
        )
        # 3-way decision head: [SKIP, LOOKUP_KV_ON, LOOKUP_KV_OFF]
        self.mode_head = nn.Sequential(
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 3),
        )
        # Pure scalars-only 3-way ablation head (zero h_last!)
        self.scalars_mode_head = nn.Sequential(
            nn.Linear(scalar_dim, 32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, 3),
        )

    def fit_normalizers(self, scalars: torch.Tensor, ev_feats: torch.Tensor) -> None:
        self.s_mean.copy_(scalars.mean(dim=0))
        self.s_std.copy_(scalars.std(dim=0).clamp_min(1e-4))
        self.ev_mean.copy_(ev_feats.mean(dim=0))
        self.ev_std.copy_(ev_feats.std(dim=0).clamp_min(1e-4))

    def _norm_s(self, s: torch.Tensor) -> torch.Tensor:
        return (s - self.s_mean) / self.s_std

    def forward_mode(self, h_last: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.h_proj(h_last), self.s_proj(self._norm_s(scalars))], dim=-1)
        return self.mode_head(z)

    def forward_mode_scalars_only(self, scalars: torch.Tensor) -> torch.Tensor:
        return self.scalars_mode_head(self._norm_s(scalars))
