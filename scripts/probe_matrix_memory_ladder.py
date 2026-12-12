"""Zero-training 4-rung matrix memory ladder & Retrieval Head probe on frozen Qwen3.

Tests without any training:
  Diag 0 : Pre-RoPE per-head effective key rank + Top-K Retrieval Head discovery
  Rung A : Pre-RoPE exact Softmax over (k, v) list (all heads, low-freq RoPE mask, top-K heads)
  Rung B : Linear Hebbian matrix M (L2 phi, low-freq mask, top-K heads, positive ReLU phi)
  Rung C : Online Delta-Rule M (uniform vs parameter-free surprisal-gated selective write)
  Rung D : Capacity across N=1, 2, 4, 8 chunks with Gold strictly in Chunk 0
  CF     : Unseen val counterfactual span-swap NLL check (new vs deleted answer)
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Optional

import torch
import torch.nn.functional as F

from dcm.config import ExperimentConfig, ModelConfig
from dcm.data.multi_chunk import DCMMultiChunkCollator, EpisodeQA, MultiChunkEpisode
from dcm.data.natural_episodes import (
    SquadMultiChunkSource,
    compute_token_f1,
    max_metric_over_golds,
    normalize_squad_answer,
)
from dcm.model import DCMModel, load_base_model_and_tokenizer


def make_lowfreq_mask(
    head_dim: int, keep_frac: float = 0.5, device: Optional[torch.device] = None
) -> torch.Tensor:
    """Keep the lower-frequency RoPE pairs in Qwen3's rotate_half layout."""
    half = head_dim // 2
    n_keep = max(1, int(round(half * keep_frac)))
    start = half - n_keep
    mask = torch.zeros(head_dim, dtype=torch.float32, device=device)
    mask[start:half] = 1.0
    mask[half + start : head_dim] = 1.0
    return mask


def compute_tok0_and_all_nll(
    logits: torch.Tensor, labels: torch.Tensor
) -> tuple[float, float]:
    """Return (first_answer_token_NLL, all_answer_tokens_NLL)."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    if not valid_mask.any():
        raise ValueError("Batch contains zero valid answer tokens.")

    per_pos_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.masked_fill(~valid_mask, 0).reshape(-1),
        reduction="none",
    ).view_as(shift_labels)

    nll_all = float(per_pos_loss[valid_mask].mean().item())

    # First valid answer token in each sequence: cumsum == 1 & valid_mask
    ans_order = torch.cumsum(valid_mask.long(), dim=1)
    tok0_mask = valid_mask & (ans_order == 1)
    nll_tok0 = float(per_pos_loss[tok0_mask].mean().item())
    return nll_tok0, nll_all


def _build_unique_val_squad_episodes(
    squad_val: SquadMultiChunkSource,
    num_paragraphs: int,
    max_qas_per_para: int,
    seed: int,
) -> list[MultiChunkEpisode]:
    rng = random.Random(seed + 19_000)
    episodes: list[MultiChunkEpisode] = []
    seen_chunks: set[str] = set()
    attempts = 0
    while len(episodes) < num_paragraphs and attempts < num_paragraphs * 20:
        attempts += 1
        ep = squad_val.sample_episode(
            num_chunks=1,
            rng=rng,
            deterministic_prompt=True,
            max_qas_per_target=max_qas_per_para,
        )
        key = ep.chunks[0]
        if key in seen_chunks:
            continue
        seen_chunks.add(key)
        episodes.append(ep)
    if len(episodes) < num_paragraphs:
        raise RuntimeError(f"Only built {len(episodes)} unique val episodes.")
    return episodes


def _build_multihop_depth_suites(
    squad_val: SquadMultiChunkSource,
    base_n1_episodes: list[MultiChunkEpisode],
    horizons: list[int],
    seed: int,
) -> dict[int, list[MultiChunkEpisode]]:
    """Keep Gold strictly in Chunk 0 and vary total N=1,2,4,8 using val distractors."""
    rng = random.Random(seed + 29_000)
    suites: dict[int, list[MultiChunkEpisode]] = {}
    for n in horizons:
        eps_n: list[MultiChunkEpisode] = []
        for ep in base_n1_episodes:
            gold_chunk = ep.chunks[0]
            gold_title = gold_chunk.split(":", 1)[0].strip()
            chunks = [gold_chunk]
            used_titles = {gold_title}
            while len(chunks) < n:
                d_art = rng.choice(squad_val.articles)
                if d_art["title"] in used_titles:
                    continue
                used_titles.add(d_art["title"])
                d_para = rng.choice(d_art["paras"])
                chunks.append(
                    f"{d_art['title']}: {' '.join(d_para['context'].split()[:squad_val.max_chunk_words])}"
                )
            qas = [
                EpisodeQA(
                    question=qa.question,
                    answer=qa.answer,
                    task_type="squad_early" if n > 1 else "squad_solo",
                    source_chunk=0,
                    eval_chunk=n,
                    system_prompt=qa.system_prompt,
                    use_qa_header=qa.use_qa_header,
                    alt_answers=qa.alt_answers,
                    gold_span=qa.gold_span,
                )
                for qa in ep.final_qas
            ]
            eps_n.append(
                MultiChunkEpisode(
                    chunks=chunks,
                    intermediate_qas=[],
                    final_qas=qas,
                    source="squad",
                )
            )
        suites[n] = eps_n
    return suites


def _build_val_cf_probes(
    episodes: list[MultiChunkEpisode], seed: int, max_probes: int = 64
) -> list[dict[str, Any]]:
    cf_rng = random.Random(seed + 37_000)
    unique_items: list[tuple[int, EpisodeQA]] = []
    all_cands: list[tuple[int, str]] = []
    for ep_idx, ep in enumerate(episodes):
        seen_q: set[str] = set()
        chunk = ep.chunks[0]
        body = chunk.split(": ", 1)[1] if ": " in chunk else chunk
        for qa in ep.final_qas:
            q_key = qa.question.strip()
            if q_key in seen_q:
                continue
            seen_q.add(q_key)
            ans = qa.answer.strip()
            if len(ans) < 2 or not normalize_squad_answer(ans):
                continue
            pat_str = (
                (r"(?<!\w)" if ans[0].isalnum() else "")
                + re.escape(ans)
                + (r"(?!\w)" if ans[-1].isalnum() else "")
            )
            if not re.search(pat_str, body, flags=re.IGNORECASE):
                continue
            unique_items.append((ep_idx, qa))
            all_cands.append((ep_idx, ans))

    cf_rng.shuffle(unique_items)
    probes: list[dict[str, Any]] = []
    for ep_idx, qa in unique_items:
        if len(probes) >= max_probes:
            break
        gold_orig = qa.answer.strip()
        norm_orig = normalize_squad_answer(gold_orig)
        orig_chunk = episodes[ep_idx].chunks[0]
        norm_chunk = normalize_squad_answer(orig_chunk)
        has_dig = any(c.isdigit() for c in gold_orig)

        same_type = [
            c
            for c in all_cands
            if c[0] != ep_idx and (any(ch.isdigit() for ch in c[1]) == has_dig)
        ]
        other = [c for c in all_cands if c[0] != ep_idx]
        cf_rng.shuffle(same_type)
        cf_rng.shuffle(other)

        chosen_cf = None
        for _, cand in same_type + other:
            norm_c = normalize_squad_answer(cand)
            if norm_c != norm_orig and norm_c not in norm_chunk:
                chosen_cf = cand
                break
        if chosen_cf is None:
            continue

        pat_str = (
            (r"(?<!\w)" if gold_orig[0].isalnum() else "")
            + re.escape(gold_orig)
            + (r"(?!\w)" if gold_orig[-1].isalnum() else "")
        )
        cf_chunk = re.sub(pat_str, lambda _: chosen_cf, orig_chunk, flags=re.IGNORECASE)
        if cf_chunk == orig_chunk or norm_orig in normalize_squad_answer(cf_chunk):
            continue
        probes.append(
            {
                "qa": qa,
                "cf_chunk": cf_chunk,
                "gold_orig": gold_orig,
                "gold_cf": chosen_cf,
            }
        )
    return probes


class MatrixLadderHookManager:
    """Version-safe hooks on Qwen3Attention for pre-RoPE K/V capture and o_proj memory add."""

    def __init__(self, base_model: torch.nn.Module) -> None:
        self.base_model = base_model
        self.layers = list(base_model.model.layers)
        self.num_layers = len(self.layers)
        cfg = base_model.config
        self.num_q_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.num_kv_groups = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // self.num_q_heads))

        self.mode: str = "off"  # "off" | "capture_kv" | "read"
        self.captured_k: dict[int, torch.Tensor] = {}
        self.captured_v: dict[int, torch.Tensor] = {}

        # Read-time config
        self.read_kind: str = "softmax"  # "softmax" | "matrix"
        self.read_scale: float = 0.0
        self.mem_state: dict[int, Any] = {}  # layer -> tensors
        self.mem_batch_idx: Optional[torch.Tensor] = None
        self.rope_mask: Optional[torch.Tensor] = None  # [head_dim] or None
        self.head_mask: Optional[torch.Tensor] = None  # [num_layers, num_kv_heads] or None
        self.positive_phi: bool = False
        self.q_cache: dict[int, torch.Tensor] = {}
        self.handles: list[Any] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        for layer_idx, layer in enumerate(self.layers):
            attn = layer.self_attn

            def _k_hook(_mod, _inp, out, l_idx: int = layer_idx, att=attn) -> None:
                if self.mode != "capture_kv":
                    return
                bsz, seqlen, _ = out.shape
                k = out.view(bsz, seqlen, self.num_kv_heads, self.head_dim)
                if hasattr(att, "k_norm") and att.k_norm is not None:
                    k = att.k_norm(k)
                self.captured_k[l_idx] = k.transpose(1, 2).detach()  # [B, H_kv, T, d]

            def _v_hook(_mod, _inp, out, l_idx: int = layer_idx) -> None:
                if self.mode != "capture_kv":
                    return
                bsz, seqlen, _ = out.shape
                v = out.view(bsz, seqlen, self.num_kv_heads, self.head_dim)
                self.captured_v[l_idx] = v.transpose(1, 2).detach()  # [B, H_kv, T, d]

            def _q_hook(_mod, _inp, out, l_idx: int = layer_idx, att=attn) -> None:
                if self.mode != "read":
                    return
                bsz, seqlen, _ = out.shape
                q = out.view(bsz, seqlen, self.num_q_heads, self.head_dim)
                if hasattr(att, "q_norm") and att.q_norm is not None:
                    q = att.q_norm(q)
                self.q_cache[l_idx] = q.transpose(1, 2)  # [B_q, H_q, T_q, d]

            def _o_pre_hook(_mod, inp, l_idx: int = layer_idx):
                if self.mode != "read" or self.read_scale == 0.0:
                    return inp
                local_flat = inp[0]  # [B_q, T_q, H_q * d]
                q = self.q_cache.pop(l_idx, None)
                if q is None or l_idx not in self.mem_state:
                    return inp

                bsz_q, _, t_q, _ = q.shape
                # Group Q heads into [B_q, H_kv, G, T_q, d]
                q_grp = q.view(bsz_q, self.num_kv_heads, self.num_kv_groups, t_q, self.head_dim)
                q_flat = q_grp.permute(0, 1, 2, 3, 4).reshape(
                    bsz_q, self.num_kv_heads, self.num_kv_groups * t_q, self.head_dim
                )

                if self.rope_mask is not None:
                    q_eff = q_flat.float() * self.rope_mask.view(1, 1, 1, self.head_dim)
                else:
                    q_eff = q_flat.float()

                if self.positive_phi:
                    q_eff = F.relu(q_eff)

                idx = self.mem_batch_idx
                if self.read_kind == "softmax":
                    k_mem, v_mem, k_mask = self.mem_state[l_idx]
                    if idx is not None:
                        k_mem = k_mem[idx]
                        v_mem = v_mem[idx]
                        k_mask = k_mask[idx]
                    if self.rope_mask is not None:
                        k_eff = k_mem.float() * self.rope_mask.view(1, 1, 1, self.head_dim)
                        d_scale = math.sqrt(float(self.rope_mask.sum().item()))
                    else:
                        k_eff = k_mem.float()
                        d_scale = math.sqrt(float(self.head_dim))
                    logits = torch.matmul(q_eff, k_eff.transpose(-1, -2)) / max(1.0, d_scale)
                    # k_mask: [B_q, T_mem] -> [B_q, 1, 1, T_mem]
                    logits = logits.masked_fill((k_mask == 0).unsqueeze(1).unsqueeze(1), -1e9)
                    probs = F.softmax(logits, dim=-1)
                    out_grp = torch.matmul(probs, v_mem.float())  # [B_q, H_kv, G*T_q, d]
                else:
                    M_mem = self.mem_state[l_idx]  # [B_mem, H_kv, d_v, d_k]
                    if idx is not None:
                        M_mem = M_mem[idx]
                    q_phi = F.normalize(q_eff, dim=-1, eps=1e-6)
                    # [B_q, H_kv, G*T_q, d_k] @ [B_q, H_kv, d_k, d_v] -> [B_q, H_kv, G*T_q, d_v]
                    out_grp = torch.matmul(q_phi, M_mem.float().transpose(-1, -2))

                if self.head_mask is not None:
                    hm = self.head_mask[l_idx].view(1, self.num_kv_heads, 1, 1)
                    out_grp = out_grp * hm

                out_grp = out_grp.view(bsz_q, self.num_kv_heads, self.num_kv_groups, t_q, self.head_dim)
                mem_flat = (
                    out_grp.permute(0, 3, 1, 2, 4)
                    .contiguous()
                    .view(bsz_q, t_q, self.num_q_heads * self.head_dim)
                    .to(dtype=local_flat.dtype)
                )
                return (local_flat + self.read_scale * mem_flat,) + inp[1:]

            self.handles.append(attn.k_proj.register_forward_hook(_k_hook))
            self.handles.append(attn.v_proj.register_forward_hook(_v_hook))
            self.handles.append(attn.q_proj.register_forward_hook(_q_hook))
            self.handles.append(attn.o_proj.register_forward_pre_hook(_o_pre_hook))

    @contextmanager
    def capture_chunk_kv(self):
        self.mode = "capture_kv"
        self.captured_k.clear()
        self.captured_v.clear()
        try:
            yield
        finally:
            self.mode = "off"

    @contextmanager
    def read_memory(
        self,
        *,
        read_kind: str,
        scale: float,
        mem_state: dict[int, Any],
        mem_batch_idx: Optional[torch.Tensor],
        rope_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        positive_phi: bool = False,
    ):
        self.mode = "read"
        self.read_kind = read_kind
        self.read_scale = float(scale)
        self.mem_state = mem_state
        self.mem_batch_idx = mem_batch_idx
        self.rope_mask = rope_mask
        self.head_mask = head_mask
        self.positive_phi = positive_phi
        self.q_cache.clear()
        try:
            yield
        finally:
            self.mode = "off"
            self.mem_state = {}
            self.q_cache.clear()


@torch.no_grad()
def encode_chunk_batch_kv(
    base_model: torch.nn.Module,
    hooks: MatrixLadderHookManager,
    c_ids: torch.Tensor,
    c_mask: torch.Tensor,
    compute_surprisal: bool = False,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], Optional[torch.Tensor]]:
    """Run frozen base_model on chunk tokens and return (K_normed, V, surprisal)."""
    with hooks.capture_chunk_kv():
        out = base_model(input_ids=c_ids, attention_mask=c_mask, use_cache=False)
    k_dict = {l: t for l, t in hooks.captured_k.items()}
    v_dict = {l: t for l, t in hooks.captured_v.items()}

    surprisal = None
    if compute_surprisal:
        bsz, seqlen = c_ids.shape
        surprisal = torch.full((bsz, seqlen), -1e9, device=c_ids.device, dtype=torch.float32)
        if seqlen > 1:
            logits = out.logits[:, :-1, :].float()
            tok_nll = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                c_ids[:, 1:].reshape(-1),
                reduction="none",
            ).view(bsz, seqlen - 1)
            valid_next = c_mask[:, 1:] > 0
            tok_nll = torch.where(valid_next, tok_nll, torch.full_like(tok_nll, -1e9))
            surprisal[:, 1:] = tok_nll
        # First valid token always gets high surprisal so prefix/title token is kept.
        has_tok0 = c_mask[:, 0] > 0
        surprisal[:, 0] = torch.where(has_tok0, torch.full((bsz,), 20.0, device=c_ids.device), surprisal[:, 0])
    return k_dict, v_dict, surprisal


def build_matrix_from_chunks(
    chunk_kvs: list[tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], torch.Tensor, Optional[torch.Tensor]]],
    num_layers: int,
    *,
    rule: str,  # "hebbian" | "delta"
    beta: float = 1.0,
    topk_surprisal: Optional[int] = None,
    rope_mask: Optional[torch.Tensor] = None,
    positive_phi: bool = False,
) -> dict[int, torch.Tensor]:
    """Construct float32 per-(layer, kv_head) matrix memory M [B, H_kv, d, d] across chunks."""
    mem_by_layer: dict[int, torch.Tensor] = {}
    for l in range(num_layers):
        k0, v0, _, _ = chunk_kvs[0]
        bsz, h_kv, _, d = k0[l].shape
        M = torch.zeros((bsz, h_kv, d, d), device=k0[l].device, dtype=torch.float32)

        for k_dict, v_dict, c_mask, surprisal in chunk_kvs:
            k_l = k_dict[l].float()  # [B, H_kv, T, d]
            v_l = v_dict[l].float()
            _, _, t_len, _ = k_l.shape

            if rope_mask is not None:
                k_l = k_l * rope_mask.view(1, 1, 1, d)
            if positive_phi:
                k_l = F.relu(k_l)
            k_phi = F.normalize(k_l, dim=-1, eps=1e-6)

            valid = c_mask > 0  # [B, T]
            if topk_surprisal is not None and surprisal is not None:
                k_eff = min(int(topk_surprisal), t_len)
                top_idx = torch.topk(surprisal, k=k_eff, dim=1).indices
                sel = torch.zeros_like(valid)
                sel.scatter_(1, top_idx, True)
                write_mask = valid & sel
            else:
                write_mask = valid

            if rule == "hebbian":
                m_w = write_mask.to(torch.float32).unsqueeze(1).unsqueeze(-1)  # [B, 1, T, 1]
                # sum_t (v_t * m_w) @ k_phi_t^T -> [B, H_kv, d, d]
                M = M + torch.matmul((v_l * m_w).transpose(-1, -2), k_phi * m_w)
            elif rule == "delta":
                for t in range(t_len):
                    wm_t = write_mask[:, t]  # [B]
                    if not wm_t.any():
                        continue
                    k_t = k_phi[:, :, t, :]  # [B, H_kv, d]
                    v_t = v_l[:, :, t, :]    # [B, H_kv, d]
                    pred = torch.einsum("bhvd,bhd->bhv", M, k_t)
                    err = v_t - pred
                    delta_M = beta * torch.einsum("bhv,bhd->bhvd", err, k_t)
                    M = M + delta_M * wm_t.to(torch.float32).view(bsz, 1, 1, 1)
            else:
                raise ValueError(f"Unknown matrix rule {rule!r}")

        mem_by_layer[l] = M
    return mem_by_layer


def _find_gold_token_positions(
    tokenizer: Any, prompt_ids: list[int], gold_text: str
) -> list[int]:
    """Locate gold answer span token indices inside Teacher's prompt token sequence."""
    for variant in (gold_text, " " + gold_text, gold_text.lower(), " " + gold_text.lower()):
        g_ids = tokenizer.encode(variant, add_special_tokens=False)
        if not g_ids:
            continue
        m = len(g_ids)
        for i in range(len(prompt_ids) - m + 1):
            if prompt_ids[i : i + m] == g_ids:
                return list(range(i, i + m))
    # Fallback: match individual content tokens of gold_text
    g_tokens = set(tokenizer.encode(" " + gold_text, add_special_tokens=False))
    if g_tokens:
        hits = [i for i, tid in enumerate(prompt_ids) if tid in g_tokens]
        if hits:
            return hits[-min(4, len(hits)) :]
    return []


@torch.no_grad()
def run_diagnostic_0(
    base_model: torch.nn.Module,
    tokenizer: Any,
    hooks: MatrixLadderHookManager,
    episodes: list[MultiChunkEpisode],
    collator: DCMMultiChunkCollator,
    device: torch.device,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Measure per-head effective pre-RoPE key rank & Top-16 Retrieval Heads on val SQuAD."""
    n_l = hooks.num_layers
    h_kv = hooks.num_kv_heads
    d = hooks.head_dim

    cov_sum = torch.zeros((n_l, h_kv, d, d), device=device, dtype=torch.float64)
    tok_count = 0
    ret_score = torch.zeros((n_l, h_kv), dtype=torch.float64)
    ret_items = 0

    orig_attn_impl = getattr(base_model.config, "_attn_implementation", "sdpa")
    try:
        if hasattr(base_model, "set_attn_implementation"):
            base_model.set_attn_implementation("eager")
        for start in range(0, len(episodes), batch_size):
            batch_eps = episodes[start : start + batch_size]
            batch = collator(batch_eps)
            c_ids = batch["chunk_input_ids"][0].to(device)
            c_mask = batch["chunk_attention_mask"][0].to(device)

            # 1) Capture pre-RoPE keys for covariance effective rank
            k_dict, _, _ = encode_chunk_batch_kv(base_model, hooks, c_ids, c_mask)
            c_valid = (c_mask > 0).to(torch.float64).view(c_ids.shape[0], 1, c_ids.shape[1], 1)
            tok_count += int((c_mask > 0).sum().item())
            for l in range(n_l):
                k_u = F.normalize(k_dict[l].float(), dim=-1, eps=1e-6).to(torch.float64) * c_valid
                # [B, H_kv, T, d] -> [H_kv, d, d]
                cov_sum[l] += torch.einsum("bhtd,bhte->hde", k_u, k_u)

            # 2) Teacher post-RoPE attention from pos_ans0 onto gold answer tokens
            final = batch["final"]
            t_ids = final["teacher_input_ids"].to(device)
            t_mask = final["teacher_attention_mask"].to(device)
            t_labels = final["teacher_labels"].to(device)
            out = base_model(
                input_ids=t_ids,
                attention_mask=t_mask,
                output_attentions=True,
                use_cache=False,
            )
            atts = out.attentions
            for b_q in range(t_ids.shape[0]):
                valid_pos = (t_labels[b_q] != -100).nonzero(as_tuple=False).squeeze(-1)
                if valid_pos.numel() == 0:
                    continue
                pos_ans0 = int(valid_pos[0].item())
                pos_q = pos_ans0 - 1
                gold_txt = final["answer_texts"][b_q]
                gold_pos = _find_gold_token_positions(
                    tokenizer, t_ids[b_q, :pos_q].tolist(), gold_txt
                )
                if not gold_pos:
                    continue
                g_idx = torch.tensor(gold_pos, device=device, dtype=torch.long)
                ret_items += 1
                for l in range(n_l):
                    # atts[l]: [B_q, H_q, L, L]
                    a_q = atts[l][b_q, :, pos_q, g_idx].sum(dim=-1)  # [H_q]
                    a_kv = a_q.view(h_kv, hooks.num_kv_groups).mean(dim=-1)  # [H_kv]
                    ret_score[l] += a_kv.detach().cpu().to(torch.float64)
    finally:
        if hasattr(base_model, "set_attn_implementation"):
            base_model.set_attn_implementation(orig_attn_impl)

    cov_mean = cov_sum / max(1, tok_count)
    eff_ranks = torch.zeros((n_l, h_kv), dtype=torch.float64)
    for l in range(n_l):
        for h in range(h_kv):
            eigs = torch.linalg.eigvalsh(cov_mean[l, h]).clamp_min(1e-12)
            probs = eigs / eigs.sum()
            eff_ranks[l, h] = torch.exp(-(probs * probs.log()).sum())

    ret_mean = ret_score / max(1, ret_items)
    flat_heads: list[tuple[float, int, int, float]] = []
    for l in range(n_l):
        for h in range(h_kv):
            flat_heads.append((float(ret_mean[l, h]), l, h, float(eff_ranks[l, h])))
    flat_heads.sort(reverse=True)

    sorted_ranks = eff_ranks.flatten().sort().values
    top16_mass = sum(x[0] for x in flat_heads[:16]) / max(1e-9, sum(x[0] for x in flat_heads))

    head_mask_top16 = torch.zeros((n_l, h_kv), device=device, dtype=torch.float32)
    for _, l, h, _ in flat_heads[:16]:
        head_mask_top16[l, h] = 1.0

    summary = {
        "tok_count": tok_count,
        "ret_items": ret_items,
        "eff_rank_min": float(sorted_ranks[0]),
        "eff_rank_p25": float(sorted_ranks[int(0.25 * len(sorted_ranks))]),
        "eff_rank_median": float(sorted_ranks[len(sorted_ranks) // 2]),
        "eff_rank_p75": float(sorted_ranks[int(0.75 * len(sorted_ranks))]),
        "eff_rank_p90": float(sorted_ranks[int(0.90 * len(sorted_ranks))]),
        "eff_rank_max": float(sorted_ranks[-1]),
        "top16_retrieval_mass_frac": float(top16_mass),
        "top16_heads": [
            {"layer": l, "kv_head": h, "ret_score": s, "eff_rank": r}
            for s, l, h, r in flat_heads[:16]
        ],
    }
    return {"summary": summary, "head_mask_top16": head_mask_top16}


@torch.no_grad()
def eval_baselines_and_cache_chunks(
    dcm: DCMModel,
    hooks: MatrixLadderHookManager,
    tokenizer: Any,
    episodes: list[MultiChunkEpisode],
    collator: DCMMultiChunkCollator,
    device: torch.device,
    batch_size: int = 4,
    max_new_tokens: int = 32,
    compute_surprisal: bool = True,
    with_f1: bool = True,
) -> dict[str, Any]:
    """Compute Teacher & Empty NLL/F1 and pre-cache chunk (k, v, mask, surprisal) per batch."""
    empty_tok0_sum = 0.0
    empty_all_sum = 0.0
    teacher_tok0_sum = 0.0
    teacher_all_sum = 0.0
    empty_f1_sum = 0.0
    teacher_f1_sum = 0.0
    total_b = 0
    total_q = 0
    cached_batches: list[dict[str, Any]] = []

    for start in range(0, len(episodes), batch_size):
        batch_eps = episodes[start : start + batch_size]
        batch = collator(batch_eps)
        n_chunks = batch["num_chunks"]
        q_per_ep = batch["final_q_per_ep"]
        final = batch["final"]

        chunk_kvs = []
        for t in range(n_chunks):
            c_ids = batch["chunk_input_ids"][t].to(device)
            c_mask = batch["chunk_attention_mask"][t].to(device)
            k_d, v_d, surp = encode_chunk_batch_kv(
                dcm.base_model, hooks, c_ids, c_mask, compute_surprisal=compute_surprisal
            )
            chunk_kvs.append((k_d, v_d, c_mask, surp))

        s_ids = final["student_input_ids"].to(device)
        s_mask = final["student_attention_mask"].to(device)
        s_labels = final["student_labels"].to(device)
        t_ids = final["teacher_input_ids"].to(device)
        t_mask = final["teacher_attention_mask"].to(device)
        t_labels = final["teacher_labels"].to(device)

        e_logits = dcm.base_model(input_ids=s_ids, attention_mask=s_mask, use_cache=False).logits
        t_logits = dcm.base_model(input_ids=t_ids, attention_mask=t_mask, use_cache=False).logits
        e_t0, e_all = compute_tok0_and_all_nll(e_logits, s_labels)
        t_t0, t_all = compute_tok0_and_all_nll(t_logits, t_labels)
        empty_tok0_sum += e_t0
        empty_all_sum += e_all
        teacher_tok0_sum += t_t0
        teacher_all_sum += t_all
        total_b += 1

        if with_f1:
            e_gen = dcm.base_model.generate(
                input_ids=final["student_gen_input_ids"].to(device),
                attention_mask=final["student_gen_attention_mask"].to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            t_gen = dcm.base_model.generate(
                input_ids=final["teacher_gen_input_ids"].to(device),
                attention_mask=final["teacher_gen_attention_mask"].to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            p_s = final["student_gen_input_ids"].shape[1]
            p_t = final["teacher_gen_input_ids"].shape[1]
            for i, alts in enumerate(final["alt_answers"]):
                total_q += 1
                e_txt = tokenizer.decode(e_gen[i, p_s:], skip_special_tokens=True)
                t_txt = tokenizer.decode(t_gen[i, p_t:], skip_special_tokens=True)
                empty_f1_sum += max_metric_over_golds(compute_token_f1, e_txt, alts)
                teacher_f1_sum += max_metric_over_golds(compute_token_f1, t_txt, alts)

        cached_batches.append(
            {
                "bsz_ep": len(batch_eps),
                "q_per_ep": q_per_ep,
                "chunk_kvs": chunk_kvs,
                "s_ids": s_ids,
                "s_mask": s_mask,
                "s_labels": s_labels,
                "s_gen_ids": final["student_gen_input_ids"].to(device),
                "s_gen_mask": final["student_gen_attention_mask"].to(device),
                "alt_answers": final["alt_answers"],
            }
        )

    return {
        "empty_tok0": empty_tok0_sum / max(1, total_b),
        "empty_all": empty_all_sum / max(1, total_b),
        "teacher_tok0": teacher_tok0_sum / max(1, total_b),
        "teacher_all": teacher_all_sum / max(1, total_b),
        "empty_f1": empty_f1_sum / max(1, total_q) if with_f1 else 0.0,
        "teacher_f1": teacher_f1_sum / max(1, total_q) if with_f1 else 0.0,
        "batches": cached_batches,
    }


@torch.no_grad()
def eval_memory_variant(
    base_model: torch.nn.Module,
    hooks: MatrixLadderHookManager,
    tokenizer: Any,
    cached_batches: list[dict[str, Any]],
    baselines: dict[str, Any],
    *,
    read_kind: str,  # "softmax" | "matrix"
    scales: list[float],
    rule: str = "hebbian",  # "hebbian" | "delta"
    beta: float = 1.0,
    topk_surprisal: Optional[int] = None,
    rope_mask: Optional[torch.Tensor] = None,
    head_mask: Optional[torch.Tensor] = None,
    positive_phi: bool = False,
    eval_f1_best: bool = False,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Evaluate one memory construction across a scale sweep for DCM and Swapped."""
    # Precompute memory states per batch once (invariant across scale sweep).
    batch_mems: list[dict[int, Any]] = []
    for b in cached_batches:
        chunk_kvs = b["chunk_kvs"]
        if read_kind == "softmax":
            mem_l: dict[int, Any] = {}
            for l in range(hooks.num_layers):
                k_cat = torch.cat([ck[0][l] for ck in chunk_kvs], dim=2)
                v_cat = torch.cat([ck[1][l] for ck in chunk_kvs], dim=2)
                m_cat = torch.cat([ck[2] for ck in chunk_kvs], dim=1)
                mem_l[l] = (k_cat, v_cat, m_cat)
            batch_mems.append(mem_l)
        else:
            batch_mems.append(
                build_matrix_from_chunks(
                    chunk_kvs,
                    hooks.num_layers,
                    rule=rule,
                    beta=beta,
                    topk_surprisal=topk_surprisal,
                    rope_mask=rope_mask,
                    positive_phi=positive_phi,
                )
            )

    sweep_results: list[dict[str, float]] = []
    best_rec: Optional[dict[str, float]] = None

    for s in scales:
        dcm_t0_sum = 0.0
        dcm_all_sum = 0.0
        swp_t0_sum = 0.0
        swp_all_sum = 0.0
        n_b = 0
        for b, mem_l in zip(cached_batches, batch_mems):
            bsz_ep = b["bsz_ep"]
            q_per_ep = b["q_per_ep"]
            idx_dcm = torch.arange(bsz_ep, device=b["s_ids"].device).repeat_interleave(q_per_ep)
            with hooks.read_memory(
                read_kind=read_kind,
                scale=s,
                mem_state=mem_l,
                mem_batch_idx=idx_dcm,
                rope_mask=rope_mask,
                head_mask=head_mask,
                positive_phi=positive_phi,
            ):
                d_logits = base_model(
                    input_ids=b["s_ids"], attention_mask=b["s_mask"], use_cache=False
                ).logits
            dt0, dall = compute_tok0_and_all_nll(d_logits, b["s_labels"])
            dcm_t0_sum += dt0
            dcm_all_sum += dall

            if bsz_ep > 1:
                idx_swp = ((torch.arange(bsz_ep, device=b["s_ids"].device) - 1) % bsz_ep).repeat_interleave(
                    q_per_ep
                )
                with hooks.read_memory(
                    read_kind=read_kind,
                    scale=s,
                    mem_state=mem_l,
                    mem_batch_idx=idx_swp,
                    rope_mask=rope_mask,
                    head_mask=head_mask,
                    positive_phi=positive_phi,
                ):
                    sw_logits = base_model(
                        input_ids=b["s_ids"], attention_mask=b["s_mask"], use_cache=False
                    ).logits
                st0, sall = compute_tok0_and_all_nll(sw_logits, b["s_labels"])
                swp_t0_sum += st0
                swp_all_sum += sall
            n_b += 1

        dcm_t0 = dcm_t0_sum / max(1, n_b)
        dcm_all = dcm_all_sum / max(1, n_b)
        swp_t0 = swp_t0_sum / max(1, n_b)
        swp_all = swp_all_sum / max(1, n_b)
        rec = {
            "scale": s,
            "dcm_tok0": dcm_t0,
            "dcm_all": dcm_all,
            "swp_tok0": swp_t0,
            "swp_all": swp_all,
            "dNLL_ep_tok0": swp_t0 - dcm_t0,
            "dNLL_ep_all": swp_all - dcm_all,
            "gain_vs_empty_tok0": baselines["empty_tok0"] - dcm_t0,
        }
        sweep_results.append(rec)
        if best_rec is None or rec["dNLL_ep_tok0"] > best_rec["dNLL_ep_tok0"]:
            best_rec = dict(rec)

    assert best_rec is not None
    if eval_f1_best:
        best_s = best_rec["scale"]
        dcm_f1_sum = 0.0
        swp_f1_sum = 0.0
        total_q = 0
        for b, mem_l in zip(cached_batches, batch_mems):
            bsz_ep = b["bsz_ep"]
            q_per_ep = b["q_per_ep"]
            idx_dcm = torch.arange(bsz_ep, device=b["s_ids"].device).repeat_interleave(q_per_ep)
            idx_swp = ((torch.arange(bsz_ep, device=b["s_ids"].device) - 1) % bsz_ep).repeat_interleave(
                q_per_ep
            )
            p_len = b["s_gen_ids"].shape[1]
            with hooks.read_memory(
                read_kind=read_kind,
                scale=best_s,
                mem_state=mem_l,
                mem_batch_idx=idx_dcm,
                rope_mask=rope_mask,
                head_mask=head_mask,
                positive_phi=positive_phi,
            ):
                d_gen = base_model.generate(
                    input_ids=b["s_gen_ids"],
                    attention_mask=b["s_gen_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            with hooks.read_memory(
                read_kind=read_kind,
                scale=best_s,
                mem_state=mem_l,
                mem_batch_idx=idx_swp,
                rope_mask=rope_mask,
                head_mask=head_mask,
                positive_phi=positive_phi,
            ):
                sw_gen = base_model.generate(
                    input_ids=b["s_gen_ids"],
                    attention_mask=b["s_gen_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            for i, alts in enumerate(b["alt_answers"]):
                total_q += 1
                d_txt = tokenizer.decode(d_gen[i, p_len:], skip_special_tokens=True)
                sw_txt = tokenizer.decode(sw_gen[i, p_len:], skip_special_tokens=True)
                dcm_f1_sum += max_metric_over_golds(compute_token_f1, d_txt, alts)
                swp_f1_sum += max_metric_over_golds(compute_token_f1, sw_txt, alts)
        best_rec["dcm_f1"] = dcm_f1_sum / max(1, total_q)
        best_rec["swp_f1"] = swp_f1_sum / max(1, total_q)
        best_rec["dF1_ep"] = best_rec["dcm_f1"] - best_rec["swp_f1"]

    return {"best": best_rec, "sweep": sweep_results}


@torch.no_grad()
def eval_cf_probe(
    base_model: torch.nn.Module,
    hooks: MatrixLadderHookManager,
    collator: DCMMultiChunkCollator,
    probes: list[dict[str, Any]],
    device: torch.device,
    *,
    read_kind: str,
    scale: float,
    rule: str = "hebbian",
    beta: float = 1.0,
    topk_surprisal: Optional[int] = None,
    rope_mask: Optional[torch.Tensor] = None,
    head_mask: Optional[torch.Tensor] = None,
    positive_phi: bool = False,
    compute_surprisal: bool = False,
    batch_size: int = 8,
) -> dict[str, float]:
    """Measure NLL on cf_chunk against new gold_cf vs deleted gold_orig."""
    cf_eps: list[MultiChunkEpisode] = []
    co_eps: list[MultiChunkEpisode] = []
    for p in probes:
        qa = p["qa"]
        cf_eps.append(
            MultiChunkEpisode(
                chunks=[p["cf_chunk"]],
                intermediate_qas=[],
                final_qas=[
                    EpisodeQA(
                        question=qa.question,
                        answer=p["gold_cf"],
                        task_type=qa.task_type,
                        source_chunk=0,
                        eval_chunk=1,
                        system_prompt=qa.system_prompt,
                        use_qa_header=qa.use_qa_header,
                        alt_answers=(p["gold_cf"],),
                        gold_span=p["gold_cf"],
                    )
                ],
                source="squad",
            )
        )
        co_eps.append(
            MultiChunkEpisode(
                chunks=[p["cf_chunk"]],
                intermediate_qas=[],
                final_qas=[
                    EpisodeQA(
                        question=qa.question,
                        answer=p["gold_orig"],
                        task_type=qa.task_type,
                        source_chunk=0,
                        eval_chunk=1,
                        system_prompt=qa.system_prompt,
                        use_qa_header=qa.use_qa_header,
                        alt_answers=(p["gold_orig"],),
                        gold_span=p["gold_orig"],
                    )
                ],
                source="squad",
            )
        )

    t_cf_t0 = e_cf_t0 = d_cf_t0 = d_orig_t0 = 0.0
    t_cf_all = e_cf_all = d_cf_all = d_orig_all = 0.0
    n_b = 0

    for start in range(0, len(probes), batch_size):
        end = min(len(probes), start + batch_size)
        cf_b = collator(cf_eps[start:end])
        co_b = collator(co_eps[start:end])

        c_ids = cf_b["chunk_input_ids"][0].to(device)
        c_mask = cf_b["chunk_attention_mask"][0].to(device)
        k_d, v_d, surp = encode_chunk_batch_kv(
            base_model, hooks, c_ids, c_mask, compute_surprisal=compute_surprisal
        )
        if read_kind == "softmax":
            mem_l = {l: (k_d[l], v_d[l], c_mask) for l in range(hooks.num_layers)}
        else:
            mem_l = build_matrix_from_chunks(
                [(k_d, v_d, c_mask, surp)],
                hooks.num_layers,
                rule=rule,
                beta=beta,
                topk_surprisal=topk_surprisal,
                rope_mask=rope_mask,
                positive_phi=positive_phi,
            )

        cf_f = cf_b["final"]
        co_f = co_b["final"]
        t_logits = base_model(
            input_ids=cf_f["teacher_input_ids"].to(device),
            attention_mask=cf_f["teacher_attention_mask"].to(device),
            use_cache=False,
        ).logits
        tt0, tall = compute_tok0_and_all_nll(t_logits, cf_f["teacher_labels"].to(device))
        t_cf_t0 += tt0
        t_cf_all += tall

        e_logits = base_model(
            input_ids=cf_f["student_input_ids"].to(device),
            attention_mask=cf_f["student_attention_mask"].to(device),
            use_cache=False,
        ).logits
        et0, eall = compute_tok0_and_all_nll(e_logits, cf_f["student_labels"].to(device))
        e_cf_t0 += et0
        e_cf_all += eall

        bsz_cur = end - start
        idx_id = torch.arange(bsz_cur, device=device)
        with hooks.read_memory(
            read_kind=read_kind,
            scale=scale,
            mem_state=mem_l,
            mem_batch_idx=idx_id,
            rope_mask=rope_mask,
            head_mask=head_mask,
            positive_phi=positive_phi,
        ):
            d_cf_logits = base_model(
                input_ids=cf_f["student_input_ids"].to(device),
                attention_mask=cf_f["student_attention_mask"].to(device),
                use_cache=False,
            ).logits
            d_co_logits = base_model(
                input_ids=co_f["student_input_ids"].to(device),
                attention_mask=co_f["student_attention_mask"].to(device),
                use_cache=False,
            ).logits
        ct0, call = compute_tok0_and_all_nll(d_cf_logits, cf_f["student_labels"].to(device))
        ot0, oall = compute_tok0_and_all_nll(d_co_logits, co_f["student_labels"].to(device))
        d_cf_t0 += ct0
        d_cf_all += call
        d_orig_t0 += ot0
        d_orig_all += oall
        n_b += 1

    nb = max(1, n_b)
    return {
        "teacher_cf_tok0": t_cf_t0 / nb,
        "empty_cf_tok0": e_cf_t0 / nb,
        "dcm_cf_tok0": d_cf_t0 / nb,
        "dcm_orig_tok0": d_orig_t0 / nb,
        "cf_gain_vs_empty_tok0": (e_cf_t0 - d_cf_t0) / nb,
        "teacher_cf_all": t_cf_all / nb,
        "empty_cf_all": e_cf_all / nb,
        "dcm_cf_all": d_cf_all / nb,
        "dcm_orig_all": d_orig_all / nb,
    }


def _print_variant_line(name: str, res: dict[str, Any]) -> None:
    b = res["best"]
    f1_str = ""
    if "dcm_f1" in b:
        f1_str = f" | F1={b['dcm_f1']*100:4.1f}% (Swp={b['swp_f1']*100:4.1f}%, dF1={b['dF1_ep']*100:+4.1f}pp)"
    print(
        f"  [{name:<26}] s*={b['scale']:<4} | "
        f"DCM tok0={b['dcm_tok0']:.3f} (all={b['dcm_all']:.3f}) | "
        f"Swp tok0={b['swp_tok0']:.3f} | "
        f"dNLL_ep(tok0)={b['dNLL_ep_tok0']:+.3f} (all={b['dNLL_ep_all']:+.3f}) | "
        f"vsEmpty={b['gain_vs_empty_tok0']:+.3f}{f1_str}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-Training 4-Rung Matrix Memory Ladder & Retrieval Head Probe"
    )
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--num-paragraphs", type=int, default=64)
    parser.add_argument("--max-qas-per-para", type=int, default=2)
    parser.add_argument("--num-multi-episodes", type=int, default=32)
    parser.add_argument("--max-cf-probes", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=442)
    parser.add_argument("--output-json", type=str, default="runs/probe_matrix_ladder/results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ExperimentConfig(
        model=ModelConfig(model_name=args.model_name, dtype="bfloat16", enable_thinking=False)
    )
    print(f"[Ladder] Loading {args.model_name} on {device}...", flush=True)
    base_model, tokenizer = load_base_model_and_tokenizer(cfg.model, device)
    base_model.eval()
    dcm = DCMModel(base_model, cfg)  # wrapper unused for hooks; holds cfg/tokenizer cleanly
    hooks = MatrixLadderHookManager(base_model)
    collator = DCMMultiChunkCollator(
        tokenizer=tokenizer,
        max_chunk_tokens=320,
        max_query_tokens=192,
        max_teacher_tokens=2560,
        enable_thinking=False,
    )

    print("[Ladder] Loading unseen SQuAD validation split...", flush=True)
    squad_val = SquadMultiChunkSource(split="val", seed=args.seed, max_chunk_words=160)
    val_n1 = _build_unique_val_squad_episodes(
        squad_val,
        num_paragraphs=args.num_paragraphs,
        max_qas_per_para=args.max_qas_per_para,
        seed=args.seed,
    )
    print(
        f"[Ladder] Built {len(val_n1)} unique unseen val SQuAD N=1 paragraphs "
        f"({sum(len(e.final_qas) for e in val_n1)} QAs).",
        flush=True,
    )

    print("\n=== Diagnostic 0: Effective Key Rank & Retrieval Head Discovery (32 eps) ===", flush=True)
    diag0 = run_diagnostic_0(
        base_model=base_model,
        tokenizer=tokenizer,
        hooks=hooks,
        episodes=val_n1[:32],
        collator=collator,
        device=device,
        batch_size=args.batch_size,
    )
    d0 = diag0["summary"]
    top16_mask = diag0["head_mask_top16"]
    print(
        f"  Effective Key Rank (224 KV heads, {d0['tok_count']} tokens): "
        f"min={d0['eff_rank_min']:.1f} | p25={d0['eff_rank_p25']:.1f} | "
        f"median={d0['eff_rank_median']:.1f} | p75={d0['eff_rank_p75']:.1f} | "
        f"p90={d0['eff_rank_p90']:.1f} | max={d0['eff_rank_max']:.1f}",
        flush=True,
    )
    print(
        f"  Top-16 Retrieval Heads share of total answer-span attention: "
        f"{d0['top16_retrieval_mass_frac']*100:.1f}% (16/224 = 7.1% of heads)",
        flush=True,
    )
    for rank_i, h in enumerate(d0["top16_heads"][:10], start=1):
        print(
            f"    #{rank_i:2d}: Layer {h['layer']:2d} KV-Head {h['kv_head']} | "
            f"ret={h['ret_score']:.4f} | r_eff={h['eff_rank']:.1f}",
            flush=True,
        )

    print("\n=== Caching N=1 Val Chunk KVs, Surprisal & Baselines ===", flush=True)
    base_n1 = eval_baselines_and_cache_chunks(
        dcm=dcm,
        hooks=hooks,
        tokenizer=tokenizer,
        episodes=val_n1,
        collator=collator,
        device=device,
        batch_size=args.batch_size,
        compute_surprisal=True,
        with_f1=True,
    )
    print(
        f"  Baselines (N=1): Empty tok0={base_n1['empty_tok0']:.3f} all={base_n1['empty_all']:.3f} F1={base_n1['empty_f1']*100:.1f}% | "
        f"Teacher tok0={base_n1['teacher_tok0']:.3f} all={base_n1['teacher_all']:.3f} F1={base_n1['teacher_f1']*100:.1f}%",
        flush=True,
    )

    lowfreq_50 = make_lowfreq_mask(hooks.head_dim, keep_frac=0.5, device=device)
    cf_probes = _build_val_cf_probes(val_n1, seed=args.seed, max_probes=args.max_cf_probes)
    print(f"  Built {len(cf_probes)} unseen val Counterfactual Span-Swap pairs.", flush=True)

    # --- Rung A ---
    print("\n=== Rung A: Pre-RoPE Exact Softmax over (K, V) List ===", flush=True)
    a_scales = [0.05, 0.1, 0.25, 0.5, 1.0]
    res_a1 = eval_memory_variant(
        base_model, hooks, tokenizer, base_n1["batches"], base_n1,
        read_kind="softmax", scales=a_scales, eval_f1_best=True,
    )
    res_a2 = eval_memory_variant(
        base_model, hooks, tokenizer, base_n1["batches"], base_n1,
        read_kind="softmax", scales=a_scales, rope_mask=lowfreq_50, eval_f1_best=True,
    )
    res_a3 = eval_memory_variant(
        base_model, hooks, tokenizer, base_n1["batches"], base_n1,
        read_kind="softmax", scales=a_scales, head_mask=top16_mask, eval_f1_best=True,
    )
    res_a4 = eval_memory_variant(
        base_model, hooks, tokenizer, base_n1["batches"], base_n1,
        read_kind="softmax", scales=a_scales, rope_mask=lowfreq_50, head_mask=top16_mask, eval_f1_best=True,
    )
    _print_variant_line("A1 Softmax All-224 Full", res_a1)
    _print_variant_line("A2 Softmax All-224 LowFreq", res_a2)
    _print_variant_line("A3 Softmax Top-16 Full", res_a3)
    _print_variant_line("A4 Softmax Top-16 LowFreq", res_a4)

    best_a_cfg = max(
        [
            ("A1", res_a1, None, None),
            ("A2", res_a2, lowfreq_50, None),
            ("A3", res_a3, None, top16_mask),
            ("A4", res_a4, lowfreq_50, top16_mask),
        ],
        key=lambda x: x[1]["best"]["dNLL_ep_tok0"],
    )
    cf_a = eval_cf_probe(
        base_model, hooks, collator, cf_probes, device,
        read_kind="softmax", scale=best_a_cfg[1]["best"]["scale"],
        rope_mask=best_a_cfg[2], head_mask=best_a_cfg[3],
    )
    print(
        f"  CF Probe ({best_a_cfg[0]} @ s={best_a_cfg[1]['best']['scale']}): "
        f"Teacher_cf={cf_a['teacher_cf_tok0']:.3f} | Empty_cf={cf_a['empty_cf_tok0']:.3f} | "
        f"DCM_cf={cf_a['dcm_cf_tok0']:.3f} | DCM_orig={cf_a['dcm_orig_tok0']:.3f} | "
        f"vsEmpty={cf_a['cf_gain_vs_empty_tok0']:+.3f}",
        flush=True,
    )

    # --- Rung B ---
    print("\n=== Rung B: Linear Hebbian Matrix M (No Softmax, Frozen Heads) ===", flush=True)
    m_scales = [0.005, 0.02, 0.05, 0.1, 0.25, 0.5]
    res_b1 = eval_memory_variant(
        base_model, hooks, tokenizer, base_n1["batches"], base_n1,
        read_kind="matrix", scales=m_scales, rule="hebbian", eval_f1_best=True,
    )
    res_b2 = eval_memory_variant(
        base_model, hooks, tokenizer, base_n1["batches"], base_n1,
        read_kind="matrix", scales=m_scales, rule="hebbian", rope_mask=lowfreq_50, eval_f1_best=True,
    )
    res_b3 = eval_memory_variant(
        base_model, hooks, tokenizer, base_n1["batches"], base_n1,
        read_kind="matrix", scales=m_scales, rule="hebbian", head_mask=top16_mask, eval_f1_best=True,
    )
    res_b4 = eval_memory_variant(
        base_model, hooks, tokenizer, base_n1["batches"], base_n1,
        read_kind="matrix", scales=m_scales, rule="hebbian", rope_mask=lowfreq_50, head_mask=top16_mask, positive_phi=True, eval_f1_best=True,
    )
    _print_variant_line("B1 Hebbian All-224 Full", res_b1)
    _print_variant_line("B2 Hebbian All-224 LowFreq", res_b2)
    _print_variant_line("B3 Hebbian Top-16 Full", res_b3)
    _print_variant_line("B4 Hebbian Top-16 ReLU+LF", res_b4)

    best_b_cfg = max(
        [
            ("B1", res_b1, None, None, False),
            ("B2", res_b2, lowfreq_50, None, False),
            ("B3", res_b3, None, top16_mask, False),
            ("B4", res_b4, lowfreq_50, top16_mask, True),
        ],
        key=lambda x: x[1]["best"]["dNLL_ep_tok0"],
    )
    cf_b = eval_cf_probe(
        base_model, hooks, collator, cf_probes, device,
        read_kind="matrix", scale=best_b_cfg[1]["best"]["scale"], rule="hebbian",
        rope_mask=best_b_cfg[2], head_mask=best_b_cfg[3], positive_phi=best_b_cfg[4],
    )
    print(
        f"  CF Probe ({best_b_cfg[0]} @ s={best_b_cfg[1]['best']['scale']}): "
        f"Empty_cf={cf_b['empty_cf_tok0']:.3f} | DCM_cf={cf_b['dcm_cf_tok0']:.3f} | "
        f"DCM_orig={cf_b['dcm_orig_tok0']:.3f} | vsEmpty={cf_b['cf_gain_vs_empty_tok0']:+.3f}",
        flush=True,
    )

    # --- Rung C ---
    print("\n=== Rung C: Online Delta-Rule M (Uniform vs Surprisal Top-32) ===", flush=True)
    res_c1 = eval_memory_variant(
        base_model, hooks, tokenizer, base_n1["batches"], base_n1,
        read_kind="matrix", scales=m_scales, rule="delta", beta=1.0,
    )
    res_c2 = eval_memory_variant(
        base_model, hooks, tokenizer, base_n1["batches"], base_n1,
        read_kind="matrix", scales=m_scales, rule="delta", beta=0.5, rope_mask=lowfreq_50, head_mask=top16_mask,
    )
    res_c3 = eval_memory_variant(
        base_model, hooks, tokenizer, base_n1["batches"], base_n1,
        read_kind="matrix", scales=m_scales, rule="delta", beta=1.0, topk_surprisal=32, eval_f1_best=True,
    )
    res_c4 = eval_memory_variant(
        base_model, hooks, tokenizer, base_n1["batches"], base_n1,
        read_kind="matrix", scales=m_scales, rule="delta", beta=1.0, topk_surprisal=32, rope_mask=lowfreq_50, head_mask=top16_mask, eval_f1_best=True,
    )
    _print_variant_line("C1 Delta Uniform All (b=1)", res_c1)
    _print_variant_line("C2 Delta Top16+LF (b=0.5)", res_c2)
    _print_variant_line("C3 Delta Surp-32 All-224", res_c3)
    _print_variant_line("C4 Delta Surp-32 Top16+LF", res_c4)

    best_c_cfg = max(
        [
            ("C1", res_c1, 1.0, None, None, None),
            ("C2", res_c2, 0.5, None, lowfreq_50, top16_mask),
            ("C3", res_c3, 1.0, 32, None, None),
            ("C4", res_c4, 1.0, 32, lowfreq_50, top16_mask),
        ],
        key=lambda x: x[1]["best"]["dNLL_ep_tok0"],
    )
    cf_c = eval_cf_probe(
        base_model, hooks, collator, cf_probes, device,
        read_kind="matrix", scale=best_c_cfg[1]["best"]["scale"], rule="delta",
        beta=best_c_cfg[2], topk_surprisal=best_c_cfg[3],
        rope_mask=best_c_cfg[4], head_mask=best_c_cfg[5],
        compute_surprisal=(best_c_cfg[3] is not None),
    )
    print(
        f"  CF Probe ({best_c_cfg[0]} @ s={best_c_cfg[1]['best']['scale']}): "
        f"Empty_cf={cf_c['empty_cf_tok0']:.3f} | DCM_cf={cf_c['dcm_cf_tok0']:.3f} | "
        f"DCM_orig={cf_c['dcm_orig_tok0']:.3f} | vsEmpty={cf_c['cf_gain_vs_empty_tok0']:+.3f}",
        flush=True,
    )

    # --- Rung D ---
    print(
        f"\n=== Rung D: Multi-Chunk Horizon Decay (N=1,2,4,8 | Gold in Chunk 0 | {args.num_multi_episodes} eps) ===",
        flush=True,
    )
    horizons = [1, 2, 4, 8]
    depth_suites = _build_multihop_depth_suites(
        squad_val, val_n1[: args.num_multi_episodes], horizons=horizons, seed=args.seed
    )
    rung_d: dict[str, dict[int, Any]] = {"A_best": {}, "B_best": {}, "C1_delta_all": {}, "C3_surp32_all": {}, "C4_surp32_top16": {}}

    for n in horizons:
        base_n = eval_baselines_and_cache_chunks(
            dcm=dcm, hooks=hooks, tokenizer=tokenizer,
            episodes=depth_suites[n], collator=collator, device=device,
            batch_size=args.batch_size, compute_surprisal=True, with_f1=False,
        )
        ra = eval_memory_variant(
            base_model, hooks, tokenizer, base_n["batches"], base_n,
            read_kind="softmax", scales=[best_a_cfg[1]["best"]["scale"]],
            rope_mask=best_a_cfg[2], head_mask=best_a_cfg[3],
        )["best"]
        rb = eval_memory_variant(
            base_model, hooks, tokenizer, base_n["batches"], base_n,
            read_kind="matrix", scales=[best_b_cfg[1]["best"]["scale"]], rule="hebbian",
            rope_mask=best_b_cfg[2], head_mask=best_b_cfg[3], positive_phi=best_b_cfg[4],
        )["best"]
        rc1 = eval_memory_variant(
            base_model, hooks, tokenizer, base_n["batches"], base_n,
            read_kind="matrix", scales=[res_c1["best"]["scale"]], rule="delta", beta=1.0,
        )["best"]
        rc3 = eval_memory_variant(
            base_model, hooks, tokenizer, base_n["batches"], base_n,
            read_kind="matrix", scales=[res_c3["best"]["scale"]], rule="delta", beta=1.0, topk_surprisal=32,
        )["best"]
        rc4 = eval_memory_variant(
            base_model, hooks, tokenizer, base_n["batches"], base_n,
            read_kind="matrix", scales=[res_c4["best"]["scale"]], rule="delta", beta=1.0, topk_surprisal=32,
            rope_mask=lowfreq_50, head_mask=top16_mask,
        )["best"]
        rung_d["A_best"][n] = ra
        rung_d["B_best"][n] = rb
        rung_d["C1_delta_all"][n] = rc1
        rung_d["C3_surp32_all"][n] = rc3
        rung_d["C4_surp32_top16"][n] = rc4
        print(
            f"  [N={n}] Empty={base_n['empty_tok0']:.3f} Teacher={base_n['teacher_tok0']:.3f} | "
            f"dNLL_ep(tok0): {best_a_cfg[0]}={ra['dNLL_ep_tok0']:+.3f} | "
            f"{best_b_cfg[0]}={rb['dNLL_ep_tok0']:+.3f} | "
            f"C1_Delta={rc1['dNLL_ep_tok0']:+.3f} | "
            f"C3_Surp32={rc3['dNLL_ep_tok0']:+.3f} | "
            f"C4_Surp32_T16={rc4['dNLL_ep_tok0']:+.3f}",
            flush=True,
        )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "diag0": d0,
        "baselines_n1": {k: v for k, v in base_n1.items() if k != "batches"},
        "rung_a": {"a1": res_a1, "a2": res_a2, "a3": res_a3, "a4": res_a4, "cf": cf_a},
        "rung_b": {"b1": res_b1, "b2": res_b2, "b3": res_b3, "b4": res_b4, "cf": cf_b},
        "rung_c": {"c1": res_c1, "c2": res_c2, "c3": res_c3, "c4": res_c4, "cf": cf_c},
        "rung_d": rung_d,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Ladder] Saved complete diagnostics -> {out_path}", flush=True)
    print("LADDER_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
