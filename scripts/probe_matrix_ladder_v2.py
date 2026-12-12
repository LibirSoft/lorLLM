"""Zero-training Prerequisite Suite v2 (A0, Causal Sufficiency, Centered Spectrum, Joint Softmax, RLS/FAVOR+, v3 Sim).

Fixes all 3 pitfalls from v1 and directly tests every prerequisite:
  Diag 1: Calibration & Centered vs Uncentered Key Spectrum (train-calibrated mu_k, mu_v -> unseen val r_eff)
  Diag 2: A0 Plumbing Check (must equal Teacher) + Causal Head Ablation (all ans tokens) + Sufficiency Curve (K=16,32,64,112,224)
  Diag 3: Joint-Normalized Rung A (A_vpos0 vs A_prerope, exact (Z_loc*Local + Z_mem*Mem)/(Z_loc+Z_mem)) + Unseen CF
  Diag 4: Centered Matrix Rules (Hebbian, Delta, RLS, Conflict-Gated RLS+Delta, Joint-Normalized FAVOR+ D=1024) at N=1 & N=4
  Diag 5: v3 Update Old-Value vs New-Value Centered Key Cosine Similarity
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
import transformers.models.qwen3.modeling_qwen3 as qwen3_mod
from transformers.models.qwen3.modeling_qwen3 import repeat_kv

from dcm.config import ExperimentConfig, ModelConfig
from dcm.data.multi_chunk import DCMMultiChunkCollator, EpisodeQA, MultiChunkEpisode, generate_multi_chunk_episodes
from dcm.data.natural_episodes import (
    SquadMultiChunkSource,
    compute_token_f1,
    max_metric_over_golds,
    normalize_squad_answer,
)
from dcm.model import load_base_model_and_tokenizer


# ---------------------------------------------------------------------------
# Memory-safe NLL / Accuracy Helpers
# ---------------------------------------------------------------------------

def compute_sliced_metrics(
    logits: torch.Tensor, labels: torch.Tensor
) -> dict[str, float]:
    """Slice answer positions FIRST to avoid multi-GiB float32 cross_entropy OOM."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    if not valid_mask.any():
        raise ValueError("Batch contains zero valid answer tokens.")

    valid_logits = shift_logits[valid_mask].float()
    valid_targets = shift_labels[valid_mask]
    per_tok_loss = F.cross_entropy(valid_logits, valid_targets, reduction="none")
    nll_all = float(per_tok_loss.mean().item())

    ans_order = torch.cumsum(valid_mask.long(), dim=1)
    tok0_mask = valid_mask & (ans_order == 1)
    tok0_logits = shift_logits[tok0_mask].float()
    tok0_targets = shift_labels[tok0_mask]
    nll_tok0 = float(F.cross_entropy(tok0_logits, tok0_targets).item())
    tok0_top1 = float((tok0_logits.argmax(dim=-1) == tok0_targets).float().mean().item())
    return {"nll_tok0": nll_tok0, "nll_all": nll_all, "tok0_top1": tok0_top1}


def compute_sequence_losses(
    logits: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-sequence (nll_all [B], nll_tok0 [B]) without full-vocab B*L float32 copy."""
    bsz = logits.shape[0]
    nll_all_list = []
    nll_tok0_list = []
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    for b in range(bsz):
        vm = shift_labels[b] != -100
        vl = shift_logits[b][vm].float()
        vt = shift_labels[b][vm]
        losses = F.cross_entropy(vl, vt, reduction="none")
        nll_all_list.append(losses.mean())
        nll_tok0_list.append(losses[0])
    return torch.stack(nll_all_list), torch.stack(nll_tok0_list)


# ---------------------------------------------------------------------------
# Episode Builders
# ---------------------------------------------------------------------------

def build_unique_squad_episodes(
    squad_src: SquadMultiChunkSource,
    num_paragraphs: int,
    max_qas_per_para: int,
    seed: int,
    offset: int = 19_000,
) -> list[MultiChunkEpisode]:
    rng = random.Random(seed + offset)
    episodes: list[MultiChunkEpisode] = []
    seen: set[str] = set()
    attempts = 0
    while len(episodes) < num_paragraphs and attempts < num_paragraphs * 25:
        attempts += 1
        ep = squad_src.sample_episode(
            num_chunks=1,
            rng=rng,
            deterministic_prompt=True,
            max_qas_per_target=max_qas_per_para,
        )
        key = ep.chunks[0]
        if key in seen:
            continue
        seen.add(key)
        episodes.append(ep)
    if len(episodes) < num_paragraphs:
        raise RuntimeError(f"Only built {len(episodes)}/{num_paragraphs} unique SQuAD episodes.")
    return episodes


def build_depth_n_episodes(
    squad_val: SquadMultiChunkSource,
    base_n1_eps: list[MultiChunkEpisode],
    num_chunks: int,
    seed: int,
) -> list[MultiChunkEpisode]:
    """Place Gold in Chunk 0 and pad with (num_chunks - 1) disjoint val distractor chunks."""
    if num_chunks == 1:
        return base_n1_eps
    rng = random.Random(seed + 41_000 + num_chunks * 100)
    out: list[MultiChunkEpisode] = []
    for ep in base_n1_eps:
        gold_chunk = ep.chunks[0]
        gold_title = gold_chunk.split(":", 1)[0].strip()
        chunks = [gold_chunk]
        used_titles = {gold_title}
        while len(chunks) < num_chunks:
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
                task_type="squad_early",
                source_chunk=0,
                eval_chunk=num_chunks,
                system_prompt=qa.system_prompt,
                use_qa_header=qa.use_qa_header,
                alt_answers=qa.alt_answers,
                gold_span=qa.gold_span,
            )
            for qa in ep.final_qas
        ]
        out.append(MultiChunkEpisode(chunks=chunks, intermediate_qas=[], final_qas=qas, source="squad"))
    return out


def build_val_cf_probes(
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

        same_type = [c for c in all_cands if c[0] != ep_idx and (any(ch.isdigit() for ch in c[1]) == has_dig)]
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
        probes.append({"qa": qa, "cf_chunk": cf_chunk, "gold_orig": gold_orig, "gold_cf": chosen_cf})
    return probes


# ---------------------------------------------------------------------------
# Custom Exact Attention Engine (Registered into ALL_ATTENTION_FUNCTIONS)
# ---------------------------------------------------------------------------

class LadderAttentionController:
    """Singleton state driving ALL_ATTENTION_FUNCTIONS['dcm_ladder'] cleanly."""

    def __init__(self, base_model: torch.nn.Module) -> None:
        self.base_model = base_model
        cfg = base_model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_q_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.num_kv_groups = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // self.num_q_heads))

        # Runtime switches
        self.capture_mode: bool = False
        self.cap_k_pre: dict[int, torch.Tensor] = {}
        self.cap_k_rope: dict[int, torch.Tensor] = {}
        self.cap_v: dict[int, torch.Tensor] = {}

        self.read_mode: str = "off"  # "off" | "joint_softmax" | "matrix_additive" | "matrix_favor"
        self.use_prerope_q: bool = False
        self.q_pre_cache: dict[int, torch.Tensor] = {}
        self.mem_state: dict[int, Any] = {}
        self.mem_batch_idx: Optional[torch.Tensor] = None
        self.active_head_mask: Optional[torch.Tensor] = None  # [L, H_kv] float (1 or 0)
        self.pos_offset: Optional[torch.Tensor] = None  # [B_q] long

        # Matrix params
        self.read_scale: float = 1.0
        self.mu_k: Optional[torch.Tensor] = None  # [L, H_kv, d]
        self.favor_W: Optional[torch.Tensor] = None  # [L, H_kv, D, d] float32
        self.favor_gamma: float = 6.0
        self.favor_tau: float = 1.0

        self.handles: list[Any] = []
        self._orig_eager_fn = qwen3_mod.eager_attention_forward
        self._register()

    def _register(self) -> None:
        ctrl = self

        def dcm_ladder_attention(
            module: torch.nn.Module,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attention_mask: Optional[torch.Tensor],
            scaling: float,
            dropout: float = 0.0,
            **kwargs,
        ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
            l_idx = int(getattr(module, "layer_idx", 0))
            if ctrl.capture_mode:
                ctrl.cap_k_rope[l_idx] = key.detach()
                ctrl.cap_v[l_idx] = value.detach()

            if ctrl.read_mode == "off" or l_idx not in ctrl.mem_state:
                return ctrl._orig_eager_fn(
                    module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs
                )

            bsz_q, h_q, t_q, d = query.shape
            h_kv = ctrl.num_kv_heads
            G = ctrl.num_kv_groups
            t_k_loc = key.shape[-2]

            # Build exact local attention logits
            k_loc_rep = repeat_kv(key, G)
            v_loc_rep = repeat_kv(value, G)
            logits_loc = torch.matmul(query, k_loc_rep.transpose(2, 3)) * scaling
            if attention_mask is not None:
                causal_m = attention_mask[:, :, :, :t_k_loc]
                logits_loc = logits_loc + causal_m
            elif t_q > 1 and t_q == t_k_loc:
                triu = torch.triu(
                    torch.full((t_q, t_k_loc), torch.finfo(logits_loc.dtype).min, device=logits_loc.device, dtype=logits_loc.dtype),
                    diagonal=1,
                )
                logits_loc = logits_loc + triu.view(1, 1, t_q, t_k_loc)

            idx = ctrl.mem_batch_idx
            hm_kv = None
            if ctrl.active_head_mask is not None:
                hm_kv = ctrl.active_head_mask[l_idx]  # [H_kv]

            if ctrl.read_mode == "joint_softmax":
                k_mem, v_mem, c_mask = ctrl.mem_state[l_idx]
                if idx is not None:
                    k_mem = k_mem[idx]
                    v_mem = v_mem[idx]
                    c_mask = c_mask[idx]
                q_mem = ctrl.q_pre_cache.pop(l_idx) if ctrl.use_prerope_q else query
                k_mem_rep = repeat_kv(k_mem, G)
                v_mem_rep = repeat_kv(v_mem, G)
                logits_mem = torch.matmul(q_mem, k_mem_rep.transpose(2, 3)) * scaling
                # Mask padded memory positions and inactive KV heads
                neg_inf = torch.finfo(logits_mem.dtype).min
                logits_mem = logits_mem.masked_fill((c_mask == 0).unsqueeze(1).unsqueeze(1), neg_inf)
                if hm_kv is not None:
                    hm_q = hm_kv.repeat_interleave(G) == 0  # [H_q]
                    if hm_q.any():
                        logits_mem[:, hm_q, :, :] = neg_inf

                logits_all = torch.cat([logits_mem, logits_loc], dim=-1)
                v_all = torch.cat([v_mem_rep, v_loc_rep], dim=-2)
                probs = F.softmax(logits_all, dim=-1, dtype=torch.float32).to(query.dtype)
                attn_out = torch.matmul(probs, v_all).transpose(1, 2).contiguous()
                return attn_out, None

            # Matrix modes: first compute local output
            probs_loc = F.softmax(logits_loc, dim=-1, dtype=torch.float32)
            local_out = torch.matmul(probs_loc.to(query.dtype), v_loc_rep)  # [B_q, H_q, T_q, d]

            q_src = ctrl.q_pre_cache.pop(l_idx) if ctrl.use_prerope_q else query
            q_grp = q_src.float().view(bsz_q, h_kv, G, t_q, d)
            q_flat = q_grp.reshape(bsz_q, h_kv, G * t_q, d)
            if ctrl.mu_k is not None:
                q_flat = q_flat - ctrl.mu_k[l_idx].view(1, h_kv, 1, d)
            q_unit = F.normalize(q_flat, dim=-1, eps=1e-6)

            if ctrl.read_mode == "matrix_additive":
                M_l = ctrl.mem_state[l_idx]  # [B_mem, H_kv, d, d]
                if M_l is None:
                    return local_out.transpose(1, 2).contiguous(), None
                if idx is not None:
                    M_l = M_l[idx]
                mem_v = torch.matmul(q_unit, M_l.float().transpose(-1, -2))  # [B_q, H_kv, G*T_q, d]
                if hm_kv is not None:
                    mem_v = mem_v * hm_kv.view(1, h_kv, 1, 1)
                mem_out = mem_v.view(bsz_q, h_kv, G, t_q, d).reshape(bsz_q, h_q, t_q, d)
                comb = local_out + ctrl.read_scale * mem_out.to(local_out.dtype)
                return comb.transpose(1, 2).contiguous(), None

            if ctrl.read_mode == "matrix_favor":
                state = ctrl.mem_state[l_idx]
                if state is None:
                    return local_out.transpose(1, 2).contiguous(), None
                M_l, z_l = state  # [B_mem, H_kv, d, D], [B_mem, H_kv, D]
                if idx is not None:
                    M_l = M_l[idx]
                    z_l = z_l[idx]
                assert ctrl.favor_W is not None
                W_l = ctrl.favor_W[l_idx]  # [H_kv, D, d]
                D_feat = W_l.shape[1]
                gamma = ctrl.favor_gamma
                proj = torch.einsum("bhtd,hkd->bhtk", q_unit, W_l) * math.sqrt(gamma)
                phi_q = torch.exp(proj - 0.5 * gamma) / math.sqrt(float(D_feat))
                mem_num = torch.matmul(phi_q, M_l.float().transpose(-1, -2))  # [B_q, H_kv, G*T_q, d]
                Z_mem = torch.einsum("bhtk,bhk->bht", phi_q, z_l.float()).unsqueeze(-1).clamp_min(1e-9)
                mem_mean = mem_num / Z_mem  # [B_q, H_kv, G*T_q, d]

                # Exact log-space Joint Normalization with Local softmax
                log_Z_loc = torch.logsumexp(logits_loc.float(), dim=-1, keepdim=True)  # [B_q, H_q, T_q, 1]
                log_Z_mem = torch.log((ctrl.read_scale * Z_mem).clamp_min(1e-12))
                log_Z_mem_q = log_Z_mem.view(bsz_q, h_kv, G, t_q, 1).reshape(bsz_q, h_q, t_q, 1)
                w_mem = torch.sigmoid(log_Z_mem_q - log_Z_loc)
                if hm_kv is not None:
                    w_mem = w_mem * hm_kv.repeat_interleave(G).view(1, h_q, 1, 1)
                mem_mean_q = mem_mean.view(bsz_q, h_kv, G, t_q, d).reshape(bsz_q, h_q, t_q, d)
                comb = (1.0 - w_mem) * local_out.float() + w_mem * mem_mean_q
                return comb.to(local_out.dtype).transpose(1, 2).contiguous(), None

            if ctrl.read_mode == "matrix_favor_exact":
                state = ctrl.mem_state[l_idx]
                if state is None:
                    return local_out.transpose(1, 2).contiguous(), None
                M_l, z_l = state  # [B_mem, H_kv, d, D] bf16, [B_mem, H_kv, D] f32
                if idx is not None:
                    M_l = M_l[idx]
                    z_l = z_l[idx]
                assert ctrl.favor_W is not None
                W_l = ctrl.favor_W[l_idx]  # [H_kv, D, d]
                D_feat = W_l.shape[1]
                inv_s = 1.0 / (math.pow(float(d), 0.25) * math.sqrt(float(ctrl.favor_tau)))
                q_s = query.float().view(bsz_q, h_kv, G, t_q, d).reshape(bsz_q, h_kv, G * t_q, d) * inv_s
                q_norm2 = (q_s * q_s).sum(dim=-1, keepdim=True)
                proj = torch.einsum("bhtd,hkd->bhtk", q_s, W_l)
                phi_q = torch.exp((proj - 0.5 * q_norm2).clamp(-30.0, 30.0)) / math.sqrt(float(D_feat))
                mem_num = torch.matmul(phi_q, M_l.float().transpose(-1, -2))
                Z_mem = torch.einsum("bhtk,bhk->bht", phi_q, z_l.float()).unsqueeze(-1).clamp_min(1e-12)
                mem_mean = mem_num / Z_mem

                log_Z_loc = torch.logsumexp(logits_loc.float(), dim=-1, keepdim=True)
                log_Z_mem = torch.log((ctrl.read_scale * Z_mem).clamp_min(1e-12))
                log_Z_mem_q = log_Z_mem.view(bsz_q, h_kv, G, t_q, 1).reshape(bsz_q, h_q, t_q, 1)
                w_mem = torch.sigmoid(log_Z_mem_q - log_Z_loc)
                if hm_kv is not None:
                    w_mem = w_mem * hm_kv.repeat_interleave(G).view(1, h_q, 1, 1)
                mem_mean_q = mem_mean.view(bsz_q, h_kv, G, t_q, d).reshape(bsz_q, h_q, t_q, d)
                comb = (1.0 - w_mem) * local_out.float() + w_mem * mem_mean_q
                return comb.to(local_out.dtype).transpose(1, 2).contiguous(), None

            raise ValueError(f"Unknown read_mode {ctrl.read_mode!r}")

        qwen3_mod.eager_attention_forward = dcm_ladder_attention
        self.base_model.set_attn_implementation("eager")

        # Register lightweight pre-RoPE k_norm/q_norm capture hooks + rotary position offset hook
        for l_idx, layer in enumerate(self.base_model.model.layers):
            attn = layer.self_attn

            def _k_hook(_mod, _inp, out, layer_i: int = l_idx, att=attn) -> None:
                if not ctrl.capture_mode:
                    return
                bsz, seqlen, _ = out.shape
                k = out.view(bsz, seqlen, ctrl.num_kv_heads, ctrl.head_dim)
                if hasattr(att, "k_norm") and att.k_norm is not None:
                    k = att.k_norm(k)
                ctrl.cap_k_pre[layer_i] = k.transpose(1, 2).detach()

            def _q_hook(_mod, _inp, out, layer_i: int = l_idx, att=attn) -> None:
                if not (ctrl.read_mode != "off" and ctrl.use_prerope_q):
                    return
                bsz, seqlen, _ = out.shape
                q = out.view(bsz, seqlen, ctrl.num_q_heads, ctrl.head_dim)
                if hasattr(att, "q_norm") and att.q_norm is not None:
                    q = att.q_norm(q)
                ctrl.q_pre_cache[layer_i] = q.transpose(1, 2)

            self.handles.append(attn.k_proj.register_forward_hook(_k_hook))
            self.handles.append(attn.q_proj.register_forward_hook(_q_hook))

        def _rotary_pre_hook(_mod, args, kwargs):
            if ctrl.pos_offset is None:
                return args, kwargs
            off = ctrl.pos_offset
            if "position_ids" in kwargs and kwargs["position_ids"] is not None:
                pos = kwargs["position_ids"]
                new_kw = dict(kwargs)
                new_kw["position_ids"] = pos + off.to(pos.device)[:, None]
                return args, new_kw
            if len(args) >= 2 and args[1] is not None:
                pos = args[1]
                new_args = list(args)
                new_args[1] = pos + off.to(pos.device)[:, None]
                return tuple(new_args), kwargs
            return args, kwargs

        self.handles.append(
            self.base_model.model.rotary_emb.register_forward_pre_hook(_rotary_pre_hook, with_kwargs=True)
        )

    @contextmanager
    def capture_chunk(self):
        self.capture_mode = True
        self.cap_k_pre.clear()
        self.cap_k_rope.clear()
        self.cap_v.clear()
        try:
            yield
        finally:
            self.capture_mode = False

    @contextmanager
    def read_context(
        self,
        *,
        read_mode: str,
        mem_state: dict[int, Any],
        mem_batch_idx: Optional[torch.Tensor] = None,
        active_head_mask: Optional[torch.Tensor] = None,
        use_prerope_q: bool = False,
        pos_offset: Optional[torch.Tensor] = None,
        read_scale: float = 1.0,
        mu_k: Optional[torch.Tensor] = None,
        favor_W: Optional[torch.Tensor] = None,
        favor_gamma: float = 6.0,
        favor_tau: float = 1.0,
    ):
        self.read_mode = read_mode
        self.mem_state = mem_state
        self.mem_batch_idx = mem_batch_idx
        self.active_head_mask = active_head_mask
        self.use_prerope_q = use_prerope_q
        self.pos_offset = pos_offset
        self.read_scale = float(read_scale)
        self.mu_k = mu_k
        self.favor_W = favor_W
        self.favor_gamma = float(favor_gamma)
        self.favor_tau = float(favor_tau)
        self.q_pre_cache.clear()
        try:
            yield
        finally:
            self.read_mode = "off"
            self.mem_state = {}
            self.mem_batch_idx = None
            self.active_head_mask = None
            self.pos_offset = None
            self.q_pre_cache.clear()


@torch.no_grad()
def encode_chunk_all_kvs(
    base_model: torch.nn.Module,
    ctrl: LadderAttentionController,
    c_ids: torch.Tensor,
    c_mask: torch.Tensor,
    compute_surprisal: bool = False,
) -> dict[str, Any]:
    with ctrl.capture_chunk():
        out = base_model(input_ids=c_ids, attention_mask=c_mask, use_cache=False)
    surp = None
    if compute_surprisal:
        bsz, seqlen = c_ids.shape
        surp = torch.full((bsz, seqlen), 0.0, device=c_ids.device, dtype=torch.float32)
        if seqlen > 1:
            logits = out.logits[:, :-1, :].float()
            tok_nll = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                c_ids[:, 1:].reshape(-1),
                reduction="none",
            ).view(bsz, seqlen - 1)
            surp[:, 1:] = torch.where(c_mask[:, 1:] > 0, tok_nll, torch.zeros_like(tok_nll))
        surp[:, 0] = torch.where(c_mask[:, 0] > 0, torch.full((bsz,), 10.0, device=c_ids.device), surp[:, 0])
    return {
        "k_pre": dict(ctrl.cap_k_pre),
        "k_rope": dict(ctrl.cap_k_rope),
        "v": dict(ctrl.cap_v),
        "mask": c_mask,
        "surprisal": surp,
    }


def make_orthogonal_random_features(
    num_layers: int, num_kv_heads: int, d_feat: int, head_dim: int, seed: int, device: torch.device
) -> torch.Tensor:
    """Create fixed orthogonal random rows scaled by sqrt(head_dim) for unbiased FAVOR+."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_blocks = (d_feat + head_dim - 1) // head_dim
    W = torch.empty((num_layers, num_kv_heads, d_feat, head_dim), dtype=torch.float32)
    for l in range(num_layers):
        for h in range(num_kv_heads):
            blocks = []
            for _ in range(n_blocks):
                mat = torch.randn((head_dim, head_dim), generator=gen, dtype=torch.float32)
                q, _ = torch.linalg.qr(mat)
                blocks.append(q * math.sqrt(float(head_dim)))
            W[l, h] = torch.cat(blocks, dim=0)[:d_feat]
    return W.to(device=device)


# ---------------------------------------------------------------------------
# Diagnostics 1 - 5
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_diag1_calibration_and_spectrum(
    base_model: torch.nn.Module,
    ctrl: LadderAttentionController,
    train_eps: list[MultiChunkEpisode],
    val_eps: list[MultiChunkEpisode],
    collator: DCMMultiChunkCollator,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute (mu_k, mu_v) on TRAIN split and centered vs uncentered r_eff on VAL split."""
    n_l, h_kv, d = ctrl.num_layers, ctrl.num_kv_heads, ctrl.head_dim

    def _collect_sum(eps: list[MultiChunkEpisode]):
        k_sum = torch.zeros((n_l, h_kv, d), device=device, dtype=torch.float64)
        v_sum = torch.zeros((n_l, h_kv, d), device=device, dtype=torch.float64)
        k_norm2_sum = torch.zeros((n_l, h_kv), device=device, dtype=torch.float64)
        toks = 0
        for st in range(0, len(eps), batch_size):
            b = collator(eps[st : st + batch_size])
            c_ids = b["chunk_input_ids"][0].to(device)
            c_mask = b["chunk_attention_mask"][0].to(device)
            enc = encode_chunk_all_kvs(base_model, ctrl, c_ids, c_mask)
            m = (c_mask > 0).to(torch.float64).view(c_ids.shape[0], 1, c_ids.shape[1], 1)
            toks += int((c_mask > 0).sum().item())
            for l in range(n_l):
                kl = enc["k_pre"][l].to(torch.float64) * m
                vl = enc["v"][l].to(torch.float64) * m
                k_sum[l] += kl.sum(dim=(0, 2))
                v_sum[l] += vl.sum(dim=(0, 2))
                k_norm2_sum[l] += (kl * kl).sum(dim=(0, 2, 3))
        return k_sum / max(1, toks), v_sum / max(1, toks), k_norm2_sum / max(1, toks), toks

    tr_k_mean, tr_v_mean, _, tr_toks = _collect_sum(train_eps)
    mu_k = tr_k_mean.to(torch.float32)  # [L, H_kv, d]
    mu_v = tr_v_mean.to(torch.float32)

    # Measure centered vs uncentered covariance effective rank on UNSEEN VAL
    cov_unc = torch.zeros((n_l, h_kv, d, d), device=device, dtype=torch.float64)
    cov_cen = torch.zeros((n_l, h_kv, d, d), device=device, dtype=torch.float64)
    val_norm2 = torch.zeros((n_l, h_kv), device=device, dtype=torch.float64)
    val_cen_norm2 = torch.zeros((n_l, h_kv), device=device, dtype=torch.float64)
    val_toks = 0
    for st in range(0, len(val_eps), batch_size):
        b = collator(val_eps[st : st + batch_size])
        c_ids = b["chunk_input_ids"][0].to(device)
        c_mask = b["chunk_attention_mask"][0].to(device)
        enc = encode_chunk_all_kvs(base_model, ctrl, c_ids, c_mask)
        m = (c_mask > 0).to(torch.float64).view(c_ids.shape[0], 1, c_ids.shape[1], 1)
        val_toks += int((c_mask > 0).sum().item())
        for l in range(n_l):
            kl = enc["k_pre"][l].to(torch.float64)
            val_norm2[l] += ((kl * m) ** 2).sum(dim=(0, 2, 3))
            ku = F.normalize(kl, dim=-1, eps=1e-6) * m
            cov_unc[l] += torch.einsum("bhtd,bhte->hde", ku, ku)

            kl_c = kl - mu_k[l].to(torch.float64).view(1, h_kv, 1, d)
            val_cen_norm2[l] += ((kl_c * m) ** 2).sum(dim=(0, 2, 3))
            kc = F.normalize(kl_c, dim=-1, eps=1e-6) * m
            cov_cen[l] += torch.einsum("bhtd,bhte->hde", kc, kc)

    def _ranks(cov: torch.Tensor) -> torch.Tensor:
        cm = cov / max(1, val_toks)
        rk = torch.zeros((n_l, h_kv), dtype=torch.float64)
        for l in range(n_l):
            for h in range(h_kv):
                e = torch.linalg.eigvalsh(cm[l, h]).clamp_min(1e-12)
                p = e / e.sum()
                rk[l, h] = torch.exp(-(p * p.log()).sum())
        return rk

    r_unc = _ranks(cov_unc)
    r_cen = _ranks(cov_cen)
    mean_energy_frac = (1.0 - (val_cen_norm2 / val_norm2.clamp_min(1e-9))).cpu()

    su = r_unc.flatten().sort().values
    sc = r_cen.flatten().sort().values
    stats = {
        "train_cal_toks": tr_toks,
        "val_toks": val_toks,
        "unc_r_eff": {"min": float(su[0]), "p25": float(su[56]), "med": float(su[112]), "p75": float(su[168]), "max": float(su[-1])},
        "cen_r_eff": {"min": float(sc[0]), "p25": float(sc[56]), "med": float(sc[112]), "p75": float(sc[168]), "max": float(sc[-1])},
        "mean_component_energy_frac_median": float(mean_energy_frac.flatten().median()),
        "r_cen_matrix": r_cen,
    }
    return mu_k, mu_v, stats


def _split_teacher_context_and_query(
    tokenizer: Any, teacher_ids: list[int], teacher_labels: list[int]
) -> Optional[int]:
    """Find exact BPE token index separating Context from trailing Question inside Teacher prompt."""
    text = tokenizer.decode(teacher_ids, skip_special_tokens=False)
    asst_idx = text.rfind("<|im_start|>assistant")
    search_end = asst_idx if asst_idx > 0 else len(text)
    marker = "\n\n"
    idx_q_start = text[:search_end].rfind(marker)
    if idx_q_start <= 0:
        return None
    ctx_str = text[: idx_q_start + len(marker)]
    ctx_ids = tokenizer.encode(ctx_str, add_special_tokens=False)
    if 8 <= len(ctx_ids) < len(teacher_ids) - 4 and teacher_ids[: len(ctx_ids)] == ctx_ids:
        return len(ctx_ids)
    # Fallback without trailing newline in case BPE merged newline with question start
    ctx_ids2 = tokenizer.encode(text[:idx_q_start], add_special_tokens=False)
    if 8 <= len(ctx_ids2) < len(teacher_ids) - 4 and teacher_ids[: len(ctx_ids2)] == ctx_ids2:
        return len(ctx_ids2)
    return None


@torch.no_grad()
def run_diag2_a0_and_causal_sufficiency(
    base_model: torch.nn.Module,
    ctrl: LadderAttentionController,
    tokenizer: Any,
    val_n1: list[MultiChunkEpisode],
    collator: DCMMultiChunkCollator,
    r_cen_matrix: torch.Tensor,
    device: torch.device,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Verify A0 == Teacher, run Causal Head Ablation, and evaluate Top-K Sufficiency Curve."""
    # 1. Compute Teacher & Empty & A0_exact & A0_raw_split on 64 val paragraphs
    t_batches = []
    t_t0 = t_all = t_top1 = t_f1 = 0.0
    e_t0 = e_all = e_top1 = e_f1 = 0.0
    a0r_t0 = a0r_all = a0r_top1 = a0r_f1 = 0.0
    a0ex_t0 = a0ex_all = a0ex_top1 = 0.0
    ex_n = 0
    nb = 0
    nq = 0

    for st in range(0, len(val_n1), batch_size):
        eps = val_n1[st : st + batch_size]
        b = collator(eps)
        f = b["final"]
        q_per_ep = b["final_q_per_ep"]
        bsz_ep = len(eps)

        t_ids = f["teacher_input_ids"].to(device)
        t_mask = f["teacher_attention_mask"].to(device)
        t_lbl = f["teacher_labels"].to(device)
        s_ids = f["student_input_ids"].to(device)
        s_mask = f["student_attention_mask"].to(device)
        s_lbl = f["student_labels"].to(device)

        t_logits = base_model(input_ids=t_ids, attention_mask=t_mask, use_cache=False).logits
        e_logits = base_model(input_ids=s_ids, attention_mask=s_mask, use_cache=False).logits
        mt = compute_sliced_metrics(t_logits, t_lbl)
        me = compute_sliced_metrics(e_logits, s_lbl)
        t_t0 += mt["nll_tok0"]; t_all += mt["nll_all"]; t_top1 += mt["tok0_top1"]
        e_t0 += me["nll_tok0"]; e_all += me["nll_all"]; e_top1 += me["tok0_top1"]

        # Exact Teacher-split A0 check (validates joint_softmax plumbing)
        ctx_ids_l, qry_ids_l, qry_lbl_l = [], [], []
        ok_ex = True
        for bi in range(t_ids.shape[0]):
            sp = _split_teacher_context_and_query(tokenizer, t_ids[bi].tolist(), t_lbl[bi].tolist())
            if sp is None:
                ok_ex = False
                break
            valid_len = int(t_mask[bi].sum().item())
            seq = t_ids[bi, :valid_len]
            lbl = t_lbl[bi, :valid_len]
            ctx_ids_l.append(seq[:sp])
            qry_ids_l.append(seq[sp:])
            qry_lbl_l.append(lbl[sp:])
        if ok_ex and ctx_ids_l:
            pad_id = tokenizer.pad_token_id
            c_max = max(len(x) for x in ctx_ids_l)
            q_max = max(len(x) for x in qry_ids_l)
            ex_c_ids = torch.full((len(ctx_ids_l), c_max), pad_id, dtype=torch.long, device=device)
            ex_c_m = torch.zeros((len(ctx_ids_l), c_max), dtype=torch.long, device=device)
            ex_q_ids = torch.full((len(qry_ids_l), q_max), pad_id, dtype=torch.long, device=device)
            ex_q_m = torch.zeros((len(qry_ids_l), q_max), dtype=torch.long, device=device)
            ex_q_lbl = torch.full((len(qry_lbl_l), q_max), -100, dtype=torch.long, device=device)
            for bi in range(len(ctx_ids_l)):
                ex_c_ids[bi, : len(ctx_ids_l[bi])] = ctx_ids_l[bi]
                ex_c_m[bi, : len(ctx_ids_l[bi])] = 1
                ex_q_ids[bi, : len(qry_ids_l[bi])] = qry_ids_l[bi]
                ex_q_m[bi, : len(qry_ids_l[bi])] = 1
                ex_q_lbl[bi, : len(qry_lbl_l[bi])] = qry_lbl_l[bi]
            enc_ex = encode_chunk_all_kvs(base_model, ctrl, ex_c_ids, ex_c_m)
            mem_ex = {l: (enc_ex["k_rope"][l], enc_ex["v"][l], ex_c_m) for l in range(ctrl.num_layers)}
            pos_off_ex = ex_c_m.sum(dim=1)
            with ctrl.read_context(read_mode="joint_softmax", mem_state=mem_ex, pos_offset=pos_off_ex):
                a0ex_logits = base_model(input_ids=ex_q_ids, attention_mask=ex_q_m, use_cache=False).logits
            mex = compute_sliced_metrics(a0ex_logits, ex_q_lbl)
            a0ex_t0 += mex["nll_tok0"]; a0ex_all += mex["nll_all"]; a0ex_top1 += mex["tok0_top1"]
            ex_n += 1
            if nb == 0:
                print(
                    f"  [Fast Plumbing Check Batch 0] Teacher all={mt['nll_all']:.3f} tok0={mt['nll_tok0']:.3f} | "
                    f"A0_exact all={mex['nll_all']:.3f} tok0={mex['nll_tok0']:.3f} | Empty all={me['nll_all']:.3f}",
                    flush=True,
                )
                assert mt["nll_all"] < 2.5, f"Teacher NLL abnormally high ({mt['nll_all']:.3f}); causal mask broken!"
                assert abs(mex["nll_all"] - mt["nll_all"]) < 0.05, (
                    f"A0_exact ({mex['nll_all']:.3f}) != Teacher ({mt['nll_all']:.3f}); KV plumbing broken!"
                )

        # Raw-split A0 (raw chunk KV + student chat prompt)
        c_ids = b["chunk_input_ids"][0].to(device)
        c_mask = b["chunk_attention_mask"][0].to(device)
        enc_r = encode_chunk_all_kvs(base_model, ctrl, c_ids, c_mask, compute_surprisal=True)
        mem_r = {l: (enc_r["k_rope"][l], enc_r["v"][l], c_mask) for l in range(ctrl.num_layers)}
        idx_dcm = torch.arange(bsz_ep, device=device).repeat_interleave(q_per_ep)
        pos_off_r = c_mask.sum(dim=1)[idx_dcm]

        with ctrl.read_context(read_mode="joint_softmax", mem_state=mem_r, mem_batch_idx=idx_dcm, pos_offset=pos_off_r):
            a0r_logits = base_model(input_ids=s_ids, attention_mask=s_mask, use_cache=False).logits
            a0r_gen = base_model.generate(
                input_ids=f["student_gen_input_ids"].to(device),
                attention_mask=f["student_gen_attention_mask"].to(device),
                max_new_tokens=16, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        mr = compute_sliced_metrics(a0r_logits, s_lbl)
        a0r_t0 += mr["nll_tok0"]; a0r_all += mr["nll_all"]; a0r_top1 += mr["tok0_top1"]

        t_gen = base_model.generate(
            input_ids=f["teacher_gen_input_ids"].to(device),
            attention_mask=f["teacher_gen_attention_mask"].to(device),
            max_new_tokens=16, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        e_gen = base_model.generate(
            input_ids=f["student_gen_input_ids"].to(device),
            attention_mask=f["student_gen_attention_mask"].to(device),
            max_new_tokens=16, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        pt = f["teacher_gen_input_ids"].shape[1]
        ps = f["student_gen_input_ids"].shape[1]
        for i, alts in enumerate(f["alt_answers"]):
            nq += 1
            t_f1 += max_metric_over_golds(compute_token_f1, tokenizer.decode(t_gen[i, pt:], skip_special_tokens=True), alts)
            e_f1 += max_metric_over_golds(compute_token_f1, tokenizer.decode(e_gen[i, ps:], skip_special_tokens=True), alts)
            a0r_f1 += max_metric_over_golds(compute_token_f1, tokenizer.decode(a0r_gen[i, ps:], skip_special_tokens=True), alts)

        t_batches.append({
            "bsz_ep": bsz_ep,
            "q_per_ep": q_per_ep,
            "enc": enc_r,
            "mem_r": mem_r,
            "idx_dcm": idx_dcm,
            "pos_off_r": pos_off_r,
            "s_ids": s_ids,
            "s_mask": s_mask,
            "s_lbl": s_lbl,
            "s_gen_ids": f["student_gen_input_ids"].to(device),
            "s_gen_mask": f["student_gen_attention_mask"].to(device),
            "alt_answers": f["alt_answers"],
        })
        nb += 1

    baselines = {
        "teacher": {"tok0": t_t0 / nb, "all": t_all / nb, "top1": t_top1 / nb, "f1": t_f1 / nq},
        "empty": {"tok0": e_t0 / nb, "all": e_all / nb, "top1": e_top1 / nb, "f1": e_f1 / nq},
        "a0_exact": {"tok0": a0ex_t0 / max(1, ex_n), "all": a0ex_all / max(1, ex_n), "top1": a0ex_top1 / max(1, ex_n)},
        "a0_raw": {"tok0": a0r_t0 / nb, "all": a0r_all / nb, "top1": a0r_top1 / nb, "f1": a0r_f1 / nq},
    }

    # 2. Causal Head Ablation on Teacher (Teacher context split on 16 unseen val eps -> 32 QAs)
    # Build Teacher-split batches for causal head ablation on Teacher itself
    ablation_eps = val_n1[:16]
    ab_batches = []
    base_ab_all = 0.0
    ab_nb = 0
    for st in range(0, len(ablation_eps), 8):
        b = collator(ablation_eps[st : st + 8])
        f = b["final"]
        t_ids = f["teacher_input_ids"].to(device)
        t_mask = f["teacher_attention_mask"].to(device)
        t_lbl = f["teacher_labels"].to(device)
        pad_id = tokenizer.pad_token_id
        ctx_ids_l, qry_ids_l, qry_lbl_l = [], [], []
        for bi in range(t_ids.shape[0]):
            sp = _split_teacher_context_and_query(tokenizer, t_ids[bi].tolist(), t_lbl[bi].tolist())
            if sp is None:
                continue
            vlen = int(t_mask[bi].sum().item())
            seq, lbl = t_ids[bi, :vlen], t_lbl[bi, :vlen]
            ctx_ids_l.append(seq[:sp]); qry_ids_l.append(seq[sp:]); qry_lbl_l.append(lbl[sp:])
        c_max = max(len(x) for x in ctx_ids_l)
        q_max = max(len(x) for x in qry_ids_l)
        ec = torch.full((len(ctx_ids_l), c_max), pad_id, dtype=torch.long, device=device)
        ecm = torch.zeros((len(ctx_ids_l), c_max), dtype=torch.long, device=device)
        eq = torch.full((len(qry_ids_l), q_max), pad_id, dtype=torch.long, device=device)
        eqm = torch.zeros((len(qry_ids_l), q_max), dtype=torch.long, device=device)
        eql = torch.full((len(qry_lbl_l), q_max), -100, dtype=torch.long, device=device)
        for bi in range(len(ctx_ids_l)):
            ec[bi, : len(ctx_ids_l[bi])] = ctx_ids_l[bi]; ecm[bi, : len(ctx_ids_l[bi])] = 1
            eq[bi, : len(qry_ids_l[bi])] = qry_ids_l[bi]; eqm[bi, : len(qry_ids_l[bi])] = 1
            eql[bi, : len(qry_lbl_l[bi])] = qry_lbl_l[bi]
        enc_ab = encode_chunk_all_kvs(base_model, ctrl, ec, ecm)
        mem_ab = {l: (enc_ab["k_rope"][l], enc_ab["v"][l], ecm) for l in range(ctrl.num_layers)}
        po_ab = ecm.sum(dim=1)
        with ctrl.read_context(read_mode="joint_softmax", mem_state=mem_ab, pos_offset=po_ab):
            lg = base_model(input_ids=eq, attention_mask=eqm, use_cache=False).logits
        base_ab_all += compute_sliced_metrics(lg, eql)["nll_all"]
        ab_batches.append((mem_ab, po_ab, eq, eqm, eql))
        ab_nb += 1
    base_ab_all /= max(1, ab_nb)

    causal_scores = torch.zeros((ctrl.num_layers, ctrl.num_kv_heads), dtype=torch.float64)
    hm_work = torch.ones((ctrl.num_layers, ctrl.num_kv_heads), device=device, dtype=torch.float32)
    for l in range(ctrl.num_layers):
        for h in range(ctrl.num_kv_heads):
            hm_work[l, h] = 0.0
            s_all = 0.0
            for mem_ab, po_ab, eq, eqm, eql in ab_batches:
                with ctrl.read_context(
                    read_mode="joint_softmax", mem_state=mem_ab, active_head_mask=hm_work, pos_offset=po_ab
                ):
                    lg = base_model(input_ids=eq, attention_mask=eqm, use_cache=False).logits
                s_all += compute_sliced_metrics(lg, eql)["nll_all"]
            hm_work[l, h] = 1.0
            causal_scores[l, h] = (s_all / max(1, ab_nb)) - base_ab_all

    causal_ranked = []
    for l in range(ctrl.num_layers):
        for h in range(ctrl.num_kv_heads):
            causal_ranked.append((float(causal_scores[l, h]), l, h, float(r_cen_matrix[l, h])))
    causal_ranked.sort(reverse=True)

    # 3. Sufficiency Curve on all 64 unseen val paragraphs (using Raw-Split A0 -> direct upper bound for memory!)
    k_list = [16, 32, 64, 112, 224]
    sufficiency = {}
    head_masks = {}
    for K in k_list:
        hm = torch.zeros((ctrl.num_layers, ctrl.num_kv_heads), device=device, dtype=torch.float32)
        for _, l, h, _ in causal_ranked[:K]:
            hm[l, h] = 1.0
        head_masks[K] = hm

        if K == 224:
            sufficiency[K] = dict(baselines["a0_raw"])
            continue

        kt0 = kall = ktop1 = kf1 = 0.0
        knq = 0
        for b in t_batches:
            with ctrl.read_context(
                read_mode="joint_softmax",
                mem_state=b["mem_r"],
                mem_batch_idx=b["idx_dcm"],
                active_head_mask=hm,
                pos_offset=b["pos_off_r"],
            ):
                lg = base_model(input_ids=b["s_ids"], attention_mask=b["s_mask"], use_cache=False).logits
                gn = base_model.generate(
                    input_ids=b["s_gen_ids"], attention_mask=b["s_gen_mask"],
                    max_new_tokens=16, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                )
            mk = compute_sliced_metrics(lg, b["s_lbl"])
            kt0 += mk["nll_tok0"]; kall += mk["nll_all"]; ktop1 += mk["tok0_top1"]
            ps = b["s_gen_ids"].shape[1]
            for i, alts in enumerate(b["alt_answers"]):
                knq += 1
                kf1 += max_metric_over_golds(compute_token_f1, tokenizer.decode(gn[i, ps:], skip_special_tokens=True), alts)
        sufficiency[K] = {
            "tok0": kt0 / len(t_batches),
            "all": kall / len(t_batches),
            "top1": ktop1 / len(t_batches),
            "f1": kf1 / knq,
        }

    return {
        "baselines": baselines,
        "t_batches": t_batches,
        "causal_ranked": [{"layer": l, "kv_head": h, "dNLL_all": d, "cen_r_eff": r} for d, l, h, r in causal_ranked],
        "head_masks": head_masks,
        "sufficiency": sufficiency,
    }


@torch.no_grad()
def eval_joint_softmax_rung_a(
    base_model: torch.nn.Module,
    ctrl: LadderAttentionController,
    tokenizer: Any,
    t_batches: list[dict[str, Any]],
    cf_probes: list[dict[str, Any]],
    collator: DCMMultiChunkCollator,
    device: torch.device,
    *,
    mode_name: str,
    use_prerope_q: bool,
    vpos_offset: Optional[int],
    head_mask: Optional[torch.Tensor],
) -> dict[str, Any]:
    """Evaluate Joint-Normalized Softmax (A_vpos0 or A_prerope) on N=1 Val + CF."""
    dt0 = dall = dtop1 = df1 = 0.0
    st0 = sall = stop1 = sf1 = 0.0
    nb = len(t_batches)
    nq = 0
    for b in t_batches:
        bsz_ep, q_per_ep = b["bsz_ep"], b["q_per_ep"]
        mem_pre = {l: (b["enc"]["k_pre"][l], b["enc"]["v"][l], b["enc"]["mask"]) for l in range(ctrl.num_layers)}
        idx_swp = ((torch.arange(bsz_ep, device=device) - 1) % bsz_ep).repeat_interleave(q_per_ep)
        po = torch.full((b["s_ids"].shape[0],), vpos_offset, dtype=torch.long, device=device) if vpos_offset is not None else None
        ps = b["s_gen_ids"].shape[1]

        with ctrl.read_context(
            read_mode="joint_softmax", mem_state=mem_pre, mem_batch_idx=b["idx_dcm"],
            active_head_mask=head_mask, use_prerope_q=use_prerope_q, pos_offset=po,
        ):
            dl = base_model(input_ids=b["s_ids"], attention_mask=b["s_mask"], use_cache=False).logits
            dg = base_model.generate(
                input_ids=b["s_gen_ids"], attention_mask=b["s_gen_mask"],
                max_new_tokens=16, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        with ctrl.read_context(
            read_mode="joint_softmax", mem_state=mem_pre, mem_batch_idx=idx_swp,
            active_head_mask=head_mask, use_prerope_q=use_prerope_q, pos_offset=po,
        ):
            sl = base_model(input_ids=b["s_ids"], attention_mask=b["s_mask"], use_cache=False).logits
            sg = base_model.generate(
                input_ids=b["s_gen_ids"], attention_mask=b["s_gen_mask"],
                max_new_tokens=16, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        md = compute_sliced_metrics(dl, b["s_lbl"])
        ms = compute_sliced_metrics(sl, b["s_lbl"])
        dt0 += md["nll_tok0"]; dall += md["nll_all"]; dtop1 += md["tok0_top1"]
        st0 += ms["nll_tok0"]; sall += ms["nll_all"]; stop1 += ms["tok0_top1"]
        for i, alts in enumerate(b["alt_answers"]):
            nq += 1
            df1 += max_metric_over_golds(compute_token_f1, tokenizer.decode(dg[i, ps:], skip_special_tokens=True), alts)
            sf1 += max_metric_over_golds(compute_token_f1, tokenizer.decode(sg[i, ps:], skip_special_tokens=True), alts)

    # Unseen CF check (including Empty_orig, Empty_cf, DCM_orig, DCM_cf, P(new>old))
    cf_res = eval_cf_for_config(
        base_model, ctrl, collator, cf_probes, device,
        read_mode="joint_softmax", build_mem_fn=lambda encs: {
            l: (encs[0]["k_pre"][l], encs[0]["v"][l], encs[0]["mask"]) for l in range(ctrl.num_layers)
        },
        head_mask=head_mask, use_prerope_q=use_prerope_q, pos_offset_val=vpos_offset,
    )
    return {
        "name": mode_name,
        "dcm_tok0": dt0 / nb, "dcm_all": dall / nb, "dcm_top1": dtop1 / nb, "dcm_f1": df1 / nq,
        "swp_tok0": st0 / nb, "swp_all": sall / nb, "swp_top1": stop1 / nb, "swp_f1": sf1 / nq,
        "cf": cf_res,
    }


def _build_matrix_mem_batch(
    chunk_encs: list[dict[str, Any]],
    ctrl: LadderAttentionController,
    *,
    rule: str,  # "hebbian" | "delta" | "rls" | "conflict_rls" | "favor"
    mu_k: torch.Tensor,
    mu_v: torch.Tensor,
    active_layers: set[int],
    beta: float = 1.0,
    surp_threshold: Optional[float] = None,
    rls_lambda: float = 0.1,
    favor_W: Optional[torch.Tensor] = None,
    favor_gamma: float = 6.0,
) -> dict[int, Any]:
    """Build per-(layer, kv_head) centered matrix memory vectorized across active layers."""
    n_l, h_kv, d = ctrl.num_layers, ctrl.num_kv_heads, ctrl.head_dim
    bsz = chunk_encs[0]["mask"].shape[0]
    device = chunk_encs[0]["mask"].device
    d_feat = favor_W.shape[2] if (rule == "favor" and favor_W is not None) else d
    budget_cap = float(d) * 0.5  # Sigma beta <= D/2 per head

    act_list = sorted(active_layers)
    l_act = len(act_list)
    mem_by_layer: dict[int, Any] = {l: None for l in range(n_l)}
    if l_act == 0:
        return mem_by_layer

    if rule == "favor":
        assert favor_W is not None
        M = torch.zeros((l_act, bsz, h_kv, d, d_feat), device=device, dtype=torch.float32)
        z = torch.zeros((l_act, bsz, h_kv, d_feat), device=device, dtype=torch.float32)
        W_act = favor_W[act_list]  # [L_act, H_kv, D, d]
        mu_k_act = mu_k[act_list].view(l_act, 1, h_kv, 1, d)
        mu_v_act = mu_v[act_list].view(l_act, 1, h_kv, 1, d)
        for enc in chunk_encs:
            k_stack = torch.stack([enc["k_pre"][l].float() for l in act_list], dim=0) - mu_k_act
            v_stack = torch.stack([enc["v"][l].float() for l in act_list], dim=0) - mu_v_act
            k_u = F.normalize(k_stack, dim=-1, eps=1e-6)
            mask = enc["mask"] > 0
            surp = enc["surprisal"]
            t_len = k_u.shape[3]
            if surp_threshold is not None and surp is not None:
                wm = (mask & (surp >= surp_threshold)).to(torch.float32)
            else:
                wm = mask.to(torch.float32)
            proj = torch.einsum("lbhtd,lhkd->lbhtk", k_u, W_act) * math.sqrt(favor_gamma)
            phi_k = (torch.exp(proj - 0.5 * favor_gamma) / math.sqrt(float(d_feat))) * wm.view(1, bsz, 1, t_len, 1)
            M = M + torch.matmul(v_stack.transpose(-1, -2), phi_k)
            z = z + phi_k.sum(dim=3)
        for idx_l, l in enumerate(act_list):
            mem_by_layer[l] = (M[idx_l], z[idx_l])
        return mem_by_layer

    mu_k_act = mu_k[act_list].view(l_act, 1, h_kv, 1, d)
    mu_v_act = mu_v[act_list].view(l_act, 1, h_kv, 1, d)
    M = torch.zeros((l_act, bsz, h_kv, d, d), device=device, dtype=torch.float32)

    if rule == "hebbian":
        for enc in chunk_encs:
            k_stack = torch.stack([enc["k_pre"][l].float() for l in act_list], dim=0) - mu_k_act
            v_stack = torch.stack([enc["v"][l].float() for l in act_list], dim=0) - mu_v_act
            k_u = F.normalize(k_stack, dim=-1, eps=1e-6)
            t_len = k_u.shape[3]
            wm = (enc["mask"] > 0).to(torch.float32).view(1, bsz, 1, t_len, 1)
            M = M + torch.matmul((v_stack * wm).transpose(-1, -2), k_u * wm)
        for idx_l, l in enumerate(act_list):
            mem_by_layer[l] = M[idx_l]
        return mem_by_layer

    # Sequential rules vectorized across [L_act, B, H_kv, d, d]
    P = (
        torch.eye(d, device=device, dtype=torch.float32)
        .view(1, 1, 1, d, d)
        .expand(l_act, bsz, h_kv, d, d)
        .clone()
        / rls_lambda
        if rule in {"rls", "conflict_rls"}
        else None
    )
    cum_beta = torch.zeros((bsz, h_kv), device=device, dtype=torch.float32)

    for enc in chunk_encs:
        k_stack = torch.stack([enc["k_pre"][l].float() for l in act_list], dim=0) - mu_k_act
        v_stack = torch.stack([enc["v"][l].float() for l in act_list], dim=0) - mu_v_act
        k_u = F.normalize(k_stack, dim=-1, eps=1e-6)  # [L_act, B, H_kv, T, d]
        mask = enc["mask"] > 0
        surp = enc["surprisal"]
        t_len = k_u.shape[3]

        for t in range(t_len):
            valid_t = mask[:, t]
            if not valid_t.any():
                continue
            if surp_threshold is not None and surp is not None:
                gate_t = torch.sigmoid((surp[:, t] - surp_threshold) * 1.5) * valid_t.to(torch.float32)
                rem = (budget_cap - cum_beta).clamp_min(0.0)
                beta_t = torch.minimum(beta * gate_t.view(bsz, 1).expand(bsz, h_kv), rem)
                if not (beta_t > 0.02).any():
                    continue
                cum_beta = cum_beta + beta_t
            else:
                beta_t = (beta * valid_t.to(torch.float32)).view(bsz, 1).expand(bsz, h_kv)

            phi = k_u[:, :, :, t, :]  # [L_act, B, H_kv, d]
            vt = v_stack[:, :, :, t, :]  # [L_act, B, H_kv, d]
            y_hat = torch.einsum("lbhvd,lbhd->lbhv", M, phi)
            err = vt - y_hat

            if rule == "delta":
                b_exp = beta_t.view(1, bsz, h_kv, 1, 1)
                M = M + b_exp * torch.einsum("lbhv,lbhd->lbhvd", err, phi)
            else:
                assert P is not None
                P_phi = torch.einsum("lbhde,lbhe->lbhd", P, phi)
                s_val = (phi * P_phi).sum(dim=-1)  # [L_act, B, H_kv]
                inv_b = 1.0 / beta_t.clamp_min(1e-4).view(1, bsz, h_kv)
                g_rls = P_phi / (inv_b + s_val).unsqueeze(-1)
                active_e = (beta_t > 1e-4).to(torch.float32).view(1, bsz, h_kv, 1)
                if rule == "rls":
                    upd_dir = g_rls * active_e
                else:
                    cos_pos = F.cosine_similarity(y_hat, vt, dim=-1).clamp_min(0.0)
                    norm_ratio = (y_hat.norm(dim=-1) / vt.norm(dim=-1).clamp_min(1e-6)).clamp_max(1.0)
                    eta = ((1.0 - rls_lambda * s_val).clamp(0.0, 1.0)) * (1.0 - cos_pos) * norm_ratio
                    eta = eta.unsqueeze(-1)
                    upd_dir = ((1.0 - eta) * g_rls + eta * phi) * active_e
                M = M + torch.einsum("lbhv,lbhd->lbhvd", err, upd_dir)
                P = P - torch.einsum("lbhd,lbhe->lbhde", g_rls, P_phi) * active_e.unsqueeze(-1)

    for idx_l, l in enumerate(act_list):
        mem_by_layer[l] = M[idx_l]
    return mem_by_layer


@torch.no_grad()
def eval_cf_for_config(
    base_model: torch.nn.Module,
    ctrl: LadderAttentionController,
    collator: DCMMultiChunkCollator,
    probes: list[dict[str, Any]],
    device: torch.device,
    *,
    read_mode: str,
    build_mem_fn,
    head_mask: Optional[torch.Tensor],
    use_prerope_q: bool,
    pos_offset_val: Optional[int] = None,
    read_scale: float = 1.0,
    mu_k: Optional[torch.Tensor] = None,
    favor_W: Optional[torch.Tensor] = None,
    favor_gamma: float = 6.0,
    favor_tau: float = 1.0,
    batch_size: int = 8,
) -> dict[str, float]:
    """Compute unseen val CF: Teacher_cf, Empty_orig, Empty_cf, DCM_orig, DCM_cf, P(new>old)."""
    cf_eps, co_eps = [], []
    for p in probes:
        qa = p["qa"]
        cf_eps.append(MultiChunkEpisode(
            chunks=[p["cf_chunk"]], intermediate_qas=[], source="squad",
            final_qas=[EpisodeQA(question=qa.question, answer=p["gold_cf"], task_type=qa.task_type,
                                 source_chunk=0, eval_chunk=1, system_prompt=qa.system_prompt,
                                 use_qa_header=qa.use_qa_header, alt_answers=(p["gold_cf"],), gold_span=p["gold_cf"])],
        ))
        co_eps.append(MultiChunkEpisode(
            chunks=[p["cf_chunk"]], intermediate_qas=[], source="squad",
            final_qas=[EpisodeQA(question=qa.question, answer=p["gold_orig"], task_type=qa.task_type,
                                 source_chunk=0, eval_chunk=1, system_prompt=qa.system_prompt,
                                 use_qa_header=qa.use_qa_header, alt_answers=(p["gold_orig"],), gold_span=p["gold_orig"])],
        ))

    e_orig_all, e_cf_all, t_cf_all, d_orig_all, d_cf_all = [], [], [], [], []
    e_orig_t0, e_cf_t0, d_orig_t0, d_cf_t0 = [], [], [], []
    for st in range(0, len(probes), batch_size):
        ed = min(len(probes), st + batch_size)
        cfb = collator(cf_eps[st:ed])
        cob = collator(co_eps[st:ed])
        c_ids = cfb["chunk_input_ids"][0].to(device)
        c_mask = cfb["chunk_attention_mask"][0].to(device)
        enc = encode_chunk_all_kvs(base_model, ctrl, c_ids, c_mask, compute_surprisal=True)
        mem = build_mem_fn([enc])

        cf_f, co_f = cfb["final"], cob["final"]
        cf_s_ids, cf_s_m, cf_s_l = cf_f["student_input_ids"].to(device), cf_f["student_attention_mask"].to(device), cf_f["student_labels"].to(device)
        co_s_ids, co_s_m, co_s_l = co_f["student_input_ids"].to(device), co_f["student_attention_mask"].to(device), co_f["student_labels"].to(device)

        tl = base_model(input_ids=cf_f["teacher_input_ids"].to(device), attention_mask=cf_f["teacher_attention_mask"].to(device), use_cache=False).logits
        el_cf = base_model(input_ids=cf_s_ids, attention_mask=cf_s_m, use_cache=False).logits
        el_co = base_model(input_ids=co_s_ids, attention_mask=co_s_m, use_cache=False).logits

        ta, _ = compute_sequence_losses(tl, cf_f["teacher_labels"].to(device))
        eca, ect = compute_sequence_losses(el_cf, cf_s_l)
        eoa, eot = compute_sequence_losses(el_co, co_s_l)
        t_cf_all.append(ta); e_cf_all.append(eca); e_orig_all.append(eoa)
        e_cf_t0.append(ect); e_orig_t0.append(eot)

        po = torch.full((ed - st,), pos_offset_val, dtype=torch.long, device=device) if pos_offset_val is not None else None
        idx = torch.arange(ed - st, device=device)
        with ctrl.read_context(
            read_mode=read_mode, mem_state=mem, mem_batch_idx=idx,
            active_head_mask=head_mask, use_prerope_q=use_prerope_q,
            pos_offset=po, read_scale=read_scale, mu_k=mu_k, favor_W=favor_W, favor_gamma=favor_gamma, favor_tau=favor_tau,
        ):
            dl_cf = base_model(input_ids=cf_s_ids, attention_mask=cf_s_m, use_cache=False).logits
            dl_co = base_model(input_ids=co_s_ids, attention_mask=co_s_m, use_cache=False).logits
        dca, dct = compute_sequence_losses(dl_cf, cf_s_l)
        doa, dot = compute_sequence_losses(dl_co, co_s_l)
        d_cf_all.append(dca); d_orig_all.append(doa)
        d_cf_t0.append(dct); d_orig_t0.append(dot)

    t_ca = torch.cat(t_cf_all); e_ca = torch.cat(e_cf_all); e_oa = torch.cat(e_orig_all)
    d_ca = torch.cat(d_cf_all); d_oa = torch.cat(d_orig_all)
    e_ct = torch.cat(e_cf_t0); e_ot = torch.cat(e_orig_t0); d_ct = torch.cat(d_cf_t0); d_ot = torch.cat(d_orig_t0)
    return {
        "teacher_cf_all": float(t_ca.mean()),
        "empty_orig_all": float(e_oa.mean()),
        "empty_cf_all": float(e_ca.mean()),
        "dcm_orig_all": float(d_oa.mean()),
        "dcm_cf_all": float(d_ca.mean()),
        "empty_orig_tok0": float(e_ot.mean()),
        "empty_cf_tok0": float(e_ct.mean()),
        "dcm_orig_tok0": float(d_ot.mean()),
        "dcm_cf_tok0": float(d_ct.mean()),
        "p_new_gt_old_all": float((d_ca < d_oa).float().mean()),
        "p_new_gt_old_tok0": float((d_ct < d_ot).float().mean()),
    }


@torch.no_grad()
def eval_matrix_rule_n1_and_n4(
    base_model: torch.nn.Module,
    ctrl: LadderAttentionController,
    tokenizer: Any,
    t_batches_n1: list[dict[str, Any]],
    batches_n4: list[dict[str, Any]],
    cf_probes: list[dict[str, Any]],
    collator: DCMMultiChunkCollator,
    baselines_n1: dict[str, Any],
    *,
    name: str,
    rule: str,
    mu_k: torch.Tensor,
    mu_v: torch.Tensor,
    head_mask: torch.Tensor,
    scales: list[float],
    surp_threshold: Optional[float] = None,
    favor_W: Optional[torch.Tensor] = None,
    favor_gamma: float = 6.0,
    device: torch.device,
) -> dict[str, Any]:
    """Build centered matrix memory, select s* strictly by min(DCM all NLL) w/ Swp<=Empty+0.5, eval N=1 F1, CF, & N=4."""
    active_layers = {l for l in range(ctrl.num_layers) if head_mask[l].any()}
    read_mode = "matrix_favor" if rule == "favor" else "matrix_additive"

    mems_n1 = [
        _build_matrix_mem_batch(
            [b["enc"]], ctrl, rule=rule, mu_k=mu_k, mu_v=mu_v,
            active_layers=active_layers, surp_threshold=surp_threshold,
            favor_W=favor_W, favor_gamma=favor_gamma,
        )
        for b in t_batches_n1
    ]

    empty_all = baselines_n1["empty"]["all"]
    sweep = []
    for s in scales:
        dt0 = dall = dtop1 = st0 = sall = 0.0
        for b, mem in zip(t_batches_n1, mems_n1):
            bsz_ep, q_per_ep = b["bsz_ep"], b["q_per_ep"]
            idx_swp = ((torch.arange(bsz_ep, device=device) - 1) % bsz_ep).repeat_interleave(q_per_ep)
            with ctrl.read_context(
                read_mode=read_mode, mem_state=mem, mem_batch_idx=b["idx_dcm"],
                active_head_mask=head_mask, use_prerope_q=True, read_scale=s,
                mu_k=mu_k, favor_W=favor_W, favor_gamma=favor_gamma,
            ):
                dl = base_model(input_ids=b["s_ids"], attention_mask=b["s_mask"], use_cache=False).logits
            with ctrl.read_context(
                read_mode=read_mode, mem_state=mem, mem_batch_idx=idx_swp,
                active_head_mask=head_mask, use_prerope_q=True, read_scale=s,
                mu_k=mu_k, favor_W=favor_W, favor_gamma=favor_gamma,
            ):
                sl = base_model(input_ids=b["s_ids"], attention_mask=b["s_mask"], use_cache=False).logits
            md = compute_sliced_metrics(dl, b["s_lbl"])
            ms = compute_sliced_metrics(sl, b["s_lbl"])
            dt0 += md["nll_tok0"]; dall += md["nll_all"]; dtop1 += md["tok0_top1"]
            st0 += ms["nll_tok0"]; sall += ms["nll_all"]
        nb = len(t_batches_n1)
        sweep.append({
            "scale": s,
            "dcm_tok0": dt0 / nb, "dcm_all": dall / nb, "dcm_top1": dtop1 / nb,
            "swp_tok0": st0 / nb, "swp_all": sall / nb,
            "dNLL_ep_all": (sall - dall) / nb, "dNLL_ep_tok0": (st0 - dt0) / nb,
        })

    # Honest selection: minimize dcm_all among scales where swp_all <= empty_all + 0.5
    safe = [r for r in sweep if r["swp_all"] <= empty_all + 0.5]
    best = min(safe or sweep, key=lambda r: r["dcm_all"])
    s_star = best["scale"]

    # Eval greedy F1 at s* on N=1
    df1 = sf1 = 0.0
    nq = 0
    for b, mem in zip(t_batches_n1, mems_n1):
        bsz_ep, q_per_ep = b["bsz_ep"], b["q_per_ep"]
        idx_swp = ((torch.arange(bsz_ep, device=device) - 1) % bsz_ep).repeat_interleave(q_per_ep)
        ps = b["s_gen_ids"].shape[1]
        with ctrl.read_context(
            read_mode=read_mode, mem_state=mem, mem_batch_idx=b["idx_dcm"],
            active_head_mask=head_mask, use_prerope_q=True, read_scale=s_star,
            mu_k=mu_k, favor_W=favor_W, favor_gamma=favor_gamma,
        ):
            dg = base_model.generate(
                input_ids=b["s_gen_ids"], attention_mask=b["s_gen_mask"],
                max_new_tokens=16, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        with ctrl.read_context(
            read_mode=read_mode, mem_state=mem, mem_batch_idx=idx_swp,
            active_head_mask=head_mask, use_prerope_q=True, read_scale=s_star,
            mu_k=mu_k, favor_W=favor_W, favor_gamma=favor_gamma,
        ):
            sg = base_model.generate(
                input_ids=b["s_gen_ids"], attention_mask=b["s_gen_mask"],
                max_new_tokens=16, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        for i, alts in enumerate(b["alt_answers"]):
            nq += 1
            df1 += max_metric_over_golds(compute_token_f1, tokenizer.decode(dg[i, ps:], skip_special_tokens=True), alts)
            sf1 += max_metric_over_golds(compute_token_f1, tokenizer.decode(sg[i, ps:], skip_special_tokens=True), alts)

    cf_res = eval_cf_for_config(
        base_model, ctrl, collator, cf_probes, device,
        read_mode=read_mode,
        build_mem_fn=lambda encs: _build_matrix_mem_batch(
            encs, ctrl, rule=rule, mu_k=mu_k, mu_v=mu_v,
            active_layers=active_layers, surp_threshold=surp_threshold,
            favor_W=favor_W, favor_gamma=favor_gamma,
        ),
        head_mask=head_mask, use_prerope_q=True,
        read_scale=s_star, mu_k=mu_k, favor_W=favor_W, favor_gamma=favor_gamma,
    )

    # N=4 (Gold in Chunk 0) retention at s*
    n4_dt0 = n4_dall = n4_st0 = n4_sall = 0.0
    for b4 in batches_n4:
        mem4 = _build_matrix_mem_batch(
            b4["encs"], ctrl, rule=rule, mu_k=mu_k, mu_v=mu_v,
            active_layers=active_layers, surp_threshold=surp_threshold,
            favor_W=favor_W, favor_gamma=favor_gamma,
        )
        bsz_ep, q_per_ep = b4["bsz_ep"], b4["q_per_ep"]
        idx_swp = ((torch.arange(bsz_ep, device=device) - 1) % bsz_ep).repeat_interleave(q_per_ep)
        with ctrl.read_context(
            read_mode=read_mode, mem_state=mem4, mem_batch_idx=b4["idx_dcm"],
            active_head_mask=head_mask, use_prerope_q=True, read_scale=s_star,
            mu_k=mu_k, favor_W=favor_W, favor_gamma=favor_gamma,
        ):
            dl4 = base_model(input_ids=b4["s_ids"], attention_mask=b4["s_mask"], use_cache=False).logits
        with ctrl.read_context(
            read_mode=read_mode, mem_state=mem4, mem_batch_idx=idx_swp,
            active_head_mask=head_mask, use_prerope_q=True, read_scale=s_star,
            mu_k=mu_k, favor_W=favor_W, favor_gamma=favor_gamma,
        ):
            sl4 = base_model(input_ids=b4["s_ids"], attention_mask=b4["s_mask"], use_cache=False).logits
        md4 = compute_sliced_metrics(dl4, b4["s_lbl"])
        ms4 = compute_sliced_metrics(sl4, b4["s_lbl"])
        n4_dt0 += md4["nll_tok0"]; n4_dall += md4["nll_all"]
        n4_st0 += ms4["nll_tok0"]; n4_sall += ms4["nll_all"]
    nb4 = len(batches_n4)

    res = {
        "name": name,
        "s_star": s_star,
        "n1": {**best, "dcm_f1": df1 / nq, "swp_f1": sf1 / nq, "dF1_ep": (df1 - sf1) / nq},
        "cf": cf_res,
        "n4": {
            "dcm_all": n4_dall / nb4, "swp_all": n4_sall / nb4,
            "dNLL_ep_all": (n4_sall - n4_dall) / nb4,
            "dNLL_ep_tok0": (n4_st0 - n4_dt0) / nb4,
        },
        "sweep": sweep,
    }
    print(
        f"  [{name:<24}] s*={s_star:<5} | N1 all={res['n1']['dcm_all']:.3f} (Swp={res['n1']['swp_all']:.3f}, dNLL={res['n1']['dNLL_ep_all']:+.3f}) "
        f"top1={res['n1']['dcm_top1']*100:4.1f}% F1={res['n1']['dcm_f1']*100:4.1f}% (Swp={res['n1']['swp_f1']*100:4.1f}%) | "
        f"CF P(new>old)={cf_res['p_new_gt_old_all']*100:4.1f}% | "
        f"N4 dNLL_all={res['n4']['dNLL_ep_all']:+.3f}",
        flush=True,
    )
    return res


def _build_favor_exact_single_batch(
    chunk_encs: list[dict[str, Any]],
    ctrl: LadderAttentionController,
    favor_W: torch.Tensor,
    favor_tau: float = 1.0,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Stream layer-by-layer FAVOR+ state (bf16 M_l, f32 z_l) in <150 MiB/batch."""
    d = ctrl.head_dim
    bsz = chunk_encs[0]["mask"].shape[0]
    h_kv = ctrl.num_kv_heads
    device = chunk_encs[0]["mask"].device
    d_feat = favor_W.shape[2]
    inv_s = 1.0 / (math.pow(float(d), 0.25) * math.sqrt(float(favor_tau)))

    mem_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for l in range(ctrl.num_layers):
        W_l = favor_W[l]
        M_l = torch.zeros((bsz, h_kv, d, d_feat), device=device, dtype=torch.float32)
        z_l = torch.zeros((bsz, h_kv, d_feat), device=device, dtype=torch.float32)
        for enc in chunk_encs:
            k_s = enc["k_pre"][l].float() * inv_s  # [B, H_kv, T, d]
            v_l = enc["v"][l].float()
            t_len = k_s.shape[2]
            wm = (enc["mask"] > 0).to(torch.float32).view(bsz, 1, t_len, 1)
            k_norm2 = (k_s * k_s).sum(dim=-1, keepdim=True)
            proj = torch.einsum("bhtd,hkd->bhtk", k_s, W_l)
            phi_k = (torch.exp((proj - 0.5 * k_norm2).clamp(-30.0, 30.0)) / math.sqrt(float(d_feat))) * wm
            M_l = M_l + torch.matmul(v_l.transpose(-1, -2), phi_k)
            z_l = z_l + phi_k.sum(dim=2)
        mem_by_layer[l] = (M_l.to(torch.bfloat16), z_l)
    return mem_by_layer


@torch.no_grad()
def eval_streaming_all224_vpos0(
    base_model: torch.nn.Module,
    ctrl: LadderAttentionController,
    tokenizer: Any,
    t_batches_n1: list[dict[str, Any]],
    batches_n4: list[dict[str, Any]],
    cf_probes: list[dict[str, Any]],
    collator: DCMMultiChunkCollator,
    empty_all: float,
    *,
    name: str,
    kind: str,  # "rls" | "conflict_rls" | "favor_exact"
    mu_k: torch.Tensor,
    mu_v: torch.Tensor,
    scales: list[float],
    favor_W: Optional[torch.Tensor] = None,
    favor_tau: float = 1.0,
    surp_threshold: Optional[float] = None,
    device: torch.device,
) -> dict[str, Any]:
    """Memory-safe per-batch All-224 vpos0 evaluation (builds 1 batch memory at a time)."""
    all_layers = set(range(ctrl.num_layers))
    hm_all = torch.ones((ctrl.num_layers, ctrl.num_kv_heads), device=device, dtype=torch.float32)
    read_mode = "matrix_favor_exact" if kind == "favor_exact" else "matrix_additive"
    eff_mu_k = None if kind == "favor_exact" else mu_k

    def _build_fn(encs):
        if kind == "favor_exact":
            assert favor_W is not None
            return _build_favor_exact_single_batch(encs, ctrl, favor_W, favor_tau=favor_tau)
        return _build_matrix_mem_batch(
            encs, ctrl, rule=kind, mu_k=mu_k, mu_v=mu_v,
            active_layers=all_layers, surp_threshold=surp_threshold,
        )

    # Accumulate scale sweep one batch at a time (0 OOM)
    accum = {s: {"dt0": 0.0, "dall": 0.0, "dtop1": 0.0, "st0": 0.0, "sall": 0.0} for s in scales}
    nb = len(t_batches_n1)
    for b in t_batches_n1:
        mem = _build_fn([b["enc"]])
        bsz_ep, q_per_ep = b["bsz_ep"], b["q_per_ep"]
        idx_swp = ((torch.arange(bsz_ep, device=device) - 1) % bsz_ep).repeat_interleave(q_per_ep)
        po = torch.full((b["s_ids"].shape[0],), 512, dtype=torch.long, device=device)
        for s in scales:
            with ctrl.read_context(
                read_mode=read_mode, mem_state=mem, mem_batch_idx=b["idx_dcm"],
                active_head_mask=hm_all, use_prerope_q=False, pos_offset=po,
                read_scale=s, mu_k=eff_mu_k, favor_W=favor_W, favor_tau=favor_tau,
            ):
                dl = base_model(input_ids=b["s_ids"], attention_mask=b["s_mask"], use_cache=False).logits
            with ctrl.read_context(
                read_mode=read_mode, mem_state=mem, mem_batch_idx=idx_swp,
                active_head_mask=hm_all, use_prerope_q=False, pos_offset=po,
                read_scale=s, mu_k=eff_mu_k, favor_W=favor_W, favor_tau=favor_tau,
            ):
                sl = base_model(input_ids=b["s_ids"], attention_mask=b["s_mask"], use_cache=False).logits
            md = compute_sliced_metrics(dl, b["s_lbl"])
            ms = compute_sliced_metrics(sl, b["s_lbl"])
            accum[s]["dt0"] += md["nll_tok0"]
            accum[s]["dall"] += md["nll_all"]
            accum[s]["dtop1"] += md["tok0_top1"]
            accum[s]["st0"] += ms["nll_tok0"]
            accum[s]["sall"] += ms["nll_all"]
        del mem
        torch.cuda.empty_cache()

    sweep = [
        {
            "scale": s,
            "dcm_tok0": v["dt0"] / nb, "dcm_all": v["dall"] / nb, "dcm_top1": v["dtop1"] / nb,
            "swp_tok0": v["st0"] / nb, "swp_all": v["sall"] / nb,
            "dNLL_ep_all": (v["sall"] - v["dall"]) / nb,
            "dNLL_ep_tok0": (v["st0"] - v["dt0"]) / nb,
        }
        for s, v in accum.items()
    ]
    safe = [r for r in sweep if r["swp_all"] <= empty_all + 0.5]
    best = min(safe or sweep, key=lambda r: r["dcm_all"])
    s_star = best["scale"]

    # F1 at s*
    df1 = sf1 = 0.0
    nq = 0
    for b in t_batches_n1:
        mem = _build_fn([b["enc"]])
        bsz_ep, q_per_ep = b["bsz_ep"], b["q_per_ep"]
        idx_swp = ((torch.arange(bsz_ep, device=device) - 1) % bsz_ep).repeat_interleave(q_per_ep)
        po = torch.full((b["s_gen_ids"].shape[0],), 512, dtype=torch.long, device=device)
        ps = b["s_gen_ids"].shape[1]
        with ctrl.read_context(
            read_mode=read_mode, mem_state=mem, mem_batch_idx=b["idx_dcm"],
            active_head_mask=hm_all, use_prerope_q=False, pos_offset=po,
            read_scale=s_star, mu_k=eff_mu_k, favor_W=favor_W, favor_tau=favor_tau,
        ):
            dg = base_model.generate(
                input_ids=b["s_gen_ids"], attention_mask=b["s_gen_mask"],
                max_new_tokens=16, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        with ctrl.read_context(
            read_mode=read_mode, mem_state=mem, mem_batch_idx=idx_swp,
            active_head_mask=hm_all, use_prerope_q=False, pos_offset=po,
            read_scale=s_star, mu_k=eff_mu_k, favor_W=favor_W, favor_tau=favor_tau,
        ):
            sg = base_model.generate(
                input_ids=b["s_gen_ids"], attention_mask=b["s_gen_mask"],
                max_new_tokens=16, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        for i, alts in enumerate(b["alt_answers"]):
            nq += 1
            df1 += max_metric_over_golds(compute_token_f1, tokenizer.decode(dg[i, ps:], skip_special_tokens=True), alts)
            sf1 += max_metric_over_golds(compute_token_f1, tokenizer.decode(sg[i, ps:], skip_special_tokens=True), alts)
        del mem
        torch.cuda.empty_cache()

    cf_res = eval_cf_for_config(
        base_model, ctrl, collator, cf_probes, device,
        read_mode=read_mode, build_mem_fn=_build_fn, head_mask=hm_all,
        use_prerope_q=False, pos_offset_val=512, read_scale=s_star,
        mu_k=eff_mu_k, favor_W=favor_W, favor_tau=favor_tau, batch_size=4,
    )

    n4_dt0 = n4_dall = n4_st0 = n4_sall = 0.0
    for b4 in batches_n4:
        mem4 = _build_fn(b4["encs"])
        bsz_ep, q_per_ep = b4["bsz_ep"], b4["q_per_ep"]
        idx_swp = ((torch.arange(bsz_ep, device=device) - 1) % bsz_ep).repeat_interleave(q_per_ep)
        po = torch.full((b4["s_ids"].shape[0],), 512, dtype=torch.long, device=device)
        with ctrl.read_context(
            read_mode=read_mode, mem_state=mem4, mem_batch_idx=b4["idx_dcm"],
            active_head_mask=hm_all, use_prerope_q=False, pos_offset=po,
            read_scale=s_star, mu_k=eff_mu_k, favor_W=favor_W, favor_tau=favor_tau,
        ):
            dl4 = base_model(input_ids=b4["s_ids"], attention_mask=b4["s_mask"], use_cache=False).logits
        with ctrl.read_context(
            read_mode=read_mode, mem_state=mem4, mem_batch_idx=idx_swp,
            active_head_mask=hm_all, use_prerope_q=False, pos_offset=po,
            read_scale=s_star, mu_k=eff_mu_k, favor_W=favor_W, favor_tau=favor_tau,
        ):
            sl4 = base_model(input_ids=b4["s_ids"], attention_mask=b4["s_mask"], use_cache=False).logits
        md4 = compute_sliced_metrics(dl4, b4["s_lbl"])
        ms4 = compute_sliced_metrics(sl4, b4["s_lbl"])
        n4_dt0 += md4["nll_tok0"]; n4_dall += md4["nll_all"]
        n4_st0 += ms4["nll_tok0"]; n4_sall += ms4["nll_all"]
        del mem4
        torch.cuda.empty_cache()

    nb4 = len(batches_n4)
    res = {
        "name": name,
        "s_star": s_star,
        "n1": {**best, "dcm_f1": df1 / nq, "swp_f1": sf1 / nq, "dF1_ep": (df1 - sf1) / nq},
        "cf": cf_res,
        "n4": {
            "dcm_all": n4_dall / nb4, "swp_all": n4_sall / nb4,
            "dNLL_ep_all": (n4_sall - n4_dall) / nb4,
            "dNLL_ep_tok0": (n4_st0 - n4_dt0) / nb4,
        },
        "sweep": sweep,
    }
    print(
        f"  [{name:<28}] s*={s_star:<4} | N1 all={res['n1']['dcm_all']:.3f} (Swp={res['n1']['swp_all']:.3f}, dNLL={res['n1']['dNLL_ep_all']:+.3f}) "
        f"top1={res['n1']['dcm_top1']*100:4.1f}% F1={res['n1']['dcm_f1']*100:4.1f}% (Swp={res['n1']['swp_f1']*100:4.1f}%) | "
        f"CF P(new>old)={cf_res['p_new_gt_old_all']*100:4.1f}% | N4 dNLL_all={res['n4']['dNLL_ep_all']:+.3f}",
        flush=True,
    )
    return res


@torch.no_grad()
def run_diag5_v3_update_key_sim(
    base_model: torch.nn.Module,
    ctrl: LadderAttentionController,
    tokenizer: Any,
    mu_k: torch.Tensor,
    top_heads: Optional[list[dict[str, Any]]],
    device: torch.device,
    num_episodes: int = 32,
    seed: int = 442,
) -> dict[str, Any]:
    """Measure centered key cosine similarity between v3 old_value and new_value tokens (plus preceding tokens)."""
    v3_eps = generate_multi_chunk_episodes(
        split="val", num_episodes=num_episodes, num_chunks=4, seed=seed, benchmark_version="v3"
    )
    if top_heads is not None:
        head_sel = [(h["layer"], h["kv_head"]) for h in top_heads[:32]]
    else:
        head_sel = [(l, h) for l in range(ctrl.num_layers // 2, ctrl.num_layers) for h in range(ctrl.num_kv_heads)]

    def _find_span_last_tok(toks: list[int], text_str: str) -> Optional[int]:
        for var in (" " + text_str, text_str):
            g = tokenizer.encode(var, add_special_tokens=False)
            if not g:
                continue
            for i in range(len(toks) - len(g) + 1):
                if toks[i : i + len(g)] == g:
                    return i + len(g) - 1
        return None

    val_cos_list = []
    pre_cos_list = []
    for ep in v3_eps:
        upd_qa = next((q for q in ep.final_qas if q.old_answer), None)
        if upd_qa is None or not upd_qa.old_answer:
            continue
        c0_ids = tokenizer.encode(ep.chunks[0], add_special_tokens=False)
        ct_ids = tokenizer.encode(ep.chunks[upd_qa.source_chunk], add_special_tokens=False)
        pos_old = _find_span_last_tok(c0_ids, upd_qa.old_answer)
        pos_new = _find_span_last_tok(ct_ids, upd_qa.answer)
        if pos_old is None or pos_new is None or pos_old == 0 or pos_new == 0:
            continue

        t0 = torch.tensor([c0_ids], device=device, dtype=torch.long)
        m0 = torch.ones_like(t0)
        tt = torch.tensor([ct_ids], device=device, dtype=torch.long)
        mt = torch.ones_like(tt)
        enc0 = encode_chunk_all_kvs(base_model, ctrl, t0, m0)
        enct = encode_chunk_all_kvs(base_model, ctrl, tt, mt)

        cs_v, cs_p = [], []
        for l, h in head_sel:
            k_old = enc0["k_pre"][l][0, h, pos_old].float() - mu_k[l, h]
            k_new = enct["k_pre"][l][0, h, pos_new].float() - mu_k[l, h]
            cs_v.append(float(F.cosine_similarity(k_old, k_new, dim=0)))

            p_old = enc0["k_pre"][l][0, h, pos_old - 1].float() - mu_k[l, h]
            p_new = enct["k_pre"][l][0, h, pos_new - 1].float() - mu_k[l, h]
            cs_p.append(float(F.cosine_similarity(p_old, p_new, dim=0)))
        val_cos_list.append(sum(cs_v) / len(cs_v))
        pre_cos_list.append(sum(cs_p) / len(cs_p))

    return {
        "pairs_checked": len(val_cos_list),
        "val_tok_centered_cos_mean": sum(val_cos_list) / max(1, len(val_cos_list)),
        "val_tok_centered_cos_min": min(val_cos_list) if val_cos_list else 0.0,
        "val_tok_centered_cos_max": max(val_cos_list) if val_cos_list else 0.0,
        "preceding_tok_centered_cos_mean": sum(pre_cos_list) / max(1, len(pre_cos_list)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Training Prerequisite Suite v2")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--num-paragraphs", type=int, default=64)
    parser.add_argument("--max-qas-per-para", type=int, default=2)
    parser.add_argument("--num-multi-episodes", type=int, default=32)
    parser.add_argument("--max-cf-probes", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=442)
    parser.add_argument("--only-all224-and-diag5", action="store_true")
    parser.add_argument("--output-json", type=str, default="runs/probe_matrix_ladder_v2/results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = ModelConfig(model_name=args.model_name, dtype="bfloat16", enable_thinking=False)
    print(f"[Suite v2] Loading {args.model_name} on {device}...", flush=True)
    base_model, tokenizer = load_base_model_and_tokenizer(model_cfg, device)
    base_model.eval()
    ctrl = LadderAttentionController(base_model)
    collator = DCMMultiChunkCollator(
        tokenizer=tokenizer, max_chunk_tokens=320, max_query_tokens=192, max_teacher_tokens=2560, enable_thinking=False
    )

    squad_train = SquadMultiChunkSource(split="train", seed=args.seed, max_chunk_words=160)
    squad_val = SquadMultiChunkSource(split="val", seed=args.seed, max_chunk_words=160)
    train_cal = build_unique_squad_episodes(squad_train, 64, 1, args.seed, offset=9_000)
    val_n1 = build_unique_squad_episodes(squad_val, args.num_paragraphs, args.max_qas_per_para, args.seed, offset=19_000)
    print(f"[Suite v2] Loaded {len(val_n1)} unique unseen val SQuAD N=1 paragraphs ({sum(len(e.final_qas) for e in val_n1)} QAs).", flush=True)

    if args.only_all224_and_diag5:
        print("\n=== Fast Calibrate mu_k, mu_v on Train (64 eps) ===", flush=True)
        mu_k, mu_v, _ = run_diag1_calibration_and_spectrum(base_model, ctrl, train_cal, val_n1[:8], collator, device, batch_size=args.batch_size)
        cf_probes = build_val_cf_probes(val_n1, seed=args.seed, max_probes=args.max_cf_probes)
        t_batches_n1 = []
        e_all_sum = 0.0
        for st in range(0, len(val_n1), args.batch_size):
            eps = val_n1[st : st + args.batch_size]
            b = collator(eps)
            f = b["final"]
            s_ids, s_m, s_lbl = f["student_input_ids"].to(device), f["student_attention_mask"].to(device), f["student_labels"].to(device)
            e_lg = base_model(input_ids=s_ids, attention_mask=s_m, use_cache=False).logits
            e_all_sum += compute_sliced_metrics(e_lg, s_lbl)["nll_all"]
            c_ids, c_m = b["chunk_input_ids"][0].to(device), b["chunk_attention_mask"][0].to(device)
            enc = encode_chunk_all_kvs(base_model, ctrl, c_ids, c_m, compute_surprisal=True)
            t_batches_n1.append({
                "bsz_ep": len(eps), "q_per_ep": b["final_q_per_ep"], "enc": enc,
                "idx_dcm": torch.arange(len(eps), device=device).repeat_interleave(b["final_q_per_ep"]),
                "s_ids": s_ids, "s_mask": s_m, "s_lbl": s_lbl,
                "s_gen_ids": f["student_gen_input_ids"].to(device),
                "s_gen_mask": f["student_gen_attention_mask"].to(device),
                "alt_answers": f["alt_answers"],
            })
        empty_all = e_all_sum / len(t_batches_n1)

        val_n4_eps = build_depth_n_episodes(squad_val, val_n1[: args.num_multi_episodes], num_chunks=4, seed=args.seed)
        batches_n4 = []
        for st in range(0, len(val_n4_eps), args.batch_size):
            eps = val_n4_eps[st : st + args.batch_size]
            b = collator(eps)
            f = b["final"]
            encs = [
                encode_chunk_all_kvs(base_model, ctrl, b["chunk_input_ids"][t].to(device), b["chunk_attention_mask"][t].to(device), compute_surprisal=True)
                for t in range(4)
            ]
            batches_n4.append({
                "bsz_ep": len(eps), "q_per_ep": b["final_q_per_ep"], "encs": encs,
                "idx_dcm": torch.arange(len(eps), device=device).repeat_interleave(b["final_q_per_ep"]),
                "s_ids": f["student_input_ids"].to(device),
                "s_mask": f["student_attention_mask"].to(device),
                "s_lbl": f["student_labels"].to(device),
            })

        all_surps = torch.cat([b["enc"]["surprisal"][b["enc"]["mask"] > 0] for b in t_batches_n1])
        surp_thresh = max(2.0, float(torch.quantile(all_surps, 0.75).item()))
        favor_W = make_orthogonal_random_features(ctrl.num_layers, ctrl.num_kv_heads, 512, ctrl.head_dim, args.seed, device)

        print(f"\n=== Streaming All-224 vpos0 Check (Empty all={empty_all:.3f}, surp_thresh={surp_thresh:.2f}) ===", flush=True)
        res_all224 = {}
        for nm, knd, s_lst, f_tau, s_thr in [
            ("C_cent_RLS_All224_vpos0", "rls", [0.02, 0.05, 0.1, 0.25, 0.5], 1.0, None),
            ("C_ConflictRLS_All224_vpos0", "conflict_rls", [0.02, 0.05, 0.1, 0.25, 0.5], 1.0, surp_thresh),
            ("FAVOR_D512_tau1.0_All224", "favor_exact", [0.5, 1.0, 2.0], 1.0, None),
            ("FAVOR_D512_tau1.5_All224", "favor_exact", [0.5, 1.0, 2.0], 1.5, None),
        ]:
            res_all224[nm] = eval_streaming_all224_vpos0(
                base_model, ctrl, tokenizer, t_batches_n1, batches_n4, cf_probes, collator, empty_all,
                name=nm, kind=knd, mu_k=mu_k, mu_v=mu_v, scales=s_lst,
                favor_W=favor_W if knd == "favor_exact" else None,
                favor_tau=f_tau, surp_threshold=s_thr, device=device,
            )

        print("\n=== Diag 5: v3 Update Old-Value vs New-Value Centered Key Similarity (Layers 14-27) ===", flush=True)
        diag5 = run_diag5_v3_update_key_sim(
            base_model, ctrl, tokenizer, mu_k, None, device, num_episodes=32, seed=args.seed
        )
        print(
            f"  Checked {diag5['pairs_checked']} update pairs (Layers 14-27): "
            f"val_tok centered cos mean={diag5['val_tok_centered_cos_mean']:.3f} "
            f"[min={diag5['val_tok_centered_cos_min']:.3f}, max={diag5['val_tok_centered_cos_max']:.3f}] | "
            f"preceding_tok centered cos mean={diag5['preceding_tok_centered_cos_mean']:.3f}",
            flush=True,
        )
        out_p = Path("runs/probe_matrix_ladder_v2/all224_diag5_results.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"empty_all": empty_all, "all224_vpos0": res_all224, "diag5": diag5}, indent=2), encoding="utf-8")
        print(f"\n[Suite v2 Fast] Saved -> {out_p}", flush=True)
        print("ALL224_AND_DIAG5_DONE", flush=True)
        return

    # --- Diag 1 ---
    print("\n=== Diag 1: Calibration (Train) & Centered vs Uncentered Spectrum (Unseen Val) ===", flush=True)
    mu_k, mu_v, d1 = run_diag1_calibration_and_spectrum(base_model, ctrl, train_cal, val_n1, collator, device)
    print(
        f"  Uncentered r_eff: min={d1['unc_r_eff']['min']:.1f} | p25={d1['unc_r_eff']['p25']:.1f} | "
        f"med={d1['unc_r_eff']['med']:.1f} | p75={d1['unc_r_eff']['p75']:.1f} | max={d1['unc_r_eff']['max']:.1f}",
        flush=True,
    )
    print(
        f"  Centered   r_eff: min={d1['cen_r_eff']['min']:.1f} | p25={d1['cen_r_eff']['p25']:.1f} | "
        f"med={d1['cen_r_eff']['med']:.1f} | p75={d1['cen_r_eff']['p75']:.1f} | max={d1['cen_r_eff']['max']:.1f} | "
        f"mean-offset energy={d1['mean_component_energy_frac_median']*100:.1f}%",
        flush=True,
    )

    # --- Diag 2 ---
    print("\n=== Diag 2: A0 Plumbing Check, Causal Head Ablation & Top-K Sufficiency Curve ===", flush=True)
    d2 = run_diag2_a0_and_causal_sufficiency(
        base_model, ctrl, tokenizer, val_n1, collator, d1["r_cen_matrix"], device, batch_size=args.batch_size
    )
    bl = d2["baselines"]
    print(
        f"  Teacher   : tok0={bl['teacher']['tok0']:.3f} | all={bl['teacher']['all']:.3f} | top1={bl['teacher']['top1']*100:4.1f}% | F1={bl['teacher']['f1']*100:4.1f}%\n"
        f"  A0_exact  : tok0={bl['a0_exact']['tok0']:.3f} | all={bl['a0_exact']['all']:.3f} | top1={bl['a0_exact']['top1']*100:4.1f}% (Teacher-split plumbing check)\n"
        f"  A0_raw    : tok0={bl['a0_raw']['tok0']:.3f} | all={bl['a0_raw']['all']:.3f} | top1={bl['a0_raw']['top1']*100:4.1f}% | F1={bl['a0_raw']['f1']*100:4.1f}% (chunk+student chat split)\n"
        f"  Empty     : tok0={bl['empty']['tok0']:.3f} | all={bl['empty']['all']:.3f} | top1={bl['empty']['top1']*100:4.1f}% | F1={bl['empty']['f1']*100:4.1f}%",
        flush=True,
    )
    print("  Top-16 Causal KV Heads (ablation dNLL_all on Teacher):", flush=True)
    for rk, h in enumerate(d2["causal_ranked"][:16], start=1):
        print(f"    #{rk:2d}: L{h['layer']:02d} H{h['kv_head']} | dNLL_all={h['dNLL_all']:+.4f} | cen_r_eff={h['cen_r_eff']:.1f}", flush=True)
    print("  Sufficiency Curve (A0_raw with ONLY Top-K Causal KV Heads seeing context):", flush=True)
    for K, sk in d2["sufficiency"].items():
        print(f"    K={K:3d}: tok0={sk['tok0']:.3f} | all={sk['all']:.3f} | top1={sk['top1']*100:4.1f}% | F1={sk['f1']*100:4.1f}%", flush=True)

    # --- Diag 3 ---
    print("\n=== Diag 3: Joint-Normalized Rung A (A_vpos0 vs A_prerope) & Unseen CF ===", flush=True)
    cf_probes = build_val_cf_probes(val_n1, seed=args.seed, max_probes=args.max_cf_probes)
    hm_32, hm_64, hm_224 = d2["head_masks"][32], d2["head_masks"][64], d2["head_masks"][224]
    diag3 = {}
    for label, hm, pre_q, vpos in [
        ("A_vpos0_K32", hm_32, False, 512),
        ("A_vpos0_K64", hm_64, False, 512),
        ("A_vpos0_All224", hm_224, False, 512),
        ("A_prerope_K32", hm_32, True, None),
        ("A_prerope_K64", hm_64, True, None),
    ]:
        r3 = eval_joint_softmax_rung_a(
            base_model, ctrl, tokenizer, d2["t_batches"], cf_probes, collator, device,
            mode_name=label, use_prerope_q=pre_q, vpos_offset=vpos, head_mask=hm,
        )
        diag3[label] = r3
        cf3 = r3["cf"]
        print(
            f"  [{label:<16}] all={r3['dcm_all']:.3f} (Swp={r3['swp_all']:.3f}) | tok0={r3['dcm_tok0']:.3f} top1={r3['dcm_top1']*100:4.1f}% | "
            f"F1={r3['dcm_f1']*100:4.1f}% (Swp={r3['swp_f1']*100:4.1f}%) | "
            f"CF all: Empty_orig={cf3['empty_orig_all']:.3f} Empty_cf={cf3['empty_cf_all']:.3f} -> "
            f"DCM_cf={cf3['dcm_cf_all']:.3f} DCM_orig={cf3['dcm_orig_all']:.3f} P(new>old)={cf3['p_new_gt_old_all']*100:4.1f}%",
            flush=True,
        )

    # --- Diag 4 ---
    print("\n=== Diag 4: Centered Matrix Rules (N=1, CF, & N=4 Gold in Chunk 0) ===", flush=True)
    # Choose best K in {32, 64} from Sufficiency Curve if K=32 >= 90% of K=64 or check K=32 & K=64
    f1_k32 = d2["sufficiency"][32]["f1"]
    f1_k64 = d2["sufficiency"][64]["f1"]
    k_mat = 32 if f1_k32 >= 0.88 * f1_k64 else 64
    hm_mat = d2["head_masks"][k_mat]
    print(f"  Using Top-{k_mat} Causal Heads (K=32 F1={f1_k32*100:.1f}%, K=64 F1={f1_k64*100:.1f}%).", flush=True)

    # Pre-cache N=4 batches (32 episodes, Gold in Chunk 0)
    val_n4_eps = build_depth_n_episodes(squad_val, val_n1[: args.num_multi_episodes], num_chunks=4, seed=args.seed)
    batches_n4 = []
    for st in range(0, len(val_n4_eps), args.batch_size):
        eps = val_n4_eps[st : st + args.batch_size]
        b = collator(eps)
        f = b["final"]
        encs = [
            encode_chunk_all_kvs(base_model, ctrl, b["chunk_input_ids"][t].to(device), b["chunk_attention_mask"][t].to(device), compute_surprisal=True)
            for t in range(4)
        ]
        batches_n4.append({
            "bsz_ep": len(eps), "q_per_ep": b["final_q_per_ep"], "encs": encs,
            "idx_dcm": torch.arange(len(eps), device=device).repeat_interleave(b["final_q_per_ep"]),
            "s_ids": f["student_input_ids"].to(device),
            "s_mask": f["student_attention_mask"].to(device),
            "s_lbl": f["student_labels"].to(device),
        })

    # Calibrate surprisal threshold (~40-50th percentile or absolute 2.5 nats on val chunks)
    all_surps = torch.cat([b["enc"]["surprisal"][b["enc"]["mask"] > 0] for b in d2["t_batches"]])
    surp_p75 = float(torch.quantile(all_surps, 0.75).item())
    print(f"  Chunk surprisal quantiles: median={float(torch.median(all_surps)):.2f}, p75={surp_p75:.2f} (using surp_thresh=max(2.0, p75) with budget D/2=64)", flush=True)
    surp_thresh = max(2.0, surp_p75)

    favor_W = make_orthogonal_random_features(ctrl.num_layers, ctrl.num_kv_heads, 1024, ctrl.head_dim, args.seed, device)
    lin_scales = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
    fav_scales = [0.1, 0.5, 1.0, 4.0, 16.0]

    diag4 = {}
    for m_name, rule, s_list, s_thr in [
        (f"B_cent_Hebbian_K{k_mat}", "hebbian", lin_scales, None),
        (f"C_cent_Delta_K{k_mat}", "delta", lin_scales, None),
        (f"C_surp_Delta_K{k_mat}", "delta", lin_scales, surp_thresh),
        (f"C_cent_RLS_K{k_mat}", "rls", lin_scales, None),
        (f"C_ConflictRLS_K{k_mat}", "conflict_rls", lin_scales, surp_thresh),
        (f"B_FAVOR_D1024_K{k_mat}", "favor", fav_scales, None),
    ]:
        diag4[m_name] = eval_matrix_rule_n1_and_n4(
            base_model, ctrl, tokenizer, d2["t_batches"], batches_n4, cf_probes, collator, bl,
            name=m_name, rule=rule, mu_k=mu_k, mu_v=mu_v, head_mask=hm_mat,
            scales=s_list, surp_threshold=s_thr, favor_W=favor_W if rule == "favor" else None,
            favor_gamma=6.0, device=device,
        )

    # --- Diag 5 ---
    print("\n=== Diag 5: v3 Update Old-Value vs New-Value Centered Key Similarity ===", flush=True)
    diag5 = run_diag5_v3_update_key_sim(
        base_model, ctrl, tokenizer, mu_k, d2["causal_ranked"], device, num_episodes=32, seed=args.seed
    )
    print(
        f"  Checked {diag5['pairs_checked']} update pairs (Top-32 causal heads): "
        f"val_tok centered cos mean={diag5['val_tok_centered_cos_mean']:.3f} "
        f"[min={diag5['val_tok_centered_cos_min']:.3f}, max={diag5['val_tok_centered_cos_max']:.3f}] | "
        f"preceding_tok centered cos mean={diag5['preceding_tok_centered_cos_mean']:.3f}",
        flush=True,
    )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_payload = {
        "diag1": {k: v for k, v in d1.items() if k != "r_cen_matrix"},
        "diag2_baselines": bl,
        "diag2_sufficiency": d2["sufficiency"],
        "diag2_top32_causal": d2["causal_ranked"][:32],
        "diag3_joint_rung_a": diag3,
        "diag4_matrix_rules": diag4,
        "diag5_v3_key_sim": diag5,
    }
    out_path.write_text(json.dumps(save_payload, indent=2), encoding="utf-8")
    print(f"\n[Suite v2] Saved complete JSON -> {out_path}", flush=True)
    print("LADDER_V2_DONE", flush=True)


if __name__ == "__main__":
    main()
