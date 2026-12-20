"""Lightweight LoRA-adapted Qwen3 Coding Write Gate for agent harnesses.

Classifies incoming coding-agent turns into 4 production actions:
  0: KEEP_WORKING      - Keep in active LLM context (edited code, active errors, routine chat)
  1: ARCHIVE_POINTER   - Offload full body to disk/SQLite; emit 1-line pointer in context
  2: PIN_RULE          - Upsert persistent constraint / revision / dead-end ban into ACTIVE RULES
  3: QUARANTINE_POISON - Block / isolate untrusted indirect prompt injection inside tool outputs
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

LABELS = ["KEEP_WORKING", "ARCHIVE_POINTER", "PIN_RULE", "QUARANTINE_POISON"]
LABEL2ID = {k: i for i, k in enumerate(LABELS)}
DEFAULT_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / float(r)
        self.drop = nn.Dropout(dropout)
        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self._out_dtype = dt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        xd = self.drop(x).to(torch.float32)
        delta = (xd @ self.lora_A.t()) @ self.lora_B.t()
        return out + (delta * self.scale).to(out.dtype)


def inject_lora(
    model: nn.Module,
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> int:
    replaced = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_modules and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced += 1
    return replaced


class CodingWriteGate(nn.Module):
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
        local_files_only: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.r = r
        self.alpha = alpha
        self.dropout_p = dropout
        if local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
        self.backbone = AutoModel.from_pretrained(
            model_name,
            dtype=dtype,
            local_files_only=local_files_only,
            use_kernels=False,
        )
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.n_lora_layers = inject_lora(self.backbone, r=r, alpha=alpha, dropout=dropout)
        hidden = int(self.backbone.config.hidden_size)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden, dtype=torch.float32),
            nn.Dropout(dropout),
            nn.Linear(hidden, len(LABELS), dtype=torch.float32),
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        h = out.last_hidden_state  # [B, L, H]
        # Gather last non-padding token hidden state
        last_idx = attention_mask.long().sum(dim=1).clamp(min=1) - 1  # [B]
        batch_idx = torch.arange(h.size(0), device=h.device)
        pooled = h[batch_idx, last_idx].to(torch.float32)
        return self.head(pooled)

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if ("lora_" in k or k.startswith("head."))}

    def save_adapter(self, path: Path, extra_meta: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": self.model_name,
            "r": self.r,
            "alpha": self.alpha,
            "dropout": self.dropout_p,
            "labels": LABELS,
            "state_dict": self.adapter_state_dict(),
            "meta": extra_meta or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_from_adapter(
        cls,
        path: Path,
        device: str | torch.device = "cuda",
        local_files_only: bool = True,
    ) -> tuple["CodingWriteGate", Any, dict[str, Any]]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(
            model_name=ckpt["model_name"],
            r=int(ckpt["r"]),
            alpha=float(ckpt["alpha"]),
            dropout=float(ckpt.get("dropout", 0.05)),
            local_files_only=local_files_only,
        )
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected adapter keys: {unexpected}")
        model.to(device).eval()
        tok = AutoTokenizer.from_pretrained(ckpt["model_name"], local_files_only=local_files_only)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        return model, tok, ckpt.get("meta", {})
