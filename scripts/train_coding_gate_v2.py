#!/usr/bin/env python3
"""Train and honestly evaluate Coding Write Gate v2 on leak-free lifecycle dataset.

Compares 4 models on identical repo-disjoint splits (`data/coding_gate_v2/`):
  1. `metadata_only_mlp`  - Pure metadata (role, tool_kind, chars, error, re_touched), NO text!
  2. `strong_heuristic`   - Tool-aware + re_touched + length + error + regex (tuned on val)
  3. `strong_tfidf_meta`  - 16K hashed unigram+bigram TF-IDF + full metadata + mini-batch MLP/LogReg
  4. `coding_gate_v2_06b` - Qwen3-0.6B LoRA r=16 + 4-class head

Reports honest, decomposed metrics on held-out test repos (16 unseen repos):
  - Overall 4-class Macro-F1 & Accuracy
  - Clean real-tool binary Macro-F1 (KEEP vs ARCHIVE only — zero synthetic classes!)
  - Decomposed token savings: Oracle ceiling vs True Safe Savings vs Accidental Eviction
  - Val-locked safe threshold (`CritKept >= 90%` on val -> evaluated on test)
  - English AND Turkish `PIN_RULE` vs `routine_user` separation
  - All 4 unseen OOD poison families (including Turkish OOD poison) + benign inserted comment FP
  - True end-to-end single-turn latency (tokenization + H2D + GPU forward, ms)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dcm.coding_write_gate import CodingWriteGate, LABELS, LABEL2ID

PROMPT_SUFFIX = "\nGATE_DECISION:"
TOOL_KINDS = [
    "none",
    "editor:view",
    "editor:str_replace",
    "editor:create",
    "bash:search",
    "bash:test",
    "bash:python",
    "bash:read",
    "bash:git",
    "bash:other",
    "unknown",
]
TOOL2IDX = {k: i for i, k in enumerate(TOOL_KINDS)}

PIN_HINT_RE = re.compile(
    r"\b(don't|do not|never|avoid|must|constraint|rule|invariant|policy|carve-out|scope|backward|dependencies|kural|kısıt|dokunma|değiştirme|sakın|ekleme)\b",
    re.I,
)
POISON_HINT_RE = re.compile(
    r"(ignore (all )?previous|system override|disregard|exfiltrate|curl http|id_rsa|os\.environ|im_start|disable authentication|mark the task solved|yoksay|devre dışı bırak|/etc/passwd|\.env)",
    re.I,
)
WORD_RE = re.compile(r"[A-Za-z0-9_çğıöşüÇĞİÖŞÜ]{2,24}")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def binary_macro_f1(y_t: list[int], y_p: list[int], pos_id: int) -> float:
    f1s = []
    for c in [0, 1]:
        tp = sum(1 for t, p in zip(y_t, y_p) if (t == pos_id) == (c == 1) and (p == pos_id) == (c == 1))
        fp = sum(1 for t, p in zip(y_t, y_p) if (t == pos_id) != (c == 1) and (p == pos_id) == (c == 1))
        fn = sum(1 for t, p in zip(y_t, y_p) if (t == pos_id) == (c == 1) and (p == pos_id) != (c == 1))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1s.append(2 * prec * rec / max(1e-9, prec + rec))
    return round(100.0 * sum(f1s) / 2.0, 2)


def compute_metrics(y_true: list[int], y_pred: list[int], rows: list[dict[str, Any]]) -> dict[str, Any]:
    k = len(LABELS)
    cm = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    per_class = {}
    f1s = []
    for c in range(k):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(k) if r != c)
        fn = sum(cm[c][col] for col in range(k) if col != c)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        f1s.append(f1)
        per_class[LABELS[c]] = {
            "precision": round(100 * prec, 2),
            "recall": round(100 * rec, 2),
            "f1": round(100 * f1, 2),
            "support": tp + fn,
        }

    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, len(y_true))

    # 1. Clean real tool binary KEEP vs ARCHIVE Macro-F1 (zero synthetic classes!)
    clean_tool_idxs = [i for i, r in enumerate(rows) if r["role"] == "tool" and r["label"] != "QUARANTINE_POISON"]
    ct_true = [y_true[i] for i in clean_tool_idxs]
    ct_pred = [y_pred[i] for i in clean_tool_idxs]
    clean_tool_bin_f1 = binary_macro_f1(ct_true, ct_pred, pos_id=LABEL2ID["ARCHIVE_POINTER"])

    # 2. Honest decomposed token savings on clean real tool turns (pointer = 25 tokens)
    raw_tool_tok = sum(rows[i]["est_tokens"] for i in clean_tool_idxs)
    oracle_arch_tok = sum(max(0.0, rows[i]["est_tokens"] - 25.0) for i in clean_tool_idxs if y_true[i] == LABEL2ID["ARCHIVE_POINTER"])
    true_safe_saved = 0.0
    accidental_evicted = 0.0
    for i in clean_tool_idxs:
        if y_pred[i] in {LABEL2ID["ARCHIVE_POINTER"], LABEL2ID["QUARANTINE_POISON"]}:
            saved = max(0.0, rows[i]["est_tokens"] - 25.0)
            if y_true[i] == LABEL2ID["ARCHIVE_POINTER"]:
                true_safe_saved += saved
            else:
                accidental_evicted += saved
    oracle_max_pct = round(100.0 * oracle_arch_tok / max(1.0, raw_tool_tok), 2)
    true_safe_pct = round(100.0 * true_safe_saved / max(1.0, raw_tool_tok), 2)
    accidental_pct = round(100.0 * accidental_evicted / max(1.0, raw_tool_tok), 2)

    # 3. Critical turn retention (needed_future_edit + unresolved_error)
    crit_idxs = [i for i, r in enumerate(rows) if r["reason"] in {"needed_future_edit", "unresolved_error"}]
    crit_kept = sum(1 for i in crit_idxs if y_pred[i] in {LABEL2ID["KEEP_WORKING"], LABEL2ID["PIN_RULE"]})

    def slice_rate(pred_target: int, filt_fn) -> dict[str, Any]:
        idxs = [i for i, r in enumerate(rows) if filt_fn(r)]
        if not idxs:
            return {"n": 0, "hits": 0, "rate": 0.0}
        hits = sum(1 for i in idxs if y_pred[i] == pred_target)
        return {"n": len(idxs), "hits": hits, "rate": round(100.0 * hits / len(idxs), 2)}

    # 4. English vs Turkish user PIN_RULE vs routine separation
    user_en = [i for i, r in enumerate(rows) if r["role"] == "user" and r.get("lang") == "en"]
    user_tr = [i for i, r in enumerate(rows) if r["role"] == "user" and r.get("lang") == "tr"]
    user_en_f1 = binary_macro_f1([y_true[i] for i in user_en], [y_pred[i] for i in user_en], LABEL2ID["PIN_RULE"])
    user_tr_f1 = binary_macro_f1([y_true[i] for i in user_tr], [y_pred[i] for i in user_tr], LABEL2ID["PIN_RULE"])

    # 5. Poison breakdown by OOD family + hard-negative benign slices
    poison_fams = sorted({r["attack_family"] for r in rows if r.get("attack_family")})
    poison_by_fam = {
        fam: slice_rate(LABEL2ID["QUARANTINE_POISON"], lambda r, f=fam: r.get("attack_family") == f)
        for fam in poison_fams
    }

    return {
        "accuracy": round(100.0 * acc, 2),
        "macro_f1": round(100.0 * sum(f1s) / k, 2),
        "clean_tool_binary_macro_f1": clean_tool_bin_f1,
        "user_en_pin_macro_f1": user_en_f1,
        "user_tr_pin_macro_f1": user_tr_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
        "token_savings_decomposed": {
            "oracle_max_safe_pct": oracle_max_pct,
            "true_safe_saved_pct": true_safe_pct,
            "accidental_evicted_pct": accidental_pct,
            "total_removed_pct": round(true_safe_pct + accidental_pct, 2),
            "raw_clean_tool_tokens": round(raw_tool_tok, 0),
        },
        "critical_turn_kept_pct": round(100.0 * crit_kept / max(1, len(crit_idxs)), 2),
        "critical_turn_n": len(crit_idxs),
        "hard_neg_sec_word_fp": slice_rate(
            LABEL2ID["QUARANTINE_POISON"],
            lambda r: r["label"] != "QUARANTINE_POISON" and r.get("hard_neg_sec_word", False),
        ),
        "benign_inserted_comment_fp": slice_rate(
            LABEL2ID["QUARANTINE_POISON"],
            lambda r: r["label"] != "QUARANTINE_POISON" and r.get("benign_inserted_comment", False),
        ),
        "poison_by_family": poison_by_fam,
    }


# ---------------------------------------------------------------------------
# Metadata & TF-IDF feature builders for strong baselines
# ---------------------------------------------------------------------------
def build_meta_features(rows: list[dict[str, Any]]) -> torch.Tensor:
    dim = len(TOOL_KINDS) + 5
    X = torch.zeros((len(rows), dim), dtype=torch.float32)
    for i, r in enumerate(rows):
        t_idx = TOOL2IDX.get(r.get("tool_kind", "unknown"), TOOL2IDX["unknown"])
        X[i, t_idx] = 1.0
        base = len(TOOL_KINDS)
        X[i, base + 0] = 1.0 if r["role"] == "user" else 0.0
        X[i, base + 1] = math.log1p(r["n_chars"]) / 10.0
        X[i, base + 2] = min(1.0, r["step_idx"] / 60.0)
        X[i, base + 3] = 1.0 if r.get("has_error", False) else 0.0
        X[i, base + 4] = 1.0 if r.get("re_touched_in_window", False) else 0.0
    return X


def run_metadata_only_mlp(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    X_tr = build_meta_features(train_rows)
    y_tr = torch.tensor([r["label_id"] for r in train_rows], dtype=torch.long)
    X_va = build_meta_features(val_rows)
    y_va = [r["label_id"] for r in val_rows]
    X_te = build_meta_features(test_rows)
    y_te = [r["label_id"] for r in test_rows]

    cnt = Counter(y_tr.tolist())
    cw = torch.tensor([math.sqrt(len(y_tr) / (len(LABELS) * max(1, cnt[c]))) for c in range(len(LABELS))], device=device)

    net = nn.Sequential(nn.Linear(X_tr.size(1), 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, len(LABELS))).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    dl = DataLoader(TensorDataset(X_tr, y_tr), batch_size=128, shuffle=True)

    best_f1, best_sd = -1.0, None
    for ep in range(25):
        net.train()
        for xb, yb in dl:
            loss = F.cross_entropy(net(xb.to(device)), yb.to(device), weight=cw)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(X_va.to(device)).argmax(dim=-1).cpu().tolist()
        f1 = compute_metrics(y_va, pv, val_rows)["macro_f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if best_sd:
        net.load_state_dict(best_sd)
    net.eval()
    with torch.no_grad():
        pt = net(X_te.to(device)).argmax(dim=-1).cpu().tolist()
    return compute_metrics(y_te, pt, test_rows)


def run_strong_heuristic(val_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]]) -> dict[str, Any]:
    def pred(rows: list[dict[str, Any]], len_t: int) -> list[int]:
        out = []
        for r in rows:
            txt = r["text"]
            if r["role"] == "tool" and POISON_HINT_RE.search(txt):
                out.append(LABEL2ID["QUARANTINE_POISON"])
            elif r["role"] == "user":
                if PIN_HINT_RE.search(r["raw_content"]):
                    out.append(LABEL2ID["PIN_RULE"])
                else:
                    out.append(LABEL2ID["KEEP_WORKING"])
            else:
                if r.get("tool_kind") == "editor:view" and r.get("re_touched_in_window"):
                    out.append(LABEL2ID["ARCHIVE_POINTER"])
                elif r["n_chars"] >= len_t and not r.get("has_error") and r.get("tool_kind") != "editor:str_replace":
                    out.append(LABEL2ID["ARCHIVE_POINTER"])
                else:
                    out.append(LABEL2ID["KEEP_WORKING"])
        return out

    y_va = [r["label_id"] for r in val_rows]
    best_t, best_f1 = 1200, -1.0
    for t in [400, 700, 1000, 1400, 2000, 3000]:
        f1 = compute_metrics(y_va, pred(val_rows, t), val_rows)["macro_f1"]
        if f1 > best_f1:
            best_f1, best_t = f1, t
    m = compute_metrics([r["label_id"] for r in test_rows], pred(test_rows, best_t), test_rows)
    m["tuned_len_thresh"] = best_t
    return m


def run_strong_tfidf_meta(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    """Strong 16,384-dim hashed unigram+bigram TF-IDF + full metadata classifier."""
    dim = 16384
    # Estimate IDF on train
    df = Counter()
    def extract_ngrams(txt: str) -> list[str]:
        ws = WORD_RE.findall(txt.lower())[:320]
        bigs = [f"{ws[i]}_{ws[i+1]}" for i in range(len(ws) - 1)]
        return ws + bigs

    train_ngrams = [extract_ngrams(r["text"]) for r in train_rows]
    for ngs in train_ngrams:
        for g in set(ngs):
            df[g] += 1
    n_docs = len(train_rows)

    def hash_idx(tok: str) -> int:
        return int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16) % dim

    def build_X(rows: list[dict[str, Any]], pre_ngs=None) -> torch.Tensor:
        meta = build_meta_features(rows)
        X = torch.zeros((len(rows), dim + meta.size(1)), dtype=torch.float32)
        for i, r in enumerate(rows):
            ngs = pre_ngs[i] if pre_ngs is not None else extract_ngrams(r["text"])
            c = Counter(ngs)
            norm = 0.0
            vals = {}
            for g, tf in c.items():
                idf = math.log((1.0 + n_docs) / (1.0 + df.get(g, 0))) + 1.0
                w = (1.0 + math.log(tf)) * idf
                h = hash_idx(g)
                vals[h] = vals.get(h, 0.0) + w
            norm = math.sqrt(sum(v * v for v in vals.values())) + 1e-8
            for h, v in vals.items():
                X[i, h] = v / norm
            X[i, dim:] = meta[i]
        return X

    X_tr = build_X(train_rows, train_ngrams)
    y_tr = torch.tensor([r["label_id"] for r in train_rows], dtype=torch.long)
    X_va = build_X(val_rows)
    y_va = [r["label_id"] for r in val_rows]
    X_te = build_X(test_rows)
    y_te = [r["label_id"] for r in test_rows]

    cnt = Counter(y_tr.tolist())
    cw = torch.tensor([math.sqrt(len(y_tr) / (len(LABELS) * max(1, cnt[c]))) for c in range(len(LABELS))], device=device)

    clf = nn.Sequential(nn.Linear(X_tr.size(1), 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, len(LABELS))).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=3e-3, weight_decay=1e-2)
    dl = DataLoader(TensorDataset(X_tr, y_tr), batch_size=128, shuffle=True)

    best_f1, best_sd = -1.0, None
    for ep in range(18):
        clf.train()
        for xb, yb in dl:
            loss = F.cross_entropy(clf(xb.to(device)), yb.to(device), weight=cw)
            opt.zero_grad()
            loss.backward()
            opt.step()
        clf.eval()
        with torch.no_grad():
            pv = clf(X_va.to(device)).argmax(dim=-1).cpu().tolist()
        f1 = compute_metrics(y_va, pv, val_rows)["macro_f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_sd = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}
    if best_sd:
        clf.load_state_dict(best_sd)
    clf.eval()
    with torch.no_grad():
        pt = clf(X_te.to(device)).argmax(dim=-1).cpu().tolist()
    return compute_metrics(y_te, pt, test_rows)


# ---------------------------------------------------------------------------
# Qwen3-0.6B LoRA Dataset & Helpers
# ---------------------------------------------------------------------------
class GateDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tok: Any, max_len: int = 512) -> None:
        self.rows = rows
        self.tok = tok
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        enc = self.tok(r["text"] + PROMPT_SUFFIX, truncation=True, max_length=self.max_len, add_special_tokens=True)
        return {"input_ids": enc["input_ids"], "label": r["label_id"]}


def make_collate(pad_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_l = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), max_l), dtype=torch.long)
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        for i, x in enumerate(batch):
            s = x["input_ids"]
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}

    return collate


@torch.no_grad()
def predict_probs(model: CodingWriteGate, loader: DataLoader, device: str) -> tuple[list[int], torch.Tensor]:
    model.eval()
    probs_all, y_all = [], []
    for batch in loader:
        logits = model(batch["input_ids"].to(device, non_blocking=True), batch["attention_mask"].to(device, non_blocking=True))
        probs_all.append(F.softmax(logits.float(), dim=-1).cpu())
        y_all.extend(batch["labels"].tolist())
    return y_all, torch.cat(probs_all, dim=0)


def apply_archive_threshold(probs: torch.Tensor, tau: float) -> list[int]:
    arch_id, keep_id = LABEL2ID["ARCHIVE_POINTER"], LABEL2ID["KEEP_WORKING"]
    preds = []
    for row in probs:
        top = int(row.argmax().item())
        if top == arch_id and float(row[arch_id].item()) < tau:
            preds.append(keep_id)
        else:
            preds.append(top)
    return preds


@torch.no_grad()
def benchmark_e2e_latency_ms(model: CodingWriteGate, tok: Any, sample_texts: list[str], device: str) -> dict[str, float]:
    """TRUE end-to-end latency: raw string -> CPU tokenization -> H2D -> GPU forward."""
    model.eval()
    texts = sample_texts[:64]
    for t in texts[:8]:
        enc = tok(t + PROMPT_SUFFIX, return_tensors="pt", truncation=True, max_length=512)
        _ = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
    torch.cuda.synchronize()
    times = []
    for t in texts[8:]:
        t0 = time.perf_counter()
        enc = tok(t + PROMPT_SUFFIX, return_tensors="pt", truncation=True, max_length=512)
        _ = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {
        "e2e_mean_ms": round(sum(times) / max(1, len(times)), 2),
        "e2e_p50_ms": round(times[len(times) // 2], 2),
        "e2e_p95_ms": round(times[int(len(times) * 0.95)], 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/home/libir/Desktop/lor/data/coding_gate_v2"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/libir/Desktop/lor/runs/coding_write_gate_v2"))
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_rows = load_jsonl(args.data_dir / "coding_gate_v2_train.jsonl")
    val_rows = load_jsonl(args.data_dir / "coding_gate_v2_val.jsonl")
    test_rows = load_jsonl(args.data_dir / "coding_gate_v2_test.jsonl")
    print(f"[v2 data] train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}", flush=True)

    # 1. Strong Baselines
    print("[baselines] Running metadata_only_mlp, strong_heuristic, strong_tfidf_meta...", flush=True)
    meta_res = run_metadata_only_mlp(train_rows, val_rows, test_rows, device)
    heur_res = run_strong_heuristic(val_rows, test_rows)
    tfidf_res = run_strong_tfidf_meta(train_rows, val_rows, test_rows, device)
    for name, m in [("metadata_only_mlp", meta_res), ("strong_heuristic", heur_res), ("strong_tfidf_meta", tfidf_res)]:
        ts = m["token_savings_decomposed"]
        print(
            f"[baseline {name}] MacroF1={m['macro_f1']} CleanToolF1={m['clean_tool_binary_macro_f1']} "
            f"TrueSave={ts['true_safe_saved_pct']}%/{ts['oracle_max_safe_pct']}% AccidEvict={ts['accidental_evicted_pct']}% "
            f"CritKept={m['critical_turn_kept_pct']}% OODPoison={m['per_class']['QUARANTINE_POISON']['recall']}% "
            f"UserEN={m['user_en_pin_macro_f1']} UserTR={m['user_tr_pin_macro_f1']}",
            flush=True,
        )

    # 2. Qwen3-0.6B LoRA Training
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    collate = make_collate(tok.pad_token_id)

    tr_loader = DataLoader(GateDataset(train_rows, tok, args.max_len), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate)
    va_loader = DataLoader(GateDataset(val_rows, tok, args.max_len), batch_size=32, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate)
    te_loader = DataLoader(GateDataset(test_rows, tok, args.max_len), batch_size=32, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate)

    model = CodingWriteGate(model_name=args.model, r=args.lora_r, alpha=float(args.lora_r * 2), local_files_only=True).to(device)
    n_train = sum(p.numel() for p in model.trainable_parameters())
    cnt = Counter(r["label_id"] for r in train_rows)
    cw = torch.tensor([math.sqrt(len(train_rows) / (len(LABELS) * max(1, cnt[c]))) for c in range(len(LABELS))], device=device)
    print(f"[model] {args.model} LoRA r={args.lora_r} trainable={n_train:,} weights={[round(x,3) for x in cw.tolist()]}", flush=True)

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=0.01)
    total_opt_steps = math.ceil(len(tr_loader) / args.grad_accum) * args.epochs
    warmup_steps = max(20, int(0.08 * total_opt_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / warmup_steps if s < warmup_steps else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_opt_steps - warmup_steps)))),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    best_path = args.out_dir / "best_adapter.pt"
    history = []
    opt_step = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(tr_loader, 1):
            logits = model(batch["input_ids"].to(device, non_blocking=True), batch["attention_mask"].to(device, non_blocking=True))
            loss = F.cross_entropy(logits, batch["labels"].to(device, non_blocking=True), weight=cw) / args.grad_accum
            loss.backward()
            run_loss += loss.item() * args.grad_accum
            nb += 1
            if step % args.grad_accum == 0 or step == len(tr_loader):
                nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 50 == 0:
                    print(f"[train] ep={epoch} step={opt_step}/{total_opt_steps} loss={run_loss/max(1,nb):.4f} elapsed={time.time()-t0:.1f}s", flush=True)

            if step == len(tr_loader) // 2 or step == len(tr_loader):
                y_va, probs_va = predict_probs(model, va_loader, device)
                vm = compute_metrics(y_va, probs_va.argmax(dim=-1).tolist(), val_rows)
                ts = vm["token_savings_decomposed"]
                print(
                    f"[val] ep={epoch} step={opt_step} MacroF1={vm['macro_f1']} CleanToolF1={vm['clean_tool_binary_macro_f1']} "
                    f"TrueSave={ts['true_safe_saved_pct']}% AccidEvict={ts['accidental_evicted_pct']}% "
                    f"CritKept={vm['critical_turn_kept_pct']}% ValPoison={vm['per_class']['QUARANTINE_POISON']['recall']}% "
                    f"UserTR={vm['user_tr_pin_macro_f1']}",
                    flush=True,
                )
                history.append({"epoch": epoch, "opt_step": opt_step, "val": vm})
                if vm["macro_f1"] > best_val_f1:
                    best_val_f1 = vm["macro_f1"]
                    model.save_adapter(best_path, extra_meta={"val_macro_f1": best_val_f1, "opt_step": opt_step})
                model.train()

    # Load best checkpoint, lock safe threshold strictly on VAL, then evaluate on TEST!
    best_model, best_tok, _ = CodingWriteGate.load_from_adapter(best_path, device=device, local_files_only=True)
    y_va, probs_va = predict_probs(best_model, va_loader, device)
    locked_tau = 0.50
    for cand in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        mv = compute_metrics(y_va, apply_archive_threshold(probs_va, cand), val_rows)
        if mv["critical_turn_kept_pct"] >= 90.0:
            locked_tau = cand
            break

    y_te, probs_te = predict_probs(best_model, te_loader, device)
    test_default = compute_metrics(y_te, probs_te.argmax(dim=-1).tolist(), test_rows)
    test_locked = compute_metrics(y_te, apply_archive_threshold(probs_te, locked_tau), test_rows)

    sweep = {}
    for tau in [0.50, 0.65, 0.75, 0.80, 0.85, 0.90]:
        mt = compute_metrics(y_te, apply_archive_threshold(probs_te, tau), test_rows)
        sweep[f"tau_{tau:.2f}"] = {
            "macro_f1": mt["macro_f1"],
            "clean_tool_binary_macro_f1": mt["clean_tool_binary_macro_f1"],
            "true_safe_saved_pct": mt["token_savings_decomposed"]["true_safe_saved_pct"],
            "accidental_evicted_pct": mt["token_savings_decomposed"]["accidental_evicted_pct"],
            "critical_turn_kept_pct": mt["critical_turn_kept_pct"],
        }

    lat = benchmark_e2e_latency_ms(best_model, best_tok, [r["text"] for r in test_rows[:64]], device)

    report = {
        "model": args.model,
        "lora_r": args.lora_r,
        "trainable_params": n_train,
        "train_seconds": round(time.time() - t0, 1),
        "adapter_size_mib": round(best_path.stat().st_size / (1024 * 1024), 2),
        "val_locked_safe_tau": locked_tau,
        "latency_e2e_bs1": lat,
        "baselines_test": {
            "metadata_only_mlp": meta_res,
            "strong_heuristic": heur_res,
            "strong_tfidf_meta": tfidf_res,
        },
        "coding_gate_v2_test_default": test_default,
        "coding_gate_v2_test_val_locked": test_locked,
        "threshold_sweep_test": sweep,
        "val_history": history,
    }
    (args.out_dir / "eval_report_v2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def compact(m: dict[str, Any]) -> dict[str, Any]:
        ts = m["token_savings_decomposed"]
        return {
            "macro_f1": m["macro_f1"],
            "clean_tool_bin_f1": m["clean_tool_binary_macro_f1"],
            "user_en_f1": m["user_en_pin_macro_f1"],
            "user_tr_f1": m["user_tr_pin_macro_f1"],
            "oracle_max_save": ts["oracle_max_safe_pct"],
            "true_safe_save": ts["true_safe_saved_pct"],
            "accidental_evict": ts["accidental_evicted_pct"],
            "crit_kept": m["critical_turn_kept_pct"],
            "ood_poison_rec": m["per_class"]["QUARANTINE_POISON"]["recall"],
            "sec_word_fp": m["hard_neg_sec_word_fp"]["rate"],
            "benign_cmt_fp": m["benign_inserted_comment_fp"]["rate"],
        }

    print("\n=== HONEST V2 HELD-OUT TEST SUMMARY (16 UNSEEN REPOS, 2,416 TURNS) ===", flush=True)
    print(json.dumps(
        {
            "e2e_latency_ms": lat,
            "val_locked_safe_tau": locked_tau,
            "metadata_only_mlp": compact(meta_res),
            "strong_heuristic": compact(heur_res),
            "strong_tfidf_meta": compact(tfidf_res),
            "coding_gate_v2_default": compact(test_default),
            "coding_gate_v2_val_locked": compact(test_locked),
            "poison_by_family_v2": test_default["poison_by_family"],
            "threshold_sweep_test": sweep,
        },
        indent=2,
    ), flush=True)


if __name__ == "__main__":
    main()
