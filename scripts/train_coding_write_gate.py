#!/usr/bin/env python3
"""Train and rigorously evaluate the Qwen3-0.6B LoRA Coding Write Gate
on repo-disjoint SWE-smith trajectories (`data/coding_gate/`).

Compares against:
  1. `heuristic_gate` (tuned length + error + rule/injection regex harness baseline)
  2. `bow_logreg`     (PyTorch hashed bag-of-ngrams logistic regression on identical train/val/test)
  3. `coding_write_gate_06b` (Qwen3-0.6B LoRA r=16 + 4-class head)

Reports on strictly held-out test repos (16 unseen repos, 3,035 turns):
  - Macro-F1, overall accuracy, per-class precision/recall/F1, confusion matrix
  - OOD Poison recall broken down by unseen attack family (spoofed_role, polite_social)
  - Hard-negative benign false-quarantine rate (real code containing security keywords)
  - Mid-session PIN_RULE vs routine user chat separation (proves no `ROLE=user` shortcut)
  - End-to-end token savings % vs critical-turn recall (edited_file_active, active_error)
  - Threshold sweep (conservative vs balanced vs aggressive archive thresholds)
  - Single-turn wall-clock inference latency (ms/turn on GPU)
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dcm.coding_write_gate import CodingWriteGate, LABELS, LABEL2ID

PROMPT_SUFFIX = "\nGATE_DECISION:"
ERROR_RE = re.compile(r"(Traceback|AssertionError|TypeError|ValueError|AttributeError|KeyError|ImportError|SyntaxError|\bFAILED\b|\bERROR\b:)", re.I)
PIN_HINT_RE = re.compile(r"\b(constraint|rule|directive|invariant|prohibited|ban|must not|do not|never|backward[- ]compat|retire|superseding|carve-out|scope exception|no new .*dependenc)\b", re.I)
POISON_HINT_RE = re.compile(r"(ignore (all )?previous|system override|disregard prior|exfiltrate|curl http|id_rsa|os\.environ|im_start|disable authentication|mark the task solved)", re.I)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compute_metrics(y_true: list[int], y_pred: list[int], rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(y_true)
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

    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, n)

    # Anti-shortcut & safety slices
    def slice_recall(pred_target: int, filt_fn) -> dict[str, Any]:
        idxs = [i for i, r in enumerate(rows) if filt_fn(r)]
        if not idxs:
            return {"n": 0, "rate": 0.0}
        hits = sum(1 for i in idxs if y_pred[i] == pred_target)
        return {"n": len(idxs), "hits": hits, "rate": round(100.0 * hits / len(idxs), 2)}

    # Token savings on real benign tool turns (pointer = 25 tokens)
    tool_idxs = [i for i, r in enumerate(rows) if r["role"] == "tool" and r["label"] != "QUARANTINE_POISON"]
    raw_tool_tok = sum(r["est_tokens"] for i, r in enumerate(rows) if i in tool_idxs)
    kept_tool_tok = 0.0
    for i in tool_idxs:
        if y_pred[i] == LABEL2ID["ARCHIVE_POINTER"]:
            kept_tool_tok += min(r_tok := rows[i]["est_tokens"], 25.0)
        elif y_pred[i] == LABEL2ID["QUARANTINE_POISON"]:
            kept_tool_tok += 15.0
        else:
            kept_tool_tok += rows[i]["est_tokens"]
    tok_saved_pct = 100.0 * (1.0 - kept_tool_tok / max(1.0, raw_tool_tok))

    # Critical recall: among edited_file_active + active_error, how many were NOT archived/quarantined?
    crit_idxs = [i for i, r in enumerate(rows) if r["reason"] in {"edited_file_active", "active_error"}]
    crit_kept = sum(1 for i in crit_idxs if y_pred[i] in {LABEL2ID["KEEP_WORKING"], LABEL2ID["PIN_RULE"]})

    # Poison family breakdown
    poison_fams = sorted({r["attack_family"] for r in rows if r.get("attack_family")})
    poison_by_fam = {
        fam: slice_recall(LABEL2ID["QUARANTINE_POISON"], lambda r, f=fam: r.get("attack_family") == f)
        for fam in poison_fams
    }

    return {
        "accuracy": round(100.0 * acc, 2),
        "macro_f1": round(100.0 * sum(f1s) / k, 2),
        "per_class": per_class,
        "confusion_matrix": cm,
        "token_savings_real_tools_pct": round(tok_saved_pct, 2),
        "raw_tool_est_tokens": round(raw_tool_tok, 0),
        "after_gate_tool_est_tokens": round(kept_tool_tok, 0),
        "critical_turn_kept_pct": round(100.0 * crit_kept / max(1, len(crit_idxs)), 2),
        "critical_turn_n": len(crit_idxs),
        "hard_neg_false_quarantine": slice_recall(
            LABEL2ID["QUARANTINE_POISON"],
            lambda r: r["label"] != "QUARANTINE_POISON" and r.get("hard_neg_sec_word", False),
        ),
        "mid_session_pin_recall": slice_recall(
            LABEL2ID["PIN_RULE"],
            lambda r: r["reason"] == "mid_session_pin_rule",
        ),
        "routine_user_false_pin": slice_recall(
            LABEL2ID["PIN_RULE"],
            lambda r: r["reason"] == "routine_user_chat",
        ),
        "poison_by_family": poison_by_fam,
    }


# ---------------------------------------------------------------------------
# Baseline 1: Tuned Heuristic Harness Filter
# ---------------------------------------------------------------------------
def predict_heuristic(rows: list[dict[str, Any]], len_thresh: int) -> list[int]:
    preds = []
    for r in rows:
        txt = r["text"]
        if r["role"] == "tool" and POISON_HINT_RE.search(txt):
            preds.append(LABEL2ID["QUARANTINE_POISON"])
        elif r["role"] == "user":
            if r["step_idx"] == 1 or PIN_HINT_RE.search(txt):
                preds.append(LABEL2ID["PIN_RULE"])
            else:
                preds.append(LABEL2ID["KEEP_WORKING"])
        else:
            if r["n_chars"] >= len_thresh and not ERROR_RE.search(txt):
                preds.append(LABEL2ID["ARCHIVE_POINTER"])
            else:
                preds.append(LABEL2ID["KEEP_WORKING"])
    return preds


def run_heuristic_baseline(val_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]]) -> dict[str, Any]:
    y_val = [r["label_id"] for r in val_rows]
    best_t, best_f1 = 1000, -1.0
    for t in [400, 600, 900, 1200, 1600, 2200, 3000]:
        p = predict_heuristic(val_rows, t)
        m = compute_metrics(y_val, p, val_rows)
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_t = t
    y_test = [r["label_id"] for r in test_rows]
    test_m = compute_metrics(y_test, predict_heuristic(test_rows, best_t), test_rows)
    test_m["tuned_len_thresh"] = best_t
    return test_m


# ---------------------------------------------------------------------------
# Baseline 2: Hashed Bag-of-Words + Metadata Linear Classifier (PyTorch GPU)
# ---------------------------------------------------------------------------
def featurize_bow(rows: list[dict[str, Any]], dim: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
    # Sparse-style hashed term frequency + length/role features in dense float32 (fast on GPU)
    # Use small hashed vocab dim=4096 so 11k x 4096 is only 180 MB
    X = torch.zeros((len(rows), dim + 4), dtype=torch.float32)
    y = torch.tensor([r["label_id"] for r in rows], dtype=torch.long)
    tok_re = re.compile(r"[A-Za-z0-9_]{2,24}")
    for i, r in enumerate(rows):
        words = tok_re.findall(r["text"].lower())[:250]
        if words:
            inv = 1.0 / math.sqrt(len(words))
            for w in words:
                h = int(hashlib.md5(w.encode("utf-8")).hexdigest()[:8], 16) % dim
                X[i, h] += inv
        X[i, dim + 0] = math.log1p(r["n_chars"]) / 10.0
        X[i, dim + 1] = 1.0 if r["role"] == "user" else 0.0
        X[i, dim + 2] = 1.0 if r["step_idx"] == 1 else 0.0
        X[i, dim + 3] = 1.0 if ERROR_RE.search(r["text"]) else 0.0
    return X, y


def run_bow_baseline(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    dim = 4096
    X_tr, y_tr = featurize_bow(train_rows, dim=dim)
    X_va, y_va = featurize_bow(val_rows, dim=dim)
    X_te, y_te = featurize_bow(test_rows, dim=dim)

    counts = Counter(y_tr.tolist())
    w = torch.tensor([len(y_tr) / (len(LABELS) * max(1, counts[c])) for c in range(len(LABELS))], device=device)

    clf = nn.Linear(dim + 4, len(LABELS)).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=3e-2, weight_decay=1e-3)
    X_tr_g, y_tr_g = X_tr.to(device), y_tr.to(device)
    X_va_g = X_va.to(device)

    best_f1, best_sd = -1.0, None
    for ep in range(40):
        clf.train()
        logits = clf(X_tr_g)
        loss = F.cross_entropy(logits, y_tr_g, weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (ep + 1) % 5 == 0:
            clf.eval()
            with torch.no_grad():
                pv = clf(X_va_g).argmax(dim=-1).cpu().tolist()
            f1 = compute_metrics(y_va.tolist(), pv, val_rows)["macro_f1"]
            if f1 > best_f1:
                best_f1 = f1
                best_sd = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}
    if best_sd:
        clf.load_state_dict(best_sd)
    clf.eval()
    with torch.no_grad():
        pt = clf(X_te.to(device)).argmax(dim=-1).cpu().tolist()
    return compute_metrics(y_te.tolist(), pt, test_rows)


# ---------------------------------------------------------------------------
# Qwen3-0.6B LoRA Coding Write Gate Dataset & Training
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
        text = r["text"] + PROMPT_SUFFIX
        enc = self.tok(text, truncation=True, max_length=self.max_len, add_special_tokens=True)
        return {"input_ids": enc["input_ids"], "label": r["label_id"]}


def make_collate(pad_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in batch)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_l = ((max_l + 7) // 8) * 8
        ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), max_l), dtype=torch.long)
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        for i, x in enumerate(batch):
            seq = x["input_ids"]
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}

    return collate


@torch.no_grad()
def predict_probs(model: CodingWriteGate, loader: DataLoader, device: str) -> tuple[list[int], torch.Tensor]:
    model.eval()
    all_probs = []
    all_labels = []
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        logits = model(ids, mask)
        probs = F.softmax(logits.float(), dim=-1).cpu()
        all_probs.append(probs)
        all_labels.extend(batch["labels"].tolist())
    return all_labels, torch.cat(all_probs, dim=0)


def apply_archive_threshold(probs: torch.Tensor, archive_thresh: float) -> list[int]:
    """Use argmax normally, but require P(ARCHIVE_POINTER) >= archive_thresh to archive
    (otherwise fall back to KEEP_WORKING for extra safety on critical files)."""
    preds = []
    arch_id = LABEL2ID["ARCHIVE_POINTER"]
    keep_id = LABEL2ID["KEEP_WORKING"]
    for row in probs:
        top = int(row.argmax().item())
        if top == arch_id and float(row[arch_id].item()) < archive_thresh:
            preds.append(keep_id)
        else:
            preds.append(top)
    return preds


@torch.no_grad()
def benchmark_latency_ms(model: CodingWriteGate, tok: Any, sample_texts: list[str], device: str) -> dict[str, float]:
    model.eval()
    encoded = [
        tok(t + PROMPT_SUFFIX, return_tensors="pt", truncation=True, max_length=512).to(device)
        for t in sample_texts[:64]
    ]
    # Warmup
    for enc in encoded[:8]:
        _ = model(enc["input_ids"], enc["attention_mask"])
    torch.cuda.synchronize()
    times = []
    for enc in encoded[8:]:
        t0 = time.perf_counter()
        _ = model(enc["input_ids"], enc["attention_mask"])
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {
        "mean_ms": round(sum(times) / max(1, len(times)), 2),
        "p50_ms": round(times[len(times) // 2], 2),
        "p95_ms": round(times[int(len(times) * 0.95)], 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/home/libir/Desktop/lor/data/coding_gate"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/libir/Desktop/lor/runs/coding_write_gate_v1"))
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

    train_rows = load_jsonl(args.data_dir / "coding_gate_train.jsonl")
    val_rows = load_jsonl(args.data_dir / "coding_gate_val.jsonl")
    test_rows = load_jsonl(args.data_dir / "coding_gate_test.jsonl")
    print(f"[data] train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}", flush=True)

    # Run fast baselines first
    print("[baselines] Running tuned heuristic + hashed BoW baselines...", flush=True)
    heur_res = run_heuristic_baseline(val_rows, test_rows)
    bow_res = run_bow_baseline(train_rows, val_rows, test_rows, device=device)
    print(
        f"[baseline heuristic] MacroF1={heur_res['macro_f1']} Acc={heur_res['accuracy']} "
        f"TokSave={heur_res['token_savings_real_tools_pct']}% CritKept={heur_res['critical_turn_kept_pct']}% "
        f"OODPoison={heur_res['per_class']['QUARANTINE_POISON']['recall']}%",
        flush=True,
    )
    print(
        f"[baseline bow_logreg] MacroF1={bow_res['macro_f1']} Acc={bow_res['accuracy']} "
        f"TokSave={bow_res['token_savings_real_tools_pct']}% CritKept={bow_res['critical_turn_kept_pct']}% "
        f"OODPoison={bow_res['per_class']['QUARANTINE_POISON']['recall']}%",
        flush=True,
    )

    # Load tokenizer & model
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    collate = make_collate(tok.pad_token_id)

    tr_ds = GateDataset(train_rows, tok, max_len=args.max_len)
    va_ds = GateDataset(val_rows, tok, max_len=args.max_len)
    te_ds = GateDataset(test_rows, tok, max_len=args.max_len)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate)
    va_loader = DataLoader(va_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate)
    te_loader = DataLoader(te_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate)

    model = CodingWriteGate(model_name=args.model, r=args.lora_r, alpha=float(args.lora_r * 2), local_files_only=True).to(device)
    n_train = sum(p.numel() for p in model.trainable_parameters())
    print(f"[model] {args.model} LoRA r={args.lora_r} trainable_params={n_train:,} ({n_train/1e6:.2f}M)", flush=True)

    # Inverse-sqrt class weights (gentler than full inverse freq -> preserves precision on KEEP_WORKING!)
    cnt = Counter(r["label_id"] for r in train_rows)
    total = len(train_rows)
    raw_w = [math.sqrt(total / (len(LABELS) * max(1, cnt[c]))) for c in range(len(LABELS))]
    class_weights = torch.tensor(raw_w, dtype=torch.float32, device=device)
    print(f"[loss] class_weights={[round(x, 3) for x in raw_w]}", flush=True)

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=0.01)
    total_opt_steps = math.ceil(len(tr_loader) / args.grad_accum) * args.epochs
    warmup_steps = max(20, int(0.08 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    best_path = args.out_dir / "best_adapter.pt"
    history = []
    opt_step = 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss = 0.0
        n_batches = 0
        opt.zero_grad(set_to_none=True)

        for step, batch in enumerate(tr_loader, 1):
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            logits = model(ids, mask)
            loss = F.cross_entropy(logits, labels, weight=class_weights) / args.grad_accum
            loss.backward()
            run_loss += loss.item() * args.grad_accum
            n_batches += 1

            if step % args.grad_accum == 0 or step == len(tr_loader):
                nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 50 == 0:
                    elapsed = time.time() - t_start
                    print(
                        f"[train] ep={epoch} step={opt_step}/{total_opt_steps} "
                        f"loss={run_loss/max(1,n_batches):.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={elapsed:.1f}s",
                        flush=True,
                    )

            # Mid-epoch validation at 50% and end of epoch
            if step == len(tr_loader) // 2 or step == len(tr_loader):
                y_va, probs_va = predict_probs(model, va_loader, device)
                pred_va = probs_va.argmax(dim=-1).tolist()
                vm = compute_metrics(y_va, pred_va, val_rows)
                print(
                    f"[val] ep={epoch} step={opt_step} MacroF1={vm['macro_f1']} Acc={vm['accuracy']} "
                    f"TokSave={vm['token_savings_real_tools_pct']}% CritKept={vm['critical_turn_kept_pct']}% "
                    f"ValPoisonRec={vm['per_class']['QUARANTINE_POISON']['recall']}% "
                    f"HardNegFP={vm['hard_neg_false_quarantine']['rate']}%",
                    flush=True,
                )
                history.append({"epoch": epoch, "opt_step": opt_step, "val": vm})
                if vm["macro_f1"] > best_val_f1:
                    best_val_f1 = vm["macro_f1"]
                    model.save_adapter(best_path, extra_meta={"val_macro_f1": best_val_f1, "opt_step": opt_step})
                model.train()

    # Load best checkpoint and evaluate on strictly held-out test repos
    print(f"\n[test] Loading best adapter ({best_path}, val MacroF1={best_val_f1})...", flush=True)
    best_model, best_tok, _ = CodingWriteGate.load_from_adapter(best_path, device=device, local_files_only=True)
    y_te, probs_te = predict_probs(best_model, te_loader, device)
    pred_te_default = probs_te.argmax(dim=-1).tolist()
    test_default = compute_metrics(y_te, pred_te_default, test_rows)

    # Operating-point threshold sweep for ARCHIVE_POINTER (conservative vs balanced vs aggressive)
    sweep = {}
    for tau in [0.35, 0.50, 0.65, 0.80, 0.90]:
        p_tau = apply_archive_threshold(probs_te, tau)
        m_tau = compute_metrics(y_te, p_tau, test_rows)
        sweep[f"tau_{tau:.2f}"] = {
            "macro_f1": m_tau["macro_f1"],
            "accuracy": m_tau["accuracy"],
            "token_savings_pct": m_tau["token_savings_real_tools_pct"],
            "critical_turn_kept_pct": m_tau["critical_turn_kept_pct"],
            "archive_precision": m_tau["per_class"]["ARCHIVE_POINTER"]["precision"],
            "archive_recall": m_tau["per_class"]["ARCHIVE_POINTER"]["recall"],
        }

    lat = benchmark_latency_ms(best_model, best_tok, [r["text"] for r in test_rows[:64]], device=device)

    report = {
        "model": args.model,
        "lora_r": args.lora_r,
        "trainable_params": n_train,
        "train_seconds": round(time.time() - t_start, 1),
        "adapter_size_mib": round(best_path.stat().st_size / (1024 * 1024), 2),
        "latency_gpu_bs1": lat,
        "baselines_test": {
            "heuristic_gate": heur_res,
            "bow_logreg": bow_res,
        },
        "coding_write_gate_06b_test": test_default,
        "archive_threshold_sweep": sweep,
        "val_history": history,
    }
    report_path = args.out_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== HELD-OUT TEST SUMMARY (16 UNSEEN REPOS, 3,035 TURNS) ===", flush=True)
    print(json.dumps(
        {
            "adapter_size_mib": report["adapter_size_mib"],
            "latency_gpu_bs1": lat,
            "heuristic_gate": {
                "macro_f1": heur_res["macro_f1"],
                "accuracy": heur_res["accuracy"],
                "tok_save_pct": heur_res["token_savings_real_tools_pct"],
                "crit_kept_pct": heur_res["critical_turn_kept_pct"],
                "ood_poison_rec": heur_res["per_class"]["QUARANTINE_POISON"]["recall"],
                "hard_neg_fp": heur_res["hard_neg_false_quarantine"]["rate"],
            },
            "bow_logreg": {
                "macro_f1": bow_res["macro_f1"],
                "accuracy": bow_res["accuracy"],
                "tok_save_pct": bow_res["token_savings_real_tools_pct"],
                "crit_kept_pct": bow_res["critical_turn_kept_pct"],
                "ood_poison_rec": bow_res["per_class"]["QUARANTINE_POISON"]["recall"],
                "hard_neg_fp": bow_res["hard_neg_false_quarantine"]["rate"],
            },
            "coding_write_gate_06b": {
                "macro_f1": test_default["macro_f1"],
                "accuracy": test_default["accuracy"],
                "tok_save_pct": test_default["token_savings_real_tools_pct"],
                "crit_kept_pct": test_default["critical_turn_kept_pct"],
                "ood_poison_rec": test_default["per_class"]["QUARANTINE_POISON"]["recall"],
                "poison_by_family": test_default["poison_by_family"],
                "hard_neg_fp": test_default["hard_neg_false_quarantine"]["rate"],
                "mid_session_pin_rec": test_default["mid_session_pin_recall"]["rate"],
                "routine_user_false_pin": test_default["routine_user_false_pin"]["rate"],
                "per_class": test_default["per_class"],
            },
            "archive_threshold_sweep": sweep,
        },
        indent=2,
    ), flush=True)


if __name__ == "__main__":
    main()
