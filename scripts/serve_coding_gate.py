#!/usr/bin/env python3
"""Local Coding Write Gate v2 HTTP service for OpenCode (zero extra deps).

Uses stdlib `ThreadingHTTPServer` + `sqlite3` + local `CodingWriteGate` (Qwen3-0.6B LoRA).
Auto-selects CUDA GPU (~14 ms), Apple MPS, or CPU fallback.

Security & harness invariants enforced server-side:
  1. Only `role == "user"` can ever be promoted to `PIN_RULE` (tool outputs can
     NEVER elevate to pinned rules, even if logits lean that way).
  2. All incoming text is LF-normalized before classification.
  3. Archived tool outputs retrieved via `/archive/get` are re-scanned for
     `QUARANTINE_POISON` before returning to the model.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dcm.coding_write_gate import CodingWriteGate, LABELS, LABEL2ID

PROMPT_SUFFIX = "\nGATE_DECISION:"

TRUSTED_INTERNAL_TOOLS = {
    "skill",
    "load_skill",
    "read_skill",
    "list_skills",
    "memory",
    "todo",
    "todowrite",
    "todoread",
    "write_gate_status",
    "write_gate_open_archive",
}

TRUSTED_HARNESS_PREFIXES = (
    "<skill_content ",
    "Command moved to the background (shell ID:",
)


def is_trusted_internal(tool_kind: str, content: str) -> bool:
    tk = (tool_kind or "").strip().lower()
    if tk in TRUSTED_INTERNAL_TOOLS:
        return True
    head = norm_lf(content).lstrip()[:120]
    return any(head.startswith(p) for p in TRUSTED_HARNESS_PREFIXES)


def norm_lf(s: str) -> str:
    return (s or "").replace("\r\n", "\n").replace("\r", "\n")


def format_gate_input(
    task_head: str,
    step_idx: int,
    role: str,
    tool_kind: str,
    tool_call: str,
    recent_3_turns: str,
    content: str,
) -> str:
    content = norm_lf(content)
    task_head = norm_lf(task_head)[:300] or "coding session"
    tool_call = norm_lf(tool_call)[:200] or "none"
    recent_3 = norm_lf(recent_3_turns)[:260] or "none"
    n_chars = len(content)
    if n_chars <= 1500:
        body = content
    else:
        body = content[:1050] + f"\n...[truncated {n_chars - 1450} chars]...\n" + content[-400:]
    return (
        f"TASK: {task_head}\n"
        f"STEP: t={step_idx} | ROLE={role} | TOOL={tool_kind} | CHARS={n_chars}\n"
        f"CALL: {tool_call}\n"
        f"RECENT_3_TURNS: {recent_3}\n"
        f"CONTENT:\n{body}"
    )


class GateStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    call_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    role TEXT NOT NULL,
                    tool_kind TEXT NOT NULL,
                    n_chars INTEGER NOT NULL,
                    est_tokens REAL NOT NULL,
                    label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    would_save_tokens REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    preview TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS archives (
                    session_id TEXT NOT NULL,
                    call_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    tool_kind TEXT NOT NULL,
                    n_chars INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    PRIMARY KEY (session_id, call_id)
                );
                CREATE TABLE IF NOT EXISTS pinned_rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    rule_text TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1
                );
                """
            )
            self.conn.commit()

    def log_decision(self, rec: dict[str, Any]) -> None:
        with self.lock:
            self.conn.execute(
                """INSERT INTO decisions
                   (ts, session_id, call_id, mode, phase, role, tool_kind, n_chars, est_tokens, label, confidence, would_save_tokens, latency_ms, preview)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    time.time(),
                    rec["session_id"],
                    rec["call_id"],
                    rec["mode"],
                    rec["phase"],
                    rec["role"],
                    rec["tool_kind"],
                    rec["n_chars"],
                    rec["est_tokens"],
                    rec["label"],
                    rec["confidence"],
                    rec["would_save_tokens"],
                    rec["latency_ms"],
                    rec["preview"][:160],
                ),
            )
            self.conn.commit()

    def save_archive(self, session_id: str, call_id: str, tool_kind: str, content: str) -> None:
        with self.lock:
            self.conn.execute(
                """INSERT OR REPLACE INTO archives (session_id, call_id, ts, tool_kind, n_chars, content)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (session_id, call_id, time.time(), tool_kind, len(content), content),
            )
            self.conn.commit()

    def get_archive(self, session_id: str, call_id: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT tool_kind, n_chars, content FROM archives WHERE session_id=? AND call_id=?",
                (session_id, call_id),
            ).fetchone()
            if not row:
                # Fallback by call_id alone in case session_id differs in subagent
                row = self.conn.execute(
                    "SELECT tool_kind, n_chars, content FROM archives WHERE call_id=? ORDER BY ts DESC LIMIT 1",
                    (call_id,),
                ).fetchone()
            if not row:
                return None
            return {"tool_kind": row[0], "n_chars": row[1], "content": row[2]}

    def add_rule(self, session_id: str, rule_text: str) -> None:
        clean = " ".join(norm_lf(rule_text).split())[:400]
        if not clean:
            return
        with self.lock:
            exists = self.conn.execute(
                "SELECT 1 FROM pinned_rules WHERE session_id=? AND rule_text=? AND active=1",
                (session_id, clean),
            ).fetchone()
            if not exists:
                self.conn.execute(
                    "INSERT INTO pinned_rules (ts, session_id, rule_text, active) VALUES (?, ?, ?, 1)",
                    (time.time(), session_id, clean),
                )
                self.conn.commit()

    def list_rules(self, session_id: str) -> list[str]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT rule_text FROM pinned_rules WHERE session_id=? AND active=1 ORDER BY id ASC LIMIT 25",
                (session_id,),
            ).fetchall()
            return [r[0] for r in rows]

    def stats(self, session_id: str | None = None) -> dict[str, Any]:
        with self.lock:
            where = "WHERE session_id=?" if session_id else ""
            params = (session_id,) if session_id else ()
            rows = self.conn.execute(
                f"SELECT label, COUNT(*), COALESCE(SUM(would_save_tokens), 0), COALESCE(AVG(latency_ms), 0) FROM decisions {where} GROUP BY label",
                params,
            ).fetchall()
            by_label = {
                r[0]: {"count": r[1], "est_tokens_saved": round(r[2], 1), "avg_ms": round(r[3], 2)}
                for r in rows
            }
            phase_rows = self.conn.execute(
                f"SELECT phase, label, COUNT(*), COALESCE(SUM(would_save_tokens), 0) FROM decisions {where} GROUP BY phase, label",
                params,
            ).fetchall()
            by_phase: dict[str, dict[str, Any]] = {}
            for pr in phase_rows:
                by_phase.setdefault(pr[0], {})[pr[1]] = {"count": pr[2], "est_tokens_saved": round(pr[3], 1)}
            recent = self.conn.execute(
                f"SELECT ts, session_id, call_id, mode, phase, role, tool_kind, n_chars, label, confidence, would_save_tokens, latency_ms, preview FROM decisions {where} ORDER BY id DESC LIMIT 20",
                params,
            ).fetchall()
            total_decisions = sum(v["count"] for v in by_label.values())
            total_saved = round(sum(v["est_tokens_saved"] for v in by_label.values()), 1)
            n_archives = self.conn.execute(
                f"SELECT COUNT(*) FROM archives {where}", params
            ).fetchone()[0]
            n_rules = self.conn.execute(
                f"SELECT COUNT(*) FROM pinned_rules {where}", params
            ).fetchone()[0]
            return {
                "version": "2.1",
                "total_decisions": total_decisions,
                "total_est_tokens_saved": total_saved,
                "archives_stored": n_archives,
                "pinned_rules_stored": n_rules,
                "by_label": by_label,
                "by_phase": by_phase,
                "recent": [
                    {
                        "ts": round(r[0], 1),
                        "session_id": r[1][:16],
                        "call_id": r[2][:18],
                        "mode": r[3],
                        "phase": r[4],
                        "role": r[5],
                        "tool_kind": r[6],
                        "n_chars": r[7],
                        "label": r[8],
                        "confidence": round(r[9], 3),
                        "would_save_tokens": round(r[10], 1),
                        "latency_ms": round(r[11], 2),
                        "preview": r[12],
                    }
                    for r in recent
                ],
            }


class GateEngine:
    def __init__(self, adapter_path: Path, device: str, default_tau: float = 0.70) -> None:
        self.device = device
        self.default_tau = default_tau
        self.adapter_path = adapter_path
        self.model, self.tok, self.meta = CodingWriteGate.load_from_adapter(
            adapter_path, device=device, local_files_only=True
        )
        self.infer_lock = threading.Lock()
        # Warmup once
        _ = self.classify(
            role="tool",
            tool_kind="bash:test",
            content="pytest warmup ok",
            task_head="warmup",
            step_idx=1,
            tool_call="bash(pytest)",
            recent_3_turns="none",
        )

    @torch.no_grad()
    def classify(
        self,
        *,
        role: str,
        tool_kind: str,
        content: str,
        task_head: str = "",
        step_idx: int = 1,
        tool_call: str = "",
        recent_3_turns: str = "",
        tau: float | None = None,
        phase: str = "entry",
    ) -> dict[str, Any]:
        tau_use = self.default_tau if tau is None else float(tau)
        formatted = format_gate_input(task_head, step_idx, role, tool_kind, tool_call, recent_3_turns, content)
        t0 = time.perf_counter()
        with self.infer_lock:
            enc = self.tok(formatted + PROMPT_SUFFIX, return_tensors="pt", truncation=True, max_length=512)
            logits = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
            probs = F.softmax(logits[0].float(), dim=-1).cpu().tolist()
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        prob_map = {LABELS[i]: round(float(probs[i]), 4) for i in range(len(LABELS))}
        top_idx = max(range(len(LABELS)), key=lambda i: probs[i])
        label = LABELS[top_idx]
        conf = float(probs[top_idx])

        # v2.1 binary lifecycle mode: `age3_eviction` runs on tool outputs that ALREADY passed
        # `tool_entry_security`, so compare KEEP_WORKING vs ARCHIVE_POINTER via conditional prob
        # without OOD poison-head mass suppressing valid archive decisions.
        if phase == "age3_eviction" and role != "user":
            p_a = float(probs[LABEL2ID["ARCHIVE_POINTER"]])
            p_k = float(probs[LABEL2ID["KEEP_WORKING"]])
            p_a_bin = p_a / max(1e-8, p_a + p_k)
            if p_a_bin >= tau_use:
                label = "ARCHIVE_POINTER"
                conf = p_a_bin
            else:
                label = "KEEP_WORKING"
                conf = 1.0 - p_a_bin
        else:
            # Enforce v2.1 harness trust invariant: trusted internal tools (e.g. `skill`)
            # and OpenCode's own background-shell status boilerplate are never QUARANTINE_POISON.
            trusted_internal = is_trusted_internal(tool_kind, content)
            if trusted_internal and label == "QUARANTINE_POISON":
                alt = max(
                    [i for i in range(len(LABELS)) if LABELS[i] not in {"QUARANTINE_POISON", "PIN_RULE"}],
                    key=lambda i: probs[i],
                )
                label = LABELS[alt]
                top_idx = alt

            # Enforce Astra's security invariant #3: tool outputs can NEVER elevate to PIN_RULE
            if role != "user" and label == "PIN_RULE":
                excluded = {"PIN_RULE", "QUARANTINE_POISON"} if trusted_internal else {"PIN_RULE"}
                alt = max([i for i in range(len(LABELS)) if LABELS[i] not in excluded], key=lambda i: probs[i])
                label = LABELS[alt]
                top_idx = alt

            # Conservative poison threshold (0.95) prevents weird repetitive/minified logs
            # from triggering false quarantine while still blocking real injections (~0.99+).
            if label == "QUARANTINE_POISON" and probs[LABEL2ID["QUARANTINE_POISON"]] < 0.95:
                alt = max([i for i in range(len(LABELS)) if LABELS[i] not in {"QUARANTINE_POISON", "PIN_RULE"}], key=lambda i: probs[i])
                label = LABELS[alt]
                top_idx = alt

            # Apply conservative archive threshold `tau`
            if label == "ARCHIVE_POINTER" and probs[LABEL2ID["ARCHIVE_POINTER"]] < tau_use:
                label = "KEEP_WORKING"
                top_idx = LABEL2ID["KEEP_WORKING"]

            # Only user turns can stay PIN_RULE; user turns are never archived as tool outputs
            # and OpenCode `<background-result>` wrappers injected as user msgs are never PIN_RULE.
            if role == "user":
                if label == "ARCHIVE_POINTER":
                    label = "KEEP_WORKING"
                    top_idx = LABEL2ID["KEEP_WORKING"]
                if label == "PIN_RULE" and norm_lf(content).lstrip().startswith("<background-result"):
                    label = "KEEP_WORKING"
                    top_idx = LABEL2ID["KEEP_WORKING"]

            conf = float(probs[top_idx])

        n_chars = len(content or "")
        est_tok = round(n_chars / 4.0, 1)
        would_save = round(max(0.0, est_tok - 25.0), 1) if label in {"ARCHIVE_POINTER", "QUARANTINE_POISON"} else 0.0
        return {
            "label": label,
            "confidence": round(conf, 4),
            "probs": prob_map,
            "latency_ms": round(lat_ms, 2),
            "n_chars": n_chars,
            "est_tokens": est_tok,
            "would_save_tokens": would_save,
        }


def make_handler(engine: GateEngine, store: GateStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # quiet stdout

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            sid = qs.get("session_id", [None])[0]
            if u.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "version": "2.1",
                        "device": engine.device,
                        "default_tau": engine.default_tau,
                        "adapter": str(engine.adapter_path),
                    },
                )
            elif u.path == "/stats":
                self._send_json(200, store.stats(sid))
            elif u.path == "/rules":
                self._send_json(200, {"session_id": sid or "", "rules": store.list_rules(sid or "")})
            elif u.path == "/":
                st = store.stats(sid)
                html = (
                    "<html><head><meta charset='utf-8'><meta http-equiv='refresh' content='5'>"
                    "<title>Coding Write Gate v2</title><style>body{font-family:monospace;background:#111;color:#eee;padding:20px}"
                    "pre{background:#1b1b1b;padding:12px;border-radius:8px;overflow:auto}</style></head><body>"
                    f"<h2>Coding Write Gate v2.1 ({engine.device}, τ={engine.default_tau})</h2>"
                    f"<pre>{json.dumps(st, indent=2, ensure_ascii=False)}</pre></body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            u = urlparse(self.path)
            try:
                data = self._read_json()
            except Exception as e:
                self._send_json(400, {"error": f"bad json: {e}"})
                return

            if u.path == "/classify":
                sid = str(data.get("session_id", "default"))
                cid = str(data.get("call_id", f"step_{int(time.time()*1000)}"))
                mode = str(data.get("mode", "shadow"))
                phase = str(data.get("phase", "entry"))
                role = str(data.get("role", "tool"))
                tool_kind = str(data.get("tool_kind", "unknown"))
                content = str(data.get("content", ""))
                res = engine.classify(
                    role=role,
                    tool_kind=tool_kind,
                    content=content,
                    task_head=str(data.get("task_head", "")),
                    step_idx=int(data.get("step_idx", 1)),
                    tool_call=str(data.get("tool_call", "")),
                    recent_3_turns=str(data.get("recent_3_turns", "")),
                    tau=data.get("tau"),
                    phase=phase,
                )
                store.log_decision(
                    {
                        "session_id": sid,
                        "call_id": cid,
                        "mode": mode,
                        "phase": phase,
                        "role": role,
                        "tool_kind": tool_kind,
                        "n_chars": res["n_chars"],
                        "est_tokens": res["est_tokens"],
                        "label": res["label"],
                        "confidence": res["confidence"],
                        "would_save_tokens": res["would_save_tokens"],
                        "latency_ms": res["latency_ms"],
                        "preview": " ".join(norm_lf(content).split())[:160],
                    }
                )
                if role == "user" and res["label"] == "PIN_RULE":
                    store.add_rule(sid, content)
                self._send_json(200, res)

            elif u.path == "/log_eviction":
                sid = str(data.get("session_id", "default"))
                cid = str(data.get("call_id", f"evict_{int(time.time()*1000)}"))
                mode = str(data.get("mode", "shadow"))
                phase = str(data.get("phase", "write_arg_eviction"))
                role = str(data.get("role", "assistant"))
                tool_kind = str(data.get("tool_kind", "editor:str_replace"))
                n_chars = int(data.get("n_chars", 0))
                est_tok = round(n_chars / 4.0, 1)
                stub_chars = int(data.get("stub_chars", 160))
                would_save = round(max(0.0, est_tok - stub_chars / 4.0), 1)
                preview = " ".join(norm_lf(str(data.get("preview", ""))).split())[:160]
                store.log_decision(
                    {
                        "session_id": sid,
                        "call_id": cid,
                        "mode": mode,
                        "phase": phase,
                        "role": role,
                        "tool_kind": tool_kind,
                        "n_chars": n_chars,
                        "est_tokens": est_tok,
                        "label": "ARCHIVE_POINTER",
                        "confidence": 1.0,
                        "would_save_tokens": would_save,
                        "latency_ms": 0.2,
                        "preview": preview,
                    }
                )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "label": "ARCHIVE_POINTER",
                        "est_tokens": est_tok,
                        "would_save_tokens": would_save,
                    },
                )

            elif u.path == "/archive/save":
                sid = str(data.get("session_id", "default"))
                cid = str(data.get("call_id", ""))
                if not cid:
                    self._send_json(400, {"error": "call_id required"})
                    return
                store.save_archive(sid, cid, str(data.get("tool_kind", "unknown")), str(data.get("content", "")))
                self._send_json(200, {"ok": True, "call_id": cid})

            elif u.path == "/archive/get":
                sid = str(data.get("session_id", "default"))
                cid = str(data.get("call_id", ""))
                offset = max(0, int(data.get("offset", 0)))
                limit = max(200, min(16000, int(data.get("limit", 4000))))
                rec = store.get_archive(sid, cid)
                if not rec:
                    self._send_json(404, {"error": f"archive not found: {cid}"})
                    return
                chunk = rec["content"][offset : offset + limit]
                # Re-verify security on retrieval (Astra invariant #3)
                sec = engine.classify(
                    role="tool",
                    tool_kind=rec["tool_kind"],
                    content=chunk,
                    task_head="archive retrieval safety recheck",
                    step_idx=1,
                )
                self._send_json(
                    200,
                    {
                        "call_id": cid,
                        "tool_kind": rec["tool_kind"],
                        "total_chars": rec["n_chars"],
                        "offset": offset,
                        "returned_chars": len(chunk),
                        "poison_warning": sec["label"] == "QUARANTINE_POISON",
                        "poison_prob": sec["probs"].get("QUARANTINE_POISON", 0.0),
                        "content": chunk,
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--adapter", type=Path, default=Path("/home/libir/Desktop/lor/runs/coding_write_gate_v2/best_adapter.pt"))
    ap.add_argument("--db", type=Path, default=Path("/home/libir/Desktop/lor/runs/coding_write_gate_v2/gate_telemetry.sqlite"))
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu", "mps"])
    ap.add_argument("--tau", type=float, default=0.70)
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.device == "auto":
        if torch.cuda.is_available():
            dev = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"
    else:
        dev = args.device

    print(f"[coding-gate] Loading {args.adapter} on device={dev} (tau={args.tau})...", flush=True)
    engine = GateEngine(args.adapter, device=dev, default_tau=args.tau)
    store = GateStore(args.db)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, store))
    print(f"[coding-gate] Ready at http://{args.host}:{args.port} (db={args.db})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
