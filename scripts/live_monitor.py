"""Live Colab Training Monitor Dashboard for Qwen3-8B DCM (Stage 1 & Stage 2).

Runs a lightweight local web server (default http://localhost:8765) that polls
the active Colab session (`dcm-8b`) every 15 seconds and renders live progress,
GPU/VRAM stats, Loss & Accuracy charts, periodic Eval tables, and log tail.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

COLAB_BIN = "/home/libir/.local/bin/colab"

REMOTE_SNIPPET = r"""
import json, os, subprocess, glob

def run(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""

gpu_raw = run("nvidia-smi --query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader,nounits")
gpu = {}
if gpu_raw:
    parts = [p.strip() for p in gpu_raw.split(",")]
    if len(parts) >= 7:
        gpu = {
            "name": parts[0],
            "util_gpu": float(parts[1]),
            "util_mem": float(parts[2]),
            "mem_used_mib": float(parts[3]),
            "mem_total_mib": float(parts[4]),
            "power_w": float(parts[5]),
            "temp_c": float(parts[6]),
        }

ps_s1 = run("ps aux | grep train_stage2_kvbank.py | grep -v grep")
ps_s2 = run("ps aux | grep train_stage3a.py | grep -v grep")
active_stage = "stage2" if ps_s2 else ("stage1" if ps_s1 else "idle")

def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows

s1_metrics = read_jsonl("/content/runs/qwen8b_stage1/metrics.jsonl")
s2_metrics = read_jsonl("/content/runs/qwen8b_stage2_s3a/metrics.jsonl")

log_path = "/content/stage2.log" if (active_stage == "stage2" or (active_stage == "idle" and os.path.exists("/content/stage2.log"))) else "/content/stage1.log"
log_tail = ""
if os.path.exists(log_path):
    with open(log_path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
        log_tail = "".join(lines[-80:])

ckpts = []
for p in sorted(glob.glob("/content/runs/qwen8b_*/*.pt")):
    st = os.stat(p)
    ckpts.append({"path": p, "mb": round(st.st_size / (1024 * 1024), 1), "mtime": int(st.st_mtime)})

print("__MONITOR_JSON__" + json.dumps({
    "ts": time.time() if "time" in globals() else 0,
    "active_stage": active_stage,
    "gpu": gpu,
    "s1_metrics": s1_metrics,
    "s2_metrics": s2_metrics,
    "log_path": log_path,
    "log_tail": log_tail,
    "ckpts": ckpts,
}))
""".strip()

# Inject `import time` cleanly
REMOTE_SNIPPET = "import time\n" + REMOTE_SNIPPET


class MonitorState:
    def __init__(self, session: str, poll_interval: int) -> None:
        self.session = session
        self.poll_interval = poll_interval
        self.lock = threading.Lock()
        self.data: dict[str, Any] = {
            "status": "starting",
            "session": session,
            "last_fetch": None,
            "error": None,
            "active_stage": "unknown",
            "gpu": {},
            "s1_metrics": [],
            "s2_metrics": [],
            "log_tail": "Colab oturumundan veri bekleniyor...",
            "ckpts": [],
            "cu_balance": None,
            "cu_rate": None,
        }
        self._last_usage_fetch = 0.0

    def fetch_once(self) -> None:
        try:
            proc = subprocess.run(
                [COLAB_BIN, "exec", "-s", self.session, "--timeout", "35"],
                input=REMOTE_SNIPPET,
                text=True,
                capture_output=True,
                timeout=45,
            )
            marker = "__MONITOR_JSON__"
            payload = None
            for line in proc.stdout.splitlines():
                if marker in line:
                    payload = json.loads(line.split(marker, 1)[1])
                    break
            if payload is None:
                err = (proc.stderr or proc.stdout or "Boş yanıt")[-400:]
                with self.lock:
                    self.data["error"] = f"Poll hatası: {err}"
                    self.data["last_fetch"] = time.strftime("%H:%M:%S")
                return

            now = time.time()
            cu_bal, cu_rate = None, None
            if now - self._last_usage_fetch > 180:
                try:
                    uproc = subprocess.run(
                        [COLAB_BIN, "usage"], text=True, capture_output=True, timeout=20
                    )
                    for ul in uproc.stdout.splitlines():
                        if "Current balance:" in ul:
                            cu_bal = ul.split("Current balance:", 1)[1].strip()
                        elif "Usage rate:" in ul:
                            cu_rate = ul.split("Usage rate:", 1)[1].strip()
                    self._last_usage_fetch = now
                except Exception:
                    pass

            with self.lock:
                self.data.update(payload)
                self.data["status"] = "ok"
                self.data["error"] = None
                self.data["last_fetch"] = time.strftime("%H:%M:%S")
                if cu_bal is not None:
                    self.data["cu_balance"] = cu_bal
                if cu_rate is not None:
                    self.data["cu_rate"] = cu_rate
        except Exception as exc:
            with self.lock:
                self.data["error"] = str(exc)
                self.data["last_fetch"] = time.strftime("%H:%M:%S")

    def loop(self) -> None:
        while True:
            self.fetch_once()
            time.sleep(self.poll_interval)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LorLLM • Qwen3-8B DCM Canlı Eğitim Paneli</title>
<style>
  :root {
    --bg: #0b1020; --card: #121a2f; --border: #23304f;
    --text: #e6edf7; --muted: #8ea0be; --accent: #38bdf8;
    --green: #34d399; --amber: #fbbf24; --red: #f87171; --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 20px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  .wrap { max-width: 1320px; margin: 0 auto; }
  .header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 18px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
  }
  .title { font-size: 22px; font-weight: 700; letter-spacing: -0.3px; }
  .subtitle { font-size: 13px; color: var(--muted); margin-top: 3px; }
  .badge {
    display: inline-flex; align-items: center; gap: 7px; padding: 6px 12px;
    border-radius: 999px; font-size: 13px; font-weight: 600; background: #162440; border: 1px solid var(--border);
  }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot.idle { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
  .dot.err { background: var(--red); box-shadow: 0 0 8px var(--red); }
  .btn {
    background: #1d4ed8; color: #fff; border: none; padding: 7px 14px; border-radius: 8px;
    cursor: pointer; font-weight: 600; font-size: 13px;
  }
  .btn:hover { background: #2563eb; }
  .progress-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; margin-bottom: 16px;
  }
  .prog-top { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
  .bar-bg { width: 100%; height: 12px; background: #1c2744; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, #38bdf8, #34d399); transition: width 0.5s ease; }
  .grid4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 16px; }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; margin-bottom: 16px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 15px 17px;
  }
  .kpi-label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }
  .kpi-val { font-size: 28px; font-weight: 700; margin-top: 6px; }
  .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .chart-title { font-size: 14px; font-weight: 600; margin-bottom: 8px; display: flex; justify-content: space-between; }
  svg { width: 100%; height: 220px; display: block; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 8px 10px; text-align: right; border-bottom: 1px solid #1e2a45; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 12px; }
  pre {
    margin: 0; background: #070b15; border: 1px solid #1c2640; border-radius: 8px;
    padding: 12px; font-size: 12px; line-height: 1.45; color: #cbd5e1;
    max-height: 320px; overflow: auto; white-space: pre-wrap; word-break: break-word;
  }
  .errbox {
    background: rgba(248, 113, 113, 0.12); border: 1px solid var(--red); color: #fecaca;
    padding: 10px 14px; border-radius: 10px; margin-bottom: 14px; font-size: 13px; display: none;
  }
  .legend { display: flex; gap: 12px; font-size: 12px; color: var(--muted); }
  .lg-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <div class="title">LorLLM • Qwen3-8B DCM Canlı Eğitim Paneli</div>
      <div class="subtitle" id="subMeta">Colab oturumu: dcm-8b • Sabit Bellek: 10.125 MiB (18 katman, 720 slot)</div>
    </div>
    <div style="display:flex; gap:10px; align-items:center;">
      <span class="badge"><span class="dot" id="statusDot"></span><span id="statusText">Bağlanıyor...</span></span>
      <span class="badge" style="color:var(--muted); font-weight:500;" id="countdownBadge">Yenileme: 15 sn</span>
      <button class="btn" onclick="refreshNow()">Şimdi Yenile</button>
    </div>
  </div>

  <div class="errbox" id="errBox"></div>

  <div class="progress-card">
    <div class="prog-top">
      <div><strong id="stageLabel">Stage 1: Qwen3-8B KV Hizalama</strong> • <span id="stepText">Adım 0 / 800</span></div>
      <div style="font-size:13px; color:var(--muted);" id="etaText">Hız: -- sn/adım • Kalan: --</div>
    </div>
    <div class="bar-bg"><div class="bar-fill" id="progBar" style="width:0%"></div></div>
  </div>

  <div class="grid4">
    <div class="card">
      <div class="kpi-label">Toplam Kayıp (Loss)</div>
      <div class="kpi-val" id="kpiLoss">--</div>
      <div class="kpi-sub" id="kpiLossSub">KD: -- • LM: -- • FPR: --</div>
    </div>
    <div class="card">
      <div class="kpi-label">Token Doğruluğu</div>
      <div class="kpi-val" style="color:var(--green)" id="kpiAcc">--</div>
      <div class="kpi-sub" id="kpiAccSub">Adım 0 referans: N1 %26.2</div>
    </div>
    <div class="card">
      <div class="kpi-label">Colab A100 GPU</div>
      <div class="kpi-val" style="color:var(--accent)" id="kpiGpu">--</div>
      <div class="kpi-sub" id="kpiGpuSub">VRAM: -- • Güç: --</div>
    </div>
    <div class="card">
      <div class="kpi-label">En İyi Eval & Bakiye</div>
      <div class="kpi-val" style="color:var(--purple)" id="kpiBest">--</div>
      <div class="kpi-sub" id="kpiCuSub">Colab bakiye: --</div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="chart-title">
        <span>Kayıp (Loss) Eğrisi</span>
        <div class="legend">
          <span><i class="lg-dot" style="background:#38bdf8"></i>Total</span>
          <span><i class="lg-dot" style="background:#a78bfa"></i>LM</span>
          <span><i class="lg-dot" style="background:#fbbf24"></i>KD</span>
        </div>
      </div>
      <svg id="lossChart" viewBox="0 0 560 220"></svg>
    </div>
    <div class="card">
      <div class="chart-title">
        <span>Token Doğruluğu (tok_acc %)</span>
        <div class="legend"><span><i class="lg-dot" style="background:#34d399"></i>Eğitim Doğruluğu</span></div>
      </div>
      <svg id="accChart" viewBox="0 0 560 220"></svg>
    </div>
  </div>

  <div class="card" style="margin-bottom:16px;">
    <div class="chart-title">
      <span>Ara Değerlendirme (Validation Eval) Sonuçları</span>
      <span style="font-size:12px; color:var(--muted)" id="ckptText">Checkpoint: --</span>
    </div>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Adım</th><th>Score</th><th>N1 F1</th><th>N2 F1</th><th>N4 F1</th><th>N8 F1</th><th>Upd New</th><th>StaleEM</th><th>Inv F1</th><th>Bellek</th>
          </tr>
        </thead>
        <tbody id="evalBody"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="chart-title">
      <span id="logTitle">Canlı Terminal Logu</span>
      <span style="font-size:12px; color:var(--muted)" id="lastFetchText">Son güncelleme: --</span>
    </div>
    <pre id="logPre">Yükleniyor...</pre>
  </div>
</div>

<script>
const STEP0_REF = {
  step: 0, score: 29.5, n1: 26.2, n2: 14.9, n4: 21.5, n8: 18.6,
  upd: 0.0, stale: 0.0, inv: 8.3, mib: 10.125, ref: true
};

function drawChart(svgId, seriesList, unit="") {
  const svg = document.getElementById(svgId);
  const W = 560, H = 220, padL = 44, padR = 14, padT = 14, padB = 28;
  const allPts = seriesList.flatMap(s => s.pts);
  if (!allPts.length) {
    svg.innerHTML = `<text x="280" y="115" fill="#8ea0be" text-anchor="middle" font-size="13">İlk adım logu (Adım 10) bekleniyor...</text>`;
    return;
  }
  const xs = allPts.map(p => p[0]);
  const ys = allPts.map(p => p[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs, minX + 1);
  let minY = Math.min(...ys), maxY = Math.max(...ys);
  if (maxY - minY < 1e-4) { minY -= 1; maxY += 1; }
  const marginY = (maxY - minY) * 0.1;
  minY = Math.max(0, minY - marginY);
  maxY = maxY + marginY;

  const sx = x => padL + ((x - minX) / (maxX - minX)) * (W - padL - padR);
  const sy = y => H - padB - ((y - minY) / (maxY - minY)) * (H - padT - padB);

  let html = "";
  for (let i = 0; i <= 4; i++) {
    const yv = minY + (i / 4) * (maxY - minY);
    const yp = sy(yv);
    html += `<line x1="${padL}" y1="${yp}" x2="${W-padR}" y2="${yp}" stroke="#1e2a45" stroke-width="1"/>`;
    html += `<text x="${padL-6}" y="${yp+4}" fill="#8ea0be" font-size="11" text-anchor="end">${yv.toFixed(1)}${unit}</text>`;
  }
  for (const s of seriesList) {
    if (!s.pts.length) continue;
    const d = s.pts.map((p, idx) => `${idx===0?"M":"L"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ");
    html += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.4" stroke-linejoin="round"/>`;
    const last = s.pts[s.pts.length - 1];
    html += `<circle cx="${sx(last[0]).toFixed(1)}" cy="${sy(last[1]).toFixed(1)}" r="3.8" fill="${s.color}"/>`;
  }
  html += `<text x="${padL}" y="${H-6}" fill="#8ea0be" font-size="11">Adım ${minX}</text>`;
  html += `<text x="${W-padR}" y="${H-6}" fill="#8ea0be" font-size="11" text-anchor="end">Adım ${maxX}</text>`;
  svg.innerHTML = html;
}

async function fetchData(force=false) {
  try {
    const res = await fetch((force ? "/api/status?force=1&t=" : "/api/status?t=") + Date.now(), { cache: "no-store" });
    const d = await res.json();
    render(d);
  } catch (e) {
    document.getElementById("errBox").style.display = "block";
    document.getElementById("errBox").textContent = "Sunucu bağlantı hatası: " + e;
  }
}

function render(d) {
  const errBox = document.getElementById("errBox");
  if (d.error) { errBox.style.display = "block"; errBox.textContent = d.error; }
  else { errBox.style.display = "none"; }

  const dot = document.getElementById("statusDot");
  const stTxt = document.getElementById("statusText");
  if (d.active_stage === "stage1") { dot.className = "dot"; stTxt.textContent = "CANLI • Stage 1 Çalışıyor"; }
  else if (d.active_stage === "stage2") { dot.className = "dot"; stTxt.textContent = "CANLI • Stage 2 Çalışıyor"; }
  else { dot.className = "dot idle"; stTxt.textContent = "Beklemede / Tamamlandı"; }

  const s1 = d.s1_metrics || [];
  const trainRows = s1.filter(r => r.event === "train" || (r.loss !== undefined && r.event !== "eval"));
  const evalRows = s1.filter(r => r.event === "eval");
  const maxSteps = 800;

  if (trainRows.length) {
    const last = trainRows[trainRows.length - 1];
    const pct = Math.min(100, (last.step / maxSteps) * 100);
    document.getElementById("stepText").textContent = `Adım ${last.step} / ${maxSteps} (%${pct.toFixed(1)})`;
    document.getElementById("progBar").style.width = pct.toFixed(1) + "%";
    const sps = last.sec_per_step || 0;
    const remMin = Math.round(((maxSteps - last.step) * sps) / 60);
    document.getElementById("etaText").textContent = `Hız: ${sps.toFixed(2)} sn/adım • Tahmini Kalan: ~${remMin} dk`;

    document.getElementById("kpiLoss").textContent = last.loss.toFixed(2);
    document.getElementById("kpiLossSub").textContent = `KD: ${(last.kd||0).toFixed(2)} • LM: ${(last.lm||0).toFixed(2)} • FPR: ${(last.fp_rate_pct||0).toFixed(2)}%`;
    document.getElementById("kpiAcc").textContent = `%${(last.tok_acc||0).toFixed(1)}`;
    document.getElementById("kpiAccSub").textContent = `Grad norm: ${(last.grad_norm||0).toFixed(2)} • Temp: ${(last.sel_temp||0).toFixed(3)}`;
  } else {
    document.getElementById("stepText").textContent = `Adım 0 / ${maxSteps} (Kalibrasyon / İlk 10 adım çalışıyor)`;
    document.getElementById("etaText").textContent = "İlk hız ölçümü Adım 10'da gelecek (~2 dk)";
  }

  const g = d.gpu || {};
  if (g.name) {
    document.getElementById("kpiGpu").textContent = `%${g.util_gpu.toFixed(0)} GPU`;
    document.getElementById("kpiGpuSub").textContent = `VRAM: ${(g.mem_used_mib/1024).toFixed(1)} / ${(g.mem_total_mib/1024).toFixed(1)} GB • ${g.power_w.toFixed(0)}W • ${g.temp_c.toFixed(0)}°C`;
  }

  const allEvals = [STEP0_REF, ...evalRows.map(e => ({
    step: e.step, score: e.score, n1: e.n1?.dcm_f1 ?? 0, n2: e.multi?.n2?.f1 ?? 0,
    n4: e.multi?.n4?.f1 ?? 0, n8: e.multi?.n8?.f1 ?? 0, upd: e.update?.new_f1 ?? 0,
    stale: e.update?.stale_em ?? 0, inv: e.invented?.f1 ?? 0, mib: e.persistent_mib ?? 10.125, ref: false
  }))];
  const bestEv = allEvals.reduce((a, b) => (b.score > a.score ? b : a), STEP0_REF);
  document.getElementById("kpiBest").textContent = `Skor ${bestEv.score.toFixed(1)}`;
  document.getElementById("kpiCuSub").textContent = d.cu_balance ? `Bakiye: ${d.cu_balance} (${d.cu_rate || ""})` : "Adım 0 referans: 29.5";

  document.getElementById("evalBody").innerHTML = allEvals.map(r => `
    <tr style="${r.ref ? 'color:var(--muted)' : ''}">
      <td>${r.step}${r.ref ? ' (ref)' : ''}</td>
      <td><strong>${r.score.toFixed(1)}</strong></td>
      <td>${r.n1.toFixed(1)}%</td>
      <td>${r.n2.toFixed(1)}%</td>
      <td>${r.n4.toFixed(1)}%</td>
      <td>${r.n8.toFixed(1)}%</td>
      <td>${r.upd.toFixed(1)}%</td>
      <td>${r.stale.toFixed(1)}%</td>
      <td>${r.inv.toFixed(1)}%</td>
      <td>${r.mib.toFixed(3)} MiB</td>
    </tr>
  `).join("");

  drawChart("lossChart", [
    { color: "#38bdf8", pts: trainRows.map(r => [r.step, r.loss]) },
    { color: "#a78bfa", pts: trainRows.map(r => [r.step, r.lm ?? 0]) },
    { color: "#fbbf24", pts: trainRows.map(r => [r.step, r.kd ?? 0]) },
  ]);
  drawChart("accChart", [
    { color: "#34d399", pts: trainRows.map(r => [r.step, r.tok_acc ?? 0]) },
  ], "%");

  const ck = (d.ckpts || []).map(c => `${c.path.split('/').pop()} (${c.mb}MB)`).join(", ");
  document.getElementById("ckptText").textContent = ck ? `Kaydedilenler: ${ck}` : "Henüz checkpoint yok (ilk eval Adım 200)";
  document.getElementById("logTitle").textContent = `Canlı Log (${d.log_path || '/content/stage1.log'})`;
  const logEl = document.getElementById("logPre");
  logEl.textContent = d.log_tail || "";
  logEl.scrollTop = logEl.scrollHeight;
  document.getElementById("lastFetchText").textContent = `Son güncelleme: ${d.last_fetch || '--'} (her 15 sn otomatik)`;
}

const REFRESH_SEC = 15;
let secsLeft = REFRESH_SEC;

async function tickRefresh(force=false) {
  secsLeft = REFRESH_SEC;
  document.getElementById("countdownBadge").textContent = "Güncelleniyor...";
  await fetchData(force);
  document.getElementById("countdownBadge").textContent = `Sonraki yenileme: ${secsLeft} sn`;
}

function refreshNow() { tickRefresh(true); }

tickRefresh(false);
setInterval(() => {
  secsLeft -= 1;
  if (secsLeft <= 0) {
    tickRefresh(false);
  } else {
    document.getElementById("countdownBadge").textContent = `Sonraki yenileme: ${secsLeft} sn`;
  }
}, 1000);
</script>
</body>
</html>
"""


def make_handler(state: MonitorState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/api/status"):
                if "force=1" in self.path:
                    state.fetch_once()
                with state.lock:
                    body = json.dumps(state.data).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Colab training monitor web UI")
    parser.add_argument("--session", default="dcm-8b")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--poll", type=int, default=15)
    args = parser.parse_args()

    state = MonitorState(session=args.session, poll_interval=args.poll)
    state.fetch_once()
    t = threading.Thread(target=state.loop, daemon=True)
    t.start()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    print(f"[LiveMonitor] Serving http://127.0.0.1:{args.port} (polling Colab '{args.session}' every {args.poll}s)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
