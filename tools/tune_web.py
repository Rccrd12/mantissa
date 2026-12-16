"""tools/tune_web.py - Live "Tuning for this PC" screen in Mantissa's window (and browser fallback).

While tools/calibrate.py measures engine settings with the main server closed, this lightweight local HTTP server
shows every step upfront, live per-step progress, baseline vs best tok/s, a dynamic time-remaining estimate, and a
Cancel button that stops safely without touching the previous settings.

In Mantissa for Windows (Mantissa.exe: MANTISSA_APP_READY), writing {"state": "setup", "url": ...} switches the
window straight to this page; when tuning finishes (or is cancelled) and the main server starts again, Mantissa.exe
switches the window back to the app automatically.

    python tools/tune_web.py --demo      preview the live tuning screen in a browser
"""
from __future__ import annotations

import hmac
import json
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "serve" / "web"
POLL_S = 15.0
FONT_TYPES = {".woff2": "font/woff2", ".svg": "image/svg+xml", ".png": "image/png"}

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mantissa — Tuning for this PC</title>
<style>
@font-face{font-family:"Manrope";src:url("/fonts/manrope-latin-wght.woff2") format("woff2");font-weight:200 800;font-display:swap}
:root{
  --bg:#141517; --side:#111214; --card:#1b1d21; --line:#272a30; --line-soft:#202329;
  --text:#f3f4f6; --muted:#949ba6; --dim:#6c737f;
  --orange:#f97316; --orange-soft:rgba(249,115,22,.16);
  --blue:#38bdf8; --blue-bg:rgba(56,189,248,.10); --blue-line:rgba(56,189,248,.32);
  --green:#22c55e; --green-soft:rgba(34,197,94,.16);
  --red:#f87171; --red-bg:rgba(248,113,113,.12); --red-line:rgba(248,113,113,.35);
}
*{box-sizing:border-box}
html,body{height:100%;margin:0;background:var(--bg);color:var(--text);font:400 14px/1.45 "Manrope",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;-webkit-font-smoothing:antialiased}
.shell{display:flex;min-height:100vh}
.side{width:236px;flex:0 0 236px;background:var(--side);border-right:1px solid var(--line-soft);display:flex;flex-direction:column;padding:18px 14px}
.brand{display:flex;align-items:center;gap:10px;padding:4px 8px 18px;font-weight:700;font-size:16px;letter-spacing:-.01em}
.brand svg{width:24px;height:24px;color:var(--text)}
.nav-item{display:flex;align-items:center;gap:10px;padding:9px 12px;border-radius:9px;color:var(--muted);font-size:13.5px;font-weight:500;user-select:none}
.nav-item.is-on{background:#1f2228;color:var(--text)}
.nav-item svg{width:16px;height:16px;opacity:.85}
.side-grow{flex:1}
.chip{display:flex;align-items:center;gap:8px;padding:9px 11px;border-radius:10px;background:#17191d;border:1px solid var(--line-soft);font-size:12.5px;color:var(--muted)}
.chip b{color:var(--text);font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.dot{width:8px;height:8px;border-radius:50%;background:var(--blue);flex:0 0 8px;box-shadow:0 0 0 3px rgba(56,189,248,.18);animation:pulse 1.6s ease-in-out infinite}
.dot.is-ok{background:var(--green);box-shadow:0 0 0 3px rgba(34,197,94,.18);animation:none}
.dot.is-warn{background:var(--orange);box-shadow:0 0 0 3px rgba(249,115,22,.2)}
.dot.is-err{background:var(--red);box-shadow:none;animation:none}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.45;transform:scale(.88)}}

.main{flex:1;display:flex;align-items:center;justify-content:center;padding:28px 32px}
.card{width:100%;max-width:860px;background:var(--card);border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:0 20px 50px rgba(0,0,0,.35)}
.head{padding:24px 26px 18px}
.head-top{display:flex;align-items:flex-start;justify-content:space-between;gap:16px;flex-wrap:wrap}
h1{margin:0;font-size:20px;font-weight:700;letter-spacing:-.015em;line-height:1.25}
.sub{margin:5px 0 0;color:var(--muted);font-size:13.5px}
.head-acts{display:flex;align-items:center;gap:10px;flex-shrink:0}
.status-pill{display:inline-flex;align-items:center;gap:7px;padding:6px 12px;border-radius:999px;background:var(--blue-bg);border:1px solid var(--blue-line);color:#93dcff;font-size:12.5px;font-weight:600;font-variant-numeric:tabular-nums;white-space:nowrap}
.status-pill.is-done{background:var(--green-soft);border-color:rgba(34,197,94,.35);color:#86efac}
.status-pill.is-cancel{background:var(--orange-soft);border-color:rgba(249,115,22,.35);color:#fdba74}
.status-pill.is-err{background:var(--red-bg);border-color:var(--red-line);color:#fca5a5}
.btn{appearance:none;border:1px solid #353942;background:transparent;color:var(--text);font:600 13px/1 "Manrope",sans-serif;padding:9px 14px;border-radius:9px;cursor:pointer;transition:background .15s,border-color .15s,opacity .15s}
.btn:hover:not(:disabled){background:#262931;border-color:#4b515e}
.btn:disabled{opacity:.5;cursor:not-allowed}
.btn--danger:hover:not(:disabled){border-color:var(--red-line);color:#fecaca;background:var(--red-bg)}

.bar{height:6px;border-radius:999px;background:#262930;margin:18px 0 14px;overflow:hidden}
.bar>i{display:block;height:100%;width:0%;background:linear-gradient(90deg,#f97316,#fb923c);border-radius:999px;transition:width .45s cubic-bezier(.2,.8,.2,1)}
.bar.is-indet>i{width:32%!important;animation:slide 1.5s ease-in-out infinite}
@keyframes slide{0%{transform:translateX(-110%)}100%{transform:translateX(340%)}}

.metrics{display:flex;flex-wrap:wrap;gap:9px}
.metric{display:inline-flex;align-items:center;gap:6px;padding:5px 11px;border-radius:999px;background:#16181c;border:1px solid var(--line);font-size:12.5px;color:var(--muted);font-variant-numeric:tabular-nums}
.metric b{color:var(--text);font-weight:600}
.gain{color:var(--green);font-weight:700}

.steps{list-style:none;margin:0;padding:0;border-top:1px solid var(--line-soft)}
.step{display:flex;align-items:center;gap:14px;padding:14px 26px;border-bottom:1px solid var(--line-soft);transition:background .2s}
.step.is-run{background:linear-gradient(90deg,rgba(56,189,248,.10),rgba(56,189,248,.04));border-left:2px solid var(--blue);padding-left:24px}
.step.is-wait{color:var(--muted)}
.step.is-skip{color:var(--dim)}
.ic{width:20px;height:20px;flex:0 0 20px;display:flex;align-items:center;justify-content:center}
.ic-done{width:19px;height:19px;border-radius:50%;background:var(--green);color:#0b140e;display:flex;align-items:center;justify-content:center}
.ic-run{width:18px;height:18px;border-radius:50%;border:2.5px solid var(--blue);background:rgba(56,189,248,.22);box-shadow:0 0 0 4px rgba(56,189,248,.14);animation:pulse 1.6s ease-in-out infinite}
.ic-wait{width:17px;height:17px;border-radius:50%;border:1.8px solid #484e59}
.ic-skip{width:17px;height:17px;border-radius:50%;border:1.8px dashed #3e434d;color:#6c737f;font-size:11px;display:flex;align-items:center;justify-content:center}
.step-body{flex:1;min-width:0}
.step-title{font-size:14px;font-weight:600;line-height:1.35}
.step.is-wait .step-title{font-weight:500;color:#b6bcc6}
.step-detail{margin-top:4px;font-size:12.5px;color:#93dcff}
.subbar{height:4px;border-radius:999px;background:rgba(255,255,255,.08);margin-top:8px;overflow:hidden;max-width:460px}
.subbar>i{display:block;height:100%;width:0%;background:var(--blue);border-radius:999px;transition:width .35s ease}
.subbar.is-indet>i{width:35%!important;animation:slide 1.4s ease-in-out infinite}
.step-right{flex:0 0 auto;text-align:right;font-size:13px;color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
.step-right .pos{color:var(--green);font-weight:600}
.step-right .live{color:var(--text);font-weight:600}
.step-right .eta-sub{display:block;margin-top:2px;font-size:11.5px;color:var(--dim)}
.step.is-run .step-right .eta-sub{color:#93dcff}

.foot{display:flex;align-items:center;gap:10px;padding:14px 26px;background:#17191d;color:var(--muted);font-size:12.5px}
.foot svg{width:15px;height:15px;flex:0 0 15px;opacity:.8}
.err-box{margin:0 26px 16px;padding:11px 14px;border-radius:10px;background:var(--red-bg);border:1px solid var(--red-line);color:#fecaca;font-size:13px}

@media (max-width:820px){.side{display:none}.main{padding:16px}.head,.step,.foot{padding-left:18px;padding-right:18px}}
</style>
</head>
<body>
<div class="shell">
  <aside class="side" aria-hidden="true">
    <div class="brand">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2 3 7v10l9 5 9-5V7l-9-5Z"/><path d="M12 22V12"/><path d="m21 7-9 5-9-5"/></svg>
      <span>Mantissa</span>
    </div>
    <div class="nav-item is-on">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/></svg>
      <span>Models</span>
    </div>
    <div class="nav-item">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 12h4l3-7 4 14 3-7h4"/></svg>
      <span>Monitor</span>
    </div>
    <div class="nav-item">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.08a1.65 1.65 0 0 0 .92-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.08a1.65 1.65 0 0 0 1.51.92H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
      <span>Settings</span>
    </div>
    <div class="side-grow"></div>
    <div class="chip"><i id="side-dot" class="dot"></i><b id="side-label">Tuning…</b></div>
  </aside>

  <main class="main">
    <section class="card" aria-live="polite">
      <div class="head">
        <div class="head-top">
          <div>
            <h1 id="title">Tuning for this PC</h1>
            <p class="sub" id="sub">Testing each option cleanly with no time cutoff. Your chats stay safe.</p>
          </div>
          <div class="head-acts">
            <span class="status-pill" id="pill">Starting…</span>
            <button type="button" class="btn btn--danger" id="cancel-btn">Cancel tuning</button>
          </div>
        </div>
        <div class="bar is-indet" id="bar"><i id="bar-fill"></i></div>
        <div class="metrics" id="metrics">
          <span class="metric">Baseline: <b id="m-base">—</b></span>
          <span class="metric">Best so far: <b id="m-best">—</b> <span class="gain" id="m-gain"></span></span>
          <span class="metric">Elapsed: <b id="m-el">0s</b></span>
        </div>
      </div>

      <div id="err" class="err-box" hidden></div>
      <ul class="steps" id="steps"></ul>

      <div class="foot">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>
        <span id="foot-txt">Cancelling stops safely and keeps your previous settings untouched.</span>
      </div>
    </section>
  </main>
</div>

<script>
const tok = new URLSearchParams(location.search).get("t") || "";
const hdr = tok ? {"X-Tune-Token": tok} : {};
let rev = -1, state = null, tStart = Date.now(), lastElapsed = 0, lastSnapAt = Date.now();

function fmtDur(s) {
  if (s == null || !isFinite(s) || s < 0) return "";
  s = Math.round(s);
  if (s < 60) return s + "s";
  const m = Math.floor(s / 60), r = s % 60;
  return r ? (m + "m " + r + "s") : (m + "m");
}
function fmtEst(s) {
  if (s == null || !isFinite(s) || s <= 0) return "";
  if (s < 60) return Math.max(1, Math.round(s)) + "s";
  return Math.max(1, Math.round(s / 60)) + " min";
}
function fmtEta(s) {
  if (s == null || !isFinite(s) || s <= 0) return "";
  return "~" + fmtEst(s) + " left";
}
function esc(x) {
  return String(x == null ? "" : x).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

function render(s) {
  state = s;
  lastElapsed = Number(s.elapsed_s || 0);
  lastSnapAt = Date.now();
  const model = s.model || "model";
  document.getElementById("title").textContent = "Tuning " + model + " for this PC";
  document.getElementById("side-label").textContent = model + " · " + (
    s.phase === "reloading" || s.phase === "saving" ? "Reloading…" :
    s.phase === "cancelling" || s.phase === "cancelled" ? "Cancelling…" : "Tuning…"
  );
  const dot = document.getElementById("side-dot");
  dot.className = "dot" + (s.phase === "reloading" ? " is-ok" : s.phase === "cancelling" || s.phase === "cancelled" ? " is-warn" : s.phase === "failed" ? " is-err" : "");

  const pill = document.getElementById("pill");
  const btn = document.getElementById("cancel-btn");
  const foot = document.getElementById("foot-txt");
  const bar = document.getElementById("bar");
  const fill = document.getElementById("bar-fill");

  if (s.phase === "cancelling" || s.phase === "cancelled") {
    pill.className = "status-pill is-cancel";
    pill.textContent = s.phase === "cancelled" ? "Cancelled · Reloading…" : "Stopping safely…";
    btn.disabled = true;
    btn.textContent = "Cancelling…";
    foot.textContent = "Stopping the benchmark cleanly. Your previous settings remain untouched.";
  } else if (s.phase === "saving" || s.phase === "reloading") {
    pill.className = "status-pill is-done";
    pill.textContent = "Done · Reloading Mantissa…";
    btn.disabled = true;
    foot.textContent = "Settings saved. Mantissa is reloading and will open automatically.";
  } else if (s.phase === "failed") {
    pill.className = "status-pill is-err";
    pill.textContent = "Did not finish";
    btn.disabled = true;
    foot.textContent = "Previous settings kept. Mantissa is reloading…";
  } else {
    pill.className = "status-pill";
    const eta = fmtEta(s.eta_s);
    pill.textContent = s.step_count > 1
      ? ("Step " + s.step_index + " of " + s.step_count + (eta ? " · " + eta : " · estimating…"))
      : "Preparing engine…";
    btn.disabled = false;
    btn.textContent = "Cancel tuning";
    foot.textContent = "Cancelling stops safely and keeps your previous settings untouched.";
  }

  const pct = Math.max(0, Math.min(100, Math.round((s.frac || 0) * 100)));
  if (s.step_count <= 1 && s.phase === "running") {
    bar.classList.add("is-indet");
  } else {
    bar.classList.remove("is-indet");
    fill.style.width = (s.phase === "reloading" || s.phase === "saving" ? 100 : Math.max(4, pct)) + "%";
  }

  document.getElementById("m-base").textContent = s.baseline_tok_s ? (s.baseline_tok_s.toFixed(1) + " tok/s") : "—";
  document.getElementById("m-best").textContent = s.best_tok_s ? (s.best_tok_s.toFixed(1) + " tok/s") : "—";
  const g = Number(s.best_gain || 1);
  document.getElementById("m-gain").textContent = g > 1.004 ? ("+" + ((g - 1) * 100).toFixed(1) + "%") : "";
  document.getElementById("m-el").textContent = fmtDur(lastElapsed);

  const errEl = document.getElementById("err");
  if (s.error) { errEl.hidden = false; errEl.textContent = s.error; } else { errEl.hidden = true; }

  const ul = document.getElementById("steps");
  ul.innerHTML = (s.steps || []).map(st => {
    const cls = "step is-" + st.state;
    const ic = st.state === "done"
      ? '<span class="ic-done"><svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg></span>'
      : st.state === "run" ? '<span class="ic-run"></span>'
      : st.state === "skip" ? '<span class="ic-skip">–</span>'
      : '<span class="ic-wait"></span>';
    let detail = "";
    if (st.state === "run") {
      const subPct = st.sub_frac == null ? null : Math.max(4, Math.min(100, Math.round(st.sub_frac * 100)));
      detail = (st.detail ? '<div class="step-detail">' + esc(st.detail) + '</div>' : "") +
        '<div class="subbar' + (subPct == null ? ' is-indet' : '') + '"><i style="width:' + (subPct == null ? 35 : subPct) + '%"></i></div>';
    }
    let right = "";
    if (st.state === "done") {
      const parts = [];
      if (st.result) parts.push(st.positive ? '<span class="pos">' + esc(st.result) + '</span>' : esc(st.result));
      if (st.elapsed_s != null) parts.push(fmtDur(st.elapsed_s));
      right = parts.join(" · ");
    } else if (st.state === "run") {
      const top = s.current_tok_s ? ('<span class="live">' + s.current_tok_s.toFixed(1) + ' tok/s</span>') : "Running…";
      const sub = st.rem_s != null && st.rem_s > 0
        ? ('<span class="eta-sub" data-countdown="' + st.rem_s + '" data-kind="left">~' + fmtEst(st.rem_s) + ' left</span>') : "";
      right = top + sub;
    } else if (st.state === "skip") {
      right = esc(st.result || "Skipped");
    } else {
      const dur = st.est_s != null && st.est_s > 0 ? ("~" + fmtEst(st.est_s)) : "";
      const fin = st.ends_in_s != null && st.ends_in_s > 0
        ? ('<span class="eta-sub" data-countdown="' + st.ends_in_s + '" data-kind="ends">ends in ~' + fmtEst(st.ends_in_s) + '</span>') : "";
      right = dur + fin;
    }
    return '<li class="' + cls + '"><span class="ic">' + ic + '</span><div class="step-body"><div class="step-title">' +
      esc(st.label) + '</div>' + detail + '</div><div class="step-right">' + right + '</div></li>';
  }).join("");
}

document.getElementById("cancel-btn").addEventListener("click", async () => {
  const btn = document.getElementById("cancel-btn");
  btn.disabled = true;
  btn.textContent = "Cancelling…";
  try { await fetch("/api/cancel", {method: "POST", headers: {"Content-Type": "application/json", ...hdr}, body: "{}"}); } catch (e) {}
});

setInterval(() => {
  if (!state || !["running", "cancelling"].includes(state.phase)) return;
  const dt = (Date.now() - lastSnapAt) / 1000;
  document.getElementById("m-el").textContent = fmtDur(lastElapsed + dt);
  if (state.phase !== "running") return;
  document.querySelectorAll("[data-countdown]").forEach(el => {
    const base = Number(el.getAttribute("data-countdown") || 0);
    if (!base) return;
    const rem = Math.max(1, Math.round(base - dt));
    el.textContent = el.getAttribute("data-kind") === "left"
      ? ("~" + fmtEst(rem) + " left")
      : ("ends in ~" + fmtEst(rem));
  });
}, 1000);

async function poll() {
  try {
    const r = await fetch("/api/state?rev=" + rev, {headers: hdr, cache: "no-store"});
    if (r.ok) {
      const s = await r.json();
      rev = s.rev;
      render(s);
      if (s.server_url && (s.phase === "reloading" || s.phase === "cancelled" || s.phase === "failed")) {
        watchServer(s.server_url);
        return;
      }
    }
  } catch (e) {
    if (state && state.server_url) { watchServer(state.server_url); return; }
  }
  setTimeout(poll, 350);
}

async function watchServer(url) {
  for (let i = 0; i < 300; i++) {
    await new Promise(ok => setTimeout(ok, 1500));
    try {
      const r = await fetch(url.replace(/\/$/, "") + "/health", {cache: "no-store"});
      if (r.ok) { location.href = url; return; }
    } catch (e) {}
  }
}

poll();
</script>
</body>
</html>
"""


def _write_ready(path: str | None, note: dict) -> None:
    if not path:
        return
    data = json.dumps(note)
    tmp = f"{path}.{os.getpid()}.tmp"
    for _ in range(10):
        try:
            Path(tmp).write_text(data, encoding="utf-8")
            os.replace(tmp, path)
            return
        except OSError:
            time.sleep(0.05)
    try:
        Path(path).write_text(data, encoding="utf-8")
    except OSError:
        pass


class TuneBoard:
    """Thread-safe live state for the Tuning UI (pushed by calibrate.py's on_progress callback)."""

    def __init__(self, model: str, quant: str = "", server_url: str = ""):
        self.cv = threading.Condition()
        self.rev = 0
        self.cancel = threading.Event()
        self.app_quit = threading.Event()
        self.state = {
            "rev": 0, "model": model, "quant": quant, "server_url": server_url,
            "phase": "running", "step_index": 1, "step_count": 1, "frac": 0.0,
            "elapsed_s": 0.0, "eta_s": None, "baseline_tok_s": None, "best_tok_s": None,
            "best_gain": 1.0, "best_label": None, "current_tok_s": None, "error": None,
            "steps": [{"id": "prep", "label": "Prepare engine for tuning", "state": "run",
                       "detail": "Loading the model…", "sub_frac": None, "result": None,
                       "elapsed_s": None, "est_s": None, "positive": False}],
        }

    def update(self, snap: dict) -> None:
        with self.cv:
            if self.cancel.is_set() and snap.get("phase") == "running":
                snap = {**snap, "phase": "cancelling"}
            self.state.update(snap)
            self.rev += 1
            self.state["rev"] = self.rev
            self.cv.notify_all()

    def set_phase(self, phase: str, error: str | None = None) -> None:
        with self.cv:
            self.state["phase"] = phase
            if error is not None:
                self.state["error"] = error
            if phase in ("reloading", "saving"):
                for st in self.state.get("steps") or []:
                    if st["id"] == "save":
                        st["state"] = "run" if phase == "saving" else "done"
                        st["detail"] = "Reloading Mantissa…" if phase == "saving" else None
                        if phase == "reloading":
                            st["result"] = "Done"
            self.rev += 1
            self.state["rev"] = self.rev
            self.cv.notify_all()

    def request_cancel(self, quit_app: bool = False) -> None:
        with self.cv:
            self.cancel.set()
            if quit_app:
                self.app_quit.set()
            if self.state["phase"] == "running":
                self.state["phase"] = "cancelling"
            self.rev += 1
            self.state["rev"] = self.rev
            self.cv.notify_all()

    def snapshot(self, since: int = -1, wait_s: float = POLL_S) -> dict:
        with self.cv:
            if self.rev <= since:
                self.cv.wait(timeout=wait_s)
            return dict(self.state)


class TuneServer:
    """Tiny local HTTP server serving the live Tuning page to Mantissa.exe (or a browser)."""

    def __init__(self, board: TuneBoard, ready_path: str | None = None, app_token: str = ""):
        self.board = board
        self.ready_path = ready_path
        self.app_token = app_token
        self.token = secrets.token_urlsafe(18)
        self.httpd: ThreadingHTTPServer | None = None
        self.url: str = ""

    def start(self) -> str:
        board, token, app_token = self.board, self.token, self.app_token

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def _send(self, code: int, ctype: str, body: bytes):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _local_host(self) -> bool:
                h = (self.headers.get("Host") or "").split(":", 1)[0].lower()
                return h in ("127.0.0.1", "localhost", "[::1]")

            def _authed(self) -> bool:
                got = self.headers.get("X-Tune-Token") or ""
                return bool(got) and hmac.compare_digest(token.encode(), got.encode())

            def do_GET(self):
                if not self._local_host():
                    self._send(403, "text/plain", b"forbidden")
                    return
                u = urlparse(self.path)
                if u.path == "/health":
                    self._send(200, "application/json", b'{"status":"tuning"}')
                    return
                if u.path == "/":
                    self._send(200, "text/html; charset=utf-8", HTML.encode("utf-8"))
                    return
                if u.path.startswith("/fonts/"):
                    name = u.path[len("/fonts/"):]
                    ext = Path(name).suffix.lower()
                    p = WEB / "fonts" / name
                    if "/" in name or "\\" in name or ext not in FONT_TYPES or not p.is_file():
                        self._send(404, "text/plain", b"not found")
                        return
                    self._send(200, FONT_TYPES[ext], p.read_bytes())
                    return
                if u.path == "/api/state":
                    if not self._authed():
                        self._send(403, "application/json", b'{"error":"forbidden"}')
                        return
                    q = parse_qs(u.query)
                    try:
                        since = int((q.get("rev") or ["-1"])[0])
                    except ValueError:
                        since = -1
                    snap = board.snapshot(since=since)
                    self._send(200, "application/json", json.dumps(snap).encode("utf-8"))
                    return
                self._send(404, "text/plain", b"not found")

            def do_POST(self):
                if not self._local_host():
                    self._send(403, "text/plain", b"forbidden")
                    return
                length = int(self.headers.get("Content-Length") or 0)
                if length > 0:
                    self.rfile.read(min(length, 65536))
                u = urlparse(self.path)
                if u.path == "/api/cancel":
                    if not self._authed():
                        self._send(403, "application/json", b'{"error":"forbidden"}')
                        return
                    board.request_cancel(quit_app=False)
                    self._send(200, "application/json", b'{"cancelling":true}')
                    return
                if u.path == "/api/app/quit":
                    got = self.headers.get("X-Mantissa-App") or ""
                    if len(app_token) < 16 or not hmac.compare_digest(app_token.encode(), got.encode()):
                        self._send(403, "application/json", b'{"error":"forbidden"}')
                        return
                    board.request_cancel(quit_app=True)
                    self._send(200, "application/json", b'{"stopping":true}')
                    return
                self._send(404, "text/plain", b"not found")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{port}/?t={self.token}"
        threading.Thread(target=self.httpd.serve_forever, name="tune-web", daemon=True).start()
        _write_ready(self.ready_path, {"state": "setup", "url": self.url, "pid": os.getpid()})
        return self.url

    def stop(self) -> None:
        if self.httpd is not None:
            try:
                self.httpd.shutdown()
                self.httpd.server_close()
            except OSError:
                pass
            self.httpd = None


def run_live(cfg_path: Path, calibrate_fn, ready_path: str | None = None, app_token: str = "",
             server_url: str = "") -> tuple[bool, bool]:
    """Run `calibrate_fn(cfg_path, on_progress=..., cancel=..., budget_s=None)` with the live Tuning UI.
    Returns (succeeded_or_done, app_quit_requested)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import mantissa_quants as Q
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        cfg = {}
    inst = cfg.get("installer") or {}
    model = str(inst.get("shown") or Q.qwen_model(Q.config_key(cfg)) if Q.family_of(cfg) == "qwen"
                else inst.get("shown") or cfg.get("model_name") or cfg_path.stem)
    quant = str(Q.config_label(cfg) or "")
    board = TuneBoard(model=model, quant=quant, server_url=server_url)
    srv = TuneServer(board, ready_path=ready_path, app_token=app_token)
    url = srv.start()
    print(f"  Live tuning screen: {url}", flush=True)
    ok = False
    try:
        ok = bool(calibrate_fn(cfg_path, on_progress=board.update, cancel=board.cancel, budget_s=None))
        if board.cancel.is_set():
            board.set_phase("cancelled")
        elif ok:
            board.set_phase("reloading")
        else:
            board.set_phase("failed", error="Tuning did not finish; previous settings kept.")
    except Exception as e:  # noqa: BLE001
        board.set_phase("failed", error=str(e)[:300])
    # Give the page a brief beat to render the final state before shutting down (Mantissa.exe switches once server listens)
    time.sleep(0.8)
    srv.stop()
    return ok, board.app_quit.is_set()


def _demo():
    import webbrowser
    board = TuneBoard("Qwen3.8-Flash-Next", "ISTA-DASLab GSQ-RCO IQ2_XS")
    srv = TuneServer(board)
    url = srv.start()
    print(f"Demo live tuning screen: {url}", flush=True)
    webbrowser.open(url)
    steps = [
        {"id": "prep", "label": "Prepare engine for tuning", "state": "done", "detail": None, "sub_frac": None, "result": "Done", "elapsed_s": 12, "est_s": None, "positive": False},
        {"id": "baseline", "label": "Measure baseline (defaults)", "state": "done", "detail": None, "sub_frac": None, "result": "16.1 tok/s", "elapsed_s": 38, "est_s": None, "positive": False},
        {"id": "knob_pcie", "label": "Test PCIe share (0 / 0.35 / 0.55 / 0.75)", "state": "done", "detail": None, "sub_frac": None, "result": "Best: 0.75 (+8.0%)", "elapsed_s": 84, "est_s": None, "positive": True},
        {"id": "knob_floor", "label": "Test draft floor (0.3 / 0.7)", "state": "run", "detail": "Testing 0.3 — pass 2 of 2…", "sub_frac": 0.65, "result": None, "elapsed_s": None, "est_s": None, "positive": False},
        {"id": "confirm", "label": "Confirm winner vs defaults (3 rounds)", "state": "wait", "detail": None, "sub_frac": None, "result": None, "elapsed_s": None, "est_s": 75, "positive": False},
        {"id": "save", "label": "Save fastest settings & reload model", "state": "wait", "detail": None, "sub_frac": None, "result": None, "elapsed_s": None, "est_s": 35, "positive": False},
    ]
    board.update({"phase": "running", "step_index": 4, "step_count": 6, "frac": 0.62, "elapsed_s": 192, "eta_s": 120,
                  "baseline_tok_s": 16.1, "best_tok_s": 17.4, "best_gain": 1.08, "current_tok_s": 17.3, "steps": steps})
    try:
        while not board.cancel.is_set():
            time.sleep(0.5)
        board.set_phase("cancelled")
        time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()


if __name__ == "__main__":
    if "--demo" in sys.argv:
        _demo()
