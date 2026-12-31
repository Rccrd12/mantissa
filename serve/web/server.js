// serve/web/server.js - what the page asks the server: its health (the model, its defaults), the live metrics every
// second, the MCP servers, the context size and port (each a restart), the update, the shared settings and the report.
import {api, ctxfmt, esc, fmt, headers, nameOf, signInAgain} from "./lib.js";
import {DEFAULTS, P, PENALTIES, S, THINKING, confirmDialog, emit, levelFor, loadPrefs, modelId, newModelCheck, reloadHere,
        setFamily, syncRecommendedPreset, toast} from "./state.js";

// ------------------------------------------------------------------ health: the model and its recommended settings
let onHealth = () => {};
export const whenHealth = (f) => { onHealth = f; };
export async function loadHealth() {
  try {
    const r = await fetch("health");
    if (await signInAgain(r)) return;
    const h = await r.json();
    S.health = h;
    // the server's recommended settings for this model (its run config) replace the built-in defaults, and are what the
    // chat uses until its user picks settings of their own
    const d = h.defaults || {};
    setFamily(h.model, h.thinking_levels);         // (its thinking levels: from the server's template, else its family)
    const eff = levelFor(d.reasoning_effort);
    if (eff) DEFAULTS.thinking = eff;              // (the run config's level, mapped to this model's own)
    if (d.temperature !== undefined) DEFAULTS.temperature = d.temperature;
    if (d.top_p !== undefined) DEFAULTS.top_p = d.top_p;
    if (d.temperature !== undefined || d.top_k !== undefined) DEFAULTS.top_k = d.top_k !== undefined ? d.top_k : 0;
    if (d.temperature !== undefined || d.min_p !== undefined) DEFAULTS.min_p = d.min_p !== undefined ? d.min_p : 0;
    syncRecommendedPreset();
    const was = P.thinking;                        // (the level the empty chat on screen took from the defaults)
    const switched = newModelCheck();              // another model than last time: its own standard parameters
    loadPrefs();                                   // each model keeps its own (Inkling's are not Qwen's)
    // ... made before the model was known: it starts at this model's default, as a change in Settings moves it
    if (S.current && !S.current.messages.length && (S.current.thinking === was || switched)) {
      S.current.thinking = P.thinking;
      S.current.thinkingFor = modelId();
    }
    if (switched) toast("info", `${nameOf(h)}: its own settings`, "A new model starts at its standard " +
                        "parameters and thinking level; change them in Settings › Chat defaults.", 6000);
    emit();
    onHealth();
    if (h.status === "reloading") watchReload();
    if (h.status === "updating" && !S.updateWatch) loadUpdate().then((u) => u && u.state && watchUpdate(u.state.to));
  } catch (e) {
    setTimeout(loadHealth, 2000);
  }
}

// What the server says about the engine is only known once it runs: a health read while the model was not loaded yet
// (Mantissa for Windows opens so, --start-unloaded) has no "block_cjk" - the engine's INFO logit_bias=1 comes with its
// start.  The page reads the health again once the model is loaded (poll), so Settings' "Block Chinese, Japanese and
// Korean characters" shows up then and not only after a reload of the page.
export function healthBeforeLoad(h, live) {
  return !!(h && h.unloaded && live && live.state && live.state !== "unloaded" && !live.loading);
}
// The Chat settings' block_cjk counts where the engine applies it - and, with the health read before the model's load, as
// long as that is not known: the switch was set while the model ran, and the server applies it only where it can
// (Service._cjk_on), so the first answer that loads the model keeps it.
export const cjkCounts = (h) => !!(h && (h.block_cjk || h.unloaded));

// ------------------------------------------------------------------ the live metrics (the Monitor, the status, the meter)
let fails = 0, keyWarned = false, mcpTick = 0, healthAgain = false;
export const reqAll = {on: false};       // the request table: the last 12, or every one the server keeps
// `hw=0` while the page shows no hardware numbers (the chat, or the window hidden): the server then leaves the GPU alone
// when nothing runs (serve/telemetry.py, Telemetry.quiet) - its readings, once a second, made the desktop stutter
export const looksAtHardware = (s = S, hidden = document.hidden) =>
  !hidden && (s.view === "monitor" || s.view === "models" || s.view === "benchmark" || !!s.settings);
export const metricsUrl = (all, look) => "metrics" + ((q) => (q ? `?${q}` : ""))(
  [all && "requests=all", !look && "hw=0"].filter(Boolean).join("&"));
export async function poll() {
  try {
    const asked = performance.now();
    const r = await fetch(metricsUrl(reqAll.on, looksAtHardware()), {headers: headers()});
    if (await signInAgain(r)) return;
    if (r.status === 401) {
      S.conn = "key";
      if (!keyWarned) { keyWarned = true; toast("warn", "API key needed", "Add it in Settings › Use in other apps.", 6000); }
    } else if (r.ok) {
      S.metrics = await r.json();
      S.metricsAt = asked;      // (when it was asked: a token streamed after it says the prompt is read, whatever it says)
      S.conn = "ok";
      fails = 0;
      if (!healthAgain && healthBeforeLoad(S.health, S.metrics.live)) {   // (the model has loaded since: what it supports)
        healthAgain = true;
        loadHealth().finally(() => { healthAgain = false; });
      }
      const rl = S.metrics.reload;
      if (rl && (rl.state === "waiting" || rl.state === "running")) watchReload();
    } else {
      throw new Error(`HTTP ${r.status}`);
    }
  } catch (e) {
    if (++fails >= 3) S.conn = "down";
  }
  if (!document.hidden) emit();
  if ((S.view === "monitor" || S.settings === "tools") && ++mcpTick % 10 === 0) loadMcp();   // (they change rarely: every 10 s)
  setTimeout(poll, document.hidden ? 5000 : 1000);               // a hidden tab looks five times less often
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) emit(); });

// ------------------------------------------------------------------ Tune for this PC, while it runs (metrics' live.tuning)
// {left_s: the seconds it still takes, null until it knows; auto: started by itself, so a question stops it}
export const tuneLeft = (t) => (!t || t.left_s == null ? "" : t.left_s < 60 ? "under 1 min left" : `${Math.round(t.left_s / 60)} min left`);
// the one a question waits for (the user started it): chats.js answer
export const tuningNow = () => {
  const t = S.conn === "ok" && S.metrics && S.metrics.live && S.metrics.live.tuning;
  return t && !t.auto ? t : null;
};

// whether this is Mantissa for Windows' window, and the PC's system: asked once
export async function loadApp() {
  if (S.app) return S.app;
  try { S.app = await api("api/app"); emit(); } catch (e) { /* (not known: nothing that depends on it shows) */ }
  return S.app;
}
// Mantissa for Windows' window: the first-start setup again (Settings > About, and a model with files missing)
export async function runSetup() {
  const ok = await confirmDialog("Set Mantissa up again?",
    "<p>The model closes and the first-start setup opens here. Nothing downloads without asking.</p>" + (S.busy ? "<p>The current answer stops.</p>" : ""), "Set up again");
  if (!ok) return;
  try { await api("api/app/setup", {method: "POST", body: {}}); }
  catch (e) { toast("error", "The setup did not start", e.message, 6000); return; }
  S.hint = "The setup is starting…";
  emit();
  toast("info", "Setting Mantissa up again", "It opens here in a few seconds.", 10000);
}

// ------------------------------------------------------------------ Monitor figures that are computed (unit-tested)
// The Speculation card: which drafters the engine runs with (the server's engine.speculation, empty: none) and how many of
// the tokens they drafted the model kept - live while an answer is written (the engine's STAT draft_acc / draft_off, the
// drafts since the request began), else the last answer's (its DONE line).  Three states, never a made-up 0%:
//   off      no drafter is configured, or the running request asked for none (spec=1)  -> "off", "off"
//   waiting  drafting is on, nothing drafted yet                                       -> the mode, "-"
//   kept     drafting is on and drafts were offered                                    -> the mode, "62% (124 of 200)"
export function speculationView(m, now = Date.now() / 1000) {
  const eng = (m && m.engine) || {}, live = (m && m.live) || {}, tn = m && m.tiers && m.tiers.now, last = ((m && m.requests) || [])[0];
  const modes = Array.isArray(eng.speculation) ? eng.speculation : null;
  if (modes == null) return {state: "none", name: null, text: ""};                  // (a server that does not say)
  const running = live.state === "generating";
  const reqOff = running ? !!live.spec_off : !!(last && last.spec_off);
  const off = modes.length === 0 || (running && !!live.spec_off);
  if (off) return {state: "off", name: "off", text: "off", pct: null};
  // the figures: this answer's while it is written (a reading from before it began is the last answer's: not this one's),
  // else the last answer's
  let acc = null, offered = null, pct = null;
  const since = running && live.elapsed_s != null ? now - live.elapsed_s - 1 : null;
  if (running) {
    if (tn && tn.time && (since == null || tn.time >= since) && now - tn.time <= 30) {
      if (tn.draft_off != null) { offered = +tn.draft_off; acc = +tn.draft_acc || 0; }
      else if (tn.drafts != null) pct = 100 * tn.drafts;                              // (an engine that gives the share only)
    }
  } else if (last && !reqOff && last.drafts_offered != null) {
    offered = +last.drafts_offered; acc = +last.drafts_accepted || 0;
  }
  const name = modes.join(" + ");
  if (reqOff && !running) return {state: "off", name, text: "off", pct: null};      // (the last answer asked for no drafting)
  if (offered != null && offered > 0) pct = 100 * acc / offered;
  if (pct == null) return {state: "waiting", name, text: "\u2014", pct: null};
  const text = offered != null && offered > 0 ? `${fmt(pct, 0)}% (${fmt(acc)} of ${fmt(offered)})` : `${fmt(pct, 0)}%`;
  return {state: "kept", name, text, pct, accepted: acc, offered,
          short: `${fmt(pct, 0)}%`, detail: offered != null && offered > 0 ? `${fmt(acc)} of ${fmt(offered)} drafted` : ""};
}

// Settings' About: the drafters the engine runs with, in words (engine.speculation: MTP, DFlash 2, Lookup; empty: off).
// The engine's INFO mtp= says only that the MTP block is loaded - which it is with DFlash 2 drafting and with Drafting off.
const SPEC_WHAT = {"MTP": "the model's draft block proposes the next tokens", "DFlash 2": "a block drafter proposes up to 8 tokens at once",
                   "Lookup": "repeats from the prompt are proposed"};
export function speculationText(eng = {}) {
  const modes = Array.isArray(eng.speculation) ? eng.speculation : null;
  if (modes == null) return eng.mtp == null ? null : +eng.mtp ? "MTP" : "off";    // (a server that does not say)
  if (!modes.length) return eng.mtp == null ? null : "off";    // (an engine with no MTP block to say about, as Inkling's: no row)
  const what = modes.includes("MTP") && modes.includes("DFlash 2")
    ? ["the MTP block and DFlash 2 take turns, each where it drafts faster", ...modes.filter((x) => x === "Lookup").map((x) => SPEC_WHAT[x])]
    : modes.map((x) => SPEC_WHAT[x] || x);
  return `${modes.join(" + ")}: ${what.join("; ")}, the full model checks them`;
}
// the Monitor's GPU map: the drafter's name on its part of the bar ("" when none drafts: its block may still be loaded)
export function gpuDrafter(eng = {}) {
  if (!Array.isArray(eng.speculation)) return +eng.mtp ? "MTP" : "";
  return eng.speculation.filter((x) => x !== "Lookup").join(" + ");
}

// "Where the experts live": the experts in VRAM, in RAM and on the SSD only, each with its bytes (the engine's
// vram_gb / ram_gb / disk_gb; a count alone when an engine reports no bytes)
export function tierShares(n, eng = {}) {
  const vu = n.vram_used || 0, ru = n.ram_used || 0;
  const total = eng.experts || Math.max(1, vu + ru);
  const disk = Math.max(0, total - vu - ru);
  const gbOf = (x) => (typeof x === "number" && Number.isFinite(x) ? x : null);
  return {vu, ru, total, disk, vramGb: gbOf(n.vram_gb), ramGb: gbOf(n.ram_gb), diskGb: gbOf(n.disk_gb)};
}

// ------------------------------------------------------------------ MCP servers (GET /mcp)
// Tools from the MCP servers in the run config: the chat offers them to the model (opt-in per request, "strata_mcp":
// true, which only this page sends); Settings lists the servers and what they offer.
let mcpRetry = null;
export async function loadMcp() {
  try {
    const r = await fetch("mcp", {headers: headers()});
    if (!r.ok) return;
    S.mcp = await r.json();
  } catch (e) { return; /* an older server: no MCP */ }
  emit();
  clearTimeout(mcpRetry);                          // right after the start, servers may still be starting (npx downloads)
  if ((S.mcp.servers || []).some((s) => s.status === "starting")) mcpRetry = setTimeout(loadMcp, 3000);
}
export const mcpOn = () => P.mcp !== false && S.mcp.tools > 0;
// the web search (Settings › Model tools, off by default): a server that has it (serve/websearch.py)
export const webOn = () => !!P.web_search && !!(S.health && S.health.web_search);
// the offline library (Settings › Model tools, an extra): on once it has a file Mantissa can read (serve/zim.py)
export const zimReady = () => !!(S.health && S.health.zim && S.zim && S.zim.files.some((f) => !f.error));
export const zimOn = () => P.zim !== false && zimReady();

// ------------------------------------------------------------------ the context size (a reload of the model)
export const CTX_STOPS = [4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072, 196608, 262144, 393216, 524288, 786432, 1048576];
export async function loadCtxInfo() {
  try {
    const r = await fetch("api/context", {headers: headers()});
    S.ctxInfo = r.ok ? await r.json() : null;
  } catch (e) { S.ctxInfo = null; }
  emit();
  return S.ctxInfo;
}
// the Context size slider's stops (Settings > Chat defaults and the Models page's Engine settings): CTX_STOPS within a model's
// range ({min, max}: GET /api/context, or /api/models' context_range), and the sizes given (the one now, a draft's)
export function ctxStopsIn(r, ...sizes) {
  if (!r) return [];
  const own = sizes.map(Number).filter((n) => n > 0);
  return [...new Set([...CTX_STOPS.filter((v) => v >= r.min && v <= r.max), ...own])].sort((a, b) => a - b);
}
export const ctxStops = () => (S.ctxInfo ? ctxStopsIn(S.ctxInfo, S.ctxInfo.context) : []);
// what a context size costs here: the engine's own measurement of the current size, scaled
export function ctxEstimate(n) {
  const c = S.ctxInfo;
  // a streamed cache - KV streaming - keeps a fixed window in VRAM and every position in pinned RAM: its RAM
  // scales (the engine's own count at this size, kv_ram_gb), against the RAM free now
  if (c && c.kv_resident && c.kv_ram_gb && c.context) {
    const est = (c.kv_ram_gb / c.context) * n;
    return {ram: true, gb: est, delta: est - c.kv_ram_gb, free: c.ram_free_gb != null ? +c.ram_free_gb : null};
  }
  // (... without its RAM count, scaling its fixed VRAM window by the context would mislead)
  if (!c || !c.kv_gb || !c.kv_ctx || c.kv_resident) return null;
  const perTok = c.kv_gb / c.kv_ctx;
  const est = perTok * n, now = perTok * c.context;
  const expertGb = c.vram_gb && c.vram_slots ? +c.vram_gb / c.vram_slots : null;
  return {gb: est, delta: est - now, experts: expertGb ? Math.round((est - now) / expertGb) : null, vram: +c.vram_gb || null};
}
// the Context size slider's line under it (Settings > Chat defaults and the Models page alike): what n tokens of context cost.
// `live`: the running engine's own measurement scaled (ctxEstimate); else from the cache's bytes per token - `vram`: a
// cache wholly in VRAM.  `now`: the size it has now (the change in GB is shown against it).
export function ctxHint(n, {live = false, now = null, vram = 0} = {}) {
  const e = live ? ctxEstimate(n) : null, same = now == null || n === now;
  const more = (d) => (same || !d ? "." : ` · ${fmt(Math.abs(d), 1)} GB ${d > 0 ? "more" : "less"} than now.`);
  const W = ctxfmt((S.ctxInfo && S.ctxInfo.kv_resident) || 0);
  if (e && e.ram) return `≈ ${fmt(e.gb, 1)} GB of RAM for the context (kept pinned; ${W} positions of it also in VRAM)` + more(e.delta);
  if (e) return `≈ ${fmt(e.gb, 1)} GB of GPU memory for the context` + (same ? "." : e.experts
    ? ` · about ${fmt(Math.abs(e.experts))} ${e.experts > 0 ? "fewer" : "more"} experts held in VRAM than now${e.experts > 0 ? " (answers a little slower)" : ""}.` : ".");
  const gb = (bytes, k) => (bytes * k) / 2 ** 30;
  if (vram) return `≈ ${fmt(gb(vram, n), 1)} GB of GPU memory for the context, taken from the experts` + more(gb(vram, n - (now || 0)));
  return "How much text the model can hold at once. More takes GPU memory, so answers slow down a little.";
}
// how long loading the model takes here: as long as its last load (GET /api/context's load_s), else the usual 1-3 minutes
export function loadTime() {
  const s = S.ctxInfo && +S.ctxInfo.load_s;
  if (!(s > 0)) return "about 1–3 minutes";
  const m = Math.round(s / 60);
  return `about ${m <= 1 ? "a minute" : `${m} minutes`}, as its last load took`;
}
export async function confirmContext(n, chatTokens) {
  const c = S.ctxInfo, e = ctxEstimate(n);
  const parts = [`<p>The engine restarts with a <b>${esc(ctxfmt(n))}</b>-token context (now ${esc(ctxfmt(c.context))}). ` +
                 `That takes ${esc(loadTime())}.</p>`,
                 "<ul><li>Your chats stay.</li>" +
                 "<li>Other apps get a “try again” until it's back.</li>" +
                 "<li>If the new size doesn't fit, the current one comes back.</li>" +
                 (S.busy ? "<li>The current answer finishes first.</li>" : "") + "</ul>"];
  if (e && e.ram) parts.push(`<p class="muted">It uses about ${esc(fmt(e.gb, 1))} GB of RAM.</p>`);
  else if (e) parts.push(`<p class="muted">It uses about ${esc(fmt(e.gb, 1))} GB of GPU memory` +
                    (e.experts ? `, ${esc(fmt(Math.abs(e.experts)))} ${e.experts > 0 ? "fewer" : "more"} experts in VRAM than now.` : ".") + "</p>");
  if (chatTokens > n) parts.push(`<p class="warn-text">The open chat is about ${esc(fmt(chatTokens))} tokens and won't fit. Start a new chat after the reload, or keep a larger context.</p>`);
  const ok = await confirmDialog(`Reload the model with a ${ctxfmt(n)} context?`, parts.join(""), `Reload with ${ctxfmt(n)}`);
  if (!ok) return false;
  try {
    await api("api/context", {method: "POST", body: {max_context: n}});
  } catch (err) {
    toast("error", "The context did not change", err.message, 6000);
    return false;
  }
  watchReload(n);
  return true;
}
// a reload in progress: the message box waits, the status says so, and the page follows it to the end
export async function watchReload(to) {
  if (S.reload) return;
  S.reload = {to: to || (S.ctxInfo && S.ctxInfo.reload && S.ctxInfo.reload.to) || null};
  S.hint = `Reloading the model${S.reload.to ? ` with a ${ctxfmt(S.reload.to)} context` : ""}…`;
  emit();
  for (;;) {
    await new Promise((ok) => setTimeout(ok, 2000));
    const info = await loadCtxInfo();
    const rl = info && info.reload;
    if (!info) continue;                           // the server is busy restarting: ask again
    if (!S.reload.to && rl) S.reload.to = rl.to;
    if (rl && (rl.state === "waiting" || rl.state === "running")) { emit(); continue; }
    S.reload = null;
    S.hint = "";
    await loadHealth();
    if (rl && rl.state === "failed") toast("error", "The context did not change", rl.error || "the engine did not start with it", 9000);
    else toast("success", "Model reloaded", `It runs with a ${ctxfmt(info.context)} context now.`, 5000);
    // (the same setting on the Models page: its Engine settings read the run config again)
    try { window.dispatchEvent(new Event("mantissa:context")); } catch (e) { /* (no window: a test) */ }
    emit();
    return;
  }
}

// ------------------------------------------------------------------ the thinking budget (applies at once, no restart)
export async function loadThinkBudget() {
  try { S.thinkBudget = await api("api/thinking-budget"); } catch (e) { S.thinkBudget = null; }
  emit();
  return S.thinkBudget;
}
export const budgetError = (text) => {
  const t = String(text).trim();
  if (!/^\d+$/.test(t)) return "Use a whole number of tokens.";
  const n = +t;
  return n === 0 || (n >= 256 && n <= 262144) ? "" : "Use 0 (no limit) or 256 to 262144 tokens.";
};
export async function saveThinkBudget(text) {
  const bad = budgetError(text);
  if (bad) { toast("error", "The thinking budget did not change", bad, 6000); return false; }
  try {
    S.thinkBudget = await api("api/thinking-budget", {method: "POST", body: {budget: +String(text).trim()}});
    emit();
    toast("success", "Thinking budget saved", "From the next answer.", 5000);
    return true;
  } catch (e) {
    toast("error", "The thinking budget did not change", e.message, 6000);
    return false;
  }
}

// ------------------------------------------------------------------ Use on other devices (serve/access.py)
// the access state: the protection, where the server listens, the addresses a phone can use, Tailscale's state
// Settings > Model tools' search service: which one, and which keys are saved on the server (never a key itself)
export async function loadWebSearch() {
  try {
    const r = await fetch("api/websearch", {headers: headers()});
    S.websearch = r.ok ? await r.json() : null;
  } catch (e) { S.websearch = null; }
  emit();
}
// Settings > Model tools' offline library: its .zim files, and those found on this PC
export async function loadZim() {
  if (!(S.health && S.health.zim)) return;
  try {
    const r = await fetch("api/zim", {headers: headers()});
    S.zim = r.ok ? await r.json() : null;
  } catch (e) { S.zim = null; }
  emit();
}
export async function loadAccess() {
  try {
    const r = await fetch("api/access", {headers: headers()});
    S.access = r.ok ? await r.json() : null;
  } catch (e) { S.access = null; }
  emit();
  return S.access;
}
// after Mantissa starts again on its new address: this page reloads once it answers again (first it goes down)
export async function reloadWhenBack() {
  let down = false;
  for (let i = 0; i < 300; i++) {
    await new Promise((res) => setTimeout(res, 2000));
    try {
      const r = await fetch("health", {cache: "no-store"});
      if (r.ok && (down || i > 10)) { reloadHere(); return; }
    } catch (e) { down = true; }
  }
}

// ------------------------------------------------------------------ the port (Mantissa starts again on it)
export async function loadPortInfo() {
  try {
    const r = await fetch("api/port", {headers: headers()});
    S.portInfo = r.ok ? await r.json() : null;
  } catch (e) { S.portInfo = null; }
  emit();
  return S.portInfo;
}
export async function confirmPort(n) {
  const now = S.portInfo.port, url = `${location.protocol}//${location.hostname}:${n}${location.pathname}`;
  if (n < 1024 || n > 65535) { toast("error", "The port did not change", "Use a number from 1024 to 65535.", 6000); return false; }
  const ok = await confirmDialog(`Move Mantissa to port ${n}?`,
    `<p>Mantissa listens on port <b>${esc(String(now))}</b> now. ` + (S.portInfo.restarts
      ? `It restarts on the new port, ${esc(loadTime())}.</p>` +
        "<ul><li>This page moves to <b>" + esc(url) + "</b>.</li>" +
        "<li>Your apps need the new port.</li>" + (S.busy ? "<li>The current answer finishes first.</li>" : "") + "</ul>"
      : "The new port applies from the next start.</p>"), `Use port ${n}`);
  if (!ok) return false;
  try {
    const out = await api("api/port", {method: "POST", body: {port: n}});
    if (!out.restarts) { toast("success", "Port saved", "It applies from the next start.", 6000); loadPortInfo(); return true; }
  } catch (err) {
    toast("error", "The port did not change", err.message, 6000);
    return false;
  }
  S.hint = `Moving Mantissa to port ${n}…`;
  emit();
  toast("info", "Starting again", "This page follows when it's back.", 8000);
  // the new address answers once Mantissa is back (no-cors: another port is another origin; an answer at all is enough)
  for (let i = 0; i < 300; i++) {
    await new Promise((res) => setTimeout(res, 2000));
    try {
      await fetch(`${location.protocol}//${location.hostname}:${n}/health`, {mode: "no-cors", cache: "no-store"});
      location.href = url;
      return true;
    } catch (e) { /* not up yet */ }
  }
  S.hint = "";
  emit();
  toast("error", "Mantissa is not back yet", `Open ${url} when it is.`, 30000);
  return true;
}

// ------------------------------------------------------------------ "Use these for other apps too" (GET/POST /settings)
export async function loadShared() {
  try {
    const r = await fetch("settings", {headers: headers()});
    if (r.ok) { const j = await r.json(); S.shared = {on: !!j.shared, now: j.defaults || null}; emit(); }
  } catch (e) { /* an older server: the switch just stays off */ }
}
export function sharedDefaults(s) {
  const d = {temperature: +s.temperature};
  if (THINKING.length) d.reasoning_effort = s.thinking;
  // (top-k and min-p even when off: 0 - an app's request then gets no cut, not the run config's)
  if (+s.temperature > 0) Object.assign(d, {top_p: +s.top_p, top_k: Math.max(0, +s.top_k || 0), min_p: Math.max(0, +s.min_p || 0)});
  for (const k of PENALTIES) if (s[k] !== "" && s[k] != null && Number.isFinite(+s[k])) d[k] = +s[k];   // (only those set)
  if (s.seed) d.seed = +s.seed;
  if (s.max) d.max_tokens = +s.max;
  if (s.block_cjk && cjkCounts(S.health)) d.block_cjk = true;
  return d;
}
export async function saveShared(on) {
  const j = await api("settings", {method: "POST", body: {defaults: on ? sharedDefaults(P) : null}});
  S.shared = {on: !!j.shared, now: j.defaults || null};
  emit();
}
let sharedTimer = null;
// the chat settings changed: the server's copy follows (when they are shared)
export function syncShared() {
  if (!S.shared.on) return;
  clearTimeout(sharedTimer);
  sharedTimer = setTimeout(() => saveShared(true).catch((e) => toast("error", "Not saved for other apps", e.message, 6000)), 600);
}

// ------------------------------------------------------------------ updates
// the server asks GitHub for the latest release (at most every six hours) and says whether this folder can update itself
// (a git checkout without local changes, started by mantissa.sh / START-MANTISSA.bat); else the steps by hand
export async function loadUpdate(force = false) {
  try {
    const r = await fetch(force ? "api/update?force=1" : "api/update", {headers: headers()});
    S.update = r.ok ? await r.json() : null;
  } catch (e) { S.update = null; }
  emit();
  return S.update;
}
import {store} from "./lib.js";

// Settings > About and updates: Mantissa's engines and llama.cpp, with a newer version of it.  The server asks GitHub at most every six
// hours; the page asks the server when it opens and as often while it stays open (app.js), and follows an update, or its first
// install (picker.js), as it runs
let enginesTimer = 0;
export async function loadEngines(force = false) {
  try {
    const r = await fetch(force ? "api/engines?force=1" : "api/engines", {headers: headers()});
    if (r.ok) S.engines = await r.json();
  } catch (e) { /* (the server away for a moment: what the page knew stays) */ }
  emit();
  const st = llamaState();
  clearTimeout(enginesTimer);
  if (st && st.state === "updating") enginesTimer = setTimeout(followEngines, 1000);
  return S.engines;
}
export const llamaState = () => S.engines && S.engines.llama && S.engines.llama.state;
async function followEngines() {
  await loadEngines();
  const st = llamaState();
  if (st && st.state === "done") toast("success", `llama.cpp ${st.to} is installed`);
  if (st && st.state === "failed") toast("error", st.first ? "llama.cpp was not installed" : "llama.cpp was not updated", st.error || "", 9000);
}
// the version to install, while there is one and nothing installs it already
export function newerLlama() {
  const l = S.engines && S.engines.llama;
  return l && l.newer && l.latest && !(l.state && l.state.state === "updating") ? l.latest : null;
}
// a newer llama.cpp said once, in a corner note that opens Settings > About and updates (its dot there stays)
export function announceEngines() {
  const v = newerLlama();
  if (!v || store.get("engine-told") === v.tag) return;
  store.set("engine-told", v.tag);
  toast("info", `llama.cpp ${v.shown} is out`, "", 9000, {label: "See it", run: () => { S.settings = "about"; emit(); }});
}
export async function updateLlama() {
  try { await api("api/engines", {method: "POST", body: {}}); }
  catch (e) { toast("error", "The download did not start", e.message, 6000); }
  loadEngines();
}

// a new version out: the update card in the top right corner when the page opens (update-card.js), with Update where
// Mantissa can update itself (the Windows app: it downloads and installs the new installer by itself).  Later folds it
// into a pill beside it, for that version from then on.
let announced = false;
export function announceUpdate(u = S.update) {
  if (announced || !u || !u.newer || !u.latest || S.updateWatch || (u.state && u.state.state === "updating")) return;
  announced = true;
  S.updateShow = store.get("update-later") === u.latest.version ? "pill" : "card";
  emit();
}
export function updateLater() {
  if (S.update && S.update.latest && !S.updateWatch) store.set("update-later", S.update.latest.version);
  S.updateShow = "pill";
  emit();
}
export async function startUpdate() {
  const v = S.update && S.update.latest && S.update.latest.version;
  if (!v) return;
  const ok = await confirmDialog(`Update Mantissa to v${v}?`, S.update.app ?
    "<p>It downloads while you chat, then restarts by itself in a minute or two. <b>The model isn't downloaded again.</b> " +
    "Your settings and chats stay.</p>" :
    "<p>Only the code is updated: <b>the model isn't downloaded again.</b> Your settings and chats stay.</p>" +
    "<p>After the current answer it rebuilds and restarts, usually a few minutes.</p>", `Update to v${v}`);
  if (!ok) return;
  try {
    await api("api/update", {method: "POST", body: {}});
  } catch (e) {
    toast("error", "The update did not start", e.message, 9000);
    loadUpdate();
    return;
  }
  watchUpdate(v);
}
// until the server answers with the new version (then the page reloads for its new files), or says it failed
export async function watchUpdate(to) {
  if (S.updateWatch) return;
  S.updateWatch = {to, down: false, st: null};
  S.updateShow = "card";
  emit();
  // the Windows app: its download's progress (st), then the install, on the update card
  const app = S.update && S.update.app;
  for (;;) {
    await new Promise((ok) => setTimeout(ok, app ? 1500 : 3000));
    let h = null;
    try {
      const r = await fetch("health", {cache: "no-store"});
      h = r.ok ? await r.json() : null;
    } catch (e) { h = null; }
    if (!h) {                                      // stopped: compiling, or loading the model
      if (!S.updateWatch.down) { S.updateWatch.down = true; emit(); }
      continue;
    }
    if (app && h.version !== to && h.status === "updating") {
      const u = await loadUpdate();
      S.updateWatch.st = (u && u.state) || null;
      emit();
    }
    if (h.version === to) {
      toast("success", `Updated to v${to}`, "Reloading the page…", 4000);
      setTimeout(reloadHere, 1200);
      return;
    }
    if (h.status === "updating") continue;
    const restarted = S.updateWatch.down;
    S.updateWatch = null;
    S.updateShow = "pill";
    await loadUpdate();
    if (!restarted) toast("error", "The update did not happen", (S.update && S.update.state && S.update.state.error) || "", 9000);
    else toast("warn", "Mantissa started again on the same version", "The update didn't arrive. The terminal shows why.", 9000);
    return;
  }
}

// the update in progress, for the update card: what it is doing, and how far (0-100, null when it can't say)
export function updateProgress(w = S.updateWatch, app = !!(S.update && S.update.app)) {
  if (!w) return null;
  const st = w.st;
  if (w.down) return {text: app ? "Installing" : "Rebuilding and restarting", pct: null, size: ""};
  if (!app) return {text: "Starting the update", pct: null, size: ""};
  if (!st || st.phase !== "downloading") return st && st.phase === "installing"
    ? {text: "Installing", pct: 100, size: ""} : {text: "Starting the download", pct: 0, size: ""};
  const mb = (n) => Math.round(n / 1048576);
  return {text: "Downloading the update", pct: st.total ? Math.floor(100 * st.got / st.total) : null,
          size: st.total ? `${mb(st.got)} of ${mb(st.total)} MB` : `${mb(st.got)} MB`};
}

// ------------------------------------------------------------------ the troubleshooting report (GET /api/report)
export async function fetchReport() {
  const r = await fetch("api/report", {headers: headers()});
  if (!r.ok) throw new Error(r.status === 401 ? "this server needs its API key (Settings › Use in other apps)" : `HTTP ${r.status}`);
  return r.text();
}
