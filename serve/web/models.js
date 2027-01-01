// serve/web/models.js - the Models page: the models set up on this machine (the run configs the setup wrote, GET
// /api/models), the running one marked; each one opened is a picker of its quant, engine, drafter and images (picker.js), which
// loads it (POST /api/models/switch: Mantissa starts again with it) or downloads it (POST /api/pull); each one's sheet - Overview (its facts), Engine (its engine settings: POST /api/models/settings, a dry run first for
// the command they make; the running model's context size alone reloads in place, as Settings > Chat defaults does) and
// Storage (what deleting it frees and what stays because another model uses it); deleting one (POST /api/models/delete:
// off the list, and with its downloaded files - ticked - the dialog naming them and the GB freed; the running one only
// after a switch to another); and the files in the models folders no model uses (POST /api/models/leftovers deletes one).
import {html, useEffect, useRef, useState} from "./preact.js";
import {api, ctxfmt, esc, fmt, here, isPhone, modelName, nameOf as runningName, relTime} from "./lib.js";
import {S, confirmDialog, copyText, covering, emit, openDialog, reloadHere, toast} from "./state.js";
import {estimateTokens, newChat} from "./chats.js";
import {showView} from "./sidebar.js";
import {confirmContext, ctxEstimate, ctxHint, ctxStops, ctxStopsIn, loadApp, loadCtxInfo, runSetup} from "./server.js";
import {CtxSlider, Icon, Menu, MenuItem, MenuSep, ModelLogo, Seg, Switch, trapTab} from "./ui.js";
import {Mn} from "./monitor.js";
import {Picker, draftName, gbText, groupsOf, noDraft, noImages, pickOf, span, weigh} from "./picker.js";

// the page's own state (beside S: nothing else reads it but the model menu's count).  sheet: the model sheet open
// ({file, tab: overview / engine / storage, from: the button}); plans: each model's files, as deleting it would go
// (the delete's dry run); want: the sheet to open on the running model once the list is read (Settings' link)
export const MS = {data: null, err: null, add: false, edit: null, draft: null, tab: 0, preview: null, sheet: null, plans: {},
                   levels: {}, want: null, check: "", saving: false, restart: null, del: null, gone: null, cat: null, catErr: null, loadBusy: null,
                   tune: null, tuneAt: 0, tuneCancelling: false,
                   left: false, open: undefined};   // (open: the model open in the list, its group's key)

let loadingTimer = null;
export async function loadModels() {
  try {
    MS.data = await api("api/models");
    MS.err = null;
    // a switch or a restart already under way (the page was reloaded meanwhile): watched again, not offered again
    const r = MS.data.restarting;
    if (r && !MS.restart && MS.data.restarts) {
      const m = MS.data.models.find((x) => x.file === r.to);
      watchRestart({why: r.why, file: r.to, name: m ? titleOf(m) : r.to});
    }
    // a live in-process tuning already under way (the page was reloaded or reopened meanwhile): its card again
    const tn = MS.data.tuning;
    if (tn && ["running", "saving", "cancelling"].includes(tn.phase)) {
      MS.tune = tn;
      MS.tuneAt = Date.now();
      MS.tuneCancelling = tn.phase === "cancelling";
      startTunePoll();
    }
    // a load this page did not start (a request, another window): read again until it is done
    clearTimeout(loadingTimer);
    if (MS.data.loading && !MS.loadBusy && !isTuning()) loadingTimer = setTimeout(() => { if (S.view === "models") loadModels(); }, 2000);
    MS.plans = {};                                     // (read again when a Storage tab or a Delete asks)
    saidDeleted(MS.data.deleted);
    if (!isTuning()) newTuneResult();
    if (MS.want) {
      const m = MS.data.models.find((x) => x.running), tab = MS.want;
      MS.want = null;
      if (m) openSheet(m, tab);
    }
  } catch (e) {
    MS.err = e.message;
  }
  emit();
  return MS.data;
}

// Settings > Chat defaults' link: the Models page, the running model's sheet on its Engine settings
export function openModelSheet(tab = "engine") {
  const m = MS.data && MS.data.models.find((x) => x.running);
  if (m) openSheet(m, tab);
  else MS.want = tab;
  showView("models");
}

// the model that was running, deleted by the server after the switch (said once a start, not on every visit)
function saidDeleted(x) {
  if (!x || !x.time) return;
  try {
    if (sessionStorage.getItem("mantissa.deleted") === String(x.time)) return;
    sessionStorage.setItem("mantissa.deleted", String(x.time));
  } catch (e) { /* (no storage: said again on the next visit) */ }
  if (x.error) toast("error", `${x.file} was not deleted`, x.error, 12000);
  else MS.gone = {name: x.model ? `${modelName(x.model)} ${x.quant || ""}`.trim() : x.deleted, files: x.files, freed: x.freed,
                  folder: null, users: x.drafter_users || []};
}

// (m.shown: the server's own name for a model whose API id does not say it all; others: from the id)
export const shownOf = (m) => m.shown || modelName(m.model);
const titleOf = (m) => `${shownOf(m)} ${m.quant}`;
const setUpOn = (w) => {
  const d = w ? new Date(String(w).replace(" ", "T")) : null;
  return d && !Number.isNaN(d.getTime()) ? `set up ${d.toLocaleDateString([], {month: "short", day: "numeric"})}` : null;
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
// a GPU as the Monitor names it: "RTX 5060 Ti", not "NVIDIA GeForce RTX 5060 Ti"
const shortGpu = (n) => (n || "").replace(/^NVIDIA /, "").replace(/^GeForce /, "");
// ------------------------------------------------------------------ Mantissa starting again (a switch, or new settings)
// answers running or waiting on the server now: this page's own, or one it lost (a reload, a closed window, another
// app) - they go on until they end, so the page alone cannot say
export async function answering() {
  if (S.busy) return true;
  try {
    const s = await api("status");
    return !!(s.busy || s.queued);
  } catch (e) {
    return !!(MS.data && MS.data.answering);
  }
}

export async function watchRestart(r) {
  MS.restart = S.restart = r;
  emit();
  let down = false;
  for (let i = 0; i < 450; i++) {                      // (15 minutes: a big model's first load can take a while)
    await new Promise((ok) => setTimeout(ok, 2000));
    let h = null;
    try {
      const res = await fetch("health", {cache: "no-store"});
      h = res.ok ? await res.json() : null;
    } catch (e) { h = null; }
    if (!h) { down = true; continue; }
    if (down && h.status === "ok") {                   // back: the page starts over with the model that runs now
      toast("success", r.why === "switch" ? `${r.name} is running` : r.why === "tune" ? `${r.name} is tuned for this PC`
        : r.why === "reset" ? `${r.name} is back on the defaults` : r.why === "undo" ? "The last tuning is undone" : "Mantissa is back", "Reloading the page…", 3000);
      setTimeout(reloadHere, 900);
      return;
    }
  }
  MS.restart = S.restart = null;
  emit();
  toast("error", "Mantissa is not back yet", "It may still be loading. This page reconnects when it's back.", 30000);
}

// (a config as it is: the one a quant's ⋯ names, set up twice)
async function switchTo(m) {
  const run = (MS.data.models || []).find((x) => x.running);
  const restarts = MS.data.restarts, busy = await answering();
  const ok = await confirmDialog(`Switch to ${titleOf(m)}?`,
    (restarts
      ? `<p>Mantissa stops <b>${esc(run ? titleOf(run) : "the model running now")}</b> and loads <b>${esc(titleOf(m))}</b> from ` +
        `<code>${esc(m.file)}</code>. That takes a few minutes.</p><ul>` +
        `<li>Your chats stay. Chat settings switch to ${esc(titleOf(m))}'s own.</li>` +
        `<li>Apps get a “try again” until it's back, then the model <code>${esc(m.model)}</code>.</li>` +
        (busy ? "<li>The current answer stops.</li>" : "") + "</ul>"
      : `<p><b>${esc(titleOf(m))}</b> starts next time. This server can't restart by itself: stop it and start Mantissa again.</p>`),
    restarts ? "Switch model" : "Start it next");
  if (!ok) return;
  try {
    const out = await api("api/models/switch", {method: "POST", body: {file: m.file}});
    if (!out.restarts) {
      toast("success", "Saved as the next model", `${titleOf(m)} starts the next time Mantissa starts.`, 8000);
      loadModels();
      return;
    }
  } catch (e) {
    toast("error", "The model did not change", e.message, 8000);
    return;
  }
  watchRestart({why: "switch", file: m.file, name: titleOf(m)});
}

// Unload: the engine ends and the GPU has its memory back (POST /models/unload); Load starts it again (/models/load, a
// few minutes).  Any request to the API loads it too.
export async function loadOrUnload(op) {
  if (op === "unload" && await answering()) {
    const run = (MS.data.models || []).find((x) => x.running);
    const ok = await confirmDialog(`Unload ${run ? titleOf(run) : "the model"}?`,
      "<p>An answer is being written. Unloading stops it.</p>", "Stop and unload");
    if (!ok) return;
  }
  MS.loadBusy = op;
  emit();
  try {
    // (the page's Unload stops what runs first: an answer the page lost would otherwise keep the model busy)
    await api(`models/${op}`, {method: "POST", body: op === "unload" ? {stop_answers: true} : {}});
  } catch (e) {
    toast("error", op === "load" ? "The model did not load" : "The model did not unload", e.message, 8000);
  }
  MS.loadBusy = null;
  await loadModels();
}

// the running model's state while it loads or unloads (this page's Load / Unload, or a load a request started)
export const busyWord = () => MS.loadBusy === "unload" ? "Unloading…" : MS.loadBusy || (MS.data && MS.data.loading) ? "Loading…" : null;

// ------------------------------------------------------------------ a model's sheet: Overview, Engine, Storage
// (the engine settings a draft while the sheet is open: Cancel, Close or Esc drop it)
const SHEET_TABS = [{id: "overview", label: "Overview"}, {id: "engine", label: "Engine"}, {id: "storage", label: "Storage"}];
function openSheet(m, tab) {
  MS.sheet = {file: m.file, tab: tab === "engine" && !m.ok ? "overview" : tab, from: document.activeElement};
  if (m.ok) openEditor(m);
  if (MS.sheet.tab === "storage") loadPlan(m);
  emit();
}
function closeSheet() {
  const s = MS.sheet;
  if (!s || MS.saving) return;
  MS.sheet = null;
  closeEditor();
  if (s.from && s.from.focus && document.contains(s.from)) s.from.focus();
}
// closed by Esc, × or a click outside it: engine settings changed and not saved are asked about first (Cancel drops them)
async function leaveSheet() {
  const m = MS.sheet && MS.data && MS.data.models.find((x) => x.file === MS.sheet.file);
  const n = m && MS.draft && MS.edit === m.file ? changedKeys(m).length : 0;
  if (!n || await confirmDialog("Discard your changes?",
    `<p>${n === 1 ? "One engine setting is" : `${n} engine settings are`} not saved.</p>`, "Discard", true)) closeSheet();
}
function sheetTab(m, tab) {
  MS.sheet.tab = tab;
  if (tab === "storage") loadPlan(m);
  emit();
}

// a model's files as deleting it would go (the delete's dry run: nothing deleted), for its Storage tab and the dialog
async function loadPlan(m, again = false) {
  if (MS.plans[m.file] && !again) return MS.plans[m.file];
  MS.plans[m.file] = {loading: true, items: [], shared: [], kept: []};
  let p;
  try {
    p = await api("api/models/delete", {method: "POST", body: {file: m.file, files: true, dry_run: true}});
  } catch (e) {
    p = {ok: false, why: e.message, items: [], shared: [], kept: []};
  }
  MS.plans[m.file] = p;
  emit();
  return p;
}

// ------------------------------------------------------------------ the engine settings (the sheet's Engine tab, a draft)
function openEditor(m) {
  MS.edit = m.file;
  MS.draft = JSON.parse(JSON.stringify(m.settings));
  MS.tab = 0;
  MS.preview = m.command;
  MS.check = "";
  if (m.running) loadCtxInfo();                     // (the running engine's own measurement: the Context size's line)
  emit();
}
function closeEditor() {
  MS.edit = MS.draft = MS.preview = null;
  MS.check = "";
  emit();
}

// the draft as the server takes it: "" -> the default (null), a number typed -> a number
const NUMS = ["context", "parallel", "reserve_mib", "expert_cache", "prefill", "prefill_chunk", "cpu_threads", "ram_gb", "expert_mib"];
const DECS = ["cache_gb"];   // (a decimal: 1.5)
function toSend(d) {
  const out = {...d};
  for (const k of [...NUMS, ...DECS]) {
    if (!(k in out)) continue;
    const v = out[k];
    out[k] = v === "" || v == null ? null : (DECS.includes(k) ? decimal : whole)(v) ? Number(v) : v;
  }
  out.env = Object.fromEntries((d.envRows || Object.entries(d.env || {})).filter(([k]) => String(k).trim()));
  delete out.envRows;
  return out;
}

// the settings the draft changes in m's config
const changedKeys = (m, sent = toSend(MS.draft)) => Object.keys(m.settings).filter((k) => !same(sent[k], m.settings[k]));

let checkTimer = null;
function setDraft(patch) {
  Object.assign(MS.draft, patch);
  emit();
  clearTimeout(checkTimer);
  const file = MS.edit;
  checkTimer = setTimeout(async () => {               // the server checks them and says the command they make
    try {
      const out = await api("api/models/settings", {method: "POST", body: {file, settings: toSend(MS.draft), dry_run: true}});
      if (MS.edit !== file) return;
      MS.preview = out.command;
      MS.check = "";
    } catch (e) {
      if (MS.edit !== file) return;
      MS.check = e.message;
    }
    emit();
  }, 300);
}

// Live in-process tuning (POST /api/models/tune, GET /api/models/tune/status, POST /api/models/tune/cancel):
// unloads the model temporarily, measures every setting cleanly without a timeout cutoff, and shows progress in a card
// at the top of the Models page.  The rest of the app stays usable: every page's status says Tuning (metrics' live.tuning)
// and a question sent meanwhile waits for its end (chats.js answer).
export const isTuning = () => !!(MS.tune && ["running", "saving", "cancelling"].includes(MS.tune.phase));
let tunePollTimer = null;

function stopTunePoll() {
  clearTimeout(tunePollTimer);
  tunePollTimer = null;
}

function startTunePoll() {
  if (tunePollTimer) return;
  const poll = async () => {
    tunePollTimer = null;
    if (!MS.tune) return;
    try {
      const st = await api("api/models/tune/status");
      if (!st || st.phase === "idle") {
        MS.tune = null;
        MS.tuneCancelling = false;
        emit();
        return;
      }
      MS.tune = st;
      MS.tuneAt = Date.now();
      MS.tuneCancelling = st.phase === "cancelling";
      emit();
      if (st.phase === "done") {
        MS.tune = null;
        MS.tuneCancelling = false;
        emit();
        await loadModels();
        return;
      }
      if (st.phase === "cancelled") {
        MS.tune = null;
        MS.tuneCancelling = false;
        emit();
        toast("info", "Tuning cancelled", "Your previous settings were kept.", 8000);
        loadModels();
        return;
      }
      if (st.phase === "failed") {
        MS.tuneCancelling = false;
        emit();
        if (S.view !== "models") toast("error", "The tuning did not finish", "", 10000, {label: "See why", run: () => showView("models")});
        return;
      }
    } catch (e) { /* transient network hiccup: retry on next tick */ }
    tunePollTimer = setTimeout(poll, 1200);
  };
  tunePollTimer = setTimeout(poll, 900);
}

async function cancelLiveTune() {
  if (!MS.tune || MS.tuneCancelling) return;
  // (one that started by itself does not start again after a Cancel: said first)
  if (MS.tune.auto && !await confirmDialog("Stop tuning this model?",
    "<p>It won't tune by itself again. Tune for this PC starts it when you want.</p>", "Stop tuning")) return;
  if (!isTuning()) return;
  MS.tuneCancelling = true;
  if (MS.tune) MS.tune.phase = "cancelling";
  emit();
  try {
    const out = await api("api/models/tune/cancel", {method: "POST", body: {}});
    if (out && out.tuning) {
      MS.tune = out.tuning;
      MS.tuneAt = Date.now();
    }
  } catch (e) {
    MS.tuneCancelling = false;
    toast("error", "Could not cancel tuning", e.message, 6000);
  }
  emit();
}

function closeFailedTune() {
  stopTunePoll();
  MS.tune = null;
  MS.tuneCancelling = false;
  emit();
  loadModels();
}

const fmtDur = (s) => {
  if (s == null || Number.isNaN(s) || s < 0) return "—";
  const sec = Math.floor(s);
  const m = Math.floor(sec / 60), r = sec % 60;
  return m > 0 ? (r > 0 ? `${m}m ${r}s` : `${m}m`) : `${r}s`;
};
// Estimates: minutes only when >= 1 min, seconds only below 1 min
const fmtEst = (s) => {
  if (s == null || Number.isNaN(s) || s <= 0) return null;
  const sec = Math.round(s);
  if (sec >= 60) return `~${Math.max(1, Math.round(sec / 60))} min`;
  return `~${Math.max(1, sec)}s`;
};

// whether Tune for this PC has settings to measure for this model (serve/server.py's TUNED_FAMILIES)
export const canTune = (m) => !!m && (onLlama(m) || ["qwen", "gemma4", "moe", "ik2", "mistral5"].includes(m.family));

async function tuneModel(m) {
  if (MS.restart || isTuning()) return;
  const ok = await confirmDialog(`Tune ${titleOf(m)} for this PC?`,
    `<p>It tries the engine's settings and keeps the fastest. It takes ${m.family === "llama" ? "a few minutes"
      : MS.data.tune_s ? `about ${Math.max(2, Math.round(MS.data.tune_s / 60))} minutes` : "5 to 12 minutes"}.</p>` +
    `<p>${S.busy ? "The current answer finishes first. " : ""}Until it ends, new questions wait and apps have to try again.</p>`, "Start tuning");
  if (!ok) return;
  try {
    const out = await api("api/models/tune", {method: "POST", body: {file: m.file}});
    closeSheet();
    if (out && out.live && out.tuning) {
      MS.tune = out.tuning;
      MS.tuneAt = Date.now();
      MS.tuneCancelling = false;
      emit();
      startTunePoll();
      requestAnimationFrame(() => { const el = document.getElementById("mdl-tune"); if (el) el.scrollIntoView({block: "nearest"}); });
      return;
    }
    watchRestart({why: "tune", file: m.file, name: titleOf(m)});
  } catch (e) {
    toast("error", "Not tuned", e.message, 8000);
  }
}
// Settings' Help and the card that offers it (tune-card.js): Tune for this PC on the running model, from the Models page
// (its sheet where Mantissa can't restart it)
export async function tuneRunning() {
  showView("models");
  if (!MS.data) await loadModels();
  const m = MS.data && MS.data.models.find((x) => x.running);
  if (canTune(m) && MS.data.restarts) tuneModel(m);
  else if (m) openSheet(m, "engine");
}
// a tuning that had nothing to try: the engine offered no other value for this model on this PC
export const nothingToTune = (t) => !!t && !t.failed && !!t.time && !t.out_of_time && !(t.tried || []).length && !t.confirm && !t.drafter
  && !Object.keys(t.settings || {}).length;
// what the last tuning found, under Tune for this PC
function tunedLine() {
  const t = MS.data && MS.data.tuned;
  if (!t) return "Finds the fastest engine settings for this PC.";
  if (nothingToTune(t)) return `Checked on ${t.date}: this model has nothing to tune here.`;
  if (t.failed) return `The tuning on ${t.date} did not finish, so nothing changed.`;
  if (t.older) return `Tuned with ${t.version ? `Mantissa ${t.version}` : "an older Mantissa"}, worth doing again.`;
  const n = Object.keys(t.settings || {}).length + (tunedDrafter(t) ? 1 : 0);
  return n ? `Tuned on ${t.date}: ${n} setting${n === 1 ? "" : "s"} changed for this PC.`
    : `Tuned on ${t.date}: the default settings were already the fastest.`;
}
// the running model's figures: when it was tuned here, and what that gained - [label, percent or null], or null
export const tunedFigure = (t) => {
  if (!t || t.failed || !t.date || !t.time || nothingToTune(t)) return null;
  const d = new Date(`${t.date}T12:00`), day = Number.isNaN(+d) ? t.date : d.toLocaleDateString("en", {month: "short", day: "numeric"});
  return [`Tuned ${day}`, t.gain > 1.001 ? (t.gain - 1) * 100 : null];
};
// the action bar's Tune for this PC: the last tuning's result when there is one (Tune again from there), else the tuning
function tuneOrResult(m) {
  if (MS.data && MS.data.tuned && (MS.data.tuned.time || MS.data.tuned.tok_s)) showTuneResult(m, true);
  else tuneModel(m);
}

// the last tuning's result (GET /api/models' "tuned": setup.calibrate_config's record), in a dialog: shown once by itself
// after a tuning ends, then from Tune for this PC and the Engine settings
const pct = (g) => `${g >= 1 ? "+" : "−"}${fmt(Math.abs((g - 1) * 100), 1)}%`;
const DRAFTERS = {dflash2: "DFlash 2", dflash: "DFlash", mtp: "MTP", auto: "Auto", none: "off"};
const tunedValue = (v) => (v === null || v === undefined ? "default" : v === "0" ? "off" : esc(DRAFTERS[v] || v));
// the drafter a tuning switched to (installer.tuned.changed's "drafting"), or null
const tunedDrafter = (t) => ((t && t.changed) || []).find((c) => c.flag === "drafting") || null;
function showTuneResult(m, again = false) {
  const t = MS.data && MS.data.tuned;
  if (!t) return;
  const kept = Object.keys(t.settings || {}).length > 0 || !!tunedDrafter(t);
  const title = t.failed ? "The tuning did not finish" : kept ? "Tuned for this PC"
    : nothingToTune(t) ? "Nothing to tune here" : t.out_of_time ? "Tuning ran out of time" : "The defaults are already the fastest";
  let body = "";
  if (t.failed) {
    body += `<p>The engine settings stay as they were.</p><p class="muted">${esc(t.failed)}</p>`;
  } else if (nothingToTune(t)) {
    body += "<p>The engine has no other setting to try for this model on this PC.</p>";
  } else if (!t.time) {                                 // (a tuning from an older version: only what it kept was saved)
    const now = (t.current || []).filter((c) => c.value !== null && c.value !== undefined);
    body += `<p>Tuned on ${esc(t.date || "an earlier setup")}, before Mantissa kept what each tuning measured.</p>` +
      (now.length ? "<table><tbody>" + now.map((c) => `<tr><td>${esc(c.label)}</td><td>${tunedValue(c.value)}</td></tr>`).join("") +
        "</tbody></table>" : "");
  } else {
    if (t.tok_s && kept && t.gain > 1) {
      body += `<p><b>${fmt(t.tok_s, 1)} tok/s</b>, ${pct(t.gain).slice(1)} faster than the defaults at ${fmt(t.default_tok_s, 1)} tok/s.</p>`;
    } else if (t.tok_s) {
      body += `<p><b>${fmt(t.tok_s, 1)} tok/s</b> with the default settings, measured on short answers.</p>`;
    }
    if (t.read_tok_s) body += `<p>Prompts are read at <b>${fmt(t.read_tok_s, 0)} tok/s</b>, ${pct(t.read_gain).slice(1)} faster.</p>`;
    const changed = t.changed || [];
    body += changed.length
      ? "<p>What changed:</p><table><thead><tr><th>Setting</th><th>Before</th><th>Now</th></tr></thead><tbody>" +
        changed.map((c) => `<tr><td>${esc(c.label)}</td><td>${tunedValue(c.from)}</td><td>${tunedValue(c.to)}</td></tr>`).join("") +
        "</tbody></table>"
      : t.time ? "<p>Nothing changed in the engine settings.</p>" : "";
    const tried = t.tried || [];
    if (tried.length) {
      body += "<p>What was tried, against the defaults:</p><table><tbody>" +
        tried.map((x) => `<tr><td>${esc(x.what)}</td><td>${x.gain === null ? "did not run" : pct(x.gain)}</td></tr>`).join("") + "</tbody></table>";
    }
    const c = t.confirm;
    if (c) {
      body += `<p>${esc(c.what || c.candidate)}, measured again: ${(c.rounds || []).map(pct).join(", ")}. ` +
        (c.kept ? "Kept.</p>" : "Not kept, because a setting must win every round.</p>");
    }
    if (t.out_of_time) body += "<p>Time ran out first, so the settings not yet confirmed stay at their defaults.</p>";
    if (t.time) body += `<p class="muted">Each setting runs right beside the defaults and is kept only when it is surely faster.</p>`;
  }
  if (t.older) body += "<p>Mantissa has changed since, so tuning again may be faster.</p>";
  const at = !!t.at_defaults;
  const actions = [];
  if (t.can_undo && MS.data.restarts) actions.push({label: "Undo this tuning", run: () => resetTuning(m, true)});
  if (!at && MS.data.restarts) actions.push({label: "Reset to defaults", run: () => resetTuning(m)});
  if (again) actions.push({label: "Tune again", run: () => tuneModel(m)});
  actions.push({label: "Done", primary: true});
  openDialog({title, body, wide: true, actions});
}
// once by itself, the first time the page sees a tuning it has not shown (this browser remembers the last one shown): on
// the Models page the result, elsewhere a toast that leads to it
let tuneTold = 0;
function newTuneResult() {
  const t = MS.data && MS.data.tuned, m = MS.data && MS.data.models.find((x) => x.running);
  if (!t || !t.time || !m || S.dialog) return;
  let seen = 0;
  try { seen = Number(localStorage.getItem("mantissa.tuneSeen") || 0); } catch (e) { /* ignore */ }
  if (t.time <= seen) return;
  if (S.view !== "models") {
    if (t.time > tuneTold) toast("success", "The tuning is done", "", 10000, {label: "See result", run: () => showView("models")});
    tuneTold = t.time;
    return;
  }
  try { localStorage.setItem("mantissa.tuneSeen", String(t.time)); } catch (e) { /* ignore */ }
  showTuneResult(m);
}

// Reset to defaults (POST /api/models/tune-reset): what a tuning sets back to the defaults, the tuning forgotten; or Undo
// this tuning (POST /api/models/tune-undo): what the last tuning changed back as it was.  The running model starts again
async function resetTuning(m, undo = false) {
  if (MS.restart) return;
  const running = m.running && MS.data.restarts;
  const back = ((MS.data.tuned || {}).changed || []).map((c) => `${c.label} ${c.from === null || c.from === undefined ? "default" : DRAFTERS[c.from] || c.from}`);
  const ok = await confirmDialog(undo ? "Undo the last tuning?" : `Reset ${titleOf(m)} to the default engine settings?`,
    (undo ? `<p>${esc(and(back))} come${back.length === 1 ? "s" : ""} back.</p>` : "<p>The tuning for this PC is undone and forgotten.</p>") +
    (running ? `<ul><li>Mantissa restarts with ${undo ? "them" : "the defaults"} after the current answer, a few minutes.</li>` +
      "<li>Your chats stay.</li></ul>" : ""), running ? (undo ? "Undo and restart" : "Reset and restart") : undo ? "Undo" : "Reset");
  if (!ok) return;
  try {
    const out = await api(undo ? "api/models/tune-undo" : "api/models/tune-reset", {method: "POST", body: {file: m.file}});
    closeSheet();
    if (out.restarts) { watchRestart({why: undo ? "undo" : "reset", file: m.file, name: titleOf(m)}); return; }
    toast("success", undo ? "Tuning undone" : "Back to the defaults", out.changed ? "They apply from the next start." : "", 6000);
    loadModels();
  } catch (e) {
    toast("error", undo ? "Not undone" : "Not reset", e.message, 8000);
  }
}

async function saveSettings(m) {
  if (MS.saving) return;
  // the running model's, where Mantissa starts again by itself: the reload is said and confirmed first, as a switch is
  if (m.running && MS.data.restarts) {
    const ok = await confirmDialog(`Restart ${titleOf(m)} with these engine settings?`,
      `<p>Mantissa saves them into <code>${esc(m.file)}</code> and reloads the model, a few minutes.</p>` +
      "<ul><li>Your chats stay.</li>" +
      "<li>Apps get a “try again” until it's back.</li>" +
      (S.busy ? "<li>The current answer finishes first.</li>" : "") + "</ul>", "Save and restart");
    if (!ok) return;
  }
  MS.saving = true;
  emit();
  try {
    const out = await api("api/models/settings", {method: "POST", body: {file: m.file, settings: toSend(MS.draft)}});
    MS.saving = false;
    closeSheet();
    if (out.restarts) { watchRestart({why: "settings", file: m.file, name: titleOf(m)}); return; }
    toast("success", "Engine settings saved", m.running
      ? `Saved into ${m.file}. They apply from the next start.`
      : `Saved into ${m.file}. They apply when you switch to it.`, 8000);
    loadModels();
  } catch (e) {
    MS.check = e.message;
    toast("error", "Not saved", e.message, 8000);
  } finally {
    MS.saving = false;
    emit();
  }
}

// the running model's context size alone: reloaded in place (POST /api/context, saved into its config), the same as
// Settings > Chat defaults > Context size and the chat's model menu - one setting in three places
const chatTokens = () => (S.ctx && S.ctx.tokens != null ? S.ctx.tokens : S.current ? estimateTokens(S.current.messages) : 0);
async function reloadContext(n) {
  if (await confirmContext(n, chatTokens())) closeSheet();
}

// that context size, changed where it is shown (Settings > Chat defaults; `small`: a row opened in the chat's model menu):
// the slider with what a size costs - the engine's measurement, else what a context is - and, once it is moved, what the
// reload means beside its button
export function RunningContext({id, small}) {
  const c = S.ctxInfo, stops = ctxStops(), r = S.reload;
  const [pick, setPick] = useState(null), box = useRef(null);
  const v = stops.includes(pick) ? pick : c && c.context, changed = !!c && v !== c.context && !r;
  useEffect(() => { if (small && changed && box.current) box.current.scrollIntoView({block: "nearest"}); }, [changed]);
  if (!c) return html`<p class="set-note">This server can't change its context from here.</p>`;
  const e = ctxEstimate(v);
  const line = r ? `Reloading with a ${ctxfmt(r.to)} context…` : ctxHint(v, {live: true, now: c.context});
  const measured = r || /^≈/.test(line), warns = [];
  if (changed) {
    const tested = c.tested || 262144;                 // (the largest context run end to end on this engine)
    if (v > tested) warns.push(`Beyond ${ctxfmt(tested)} is untested on this engine.`);
    if (e && e.vram && e.gb > e.vram * 0.6) warns.push("Leaves little GPU memory: answers slow down and it may not start.");
    // (8 GB kept for the system: the pinned cache comes out of the RAM the experts not in VRAM use)
    if (e && e.ram && e.free != null && e.delta > e.free - 8) warns.push("Needs more RAM than is free: answers slow down and it may not start.");
    warns.push("Reload the model to apply the change.");
  }
  const reload = async () => { if (await confirmContext(v, chatTokens())) setPick(null); };
  return html`<${CtxSlider} id=${id} label=${small ? "" : undefined} value=${v} now=${c.context} stops=${stops} disabled=${!!r || !!MS.restart}
      sub=${small ? null : measured ? "How much text the model can hold at once." : line} hint=${measured || (small && !changed) ? line : null} onChange=${setPick}/>
    ${changed ? html`<div class="callout callout--warn" ref=${box}><span>${warns.join(" ")}</span>
      <button type="button" class="btn btn--primary btn--sm" disabled=${!!MS.restart} onClick=${reload}>Reload with ${ctxfmt(v)}</button></div>` : null}`;
}

const whole = (v) => v === "" || v == null || /^\s*\d+\s*$/.test(String(v));
const decimal = (v) => v === "" || v == null || /^\s*(\d+\.?\d*|\.\d+)\s*$/.test(String(v));

function Row({label, flag, hint, changed, children, below, warn}) {
  return html`<div class="mdl-field">
    <div class="mdl-field__top">
      <span class="mdl-field__text"><span class="mdl-field__name"><span title=${flag}>${label}</span>
        ${changed ? html`<i class="mdl-dot" role="img" aria-label="changed" title="Changed, not saved yet"></i>` : null}</span>
        ${hint ? html`<span class="mdl-field__hint">${hint}</span>` : null}</span>
      ${children ? html`<span class="mdl-field__ctl">${children}</span>` : null}
    </div>
    ${below}
    ${warn ? html`<div class="mdl-warn">${warn}</div>` : null}
  </div>`;
}
const Num = ({label, value, ph, unit, on}) => html`<span class="mdl-num">
  <input class=${`input input--num${whole(value) ? "" : " is-bad"}`} inputmode="numeric" aria-label=${label} value=${value ?? ""}
    placeholder=${ph} onInput=${(e) => on(e.target.value)}/>${unit ? html`<span>${unit}</span>` : null}</span>`;
const Dec = ({label, value, ph, unit, on}) => html`<span class="mdl-num">
  <input class=${`input input--num${decimal(value) ? "" : " is-bad"}`} inputmode="decimal" aria-label=${label} value=${value ?? ""}
    placeholder=${ph} onInput=${(e) => on(e.target.value.replace(",", "."))}/>${unit ? html`<span>${unit}</span>` : null}</span>`;
function Stepper({label, value, min, max, on}) {
  const v = Number(value) || min;
  return html`<span class="mdl-step" role="group" aria-label=${label}>
    <button type="button" aria-label="Fewer" disabled=${v <= min} onClick=${() => on(v - 1)}><${Icon} name="minus" sm/></button>
    <b aria-live="polite">${v}</b>
    <button type="button" aria-label="More" disabled=${v >= max} onClick=${() => on(v + 1)}><${Icon} name="plus" sm/></button></span>`;
}
// a choice of "auto" and a number of one's own (the expert cache, the prompt chunk)
function AutoOr({label, k, d, dflt, unit, subLabel}) {
  const set = d[k] != null && d[k] !== "";
  return {ctl: html`<${Seg} label=${label} value=${set ? "set" : "auto"} options=${[{id: "auto", label: "Auto"}, {id: "set", label: "Set"}]}
      onChange=${(v) => setDraft({[k]: v === "auto" ? null : String(dflt)})}/>`,
    below: set ? html`<div class="mdl-sub"><span>${subLabel}</span><${Num} label=${subLabel} value=${d[k]} ph=${String(dflt)} unit=${unit}
      on=${(v) => setDraft({[k]: v})}/></div>` : null};
}

// the Context size: Settings > Chat defaults's slider (ui.js' CtxSlider) over this model's own range (up to the context it was
// trained for: GET /api/models' context_range), with the same line under it (server.js' ctxHint). `cost`: the cache's
// bytes per token as the draft sets it (ctxHint's vram); `keys`: the settings that change it - while
// none does, the running model's line is the engine's own measurement, as in Settings
function contextRow(m, d, ch, cost, keys = [], extra = null, note = null) {
  const s = m.settings, r = m.context_range || {min: 4096, max: 262144, tested: 262144};
  const n = Number(d.context), now = Number(s.context), stops = ctxStopsIn(r, now, n);
  const warn = [n !== now && n > r.tested ? `Beyond ${ctxfmt(r.tested)} is untested on this engine.` : null, extra].filter(Boolean).join(" ");
  return html`<${Row} label="Context size" flag="--max-context" changed=${ch("context")} warn=${warn || null}
    hint=${[m.running ? "Same as Settings › Chat defaults › Context size." : null, note].filter(Boolean).join(" ") || null}
    below=${html`<${CtxSlider} id=${`mdl-ctx-${m.file}`} label="" value=${n} now=${now} stops=${stops}
      hint=${ctxHint(n, {live: m.running && !ch(...keys), now, ...cost})} onChange=${(v) => setDraft({context: v})}/>`}/>`;
}

function fieldsOf(m, d) {
  const s = m.settings, ch = (...ks) => ks.some((k) => !same(d[k], s[k]));
  const only = (MS.data.gpus || []).length === 1 && d.gpus.every((x) => x === MS.data.gpus[0].index);   // (nothing to pick)
  const gpus = only ? null : html`<${Row} label="GPUs" flag="gpu" changed=${ch("gpus")} hint="The model is split across the GPUs picked."
    warn=${m.family === "mistral5" && !onLlama(m) && d.gpus.length > 1 ? "Mistral 5 Nano's engine runs on one GPU: pick one." : null}
    below=${html`<div class="mdl-gpus">${(MS.data.gpus || []).map((g) => {
      const on = d.gpus.includes(g.index);
      return html`<button type="button" role="checkbox" aria-checked=${String(on)} class="mdl-gpu"
        onClick=${() => { if (on && d.gpus.length === 1) return; setDraft({gpus: on ? d.gpus.filter((x) => x !== g.index) : [...d.gpus, g.index].sort((a, b) => a - b)}); }}>
        <span class="mdl-gpu__box">${on ? html`<${Icon} name="check" sm/>` : null}</span>
        <span><b>GPU ${g.index}</b><span>${[shortGpu(g.name), g.vram_gb ? `${fmt(g.vram_gb)} GB` : null].filter(Boolean).join(" · ") || "on this PC"}</span></span></button>`;
    })}</div>`}/>`;
  return onLlama(m) ? llamaFields(m, d, s, ch, gpus) : m.family === "qwen" ? qwenFields(m, d, s, ch, gpus)
    : m.family === "gemma4" || m.family === "moe" ? gemma4Fields(m, d, s, ch, gpus)
    : m.family === "mistral5" ? mistral5Fields(m, d, s, ch, gpus) : ik2Fields(m, d, s, ch, gpus);
}

// a model on llama.cpp, which places it in the free memory by itself: every setting empty is llama.cpp's own (what it has
// no field for is the Advanced tab's "More llama.cpp options"; a KV cache pair without a button is written there)
const LLAMA_KV = [{id: "fp16", label: "FP16", title: "Exact, the largest"}, {id: "q8_0", label: "Q8_0", title: "About half the size"},
                  {id: "q4_0", label: "Q4_0", title: "The smallest"}];
function llamaFields(m, d, s, ch, gpus) {
  // (serve/llamacpp.py's FIT_TARGET_MIB beside an image encoder or a DFlash drafter)
  const free = d.images || d.draft === "dflash" ? "256" : "1024";
  const num = ({label, k, flag, hint, ph, unit}) => html`<${Row} label=${label} flag=${flag} changed=${ch(k)} hint=${hint}
      warn=${whole(d[k]) ? null : "A whole number, or empty."}>
      <${Num} label=${label} value=${d[k]} ph=${ph} unit=${unit} on=${(v) => setDraft({[k]: v})}/><//>`;
  return [
    {label: "Model", rows: [contextRow(m, d, ch, {}, ["kv"]),
      m.choices.images ? html`<${Row} label="Images" flag="vision" changed=${ch("images")} hint="Lets the model read images.">
        <${Switch} label="Images" on=${d.images} onChange=${(v) => setDraft({images: v})}/><//>` : null,
      m.choices.draft.length ? html`<${Row} label="Drafting" flag="--spec-type" changed=${ch("draft")}
        hint="Guesses the next words. Helps most when the whole model fits in VRAM.">
        <${Seg} label="Drafting" value=${d.draft} options=${m.choices.draft.map((id) => ({id, label: id === "none" ? "Off" : DRAFTERS[id]}))}
          onChange=${(v) => setDraft({draft: v})}/><//>` : null].filter(Boolean)},
    {label: "GPUs and memory", rows: [gpus,
      num({label: "VRAM kept free", k: "reserve_mib", flag: "--fit-target", ph: free, unit: "MiB", hint: `For other programs. Empty: ${free} MiB.`}),
      html`<${Row} label="KV cache" flag="--cache-type-k" changed=${ch("kv")} hint="Smaller formats leave more VRAM for the model.">
        <${Seg} label="KV cache" value=${d.kv} options=${LLAMA_KV} onChange=${(v) => setDraft({kv: v})}/><//>`,
      m.choices.experts ? num({label: "Expert cache", k: "expert_mib", flag: "--moe-cache-mib", ph: "off", unit: "MiB",
        hint: "VRAM for the experts in use. Empty: off."}) : null].filter(Boolean)},
    {label: "Speed", rows: [
      num({label: "CPU threads", k: "cpu_threads", flag: "--threads", ph: "auto", unit: "threads", hint: "Empty: llama.cpp picks."}),
      num({label: "Prompt batch", k: "prefill_chunk", flag: "--ubatch-size", ph: "512", unit: "tokens",
        hint: "Larger reads prompts faster and takes more VRAM. Empty: 512."})]},
  ];
}

// Mistral 5 Nano's (mantissa-nemochonk: one GPU; it stops at a flag it does not know, so only its own are offered, the
// others are environment variables; pictures through its "vision" entry)
function mistral5Fields(m, d, s, ch, gpus) {
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, {}),
      html`<${Row} label="Images" flag="vision" changed=${ch("images")}
        hint=${m.choices.images ? "Lets the model read images."
          : "This model was set up without its image encoder."}>
        <${Switch} label="Images" on=${d.images} disabled=${!m.choices.images && !d.images} onChange=${(v) => setDraft({images: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus]},
    {label: "Speed", rows: [
      ...(m.choices.draft.includes("mtp") ? [html`<${Row} label="Drafting" flag="--mtp" changed=${ch("draft")}
        hint="The MTP head guesses the next tokens for the model to check. Faster on code.">
        <${Seg} label="Drafting" value=${d.draft} options=${[{id: "mtp", label: "MTP"}, {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`] : []),
      html`<${Row} label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")}
        hint="Compute the experts not in VRAM. Empty: chosen from your CPU."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`]},
  ];
}

// Gemma 4's (mantissa-gemma4: one GPU, one answer at a time, text only; it stops at a flag it does not know, so only its own
// are offered) - and any other mixture-of-experts model added on the same engine (family "moe")
function gemma4Fields(m, d, s, ch, gpus) {
  return [
    {label: "Model", rows: [contextRow(m, d, ch, {})]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="Expert cache" flag="--cache-gb" changed=${ch("cache_gb")}
        hint="The VRAM the experts are cached in. Empty: the free VRAM, less 700 MB."
        warn=${[decimal(d.cache_gb) ? null : "A number of GB, or empty for the default.",
                d.gpus.length > 1 ? `${m.family === "moe" ? "This engine" : "Gemma 4's engine"} runs on one GPU: pick one.` : null].filter(Boolean).join(" ") || null}>
        <${Dec} label="Expert cache" value=${d.cache_gb} ph="auto" unit="GB" on=${(v) => setDraft({cache_gb: v})}/><//>`]},
    {label: "Speed", rows: [
      ...(m.choices.draft.includes("mtp") ? [html`<${Row} label="Drafting" flag=${m.family === "moe" ? "--mtp-nextn" : "--mtp"} changed=${ch("draft")}
        hint=${m.family === "moe" ? "The model's own MTP layer drafts a few tokens for it to check: the same answer, faster."
          : "Gemma 4's MTP drafter drafts a few tokens for the model to check: the same answer, about 10% faster. Its layers take a little of the expert cache."}>
        <${Seg} label="Drafting" value=${d.draft} options=${[{id: "mtp", label: "MTP"}, {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`] : []),
      html`<${Row} label="Prompt chunk" flag="--chunk" changed=${ch("prefill_chunk")}
        hint="The prompt tokens one pass reads at most. Empty: the engine's own."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")}
        hint="The threads that compute the experts not in VRAM on the CPU. 0: none, they wait for the GPU. Empty: chosen from your CPU."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`]},
  ];
}

// Inkling 2's (mantissa-ik2: it stops at a flag it does not know, so only its own are offered; pictures through its "vision"
// entry - mantissa-vision and the model's mmproj)
function ik2Fields(m, d, s, ch, gpus) {
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, {}, ["parallel"]),
      html`<${Row} label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint="Up to 8. Each one takes VRAM from the experts."
        warn=${d.parallel > 1 && d.gpus.length > 1 ? "More than one answer at once needs a single GPU picked." : null}>
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`,
      html`<${Row} label="Images" flag="vision" changed=${ch("images")}
        hint=${m.choices.images ? "Lets the model read images."
          : "Set up without images. Run the setup again to add them."}>
        <${Switch} label="Images" on=${d.images} disabled=${!m.choices.images && !d.images} onChange=${(v) => setDraft({images: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="Expert cache" flag="--cache-gb" changed=${ch("cache_gb")}
        hint="VRAM for experts. Empty: sized from free memory."
        warn=${decimal(d.cache_gb) ? null : "A number of GB, or empty for the default."}>
        <${Dec} label="Expert cache" value=${d.cache_gb} ph="auto" unit="GB" on=${(v) => setDraft({cache_gb: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} label="Prompt chunk" flag="--chunk" changed=${ch("prefill_chunk")}
        hint="Most prompt tokens read in one pass. Empty: sized from free memory."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} label="CPU threads" flag="--threads" changed=${ch("cpu_threads")} hint="Empty: the engine picks."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`]},
  ];
}

// Qwen4's (the `mantissa` engine's Qwen path; pictures through mantissa-vision and the model's mmproj).  Its KV cache's VRAM a
// context token, by format: 10 sparse-attention layers' K and V plus the indexer's pooled keys (mantissa.py's QWEN4_KV_BYTES
// for INT8)
const QWEN_KV = [{id: "fp16", label: "FP16", bytes: 21760, title: "Exact, the largest"},
                 {id: "int8", label: "INT8", bytes: 11840, title: "The setup's default"},
                 {id: "k8v4", label: "K8 V4", bytes: 9440, title: "Smaller"}, {id: "q4_0", label: "Q4_0", bytes: 7040, title: "4-bit, the smallest"},
                 {id: "nvfp4", label: "NVFP4", bytes: 7040, title: "The 4-bit format Qwen4 was trained for, fastest on an RTX 50"}];
function qwenFields(m, d, s, ch, gpus) {
  const mtp = m.choices.draft.includes("mtp"), df = m.choices.draft.includes("dflash2"),
    auto = m.choices.draft.includes("auto");
  const kv = QWEN_KV.find((f) => f.id === d.kv) || QWEN_KV[0];
  const ec = AutoOr({label: "Expert cache", k: "expert_cache", d, dflt: 8000, unit: "experts", subLabel: "Experts in the GPU's pool"});
  const pf = AutoOr({label: "Prompt chunk", k: "prefill", d, dflt: 4096, unit: "tokens", subLabel: "Tokens a prompt is read in at a time"});
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, {vram: kv.bytes}, ["kv"]),
      html`<${Row} label="Images" flag="vision" changed=${ch("images")}
        hint=${m.choices.images ? "Lets the model read images. Uses no VRAM until a picture arrives."
          : "Set up without images. Run the setup again to add them."}>
        <${Switch} label="Images" on=${d.images} disabled=${!m.choices.images && !d.images} onChange=${(v) => setDraft({images: v})}/><//>`,
      html`<${Row} label="Drafting" changed=${ch("draft")}
        hint=${(auto ? "Auto picks the faster drafter for each stretch of text. " : "") +
          (df ? "DFlash 2 drafts instead of MTP. " : "") +
          (mtp ? "Drafts tokens ahead for speed. Answers stay the same."
          : "No MTP drafter yet. The setup builds it.")}>
        <${Seg} label="Drafting" value=${d.draft} options=${[...(auto ? [{id: "auto", label: "Auto"}] : []),
          ...(df ? [{id: "dflash2", label: "DFlash 2"}] : []),
          ...(mtp ? [{id: "mtp", label: "MTP"}] : []), {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="VRAM kept free" flag="--vram-reserve-mib" changed=${ch("reserve_mib")}
        hint="For the driver, the desktop and other programs. Empty: 700 MiB."
        warn=${whole(d.reserve_mib) ? null : "A whole number of MiB, or empty for the default."}>
        <${Num} label="VRAM kept free" value=${d.reserve_mib} ph="700" unit="MiB" on=${(v) => setDraft({reserve_mib: v})}/><//>`,
      html`<${Row} label="Expert cache" flag="--expert-cache" changed=${ch("expert_cache")}
        hint="Auto uses the free VRAM. A number caps how many experts."
        below=${ec.below} warn=${whole(d.expert_cache) ? null : "A whole number, or Auto."}>${ec.ctl}<//>`,
      html`<${Row} label="Experts in RAM" flag="MANTISSA_EXPERT_RAM_GB" changed=${ch("ram_gb")}
        hint="RAM for experts that don't fit on the GPU. Empty: all that is free."
        warn=${whole(d.ram_gb) ? null : "A whole number of GB, or empty."}>
        <${Num} label="Experts in RAM" value=${d.ram_gb} ph="auto" unit="GB" on=${(v) => setDraft({ram_gb: v})}/><//>`,
      html`<${Row} label="Low memory" flag="MANTISSA_SPILL" changed=${ch("low_memory")}
        hint="Frees RAM for other apps when it runs low. Answers may slow then.">
        <${Switch} label="Low memory" on=${!!d.low_memory} onChange=${(v) => setDraft({low_memory: v})}/><//>`]},
    {label: "Prompts and cache", rows: [
      html`<${Row} label="Prompt chunk" flag="--prefill" changed=${ch("prefill")}
        hint="Auto takes the largest chunk the expert pool can lend."
        below=${pf.below} warn=${whole(d.prefill) ? null : "A whole number, or Auto."}>${pf.ctl}<//>`,
      html`<${Row} label="KV cache" flag="--kv" changed=${ch("kv")}
        hint="Smaller formats leave more VRAM for experts. INT8 is the default.">
        <${Seg} label="KV cache" value=${kv.id} options=${QWEN_KV.map((f) => ({id: f.id, label: f.label, title: f.title}))}
          onChange=${(v) => setDraft({kv: v})}/><//>`]},
  ];
}

// the command as "--flag value" pairs, one a line; the pairs the saved command does not have are the changes
function pairs(args) {
  const out = [];
  for (let i = 0; i < args.length; i += 1) {
    const a = String(args[i]), v = args[i + 1];
    if (v != null && a.startsWith("--") && !String(v).startsWith("--")) { out.push([a, String(v)]); i += 1; } else out.push([a, null]);
  }
  return out;
}
function Command({c, saved}) {
  if (!c) return null;
  const was = new Set(pairs(saved ? saved.args : []).map((p) => p.join(" ")));
  const envWas = (saved && saved.env) || {};       // (a variable is new when the saved command has it otherwise)
  const segs = [];
  for (const [k, v] of Object.entries(c.env || {})) segs.push({t: `${k}=${v} \\\n`, cls: saved && envWas[k] !== v ? "is-new" : "c-env"});
  segs.push({t: c.exe, cls: "c-exe"});
  for (const [a, v] of pairs(c.args)) {
    const isNew = saved && !was.has([a, v].join(" "));
    segs.push({t: " \\\n  ", cls: ""}, {t: a, cls: isNew ? "is-new" : "c-flag"});
    if (v != null) segs.push({t: ` ${v}`, cls: isNew ? "is-new" : ""});
  }
  return html`<pre class="mdl-cmd">${segs.map((x) => html`<span class=${x.cls}>${x.t}</span>`)}</pre>`;
}

function Editor({m}) {
  const d = MS.draft, s = m.settings;
  if (!d) return null;
  const rows = d.envRows || Object.entries(d.env || {});
  const setEnv = (r) => setDraft({envRows: r});
  const tabs = [...fieldsOf(m, d), {label: "Advanced", adv: true}];
  const tab = Math.min(MS.tab, tabs.length - 1);
  const sent = toSend(d);
  const changed = changedKeys(m, sent);
  const envChanged = !same(sent.env, s.env);
  const bad = Object.entries(d).some(([k, v]) => (NUMS.includes(k) && !whole(v)) || (DECS.includes(k) && !decimal(v)));
  const canSave = changed.length > 0 && !bad && !MS.check && !MS.saving && !MS.restart && !isTuning();
  const restarts = m.running && MS.data.restarts;
  // (the running model's context size alone, on a server that reloads it in place: Settings' reload, not a restart)
  const ctxOnly = m.running && changed.length === 1 && changed[0] === "context" && !envChanged && !!S.ctxInfo && !S.reload;
  const more = onLlama(m), moreChanged = more && !same(sent.more, s.more);
  const moreBad = more && tabs[tab].adv && /^More llama\.cpp options: (.)(.*)$/.exec(MS.check);   // (said under its own field)
  const tabDot = (t) => (t.adv ? envChanged || moreChanged : t.rows.some((r) => r && r.props && r.props.changed));
  const tabWarn = (t) => !t.adv && t.rows.some((r) => r && r.props && r.props.warn);
  const keysOf = (e) => {
    if (!["ArrowRight", "ArrowLeft"].includes(e.key)) return;
    e.preventDefault();
    const list = e.currentTarget;                  // (null once the event is over)
    MS.tab = (tab + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    emit();
    setTimeout(() => { const b = list.querySelector('[aria-selected="true"]'); if (b) b.focus(); }, 0);
  };
  const id = `mdl-${m.file.replace(/[^a-z0-9]/gi, "-")}`;
  return html`<div class="mdl-edit" role="region" aria-label=${`Engine settings for ${titleOf(m)}`}>
    <div class="mdl-edit__head"><h3>Engine settings</h3><code>${m.file}</code></div>
    <div class="mdl-tabs" role="tablist" aria-label="Engine settings" onKeyDown=${keysOf}>
      ${tabs.map((t, i) => html`<button type="button" role="tab" id=${`${id}-t${i}`} aria-controls=${`${id}-p`} aria-selected=${String(i === tab)}
        tabIndex=${i === tab ? 0 : -1} onClick=${() => { MS.tab = i; emit(); }}>${t.label}
        ${tabWarn(t) ? html`<i class="mdl-dot mdl-dot--warn" role="img" aria-label="needs a look"></i>`
          : tabDot(t) ? html`<i class="mdl-dot" role="img" aria-label="changed"></i>` : null}</button>`)}
    </div>
    <div class="mdl-panel" role="tabpanel" id=${`${id}-p`} aria-labelledby=${`${id}-t${tab}`}>
      ${tabs[tab].adv ? html`
        ${more ? html`<${Row} label="More llama.cpp options" flag="args" changed=${moreChanged} hint="Added to llama-server's command as you write them."
          below=${html`<textarea class="input mdl-mono mdl-more-opts" rows="2" spellcheck="false" aria-label="More llama.cpp options"
            placeholder="--flash-attn on --n-cpu-moe 12" value=${d.more} onInput=${(e) => setDraft({more: e.target.value})}></textarea>`}
          warn=${moreBad ? `${moreBad[1].toUpperCase()}${moreBad[2]}.` : null}/>` : null}
        <${Row} label="Environment" flag="env" changed=${envChanged} hint=${html`Variables the engine starts with, as <code>--env KEY=VALUE</code>.`}
          below=${html`<div class="mdl-env">${rows.map(([k, v], i) => html`<div class="mdl-env__row" key=${i}>
              <input class="input mdl-mono" aria-label="Variable name" placeholder="NAME" value=${k}
                onInput=${(e) => setEnv(rows.map((r, j) => (j === i ? [e.target.value.trim(), r[1]] : r)))}/>
              <span aria-hidden="true">=</span>
              <input class="input mdl-mono" aria-label=${`Value of ${k || "the variable"}`} placeholder="value" value=${v}
                onInput=${(e) => setEnv(rows.map((r, j) => (j === i ? [r[0], e.target.value] : r)))}/>
              <button type="button" class="icon-btn icon-btn--sm" aria-label=${`Remove ${k || "this variable"}`}
                onClick=${() => setEnv(rows.filter((_, j) => j !== i))}><${Icon} name="close" sm/></button></div>`)}
            <button type="button" class="btn btn--ghost btn--sm mdl-link" onClick=${() => setEnv([...rows, ["", ""]])}><${Icon} name="plus" sm/>Add a variable</button></div>`}/>
        <div class="mdl-field mdl-field--last"><span class="mdl-field__text"><span class="mdl-field__name"><span>The engine's command</span></span>
          <span class="mdl-field__hint">What Mantissa runs, changes in purple. A new setup keeps them.</span></span>
          <${Command} c=${MS.preview} saved=${m.command}/></div>`
      : tabs[tab].rows}
    </div>
    ${restarts && canTune(m) && !tab ? html`<${Row} label="Tune for this PC" hint=${tunedLine()}>
        ${MS.data.tuned ? html`<button type="button" class="btn btn--ghost btn--sm" aria-haspopup="dialog"
          onClick=${() => showTuneResult(m)}>See result</button>` : null}
        ${MS.data.tuned && !MS.data.tuned.at_defaults ? html`<button type="button" class="btn btn--ghost btn--sm" aria-haspopup="dialog"
          disabled=${!!MS.restart || MS.saving || isTuning() || changed.length > 0} title=${changed.length ? "Save or cancel the changes first" : ""}
          onClick=${() => resetTuning(m)}>Reset to defaults</button>` : null}
        <button type="button" class="btn btn--secondary btn--sm" disabled=${!!MS.restart || MS.saving || isTuning() || changed.length > 0}
          title=${changed.length ? "Save or cancel the changes first" : ""} onClick=${() => tuneModel(m)}>Tune now</button><//>` : null}
    ${MS.check && !moreBad ? html`<div class="mdl-warn mdl-warn--err" role="alert">${MS.check}</div>` : null}
    ${changed.length ? html`<p class="mdl-note">${ctxOnly
      ? `The model reloads with a ${ctxfmt(sent.context)} context, a few minutes.`
      : restarts
      ? `Mantissa restarts with these after the current answer, a few minutes. The old ones stay in ${m.file}.prev.`
      : m.running ? `Saved into ${m.file}. They apply from the next start.`
      : `Saved into ${m.file}. They apply when you switch to it.`}</p>` : null}
    <div class="mdl-edit__foot">
      <span class=${`mdl-count${changed.length ? " is-on" : ""}`}>${changed.length ? `${changed.length} change${changed.length === 1 ? "" : "s"}` : "No changes"}</span>
      <button type="button" class="btn btn--ghost btn--sm mdl-link" onClick=${() => { MS.draft = JSON.parse(JSON.stringify(m.setup)); setDraft({}); }}
        disabled=${same(toSend(d), toSend(m.setup))}><${Icon} name="undo" sm/>Reset to the setup's values</button>
      <span class="mdl-grow"></span>
      <button type="button" class="btn btn--secondary" onClick=${closeSheet}>Cancel</button>
      ${ctxOnly ? html`<button type="button" class="btn btn--primary" disabled=${!canSave} onClick=${() => reloadContext(sent.context)}>
          Reload with ${ctxfmt(sent.context)}</button>`
        : html`<button type="button" class="btn btn--primary" disabled=${!canSave} title=${isTuning() ? "Wait for the tuning to end" : ""} onClick=${() => saveSettings(m)}>
        ${MS.saving ? "Saving…" : restarts ? "Save and restart" : "Save"}</button>`}
    </div>
  </div>`;
}

// ------------------------------------------------------------------ deleting a model (POST /api/models/delete)
// MS.del: the dialog ({m, plan: what its files are (a dry run), files: the box ticked, then: the model to switch to
// when m is the one running, busy, err, from: the button}); MS.gone: what was deleted, said at the top of the page
const bytes = (b) => (b >= 1e9 ? `${fmt(b / 1e9, 1)} GB` : b >= 1e6 ? `${fmt(b / 1e6)} MB`
  : b >= 1e3 ? `${fmt(b / 1e3)} KB` : `${fmt(b || 0)} bytes`);
const nameOf = (file) => { const x = MS.data && MS.data.models.find((m) => m.file === file); return x ? titleOf(x) : file; };
const and = (xs) => (xs.length > 1 ? `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}` : xs[0] || "");
// the models the running one can be switched to before it is deleted (the most recently used first)
const startable = () => (MS.data ? MS.data.models.filter((x) => !x.running && x.ok) : []);

// why a model's Delete is off, said beside it (null: it can be deleted). The running one: only by switching to another
// model first (Mantissa deletes it at the next start, once nothing runs from it); never while it is loaded.
function deleteBlock(m) {
  if (MS.restart) return "Mantissa is starting again: delete when it is back.";
  if (!m.running) return null;
  if (!MS.data.restarts) return "It's running, and this server can't switch by itself. Start another model first.";
  if (!startable().length) return "It's running and no other model can replace it. Set up another one first.";
  return null;
}

async function askDelete(m) {
  if (deleteBlock(m)) return;
  const d = {m, plan: MS.plans[m.file] && !MS.plans[m.file].loading ? MS.plans[m.file] : null, files: false,
             then: m.running ? (startable()[0] || {}).file || null : null, busy: false, err: null, from: document.activeElement};
  d.files = !!(d.plan && d.plan.ok && d.plan.items.length);   // (Delete frees the disk: its files ticked, named first)
  MS.del = d;
  emit();
  if (d.plan) return;
  const p = await loadPlan(m, true);
  if (MS.del !== d) return;
  d.plan = p;
  d.files = !!(p.ok && p.items.length);
  emit();
}

function closeDelete() {
  const d = MS.del;
  if (!d || d.busy) return;
  MS.del = null;
  emit();
  if (d.from && d.from.focus && document.contains(d.from)) d.from.focus();
}

async function deleteModel() {
  const d = MS.del;
  if (!d || d.busy || !d.plan) return;
  d.busy = true;
  d.err = null;
  emit();
  try {
    const out = await api("api/models/delete", {method: "POST", body: {file: d.m.file, files: d.files, then: d.then}});
    if (out.deleting) {                              // (the running one: Mantissa switches, the next start deletes it)
      MS.del = null;
      MS.sheet = null;
      closeEditor();
      watchRestart({why: "switch", file: out.to, name: nameOf(out.to)});
      return;
    }
    MS.gone = {name: titleOf(d.m), files: d.files, freed: out.freed, folder: d.m.folder, users: []};
    MS.del = null;
    if (MS.sheet && MS.sheet.file === d.m.file) { MS.sheet = null; closeEditor(); }
    await loadModels();
    const h = document.querySelector(".mdl__page h1");
    if (h) { h.tabIndex = -1; h.focus(); }         // (its card is gone: the keyboard goes to the page's top)
  } catch (e) {
    d.busy = false;
    d.err = `It was not deleted: ${e.message}`;
    emit();
  }
}

// its files, said: "Its 3 GGUF files, the pack Mantissa built from them, its image encoder and its drafter (0.7 GB)."
function filesSaid(p) {
  const parts = [];
  if (p.gguf) parts.push(p.gguf === 1 ? "its GGUF file" : `its ${p.gguf} GGUF files`);
  if (p.pack) parts.push(p.gguf ? "the pack Mantissa built from them" : "the pack Mantissa built");
  if (p.vision) parts.push("its image encoder");
  if (p.drafter != null) parts.push(`its drafter (${bytes(p.drafter)})`);
  const s = and(parts);
  return s ? `${s[0].toUpperCase()}${s.slice(1)}.` : "";
}

// what deleting it deletes (each folder or file, its size) and what stays because another model uses it
const GOES = {folder: "Its folder", pack: "The pack Mantissa built", gguf: "A model file", vision: "Its image encoder", drafter: "Its drafter"};
const STAYS = {folder: "The folder", pack: "The pack", vision: "The image encoder", drafter: "The drafter"};
const baseName = (p) => String(p).split(/[\\/]/).filter(Boolean).pop() || String(p);
function PlanList({p}) {
  const shared = p.shared || [];
  return html`${p.items.length ? html`<ul class="mdl-files" aria-label="Deleted with it">${p.items.map((i) => html`<li key=${i.path}>
      <${Icon} name=${i.what === "folder" ? "folder" : "disk"} sm/>
      <span class="mdl-files__text"><span><b>${baseName(i.path)}</b> · ${GOES[i.what] || i.what}</span><code>${i.path}</code></span>
      <b class="mdl-files__size">${bytes(i.bytes)}</b></li>`)}</ul>` : null}
    ${shared.length ? html`<div class="mdl-files__cap">Kept: another model uses ${shared.length > 1 ? "them" : "it"}</div>
      <ul class="mdl-files mdl-files--kept" aria-label="Kept, another model uses them">${shared.map((s) => {
        const users = and((s.users || []).map(nameOf));
        return html`<li key=${`${s.what}:${s.path}`}><${Icon} name=${s.what === "folder" ? "folder" : "disk"} sm/>
          <span class="mdl-files__text"><span><b>${s.what === "gguf" ? `${s.files} model file${s.files === 1 ? "" : "s"}` : STAYS[s.what] || s.what}</b>
            ${" "}· ${users} ${(s.users || []).length > 1 ? "use" : "uses"} ${s.what === "gguf" && s.files > 1 ? "them" : "it"} too</span><code>${s.path}</code></span>
          <span class="mdl-files__size">stays</span></li>`;
      })}</ul>` : null}
    ${p.linked ? html`<p class="mdl-del__note">${p.linked} file${p.linked === 1 ? " in it is a hard link" : "s in it are hard links"} of another
      model's copy: deleting ${p.linked === 1 ? "it" : "them"} frees nothing, and that copy stays (not counted above).</p>` : null}
    ${(p.kept || []).map((k) => html`<p class="mdl-del__note">${k}</p>`)}`;
}

function DeleteDialog() {
  const box = useRef(null);
  useEffect(() => {   // (it destroys something: the keyboard starts on Cancel, so a stray Enter does not confirm it)
    setTimeout(() => { const b = box.current && box.current.querySelector(".dialog__actions .btn--secondary"); if (b) b.focus(); }, 0);
  }, []);
  const d = MS.del;
  if (!d) return null;
  const m = d.m, p = d.plan;
  const can = !!(p && p.ok && p.items.length);
  const files = can && d.files;
  const to = m.running ? startable() : [];
  const keys = (e) => {
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape") { e.stopPropagation(); closeDelete(); }
  };
  return html`<div ref=${covering} class="dialog-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) closeDelete(); }}>
    <div ref=${box} class="dialog mdl-del" role="dialog" aria-modal="true" aria-labelledby="mdl-del-title" onKeyDown=${keys}>
      <div class="dialog__head"><h2 id="mdl-del-title">Delete ${titleOf(m)}?</h2>
        <button type="button" class="icon-btn dialog__close" aria-label="Close" onClick=${closeDelete}><${Icon} name="close"/></button></div>
      <div class="dialog__body">
        <p>Removes its config <code>${m.file}</code>${m.script ? html` and start script <code>${m.script}</code>` : null}. Your chats stay.</p>
        ${m.running ? html`<div class="mdl-del__to" role="radiogroup" aria-labelledby="mdl-del-to">
          <p id="mdl-del-to">It's running: Mantissa switches first, a few minutes, then deletes it. Switch to:</p>
          ${to.map((x) => html`<button type="button" role="radio" aria-checked=${String(d.then === x.file)} key=${x.file} disabled=${d.busy}
            class=${`mdl-del__box mdl-del__box--radio${d.then === x.file ? " is-on" : ""}`} onClick=${() => { d.then = x.file; emit(); }}>
            <span class="mdl-del__check" aria-hidden="true"></span>
            <span class="mdl-del__text"><span class="mdl-del__top"><b>${titleOf(x)}</b></span><code>${x.file}</code></span></button>`)}</div>` : null}
        ${!p ? html`<p class="mdl-del__note" role="status">Looking at its files…</p>`
          : can ? html`<button type="button" role="checkbox" aria-checked=${String(files)} class=${`mdl-del__box${files ? " is-on" : ""}`}
              disabled=${d.busy} onClick=${() => { d.files = !d.files; emit(); }}>
              <span class="mdl-del__check" aria-hidden="true">${files ? html`<${Icon} name="check" sm/>` : null}</span>
              <span class="mdl-del__text">
                <span class="mdl-del__top"><b>Also delete its downloaded files</b><b class="mdl-del__size">${bytes(p.bytes)}</b></span>
                <span>${filesSaid(p)}${(p.shared || []).length ? "" : " No other model uses them."}</span></span></button>`
          : html`<p class="mdl-del__note">${p.ok ? "Its files are not on this PC any more." : `Its files stay: ${p.why}.`}</p>`}
        ${p && p.ok ? html`<${PlanList} p=${p}/>` : null}
        ${files ? html`<div class="mdl-warn">This cannot be undone. To use this model again, the setup ${p.gguf
          ? `downloads its ${bytes(p.bytes)} again` : "builds its pack again"}.</div>` : null}
        ${d.err ? html`<div class="mdl-warn mdl-warn--err" role="alert">${d.err}</div>` : null}
      </div>
      <div class="dialog__actions">
        <button type="button" class="btn btn--secondary" disabled=${d.busy} onClick=${closeDelete}>Cancel</button>
        <button type="button" class="btn btn--danger" disabled=${d.busy || !p || (m.running && !d.then)} onClick=${deleteModel}>
          ${d.busy ? (m.running ? "Switching…" : "Deleting…") : `${m.running ? "Switch, then delete " : "Delete "}${files ? `it and ${bytes(p.bytes)}` : "it from the list"}`}</button>
      </div>
    </div></div>`;
}

// ------------------------------------------------------------------ the sheet
function Overview({m}) {
  const w = weigh({parts: m.parts}, m.settings.draft, m.settings.images).total;
  const about = ["CUDA", w ? gbText(w) : null, setUpOn(m.written)].filter(Boolean).join(" · ");
  const facts = [["Engine", onLlama(m) ? "llama.cpp" : "Mantissa's own"], ["Config", m.path, true], ["Start script", m.script ? `./${m.script}` : "–", !!m.script], ["Model folder", m.folder || "–", true],
                 ["Port", m.port ? String(m.port) : "8080"], ["API model name", m.model, true],
                 ["Last used", m.running ? "running now" : m.used ? relTime(m.used * 1000) : "not yet"]];
  return html`<div class="mdl-sheet__sec">
    <dl class="mdl-facts">${[["Setup", about], ...facts].map(([k, v, mono]) => html`<dt>${k}</dt><dd class=${mono ? "mdl-mono-dd" : ""}>${v}</dd>`)}</dl>
  </div>`;
}

function Storage({m}) {
  const p = MS.plans[m.file], why = deleteBlock(m), L = MS.data && MS.data.leftovers;
  const toLeft = () => {
    closeSheet();
    MS.left = true;                                    // (the list opened: it is folded away on the page)
    emit();
    setTimeout(() => { const el = document.getElementById("mdl-left"); if (el) { el.scrollIntoView({block: "start", behavior: "smooth"}); el.focus(); } }, 0);
  };
  return html`<div class="mdl-sheet__sec">
    ${!p || p.loading ? html`<p class="mdl-del__note" role="status">Looking at its files…</p>`
      : !p.ok ? html`<p class="mdl-del__note">Only removed from the list. Its files stay: ${p.why}.</p>`
      : html`<p class="mdl-sheet__lead">${p.items.length > 1 ? html`Deleting it with its files frees <b>${bytes(p.bytes)}</b> on the disk:`
          : p.items.length ? "Deleting it with its files frees this on the disk:"
          : "Its files are gone. Deleting removes it from the list."}</p>
        <${PlanList} p=${p}/>`}
    <div class="mdl-sheet__del">
      <button type="button" class="btn btn--danger" aria-haspopup="dialog" disabled=${!!why} aria-describedby=${why ? "mdl-del-why" : undefined}
        onClick=${() => askDelete(m)}><${Icon} name="trash" sm/>Delete ${titleOf(m)}</button>
      ${why ? html`<span id="mdl-del-why" class="mdl-del__note">${why}</span>` : null}
    </div>
    ${L && L.items && L.items.length ? html`<button type="button" class="btn btn--ghost btn--sm mdl-link" onClick=${toLeft}>
      Files no model uses: ${bytes(L.bytes)}<${Icon} name="chevron-right" sm/></button>` : null}
  </div>`;
}

function Sheet() {
  const box = useRef(null);
  const s = MS.sheet, m = s && MS.data && MS.data.models.find((x) => x.file === s.file);
  useEffect(() => {
    setTimeout(() => { const b = box.current && box.current.querySelector('.mdl-sheet__tabs [aria-selected="true"]'); if (b) b.focus(); }, 0);
  }, []);
  if (!m) return null;
  const tabs = SHEET_TABS.map((t) => ({...t, off: t.id === "engine" && !m.ok}));
  const keys = (e) => {
    if (MS.del) return;                              // (the delete dialog over it has the keyboard)
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape" && !e.defaultPrevented) { e.stopPropagation(); leaveSheet(); }
  };
  const tabKeys = (e) => {
    if (!["ArrowRight", "ArrowLeft"].includes(e.key)) return;
    e.preventDefault();
    const on = tabs.filter((t) => !t.off), i = on.findIndex((t) => t.id === s.tab);
    sheetTab(m, on[(i + (e.key === "ArrowRight" ? 1 : -1) + on.length) % on.length].id);
    setTimeout(() => { const b = box.current && box.current.querySelector('.mdl-sheet__tabs [aria-selected="true"]'); if (b) b.focus(); }, 0);
  };
  const r = MS.restart, stopping = m.running && r && r.why === "switch", restarting = m.running && r && ["settings", "tune", "reset", "undo"].includes(r.why);
  const pill = m.running ? html`<span class=${`pill pill--${stopping ? "warn" : restarting || busyWord() ? "info" : MS.data.loaded ? "accent" : "warn"}`}>
      <i class="status__dot"></i>${stopping ? "Stopping…" : restarting ? (r.why === "tune" ? "Tuning…" : "Restarting…") : busyWord() ? busyWord() : MS.data.loaded ? "Running" : "Not loaded"}</span>`
    : !m.ok ? html`<span class="pill pill--warn">${m.missing && m.missing.startsWith("its model files") ? "Files missing" : "Incomplete"}</span>` : null;
  return html`<div ref=${covering} class="dialog-scrim mdl-sheet-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) leaveSheet(); }}>
    <div ref=${box} class="dialog mdl-sheet" role="dialog" aria-modal="true" aria-labelledby="mdl-sheet-title" onKeyDown=${keys}>
      <div class="dialog__head mdl-sheet__head"><${ModelLogo} model=${m.model} size=${40}/>
        <span class="mdl-sheet__name"><h2 id="mdl-sheet-title">${shownOf(m)}</h2><span class="mdl-badge">${m.quant}</span></span>
        ${pill}<button type="button" class="icon-btn dialog__close" aria-label="Close" onClick=${leaveSheet}><${Icon} name="close"/></button></div>
      <div class="mdl-tabs mdl-sheet__tabs" role="tablist" aria-label=${`${titleOf(m)}`} onKeyDown=${tabKeys}>
        ${tabs.map((t) => html`<button type="button" role="tab" id=${`mdl-sheet-t-${t.id}`} aria-controls="mdl-sheet-p" aria-selected=${String(t.id === s.tab)}
          tabIndex=${t.id === s.tab ? 0 : -1} disabled=${t.off} title=${t.off ? "It can't start: its files are missing" : undefined}
          onClick=${() => sheetTab(m, t.id)}>${t.label}</button>`)}</div>
      <div class="dialog__body mdl-sheet__body" role="tabpanel" id="mdl-sheet-p" aria-labelledby=${`mdl-sheet-t-${s.tab}`}>
        ${s.tab === "engine" ? html`<${Editor} m=${m} key=${m.file}/>` : s.tab === "storage" ? html`<${Storage} m=${m}/>` : html`<${Overview} m=${m}/>`}
      </div>
    </div></div>`;
}

// ------------------------------------------------------------------ downloading (GET /api/catalog, POST /api/pull)
// MS.cat: {models: what the setup can download, pull: the download running (or the last one)}.  The download is the
// setup's own (curl with resume, the sha256 check, the pack, the config), run by the server: it goes on if the page closes.
export const pulling = (p) => !!p && (p.state === "starting" || p.state === "downloading");
let pullTimer = null;

export async function loadCatalog() {
  try { MS.cat = await api("api/catalog"); MS.catErr = null; } catch (e) { if (!MS.restart) MS.catErr = e.message; }
  emit();
  watchPull();
}

function watchPull() {
  if (pullTimer || !pulling(MS.cat && MS.cat.pull)) return;
  pullTimer = setTimeout(async () => {
    pullTimer = null;
    try {
      const was = MS.cat.pull, out = await api("api/pull/status");
      MS.cat.pull = out.pull;
      if (was && out.pull && was.state !== out.pull.state && out.pull.state === "success") {
        const fromMatch = MS.from && MS.from.v && MS.from.v.source === out.pull.model;
        const c = MS.cat.models.find((x) => x.id === out.pull.model);
        const its = !fromMatch && ((MS.data && MS.data.models) || []).find((x) => x.key === out.pull.model);   // (a drafter added to it)
        const added = fromMatch ? MS.from.v.name : c ? c.name.includes(c.quant) ? c.name : `${c.name} ${c.quant}` : out.pull.model;
        if (fromMatch) {
          MS.from = null;
          MS.add = false;
        }
        toast("success", "Download finished", its ? `${its.shown || its.model} can draft with its MTP now.` : `${added} is on ${here("this PC", "your PC")} and in the list.`, 8000);
        await loadModels();
        loadCatalog();
        return;
      }
      if (out.pull && out.pull.state === "error") toast("error", "The download stopped", out.pull.error || "", 10000);
    } catch (e) { /* the server is busy or restarting: asked again */ }
    emit();
    watchPull();
  }, 2000);
}

// what the download is doing, in words: the bytes coming in, then the setup's own work on them (it reads every file's
// sha256, builds the pack and the drafter, maybe measures the speed) - each with its share, the Cancel button still there
const PHASES = {check: "Checking the files", copy: "Copying the files", prepare: "Preparing the model",
  measure: "Measuring the speed on this PC", finish: "Finishing"};
export function pullText(p) {
  const words = PHASES[p.phase];
  if (words) return p.phase_percent != null ? `${words} · ${p.phase_percent}%` : `${words}…`;
  if (!p.total) return p.phase === "download" ? "Downloading…" : "The setup is starting…";
  return `${bytes(p.completed)} of ${bytes(p.total)}${p.percent != null ? ` · ${p.percent}%` : ""}` +
    `${p.bytes_per_s ? ` · ${fmt(p.bytes_per_s / 1e6, 0)} MB/s` : ""}`;
}
// the bar: the bytes' share while they come in, then the phase's (full when the setup does not say it)
export const pullPct = (p) => (PHASES[p.phase] ? (p.phase_percent != null ? p.phase_percent : 100) : p.percent);

// options: the drafter and the images picked with it ({draft, images}: picker.js)
export async function startPull(c, options) {
  try {
    const out = await api("api/pull", {method: "POST", body: {model: c.id, options, detach: true}});
    MS.cat.pull = out.pull;
  } catch (e) {
    toast("error", "The download did not start", e.message, 8000);
  }
  emit();
  watchPull();
}

export async function cancelPull() {
  if (!(await confirmDialog("Cancel the download?", "<p>The next download picks up where this one stopped.</p>", "Cancel the download"))) return;
  try { await api("api/pull/cancel", {method: "POST", body: {}}); } catch (e) { toast("error", "Not cancelled", e.message, 6000); }
  loadCatalog();
}

// ------------------------------------------------------------------ any model by its address (POST /api/models/inspect, /add)
// MS.from: {text (what is typed), busy, err, repo (a repository's files to pick from), folder (a folder's on this PC), at (the file picked),
// v (one file's verdict: what it is, the engine that runs it, its warnings - or what is missing)}.  Nothing is downloaded
// until Download and set up: the header is read first (tools/model_add.py), then the setup runs as for a model of the catalog.
const FROM_PH = "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF";
const FROM_TIP = "Only the header is read before the download.";
const fromState = () => (MS.from = MS.from || {text: "", busy: false, err: null, repo: null, folder: null, v: null});

// picked: source is one of the files listed (the list stays)
async function inspectFrom(source, quant, picked = !!quant) {
  const F = fromState();
  if (!String(source || "").trim()) return;
  Object.assign(F, {busy: true, err: null, v: null, at: picked ? source : null, ...(picked ? {} : {repo: null, folder: null})});
  emit();
  try {
    const out = await api("api/models/inspect", {method: "POST", body: {source, ...(quant ? {quant} : {})}});
    if (out.kind === "repo") Object.assign(F, {repo: out, v: null});
    else if (out.kind === "folder") Object.assign(F, {folder: out, v: null});
    else F.v = out;
  } catch (e) { F.err = e.message; }
  F.busy = false;
  emit();
}

// Browse: the PC's own Open dialog, a file or its folder (only from the PC itself), checked as if typed
async function browseFrom() {
  const F = fromState();
  F.busy = true;
  emit();
  try {
    const {path} = await api("api/models/pick", {method: "POST", body: {start: F.text}});
    if (path) { F.text = path; return inspectFrom(path); }
  } catch (e) { F.err = e.message; }
  F.busy = false;
  emit();
}

const addFrom = (v) => addSource({source: v.source});
export const addDrafter = (source) => addSource({source, options: {draft: "mtp"}});   // (to a model set up without one)
async function addSource(body) {
  try {
    const out = await api("api/models/add", {method: "POST", body});
    MS.cat = MS.cat || {models: []};
    MS.cat.pull = out.pull;
  } catch (e) {
    toast("error", "The download did not start", e.message, 8000);
  }
  emit();
  watchPull();
}

function FromVerdict({v}) {
  const C = MS.cat, p = C && C.pull, busy = pulling(p), mine = p && p.model === v.source && (busy || p.state === "error");
  const what = [v.quant || (v.path ? "a file on this PC" : null), v.size_gb ? `${fmt(v.size_gb, 1)} GB` : null,
    v.files > 1 ? `${v.files} files` : null].filter(Boolean).join(" · ");
  if (!v.ok) {
    return html`<div class="mdl-from__v is-no" role="alert"><div class="mdl-from__name"><${Icon} name="error" sm/>
        <b>Mantissa can't run ${v.file_name}</b></div>
      <ul class="mdl-from__list">${(v.problems || []).map((x) => html`<li>${x[0].toUpperCase()}${x.slice(1)}.</li>`)}</ul></div>`;
  }
  const pct = mine ? pullPct(p) : null;
  return html`<div class="mdl-from__v" role="status">
    <div class="mdl-from__name"><${ModelLogo} model=${v.name} size=${28}/><span><b>${v.name}</b>
      <span>${what}</span></span></div>
    ${["qwen", "gemma4", "ik2", "mistral5"].includes(v.family) ? html`<span class="mdl-from__note">Runs on Mantissa's own engine.</span>` : null}
    ${(v.notes || []).map((n) => html`<span class="mdl-from__note">${n}</span>`)}
    ${(v.warnings || []).map((w) => html`<div class="mdl-warn">${w}</div>`)}
    ${v.need_token ? html`<div class="mdl-warn">The repository is gated. Accept its terms on Hugging Face and set HF_TOKEN on ${here("this PC", "the PC")}.</div>` : null}
    ${mine ? html`<span class="mdl-prog"><span class=${`mdl-prog__bar${p.state === "error" ? " is-error" : ""}`} role=${busy ? "progressbar" : "alert"}
          aria-valuemin="0" aria-valuemax="100" aria-valuenow=${pct == null ? undefined : pct} aria-label=${`Setting up ${v.name}`}><i style=${`width:${pct == null ? 4 : pct}%`}></i></span>
        <span class="mdl-prog__txt num">${p.state === "error" ? `It stopped: ${p.error}` : pullText(p)}</span></span>` : null}
    <div class="mdl-from__acts">${mine && busy
      ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${cancelPull}>Cancel</button>`
      : html`<button type="button" class="btn btn--primary btn--sm" disabled=${busy || v.need_token || !!MS.restart} onClick=${() => addFrom(v)}>
          <${Icon} name="download" sm/>${v.path ? "Set up" : "Download and set up"}</button>
        ${busy ? html`<span class="mdl-from__wait">Waits for the download running.</span>` : null}`}</div>
  </div>`;
}

// a folder's models (tools/model_add.py's folder): one to pick, one in the list already, or one that can't run and why
function FolderFiles({D, F}) {
  const facts = (f) => [f.size_gb ? `${fmt(f.size_gb, 1)} GB` : null, f.files > 1 ? `${f.files} files` : null].filter(Boolean).join(" · ");
  const name = (f) => html`<span class="mdl-from__fname"><b>${f.name}</b>${f.where ? html`<code>${f.where}</code>` : null}</span>
    <span class="mdl-from__fsize num">${facts(f)}</span>`;
  const line = (f) => {
    if (f.here) return html`<li key=${f.path} class="mdl-from__f is-here" title=${f.path}>${name(f)}<small>Already in your models.</small></li>`;
    if (f.ok === false) return html`<li key=${f.path} class="mdl-from__f is-no" title=${f.path}>${name(f)}
      <small>${(f.problems || []).map((x) => `${x[0].toUpperCase()}${x.slice(1)}.`).join(" ")}</small></li>`;
    return html`<li key=${f.path}><button type="button" title=${f.path} disabled=${F.busy} aria-pressed=${String(F.at === f.path)}
      class=${`mdl-from__f${F.at === f.path ? " is-on" : ""}`} onClick=${() => inspectFrom(f.path, null, true)}>${name(f)}</button></li>`;
  };
  return html`<div class="mdl-from__quants">
    <span class="mdl-from__cap">${D.files.some((f) => !f.here && f.ok !== false) ? "Pick a model" : "Nothing new to add from here"}</span>
    <ul class="mdl-from__files" aria-label="Models in this folder">${D.files.map(line)}</ul>
    ${D.partial ? html`<span class="mdl-from__note">This folder holds more. Choose one inside it to see the rest.</span>` : null}
  </div>`;
}

function AddFrom() {
  const F = fromState();
  const submit = (e) => { e.preventDefault(); inspectFrom(F.text); };
  const R = F.repo, D = F.folder;
  return html`<section class="card mdl-add mdl-from" id="mdl-from" aria-label=${`Add from Hugging Face or ${here("this PC", "the PC")}`}>
    <b>From Hugging Face or ${here("this PC", "the PC")}</b>
    <span>${here("Paste a repository, a GGUF file's path or a folder's.", "Paste a repository or a GGUF file's path on the PC.")}</span>
    <form class="mdl-from__row" onSubmit=${submit}>
      <input class="input mdl-mono" aria-label=${here("Repository, file or folder", "Repository or file")} placeholder=${FROM_PH} title=${FROM_TIP} value=${F.text} spellcheck="false"
        autocomplete="off" onInput=${(e) => { F.text = e.target.value; emit(); }}/>
      ${here(html`<button type="button" class="btn btn--ghost btn--sm" disabled=${F.busy} onClick=${browseFrom}><${Icon} name="folder" sm/>Browse</button>`, null)}
      <button type="submit" class="btn btn--secondary btn--sm" disabled=${F.busy || !F.text.trim()}>${F.busy && !R && !D ? "Checking…" : "Check"}</button>
    </form>
    ${F.err ? html`<div class="mdl-warn mdl-warn--err" role="alert">${F.err}</div>` : null}
    ${R ? html`<div class="mdl-from__quants" role="group" aria-label=${`${R.repo}'s files`}>
        <span class="mdl-from__cap">Pick a file</span>
        ${R.quants.map((q) => html`<button type="button" key=${q.quant} disabled=${F.busy}
            class=${`mdl-from__q${F.v && F.v.quant === q.quant ? " is-on" : ""}`} onClick=${() => inspectFrom(R.repo, q.quant)}>
          <code>${q.quant}</code><span class="num">${fmt(q.size_gb, 1)} GB</span></button>`)}
      </div>` : null}
    ${D ? html`<${FolderFiles} D=${D} F=${F}/>` : null}
    ${F.busy && (R || D) ? html`<span class="mdl-grid__note" role="status">Reading its header…</span>` : null}
    ${F.v ? html`<${FromVerdict} v=${F.v}/>` : null}
  </section>`;
}

// ------------------------------------------------------------------ files no model uses (POST /api/models/leftovers)
async function deleteLeftover(x) {
  const what = [x.pack ? "a pack Mantissa built" : null, x.hub ? "a download from Hugging Face" : null].filter(Boolean);
  const ok = await confirmDialog(`Delete ${x.name}?`,
    `<p>Mantissa deletes ${x.folder ? "this folder and everything in it" : "this file"}: <b>${esc(bytes(x.bytes))}</b> at ` +
    `<code>${esc(x.path)}</code>.</p><p>${what.length ? `It holds ${esc(and(what))}. ` : "Mantissa may not have made it. "}` +
    "No model here uses it. This can't be undone.</p>", `Delete ${bytes(x.bytes)}`, true);
  if (!ok) return;
  try {
    const out = await api("api/models/leftovers", {method: "POST", body: {path: x.path}});
    toast("success", `${x.name} is deleted`, `${bytes(out.freed)} freed on the disk.`, 6000);
  } catch (e) {
    toast("error", `${x.name} was not deleted`, e.message, 10000);
  }
  loadModels();
}

function Leftovers({L}) {
  if (!L || !L.items || !L.items.length) return null;
  const open = MS.left, toggle = () => { MS.left = !MS.left; emit(); };
  return html`<section class=${`card mdl-left${open ? " is-open" : ""}`} id="mdl-left" tabIndex="-1" aria-labelledby="mdl-left-title">
    <button type="button" class="mdl-left__head" aria-expanded=${String(!!open)} onClick=${toggle}>
      <${Icon} name="folder" sm/><span class="mdl-left__t"><b id="mdl-left-title">Files no model uses</b>
      <span class="mdl-left__sum num">${bytes(L.bytes)} in ${L.items.length} ${L.items.length === 1 ? "place" : "places"}</span></span>
      <span class="mdl-left__go">${open ? "Hide" : "Review"}<${Icon} name="chevron-right" sm cls=${open ? "is-open" : ""}/></span></button>
    ${open ? html`<span class="mdl-left__sub">In ${and(L.folders)}. No model here uses them. Mantissa may not have made them all: check before you delete.</span>
    <ul class="mdl-left__list">${L.items.map((x) => html`<li key=${x.path}>
      <span class="mdl-left__text"><span class="mdl-left__name"><${Icon} name=${x.folder ? "folder" : "disk"} sm/><b>${x.name}</b>
        ${x.pack ? html`<span class="mdl-badge">Mantissa pack</span>` : null}${x.hub ? html`<span class="mdl-badge">Hugging Face</span>` : null}
        ${x.quant ? html`<span class="mdl-badge">${x.quant}${x.files_missing ? ", model files missing" : ""}</span>` : null}</span>
        <code>${x.path}</code><span>${bytes(x.bytes)} · changed ${relTime(x.modified * 1000)}</span></span>
      <button type="button" class="btn btn--ghost btn--sm" aria-label=${`Delete ${x.name}`} disabled=${!!MS.restart}
        onClick=${() => deleteLeftover(x)}><${Icon} name="trash" sm/>Delete</button></li>`)}</ul>` : null}
  </section>`;
}

// ------------------------------------------------------------------ a model's row (the models' sheet: one grid)
// Its name, then how it is set in aligned columns (Quant, Draft, Images, Context, Size) and its state.  Opened: its picker
// (picker.js), the running one's live figures (from the Monitor's /metrics) and the actions of the config picked.
// A config's ⋯ (load: a second config of the same quant, which the picker does not list: loaded from here)
export function RowMenu({m, load}) {
  const [open, setOpen] = useState(false), btn = useRef(null), why = deleteBlock(m);
  const run = (f) => () => { setOpen(false); f(); };
  return html`<button ref=${btn} type="button" class="icon-btn mdl-more" aria-label=${`More for ${titleOf(m)}`} aria-haspopup="menu"
      aria-expanded=${String(open)} onClick=${() => setOpen(!open)}><${Icon} name="ellipsis" sm/></button>
    <${Menu} open=${open} onClose=${() => setOpen(false)} anchor=${btn} label=${titleOf(m)}>
      ${load ? html`<${MenuItem} icon="swap" label="Load" disabled=${!m.ok || !!MS.restart || !!busyWord() || isTuning() || pulling(MS.cat && MS.cat.pull)}
        onClick=${run(() => switchTo(m))}/>` : null}
      <${MenuItem} icon="sliders" label="Engine settings" disabled=${!m.ok} onClick=${run(() => openSheet(m, "engine"))}/>
      <${MenuItem} icon="info" label="Details" onClick=${run(() => openSheet(m, "overview"))}/>
      <${MenuItem} icon="disk" label="Storage" onClick=${run(() => openSheet(m, "storage"))}/>
      <${MenuSep}/>
      <${MenuItem} icon="trash" label="Delete" danger disabled=${!!why} sub=${why || ""} onClick=${run(() => askDelete(m))}/>
    <//>`;
}
// the running model's figures now: its decode speed, the GPU's memory, the context in use and the requests served
function LiveFigures() {
  const mt = S.metrics;
  if (!mt || !MS.data.loaded) return null;
  const live = mt.live || {}, last = (mt.requests || [])[0], hw = mt.hardware || {}, eng = mt.engine || {}, t = mt.totals || {};
  const gen = live.state === "generating", running = gen || live.state === "reading";
  const speed = gen ? live.tok_s : last ? last.decode_tok_s : null;
  const inUse = running ? (live.prompt_tokens || 0) + (live.generated || 0) : last ? (last.prompt_tokens || 0) + (last.output_tokens || 0) : 0;
  const GIB = 2 ** 30, tn = isTuning() ? null : tunedFigure(MS.data.tuned);
  const figs = [[gen ? "Decode now" : "Decode", html`<${Mn} v=${speed} d=${1} unit="tok/s"/>`],
                hw.gpu_mem_used != null ? ["VRAM", html`<${Mn} v=${hw.gpu_mem_used / GIB} d=${1} unit=${hw.gpu_mem_total ? `/ ${fmt(hw.gpu_mem_total / GIB)} GB` : "GB"}/>`] : null,
                eng.max_context ? ["Context in use", html`<${Mn} v=${Math.min(inUse, eng.max_context)} unit=${`/ ${fmt(eng.max_context)}`}/>`] : null,
                ["Requests served", html`<${Mn} v=${t.requests}/>`],
                tn && [tn[0], tn[1] ? html`<${Mn} v=${tn[1]} d=${1} unit="% faster"/>` : html`<span class="mn">No gain</span>`]].filter(Boolean);
  return html`<div class="mdl-live">${figs.map(([k, v]) => html`<span><small>${k}</small>${v}</span>`)}</div>`;
}
// the GPU column: the card's name when the PC has one GPU ("RTX 5070 Laptop"), its number when it has several (the
// number the setup and Engine settings' GPUs give it); its full name in the title.  A config that names none starts on
// GPU 0 (mantissa.py's default).
function gpuCell(s) {
  const all = MS.data.gpus || [], ids = s.gpus.length ? s.gpus : [0];
  const of = (i) => all.find((g) => g.index === i) || {};
  const nameOf = (i) => shortGpu(of(i).name).replace(/ GPU$/, "");
  const title = (s.gpus.length ? "" : "Its config names no GPU: the engine starts on GPU 0.\n") + ids.map((i) =>
    [`GPU ${i}`, of(i).name, of(i).vram_gb ? `${fmt(of(i).vram_gb)} GB` : null].filter(Boolean).join(" · ")).join("\n");
  const shown = all.length <= 1 && ids.length === 1 && nameOf(ids[0]) ? nameOf(ids[0])
    : ids.length > 2 ? `${ids.length} GPUs` : `GPU ${ids.join(", ")}`;
  return {shown, title};
}

// one model open at a time, as an accordion: a click on a model's line opens it (its picker, its figures, its actions)
// and closes the one open before.  MS.open: the open model's key; undefined (the page as it opens) - the running one's,
// else the first's; null - none (the open one closed again)
// the engine that runs a model: one of Mantissa's own, or llama.cpp (Settings > About and updates says more of them)
const onLlama = (m) => m.engine === "llama";
const EngineTag = ({llama}) => html`<span class=${`mdl-eng${llama ? "" : " mdl-eng--own"}`}
  title=${llama ? "Runs on llama.cpp" : "Runs on Mantissa's own engine"}><${Icon} name=${llama ? "box" : "mantissa"} sm/>${
  llama ? "llama.cpp" : "Mantissa Engine"}</span>`;
const openKey = (gs) => MS.open !== undefined ? MS.open : (gs.length ? (gs.find((g) => g.head && g.head.running) || gs[0]).key : null);
const fold = (key, open) => { MS.open = open ? null : key; emit(); };

// a model's row: its line - the name a button that opens or closes it, and a click anywhere on the line off its other
// buttons does the same - and under it the body, which slides open (inert while closed)
function Fold({g, cls = "", open, state, cells, sub, children}) {
  const key = g.key, id = `mdl-body-${key.replace(/[^\w-]/g, "-")}`;
  const toggle = () => fold(key, open);
  const onLine = (e) => { if (!e.target.closest("button, a, input, select, [role='menu']")) toggle(); };
  return html`<div class=${`mdl-row mdl-model${open ? " is-open" : ""}${cls}`} role="group" aria-label=${g.name}>
    <div class="mdl-row__line" onClick=${onLine}>
      <button type="button" class="mdl-row__main" aria-expanded=${String(open)} aria-controls=${id} onClick=${toggle}>
        <${ModelLogo} model=${g.head ? g.head.model : g.model} size=${40}/>
        <span class="mdl-row__name"><b>${g.name}</b><span>${sub}</span></span></button>
      ${cells}
      <span class="mdl-row__state">${state}<${Icon} name="chevron" sm cls=${`chev mdl-chev${open ? "" : " is-closed"}`}/></span>
    </div>
    <div class=${`mdl-body${open ? " is-open" : ""}`} id=${id} inert=${!open}><div class="mdl-body__in">${children}</div></div>
  </div>`;
}

// the grid's columns after the name (GPU: only on a PC with more than one)
const columns = () => ["Quant", "Draft", "Images", "Context", "Size", ...((MS.data.gpus || []).length > 1 ? ["GPU"] : [])];

function ModelGroup({g, open}) {
  const m = g.head, r = MS.restart, P = MS.cat && MS.cat.pull;
  // (closed, a download of one of its quants still shows, on its line)
  const dl = !open && pulling(P) && g.items.some((x) => (x.c ? x.c.id : x.add) === P.model) ? html`<span class="pill pill--info" role="status">
      <i class="status__dot is-pulse"></i>Downloading${pullPct(P) != null ? ` ${Math.round(pullPct(P))}%` : "…"}</span>` : null;
  const cell = (k, v, title) => html`<span class=${`mdl-c mdl-c--${k.toLowerCase()}`} title=${title}><i class="mdl-k">${k} </i>${v}</span>`;
  if (!m) {                                            // (Qwen4 quants downloaded, no Qwen4 config here: not set up;
                                                       //  a model the setup offers, not here: to download)
    const n = g.items.length;
    return html`<${Fold} g=${g} open=${open} cls=" is-away" state=${dl}
      sub=${html`<${EngineTag} llama=${g.family === "llama"}/>${g.avail ? null : " · not set up"}`}
      cells=${html`<span class="mdl-c mdl-c--away num">${n} ${n === 1 ? "quant" : "quants"}, ${span(g.items)}</span>`}>
      <${Picker} g=${g}/></${Fold}>`;
  }
  const s = m.settings, tuning = m.running && isTuning();
  const stopping = m.running && r && r.why === "switch" && !g.cfgs.some((x) => x.file === r.file);
  const restarting = m.running && r && ["settings", "tune", "reset", "undo"].includes(r.why);
  const loading = r && r.why === "switch" && g.cfgs.some((x) => x.file === r.file);
  // (its line says how it is set, not what is being picked in its body)
  const it = pickOf(g).base, own = {...it, draft: m.choices.draft, parts: m.parts}, gpu = gpuCell(s);
  const cells = {Quant: [it.name, it.by ? `by ${it.by}` : m.source || undefined], Draft: [m.choices.draft.length ? draftName(s.draft) : "–", m.choices.draft.length ? undefined : noDraft(m.family, m.model)],
                 Images: [m.choices.images ? (s.images ? "On" : "Off") : "–", m.choices.images ? undefined : noImages(m.family, m.model, m.choices.text_only)], Context: [ctxfmt(s.context)],
                 Size: [html`<${Mn} v=${weigh(own, s.draft, s.images).total || null} d=${1} unit="GB"/>`, "The model with its drafter and images as set"], GPU: [gpu.shown, gpu.title]};
  const pill = (tone, word, pulse) => html`<span class=${`pill pill--${tone}`} role="status"><i class=${`status__dot${pulse ? " is-pulse" : ""}`}></i>${word}</span>`;
  const state = stopping ? pill("warn", "Stopping…", true) : loading ? pill("info", "Loading…", true)
    : tuning || (restarting && r.why === "tune") ? pill("info", "Tuning…", true) : restarting ? pill("info", "Restarting…", true)
    : m.running ? (busyWord() ? pill("info", busyWord(), true) : MS.data.loaded ? pill("accent", "Running") : pill("warn", "Not loaded"))
    : !m.ok ? html`<span class="pill pill--warn" title=${m.missing || ""}>${m.missing && m.missing.startsWith("its model files") ? "Files missing" : "Incomplete"}</span>`
    : dl || (m.used ? html`<span class="mdl-used">used ${relTime(m.used * 1000).replace("Yesterday", "yesterday")}</span>` : null);
  return html`<${Fold} g=${g} open=${open} cls=${`${m.running ? " is-running" : ""}${loading ? " is-loading" : ""}`} state=${state}
      sub=${html`<${EngineTag} llama=${onLlama(m)}/>${s.parallel > 1 ? ` · ${s.parallel} answers at once` : ""}`}
      cells=${columns().map((k) => cell(k, ...cells[k]))}>
    <${Picker} g=${g}/>
    <${Acts} m=${pickOf(g).it.m}/>
  </${Fold}>`;
}

// a config that can't start, and the way to repair it: the setup, from here in Mantissa for Windows' window, else its command
const setupCommand = () => (S.app && S.app.os === "windows" ? "START-MANTISSA.bat --setup" : "./mantissa.sh --setup");
function Missing({m}) {
  const cmd = setupCommand();
  return html`<div class="mdl-warn mdl-row__warn mdl-missing"><span>It can't start: ${m.missing}. The setup repairs it.</span>
    ${S.app && S.app.setup ? html`<button type="button" class="btn btn--secondary btn--sm" onClick=${runSetup}>Set up again</button>`
      : S.app ? html`<button type="button" class="btn btn--secondary btn--sm" title=${cmd} onClick=${() => copyText(cmd)}><${Icon} name="copy" sm/>Copy the command</button>` : null}</div>`;
}

// under the picker: the running model's live figures, and what can be done with the config picked (none: a quant to
// download, or one Qwen4's config is not on)
function Acts({m}) {
  if (!m) return null;
  const r = MS.restart, why = deleteBlock(m), sheet = MS.sheet && MS.sheet.file === m.file ? MS.sheet.tab : null;
  const tab = (id, icon, label, off) => html`<button type="button" class=${`btn btn--ghost btn--sm${sheet === id ? " is-on" : ""}`}
      aria-haspopup="dialog" disabled=${!!off} onClick=${() => openSheet(m, id)}><${Icon} name=${icon} sm/>${label}</button>`;
  return html`${m.missing ? html`<${Missing} m=${m}/>` : null}
    <div class="mdl-open">
      ${m.running ? html`<${LiveFigures}/>` : null}
      <div class="mdl-acts">
        ${m.running ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${() => showView("monitor")}><${Icon} name="activity" sm/>Monitor</button>` : null}
        ${tab("engine", "sliders", "Engine settings", !m.ok)}${tab("overview", "info", "Details")}${tab("storage", "disk", "Storage")}
        ${m.running && canTune(m) ? html`<button type="button" class="btn btn--ghost btn--sm" aria-haspopup="dialog"
          disabled=${!!r || isTuning() || !!busyWord()} title=${tunedLine()} onClick=${() => tuneOrResult(m)}><${Icon} name="gauge" sm/>Tune for this PC</button>` : null}
        ${m.running ? html`<button type="button" class="btn btn--ghost btn--sm" title="What this model does in one second"
          onClick=${() => showView("benchmark")}><${Icon} name="clock" sm/>Benchmark</button>` : null}
        ${m.running && MS.data.can_unload && MS.data.loaded && !r ? html`<button type="button" class="btn btn--ghost btn--sm" disabled=${!!busyWord() || isTuning()}
          onClick=${() => loadOrUnload("unload")}><${Icon} name="stop" sm/>Unload</button>` : null}
        <button type="button" class="btn btn--ghost btn--sm mdl-card__del" aria-haspopup="dialog" aria-label=${`Delete ${titleOf(m)}`}
          disabled=${!!why} title=${why || `Delete ${titleOf(m)} and free its disk space`} onClick=${() => askDelete(m)}><${Icon} name="trash" sm/>Delete</button>
        <code class="mdl-acts__file" title=${[setUpOn(m.written), m.file].filter(Boolean).join(" · ")}>${m.file}</code>
      </div></div>`;
}

// ------------------------------------------------------------------ live in-process tuning, in the page
function TuneCard() {
  const [, setTick] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setTick((n) => n + 1), 1000);
    return () => clearInterval(id);
  }, []);
  const t = MS.tune;
  if (!t) return null;
  const active = ["running", "saving", "cancelling"].includes(t.phase);
  const dt = active && MS.tuneAt ? Math.max(0, (Date.now() - MS.tuneAt) / 1000) : 0;
  const elapsed = (t.elapsed_s || 0) + dt;
  const liveEta = t.eta_s != null ? Math.max(1, t.eta_s - dt) : null;
  const shortModel = runningName(S.health) || "the model";
  const stepTotal = t.step_count || (t.steps || []).length || 1;
  const nowCls = t.phase === "saving" ? " is-done" : t.phase === "failed" ? " is-err" : "";
  const nowTxt = t.phase === "cancelling" ? "Stopping safely…"
    : t.phase === "saving" ? "Done · Reloading model…"
    : t.phase === "failed" ? "Did not finish"
    : `Step ${t.step_index || 1} of ${stepTotal} · ${liveEta != null ? `${fmtEst(liveEta)} left` : "estimating…"}`;
  const hasPct = (t.frac || 0) > 0.01 || t.phase === "saving";
  const pctNum = t.phase === "saving" ? 100 : Math.max(2, Math.min(100, Math.round((t.frac || 0) * 100)));
  const gainPct = t.best_gain > 1.001 ? `+${fmt((t.best_gain - 1) * 100, 1)}%` : null;
  const stop = active ? html`<button type="button" class="btn btn--secondary btn--sm" title="Your settings stay as they were" disabled=${MS.tuneCancelling || t.phase === "cancelling" || t.phase === "saving"}
    onClick=${cancelLiveTune}>${MS.tuneCancelling || t.phase === "cancelling" ? "Cancelling…" : "Cancel tuning"}</button>` : null;
  // (started by itself: a line, its steps on a click)
  if (t.auto && active && !MS.tuneSteps) {
    return html`<section class="card mdl-tune mdl-tune--line" id="mdl-tune" aria-label="Tuning for this PC">
      <${Icon} name="gauge" sm/><span class="mdl-tune__say"><b>Tuning ${shortModel} for this PC</b> A question stops it and gets its answer.</span>
      <span class="mdl-tune__now">${nowTxt}</span>
      <button type="button" class="btn btn--ghost btn--sm" onClick=${() => { MS.tuneSteps = true; emit(); }}>Show steps</button>${stop}
    </section>`;
  }
  return html`<section class="card mdl-tune" id="mdl-tune" aria-labelledby="mdl-tune-title">
      <div class="mdl-tune__head">
        <div class="mdl-tune__top">
          <div class="mdl-tune__titles">
            <h2 id="mdl-tune-title">Tuning ${shortModel} for this PC</h2>
            <p>${t.auto ? "This happens once per model. A new question stops it and gets its answer." : "Your chats stay open. A question you send waits for the end."}</p>
          </div>
          <div class="mdl-tune__topacts">
            <span class=${`mdl-tune__now${nowCls}`}>${nowTxt}</span>
            ${t.auto && active ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${() => { MS.tuneSteps = false; emit(); }}>Hide steps</button>` : null}${stop}
          </div>
        </div>

        <div class="mdl-tune__bar" role="progressbar" aria-valuemin="0" aria-valuemax="100"
          aria-valuenow=${hasPct ? pctNum : undefined} aria-label="Tuning progress">
          <i style=${`width:${hasPct ? pctNum : 0}%`}></i>
        </div>

        <div class="mdl-tune__metrics">
          <span>Baseline: <b>${t.baseline_tok_s != null ? `${fmt(t.baseline_tok_s, 1)} tok/s` : "—"}</b></span>
          <span>Best so far: <b>${t.best_tok_s != null ? `${fmt(t.best_tok_s, 1)} tok/s` : "—"}</b>
            ${gainPct ? html`<em class="mdl-tune__gain">${gainPct}</em>` : null}</span>
          <span>Elapsed: <b>${fmtDur(elapsed)}</b></span>
        </div>
      </div>

      ${t.error ? html`<div class="callout callout--danger mdl-tune__err" role="alert">${t.error}</div>` : null}

      <ul class="mdl-tune__steps" aria-label="Tuning steps">
        ${(t.steps || []).map((st) => {
          const isRun = st.state === "run", isDone = st.state === "done", isSkip = st.state === "skip";
          const remLive = isRun && st.rem_s != null ? Math.max(1, st.rem_s - dt) : null;
          const endsLive = !isDone && !isSkip && st.ends_in_s != null ? Math.max(1, st.ends_in_s - dt) : null;
          const rightTop = isDone ? (st.result || "Done")
            : isSkip ? (st.result || "Skipped")
            : isRun ? (remLive != null ? `${fmtEst(remLive)} left` : "Running…")
            : (st.est_s != null ? fmtEst(st.est_s) : "Waiting");
          const rightSub = isDone && st.elapsed_s != null ? fmtDur(st.elapsed_s)
            : !isRun && !isDone && !isSkip && endsLive != null ? `ends in ${fmtEst(endsLive)}` : null;
          return html`<li key=${st.id} class=${`mdl-tstep is-${st.state || "wait"}`}>
            <span class="mdl-tstep__ico" aria-hidden="true">
              ${isDone ? html`<${Icon} name="check" sm/>` : html`<span class="mdl-tstep__dot"></span>`}
            </span>
            <span class="mdl-tstep__body">
              <span class="mdl-tstep__lbl">${st.label}</span>
              ${isRun && st.detail ? html`<span class="mdl-tstep__det">${st.detail}</span>` : null}
              ${isRun && st.sub_frac != null ? html`<span class="mdl-tstep__sub">
                <i style=${`width:${Math.max(4, Math.min(100, Math.round(st.sub_frac * 100)))}%`}></i></span>` : null}
            </span>
            <span class=${`mdl-tstep__r${st.positive ? " is-pos" : ""}`}>
              <span class=${isRun ? "is-live" : ""}>${rightTop}</span>
              ${rightSub ? html`<small>${rightSub}</small>` : null}
            </span>
          </li>`;
        })}
      </ul>

      ${t.phase === "failed" ? html`<div class="mdl-tune__foot"><span>Your engine settings stay as they were.</span>
        <button type="button" class="btn btn--primary btn--sm" onClick=${closeFailedTune}>Close</button></div>` : null}
    </section>`;
}

// ------------------------------------------------------------------ the page
export function ModelsPage() {
  useEffect(() => {
    MS.open = undefined;                          // (each visit opens on the running model)
    loadModels();
    if (!MS.cat) loadCatalog();                   // (each model's quants to download, under it)
    loadApp();                                    // (the PC's system: which setup command)
    const again = () => loadModels();             // (a context size reloaded from Settings: the configs say it now)
    window.addEventListener("mantissa:context", again);
    return () => window.removeEventListener("mantissa:context", again);
  }, []);
  const phone = isPhone(), D = MS.data, r = MS.restart;
  const gs = D ? groupsOf(D) : [], on = openKey(gs);
  const cmds = [["Linux", "./mantissa.sh --setup"], ["Windows", "START-MANTISSA.bat --setup"]];
  const Cmds = () => cmds.map(([os, c]) => html`<div class="mdl-add__cmd"><span class="mdl-add__os">${os}</span><code>${c}</code>
    <button type="button" class="icon-btn icon-btn--sm" aria-label=${`Copy ${c}`} onClick=${() => copyText(c)}><${Icon} name="copy" sm/></button></div>`);
  return html`<main class="mon mdl">
    ${phone ? html`<header class="chat-head chat-head--float">
        <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
        <span class="model-btn model-btn--phone">Models</span>
        <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></header>`
      : null}
    <div class="mon__scroll"><div class="mon__page mdl__page">
      <div class="mon__head">
        <div><h1>Models</h1><p>The models on ${here("this machine", "your PC")} and the ones to download.</p></div>
        <div class="mon__acts"><button type="button" class=${`btn btn--secondary btn--sm${MS.add ? " is-on" : ""}`} aria-expanded=${String(MS.add)}
          onClick=${() => { MS.add = !MS.add; emit(); if (MS.add) setTimeout(() => { const el = document.getElementById("mdl-from"); if (el) el.scrollIntoView({block: "nearest", behavior: "smooth"}); }, 50); }}><${Icon} name="plus" sm/>Add a model</button></div>
      </div>
      ${r ? html`<div class="callout callout--info" role="status"><${Icon} name="info" sm/><span>
          <b>${r.why === "switch" ? `Switching to ${r.name}.` : r.why === "reset" ? `Restarting ${r.name} with the default engine settings.` : r.why === "undo" ? `Restarting ${r.name} with the settings from before the tuning.` : `Restarting ${r.name} with the new engine settings.`}</b>
          ${" "}${r.why === "switch" ? "A few minutes." : "After the current answer, a few minutes."}
          ${" "}This page reloads when it is back.</span></div>` : null}
      ${MS.tune ? html`<${TuneCard}/>` : null}
      ${MS.gone ? html`<div class="callout callout--ok" role="status"><${Icon} name="check" sm/><span>
          <b>${MS.gone.name} is deleted.</b>${" "}${MS.gone.files ? `${bytes(MS.gone.freed)} freed on the disk.`
            : MS.gone.folder ? `Its files stay in ${MS.gone.folder}.` : ""}${MS.gone.users.length
            ? ` ${and(MS.gone.users)} ${MS.gone.users.length > 1 ? "draft" : "drafts"} with MTP now.` : ""}</span>
          <button type="button" class="icon-btn icon-btn--sm" aria-label="Dismiss" onClick=${() => { MS.gone = null; emit(); }}><${Icon} name="close" sm/></button></div>` : null}
      ${MS.err && !D ? html`<div class="card mon__wait">${MS.err}</div>`
        : !D ? html`<div class="card mon__wait">Reading the models…</div>`
        : html`${D.models.length ? null : html`<section class="card mdl-add mdl-empty" aria-label="No model yet">
            <p>No model yet. Run the setup to download one:</p><${Cmds}/></section>`}
          ${[[here("On this machine", "On your PC"), gs.filter((g) => !g.avail)], ["To download", gs.filter((g) => g.avail)]].map(([title, list]) => list.length ? html`
            <section class=${`card mdl-grid${columns().includes("GPU") ? " mdl-grid--gpu" : ""}`} aria-label=${title} key=${title}>
            <div class="mdl-head" aria-hidden="true"><span>${title}</span>${list[0].avail ? null : columns().map((k) => html`<span>${k}</span>`)}</div>
            ${list.map((g) => html`<${ModelGroup} g=${g} key=${g.key} open=${g.key === on}/>`)}</section>` : null)}`}
      ${MS.add ? html`<${AddFrom}/>` : null}
      ${MS.add ? html`<section class="card mdl-add" aria-label="Run the setup yourself">
        <b>Or run the setup yourself</b>
        <span>It asks for the model and quant, and shows the size before downloading.</span>
        <${Cmds}/>
      </section>` : null}
      ${D ? html`<${Leftovers} L=${D.leftovers}/>` : null}
      ${D && D.models.length ? html`<p class="mdl-foot"><${Icon} name="info" sm/><span>${D.restarts
        ? "Switching models or changing engine settings restarts Mantissa. Each model has its own chat settings."
        : "This server can't restart by itself: switches and new settings apply from the next start."}</span></p>` : null}
    </div></div>
    ${MS.sheet ? html`<${Sheet} key=${MS.sheet.file}/>` : null}
    ${MS.del ? html`<${DeleteDialog} key=${MS.del.m.file}/>` : null}
  </main>`;
}
