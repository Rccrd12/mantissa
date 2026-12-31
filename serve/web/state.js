// serve/web/state.js - the page's one state object, how the view learns that it changed, and the small things every part
// uses: toasts, dialogs (confirmations, a text to type, the HTML preview), the theme and the chat settings.
import {useEffect, useState} from "./preact.js";
import {OLD_PREFIXES, store, writeClipboard} from "./lib.js";

export const S = {
  // what the server says
  health: {model: "mantissa", images: false, max_context: 0, version: null, api_key: false, mcp_tools: false},
  metrics: null,            // GET /metrics, every second
  metricsAt: 0,             // when that poll was sent (performance.now())
  conn: "connecting",       // "ok", "connecting", "down" (three failed polls), "key" (an API key is needed)
  mcp: {servers: [], tools: 0},
  ctxInfo: null,            // GET /api/context
  portInfo: null,           // GET /api/port
  websearch: null,          // GET /api/websearch: Settings > Model tools' search service and which keys are saved
  zim: null,                // GET /api/zim: Settings > Model tools' offline library, its .zim files
  access: null,             // GET /api/access: Settings > Use on other devices
  thinkBudget: null,        // GET /api/thinking-budget: {budget, supported, saved}
  update: null,             // GET /api/update
  updateWatch: null,        // {to, down, st}: an update in progress (st: the Windows app's download, GET /api/update's state)
  updateShow: null,         // the update card in the top right corner: "card", "pill" (folded by Later) or null
  app: null,                // GET /api/app: Mantissa for Windows' window, this PC's system (server.js loadApp)
  restart: null,            // {why, name}: Mantissa starting again as this page asked (models.js watchRestart)
  reload: null,             // {to}: a context reload in progress (the composer waits)
  shared: {on: false, now: null},   // GET /settings: these settings as every API client's defaults

  // the view
  view: "chat",             // "chat", "monitor", "models" or "benchmark"
  sideOpen: store.get("side-open", true),   // the sidebar on a wide screen
  drawer: false,            // the chats drawer on a phone
  settings: null,           // the Settings dialog's open section, or null
  search: false,            // the search dialog
  dialog: null,             // a confirmation or a question
  toasts: [],

  // the chats (chats.js)
  chats: [], current: null, folders: store.get("folders", []), folderOpen: store.get("folders-open", {}),
  busy: null, editIndex: null, attachments: [], draft: "", hint: "",
  pasted: [],               // the pieces of the draft that were pasted (guard.js)
  aside: null,              // {draft, attachments, pasted}: the box's own words while a message is edited in it
  queue: {},                // chat id -> messages typed while it answered, waiting over the box (chats.js enqueue)
  waits: [],                // chats whose last question waits for the answer in another chat (chats.js nextWaiting)
  sending: null,            // the chat whose question goes in a moment (its folder put back first: chats.js send)
  compacting: null,         // {chat, auto, controller}: a chat being summed up (chats.js compactChat)
  worknote: null,           // {chat, at}: the work note open beside its chat (worknote.js)
  noting: null,             // {chat, controller}: a chat whose note is brought up to date after an answer (chats.js noteAfter)
  ctx: {tokens: null, approx: false, why: ""},
};

// ------------------------------------------------------------------ change -> one repaint (batched)
const subs = new Set();
let queued = false;
export function emit() {
  if (queued) return;
  queued = true;
  queueMicrotask(() => { queued = false; for (const f of subs) f(); });
}
export const onChange = (f) => { subs.add(f); };   // (outside the view: drafts.js)
export function useStore() {
  const [, force] = useState(0);
  useEffect(() => {
    const f = () => force((n) => n + 1);
    subs.add(f);
    return () => subs.delete(f);
  }, []);
  return S;
}
// a dialog's scrim or the update card on the page (its `ref`): <html class="is-covered"> meanwhile, and the toasts go to
// the bottom corner.  (Said by a class: as body:has(.dialog-scrim) in the CSS, every change of the page looked for one
// through the whole chat, most of a long chat's style work while an answer streamed)
let covers = 0;
export const covering = (el) => {
  covers += el ? 1 : -1;
  document.documentElement.classList.toggle("is-covered", covers > 0);
};
export const set = (patch) => { Object.assign(S, patch); emit(); };

// ------------------------------------------------------------------ toasts
let toastId = 0;
export function toast(kind, title, text = "", ms = 3500, action = null) {
  const t = {id: ++toastId, kind, title, text, action};
  S.toasts = [...S.toasts, t].slice(-4);
  emit();
  if (ms > 0) setTimeout(() => dismissToast(t.id), ms);   // (0: until it is closed)
  return t.id;
}
export function dismissToast(id) { S.toasts = S.toasts.filter((t) => t.id !== id); emit(); }
export async function copyText(text, quiet = false) {
  await writeClipboard(text);
  if (!quiet) toast("success", "Copied to clipboard", "", 1800);
}

// ------------------------------------------------------------------ the page loaded again after a restart it asked for
// Saving engine settings, a model switch, Undo this tuning, Turbo, an update: Mantissa starts again and the page loads
// again with it (S.restart meanwhile: the status says Restarting, not that the server is gone).  Where the user was - the
// page, the chat open, Settings - waits in this tab for that load (app.js).  Only then: the app opened again, or F5, still
// starts on the home.
const PLACE = "mantissa.place", PLACE_MS = 60000;
export function reloadHere() {
  const c = S.current;
  try {
    sessionStorage.setItem(PLACE, JSON.stringify({at: Date.now(), view: S.view, settings: S.settings || null,
                                                  chat: c && c.messages.length && !c.incognito ? c.id : null}));
  } catch (e) { /* (no storage: the home) */ }
  location.reload();
}
export function takePlace() {
  try {
    const p = JSON.parse(sessionStorage.getItem(PLACE));
    sessionStorage.removeItem(PLACE);
    return p && Date.now() - p.at < PLACE_MS ? p : null;
  } catch (e) { return null; }
}

// ------------------------------------------------------------------ dialogs
// {title, body (HTML text or a node), actions: [{label, primary, danger, run}], wide, onClose}
let dialogReturn = null;
export function openDialog(d) {
  dialogReturn = document.activeElement;
  S.dialog = d;
  emit();
}
export function closeDialog(byAction = false) {
  const d = S.dialog;
  if (!d) return;
  S.dialog = null;
  emit();
  if (d.onClose && !byAction) d.onClose();
  setTimeout(() => {   // the keyboard goes back where it was, else into the dialog still open (Settings)
    if (dialogReturn && dialogReturn.focus && document.contains(dialogReturn)) dialogReturn.focus();
    else { const b = document.querySelector('.dialog [aria-current="page"]'); if (b) b.focus(); }
  }, 0);
}
export function confirmDialog(title, body, okLabel, danger = false) {
  return new Promise((ok) => {
    let answered = false;
    openDialog({title, body, onClose: () => { if (!answered) ok(false); },
                actions: [{label: "Cancel", run: () => { answered = true; ok(false); }},
                          {label: okLabel, primary: !danger, danger, run: () => { answered = true; ok(true); }}]});
  });
}
// a text to type: resolves with it, or null
export function promptDialog({title, label = "", value = "", placeholder = "", okLabel = "Save", multiline = false, note = ""}) {
  return new Promise((ok) => {
    let answered = false;
    openDialog({title, prompt: {label, value, placeholder, multiline, note}, onClose: () => { if (!answered) ok(null); },
                actions: [{label: "Cancel", run: () => { answered = true; ok(null); }},
                          {label: okLabel, primary: true, run: (v) => { answered = true; ok(v); }}]});
  });
}

// ------------------------------------------------------------------ the theme: dark, light, or the system's
// (saved as "mantissa.theme"; the old dashboard's "maya.ui-theme" is not read - dark is the default for everyone)
export function themeChoice() {
  try { return localStorage.getItem("mantissa.theme") || localStorage.getItem("maya.theme") || "dark"; } catch (e) { return "dark"; }
}
export function applyTheme() {
  const c = themeChoice();
  const t = c === "system" ? (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark") : c;
  document.documentElement.dataset.theme = t;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.content = t === "dark" ? "#0f0f0f" : "#ebebeb";
}
export function setTheme(c) {
  try { localStorage.setItem("mantissa.theme", c); localStorage.removeItem("maya.theme"); localStorage.removeItem("maya.ui-theme"); } catch (e) { /* ignore */ }
  applyTheme();
  emit();
}
matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => { if (themeChoice() === "system") applyTheme(); });
// the chats' text size, in this browser: "small", "normal" or "large"; <html data-text="large"> (tokens.css)
export const textSize = () => { const t = store.get("text-size", "normal"); return t === "small" || t === "large" ? t : "normal"; };
export function applyTextSize() {
  const t = textSize();
  if (t === "normal") delete document.documentElement.dataset.text;
  else document.documentElement.dataset.text = t;
}
export function setTextSize(t) { store.set("text-size", t); applyTextSize(); emit(); }
// how wide the chats are, in this browser: "narrow", "normal" or "wide"; <html data-width="wide"> (app.css)
export const chatWidth = () => { const w = store.get("chat-width", "normal"); return w === "narrow" || w === "wide" ? w : "normal"; };
export function applyWidth() {
  const w = chatWidth();
  if (w === "normal") delete document.documentElement.dataset.width;
  else document.documentElement.dataset.width = w;
}
export function setChatWidth(w) { store.set("chat-width", w); applyWidth(); emit(); }
// the colours, in either theme: "default" (neutral greys, violet the accent) or "violet" (violet-tinted surfaces and a soft
// glow, the earlier dashboard's look) - saved as "mantissa.scheme" in this browser; <html data-scheme="violet"> (tokens.css)
export function schemeChoice() {
  try { return (localStorage.getItem("mantissa.scheme") || localStorage.getItem("maya.scheme")) === "violet" ? "violet" : "default"; }
  catch (e) { return "default"; }
}
export function applyScheme() {
  if (schemeChoice() === "violet") document.documentElement.dataset.scheme = "violet";
  else delete document.documentElement.dataset.scheme;
}
export function setScheme(c) {
  try { localStorage.removeItem("maya.scheme"); if (c === "violet") localStorage.setItem("mantissa.scheme", c); else localStorage.removeItem("mantissa.scheme"); } catch (e) { /* ignore */ }
  applyScheme();
  emit();
}

// ------------------------------------------------------------------ the chat settings (each model keeps its own)
// thinking: each model's own levels (the run config's level wins: loadHealth)
// (the penalties: blank, none sent - no model has any as a standard; its user may set them)
// (the sampling: each model's own as its developer publishes it - SAMPLING_DEFAULTS, set by setFamily - until the
// server's run config names its own: loadHealth)
export const DEFAULTS = {thinking: "high", temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0, max: "", seed: "", show: true,
                         mcp: true, system: "", sys_default: false, block_cjk: true, auto_compact: true, web_search: false, zim: true,
                         repetition_penalty: "", frequency_penalty: "", presence_penalty: ""};
export const PENALTIES = ["repetition_penalty", "frequency_penalty", "presence_penalty"];
// Fallback thinking levels by model family when /health does not report `thinking_levels` (older servers, or llama.cpp
// before the model loads when the GGUF has no chat_template):
// - Qwen4-35B-A3B: Off and its own three, low / high (default) / xhigh
// - Inkling 2: Off, Minimal 0.1, Low 0.2, Medium 0.7, High 0.9 (default), XHigh 0.99
// - Gemma 4: on or off only (its template has no effort levels)
// - Mistral 5 Nano: Off and its own three, low (default) / high / max
const THINK_LEVELS = {
  qwen4: ["none", "low", "high", "xhigh"],
  inkling: ["none", "minimal", "low", "medium", "high", "xhigh"],
  gemma4: ["none", "on"],
  mistral5: ["none", "low", "high", "max"],
  other: ["none", "on"],
};
const THINK_DEFAULT = {qwen4: "high", inkling: "high", gemma4: "on", mistral5: "low", other: "on"};
// Each model's sampling as its developer publishes it (tools/mantissa_quants.py's MODEL_DEFAULTS):
// - Qwen4-35B-A3B: thinking on: temperature 1.0, top_p 0.95, top_k 20, min_p 0; thinking off: temperature 0.7,
//   top_p 0.8, top_k 20, min_p 0, presence_penalty 1.5.
// - Inkling 2 Mini: temperature 1.0, top_p 1.0, top_k 0 (off), min_p 0.
// - Gemma 4: temperature 1.0, top_p 0.95, top_k 64, min_p 0.
// - Mistral 5 Nano: temperature 0.7, top_p 0.95, top_k 0 (off), min_p 0.
const SAMPLING_DEFAULTS = {
  qwen4: {temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0},
  inkling: {temperature: 1.0, top_p: 1.0, top_k: 0, min_p: 0},
  gemma4: {temperature: 1.0, top_p: 0.95, top_k: 64, min_p: 0},
  mistral5: {temperature: 0.7, top_p: 0.95, top_k: 0, min_p: 0},
  other: {temperature: 0.8, top_p: 0.95, top_k: 40, min_p: 0.05},
};
// The presets: those values, by the names of what they are for, and Exact (temperature 0, the same question gives the
// same answer - no developer's, for a test or a comparison).  A preset sets every value it names; a blank penalty is
// none sent (presence_penalty: "" takes off one set before).  Qwen's two are for thinking on and off, so they set that
// too: No thinking the level Off, Thinking ("on") any level but Off - the model's default when it was Off.
const EXACT = {temperature: 0};
const FAMILY_PRESETS = {
  qwen4: {thinking: {...SAMPLING_DEFAULTS.qwen4, presence_penalty: "", thinking: "on"},
          instant: {temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0, presence_penalty: 1.5, thinking: "none"},
          exact: EXACT},
};
const NAMES = {thinking: "Thinking", instant: "No thinking", recommended: "Recommended", exact: "Exact"};
const LEVEL = {none: ["Off", "Answers right away"], on: ["On", "Thinks before answering"],
               minimal: ["Minimal", "A brief think"], low: ["Low", "A short think"], medium: ["Medium", "A moderate think"],
               high: ["High", "Thinks it through"], xhigh: ["XHigh", "Thinks hard"], max: ["Max", "Thinks hard"]};
const levelInfo = (id) => {
  if (id in LEVEL) return {id, name: LEVEL[id][0], desc: LEVEL[id][1]};
  const name = String(id).replace(/[_-]+/g, " ").replace(/^\w/, (c) => c.toUpperCase());
  return {id, name, desc: `Effort ${id}`};
};
const DEFAULT_TITLES = {
  none: "No thinking: answers right away",
  on: "Thinking on: thinks before answering",
  minimal: "Reasoning effort minimal: a brief think",
  low: "Reasoning effort low: a short think",
  medium: "Reasoning effort medium: a moderate think",
  high: "Reasoning effort high: thinks it through",
  xhigh: "Reasoning effort xhigh: the most thorough",
  max: "Reasoning effort max: the most thorough",
};
export const THINK_TITLES = {
  qwen4: {none: "No thinking: answers right away", low: "Reasoning effort low: a short think",
          high: "Reasoning effort high, the default: thinks it through",
          xhigh: "Reasoning effort xhigh: the most thorough"},
  inkling: {none: "No thinking: answers right away", minimal: "Effort 0.1: a brief think",
            low: "Effort 0.2: a short think", medium: "Effort 0.7: thinks it through",
            high: "Effort 0.9, the default: thinks it through carefully",
            xhigh: "Effort 0.99: the most thorough, and the longest"},
  gemma4: {none: "No thinking: answers right away", on: "Thinking on: thinks before answering"},
  mistral5: {none: "No thinking: answers right away", low: "Reasoning effort low, the default: a short think",
             high: "Reasoning effort high: thinks it through", max: "Reasoning effort max: the most thorough"},
};
// the running model's family, its thinking levels (THINKING, LEVELS: live bindings) and their titles
export const familyOf = (model = S.health.model) => {
  const m = model || "";
  if (/inkling/i.test(m)) return "inkling";
  if (/gemma[-_ ]?4/i.test(m)) return "gemma4";
  if (/mistral[-_ ]?5|nemochonk/i.test(m)) return "mistral5";
  if (/qwen[-_ ]?(4|3\.8)/i.test(m)) return "qwen4";   // (Qwen3.8-Flash-Next too: Qwen4's engine, template and presets)
  return "other";
};
export let THINKING = THINK_LEVELS.other;
export let LEVELS = [];
export let PRESETS = {};                          // the running model's presets (live bindings), and their names
export let PRESET_NAMES = {};
export function setFamily(model, levels = null) {
  const f = familyOf(model);
  const given = Array.isArray(levels) ? levels.filter((id) => typeof id === "string" && id) : null;
  THINKING = given !== null ? given : THINK_LEVELS[f];
  LEVELS = THINKING.map(levelInfo);
  DEFAULTS.thinking = THINKING.includes(THINK_DEFAULT[f]) ? THINK_DEFAULT[f]
    : (THINKING.find((id) => id !== "none") || THINKING[0] || "none");
  Object.assign(DEFAULTS, SAMPLING_DEFAULTS[f]);  // (the server's run config, read after this, wins: loadHealth)
  PRESETS = f === "qwen4" ? FAMILY_PRESETS.qwen4
    : {recommended: {...SAMPLING_DEFAULTS[f], presence_penalty: ""}, exact: EXACT};
  PRESET_NAMES = Object.fromEntries(Object.keys(PRESETS).map((k) => [k, NAMES[k]]));
  return f;
}
// keep the Recommended preset aligned with the server's /health defaults (for Gemma 4, Mistral 5, Inkling, llama.cpp...)
export function syncRecommendedPreset() {
  if (PRESETS.recommended) {
    PRESETS.recommended = {temperature: DEFAULTS.temperature, top_p: DEFAULTS.top_p,
                           top_k: DEFAULTS.top_k, min_p: DEFAULTS.min_p, presence_penalty: ""};
  }
}
setFamily("");
export const isBinaryThinking = () => LEVELS.length === 2 && LEVELS[0].id === "none" && LEVELS[1].id === "on";
export const thinkTitles = () => {
  const fam = THINK_TITLES[familyOf()] || {};
  return Object.fromEntries(THINKING.map((id) => [id, fam[id] || DEFAULT_TITLES[id] || `Reasoning effort ${id}`]));
};
// the thinking bar's pill (chat-view.js' ThinkingBar): over the chosen level's segment only, whatever the model's levels
// - `i` its place (the first when the level is not the model's), `at` / `width` in percent of the track
export function thinkPill(level) {
  const n = LEVELS.length;
  if (!n) return {i: 0, n: 0, at: 0, width: 0};
  const i = Math.max(0, LEVELS.findIndex((l) => l.id === level));
  return {i, n, at: (i * 100) / n, width: 100 / n};
}
const same = (p, k, v) => (k === "thinking" ? (v === "on" ? p.thinking !== "none" : p.thinking === v)
                                           : Math.abs(+(p[k] ?? 0) - +v) < 1e-9);
export function presetOf(p) {
  const t = +p.temperature;
  for (const [k, v] of Object.entries(PRESETS)) {
    if (Object.entries(v).every(([kk, vv]) => (kk === "temperature" || t > 0) && same(p, kk, vv))) return k;
  }
  return null;
}
// what picking a preset saves: its values, its thinking level as P's ("on": the one chosen, the model's own after Off)
export function presetPatch(id) {
  const v = {...PRESETS[id]};
  if (v.thinking === "on") v.thinking = P.thinking !== "none" ? P.thinking : DEFAULTS.thinking;
  return v;
}

// a level this model does not offer (a chat started on another model, or an older page's Max): the nearest it has -
// not the default whatever it was
const NEAREST = {xhigh: ["max", "high", "on"], medium: ["high", "low", "on"], max: ["xhigh", "high", "on"],
                 high: ["medium", "max", "on"], low: ["minimal", "low", "on"], minimal: ["low", "none", "on"],
                 on: ["high", "medium", "low", "max"], none: ["none"]};
export function levelFor(level) {
  if (THINKING.includes(level)) return level;
  return (NEAREST[level] || []).find((l) => THINKING.includes(l)) || null;
}

// one set for every model but Inkling, which has its own ("sampling", where every model's were kept before v1.2): the
// instructions, the web search and the tools a user set stay when the model changes.  What is a model's own - its
// sampling and thinking level - goes back to its defaults at a switch (newModelCheck).
export const prefsKey = () => (familyOf() === "inkling" ? "sampling" : "sampling_qwen4");
export let P = null;                     // the running model's chat settings: its defaults, then its user's own choices
// stored: only what the user chose (a preset, a slider, a level) - the model's own defaults fill the rest, so they apply
// until its user picks something.  Before (prefs_v 3) a change saved every value as it was then, the defaults too:
// those that equal this model's defaults are not a choice and follow the model from now on
const CHOSEN = ["thinking", "temperature", "top_p", "top_k", "min_p", ...PENALTIES];
export function loadPrefs(key = prefsKey()) {
  let own = store.get(key, {}) || {};
  if (own.prefs_v !== 3 && S.health && S.health.model) {   // (once, against this model's defaults - not the built-in)
    own = {...own, prefs_v: 3};
    for (const k of CHOSEN) if (k in own && String(own[k]) === String(DEFAULTS[k])) delete own[k];
    store.set(key, own);
  }
  const p = {...DEFAULTS, ...own};
  if (!own.cjk_chosen) p.block_cjk = DEFAULTS.block_cjk;   // (off was the default up to 2.2.1, and stored: no choice)
  if (!THINKING.length) p.thinking = "none";
  else if (!THINKING.includes(p.thinking)) p.thinking = levelFor(p.thinking) || DEFAULTS.thinking;
  P = p;
  return p;
}
export function savePrefs(patch) {
  P = {...P, ...patch};
  const key = prefsKey();
  store.set(key, {...(store.get(key, {}) || {}), ...patch, ...("block_cjk" in patch ? {cjk_chosen: true} : {}), prefs_v: 3});
  emit();
}
// the model running: its id and its files (the label: "Qwen4-35B-A3B · unsloth UD-Q4_K_S") - another one is a model switch
export const modelId = () => `${S.health.model || ""}|${S.health.model_label || ""}`;
// a model switch (the Models page's, or another model found when the page loads - a setup that changed it): the
// user's sampling choices and level do not carry over - each model starts at its own standard parameters (the owner,
// 2026-10-27); within one model they stay, across reloads.  True when it was a switch.
export function newModelCheck() {
  const id = modelId(), was = store.get("model", null);
  store.set("model", id);
  if (!S.health.model || was === null || was === id) return false;
  let keys = [];                                  // (every model's stored settings: "mantissa.sampling", "mantissa.sampling_<family>")
  try {
    for (const k of Object.keys(localStorage)) {
      const p = ["mantissa.", ...OLD_PREFIXES].find((x) => k.startsWith(x + "sampling"));
      if (p) keys.push(k.slice(p.length));
    }
  } catch (e) { /* none */ }
  for (const key of new Set([prefsKey(), ...keys])) {
    const own = {...(store.get(key, {}) || {})};
    for (const k of CHOSEN) delete own[k];
    store.set(key, own);
  }
  return true;
}

// back to the model's own for these settings (Settings' Reset): no longer the user's
export function resetPrefs(keys) {
  const key = prefsKey(), own = {...(store.get(key, {}) || {})};
  for (const k of keys) delete own[k];
  store.set(key, {...own, prefs_v: 3});
  P = {...P, ...Object.fromEntries(keys.map((k) => [k, DEFAULTS[k]]))};
  emit();
}
loadPrefs("sampling");
// the instructions new chats start with
export const defaultSystem = () => (P.sys_default ? P.system || "" : "");
