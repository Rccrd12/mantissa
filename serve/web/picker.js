// serve/web/picker.js - choosing a model: its quant, the engine it runs on, what drafts with it and whether it reads
// images, each with what it weighs, and the whole added up.  One button loads them together (POST /api/models/switch {file
// or quant, settings}) or downloads what is not here yet (POST /api/pull {model, options}; llama.cpp: POST /api/engines).  The Models page shows it as an open
// model's body (Picker), the chat in its model menu (PickList).  What is picked waits in PICKS until it is loaded, the
// same in both places.
import {html, useRef, useState} from "./preact.js";
import {api, esc, fmt, modelName, relTime} from "./lib.js";
import {S, confirmDialog, emit, toast} from "./state.js";
import {llamaState, updateLlama} from "./server.js";
import {Icon, ModelLogo, Seg, Switch} from "./ui.js";
import {Mn} from "./monitor.js";
import {MS, RowMenu, answering, busyWord, cancelPull, isTuning, loadModels, loadOrUnload, pullPct, pullText, pulling, shownOf,
        addDrafter, startPull, watchRestart} from "./models.js";

// ------------------------------------------------------------------ the models and their quants
// The models set up here, one group a model: its configs (each a quant set up), Qwen4's quants downloaded here (loaded by
// pointing its config at them) and the quants of the same model the setup can download (the catalog).
export function groupsOf(D) {
  const gs = [];
  for (const m of D.models) {
    let g = gs.find((x) => x.family === m.family && x.model === m.model);
    if (!g) gs.push(g = {family: m.family, model: m.model, cfgs: [], quants: [], cat: []});
    g.cfgs.push(m);
  }
  // (the group a catalog's quant goes under: its model's - the Qwen4 engine runs more than one - or, for the other
  //  engines, the one of its family)
  const home = (fam, model) => gs.find((x) => x.family === fam && (fam !== "qwen" || x.model === model || (/^qwen4-/.test(model) && /^qwen4-/.test(x.model))));
  for (const q of D.quants || []) {                    // (downloaded Qwen quants: their model's config runs them)
    let g = gs.find((x) => x.family === "qwen" && x.model === q.model)
      || home("qwen", q.model);
    if (!g) gs.push(g = {family: "qwen", model: q.model, shown: q.shown, cfgs: [], quants: [], cat: []});
    g.quants.push(q);
  }
  const C = (MS.cat && MS.cat.models) || [];
  for (const c of C) {                                 // (a model the setup offers and none of it here: to download)
    if (home(c.family, c.model) || c.installed) continue;
    gs.push({family: c.family, model: c.model, shown: c.shown, cfgs: [], quants: [], cat: [], avail: true});
  }
  for (const g of gs) {
    g.head = g.cfgs.find((m) => m.running) || [...g.cfgs].sort((x, y) => (y.used || 0) - (x.used || 0))[0] || null;
    g.key = `${g.family}:${g.model}`;
    g.name = g.head ? shownOf(g.head) : g.shown || modelName(g.model);
    const have = new Set([...g.cfgs.map((m) => m.key), ...g.quants.map((q) => q.id)].filter(Boolean));
    g.cat = C.filter((c) => !c.installed && !have.has(c.key) && g === home(c.family, c.model));
    g.items = itemsOf(g, C);
  }
  return gs;
}

// a quant's name as its files' maker and the quant ("unsloth UD-IQ4_XS": UD-IQ4_XS, by unsloth), the maker known from
// the catalog; a name without one stays whole
function madeBy(label) {
  const makers = new Set(["unsloth", ...((MS.cat && MS.cat.models) || []).map((c) => c.by).filter(Boolean)]);
  const [first, ...rest] = String(label || "").split(" ");
  return rest.length && makers.has(first) ? {name: rest.join(" "), by: first} : {name: String(label || ""), by: null};
}

// how a config, or a downloaded quant, is set on the model's own engine: {draft: the drafters it has there, now: {draft,
// images}}; for a model on llama.cpp only, on that
const ownOf = (x) => (x.engines ? x.engines.mantissa : {draft: x.choices.draft, now: {draft: x.settings.draft || null, images: !!x.settings.images}});

// of two configs of the same files, the one the picker shows: the running one, one that can start, the setup's own, the
// one with more to choose, the one used last
const rank = (m) => [m.running, m.ok, !!m.written, ownOf(m).draft.length + (m.choices.images ? 1 : 0), m.used || 0].map(Number);
const before = (a, b) => { const x = rank(a), y = rank(b), i = x.findIndex((v, j) => v !== y[j]); return i >= 0 && x[i] > y[i]; };

// A model's quants, each once: {id, name, by, m | q | c (its config, a downloaded Qwen quant, or the catalog's entry), also
// (other configs of the same files), engine (the one it runs on: "mantissa" or "llama"), llama (how it is, or would be, set
// on llama.cpp in place of its own engine: {why, draft, now}; null: no choice), draft (the drafters it can run with on its
// own engine), images (whether it can read them), now (how it is set there, or would be), parts (bytes of each part), get
// (bytes of the parts not on this PC), ok, why, best (the one
// recommended for this PC), note (a line on it, or "")}
function itemsOf(g, C) {
  const out = [];
  for (const m of g.cfgs) {
    const twin = out.find((x) => m.weights && x.m.weights === m.weights);
    if (!twin) out.push({m, also: []});
    else if (before(m, twin.m)) { twin.also.push(twin.m); twin.m = m; } else twin.also.push(m);
  }
  for (const it of out) {
    const m = it.m, clash = out.some((x) => x !== it && (x.m.key || x.m.quant) === (m.key || m.quant));
    Object.assign(it, madeBy(m.quant), {id: clash ? m.file : m.key || m.quant, ok: m.ok, why: m.missing, ...ownOf(m),
      engine: m.engine, llama: (m.engines || {}).llama || null, images: m.choices.images, parts: {...m.parts}, get: {}});
    if (m.mtp && !it.draft.length) {                   // (its MTP layer is a file of its own: added to it)
      Object.assign(it, {draft: ["mtp", "none"], now: {...it.now, draft: "none"}, add: m.key});
      it.parts.mtp = m.mtp.gb * 1e9;
      it.get.mtp = m.mtp.here ? 0 : it.parts.mtp;
    }
    // (set up without its drafter or its image encoder: the setup can still download them)
    const c = m.written && m.ok && m.family !== "qwen" ? C.find((x) => x.family === m.family && x.key === m.key) : null;
    if (!c) continue;
    it.c = c;
    if (!it.draft.length && c.choices.draft.length) {
      Object.assign(it, {draft: c.choices.draft, now: {...it.now, draft: "none"}});
      it.parts.mtp = c.parts.mtp * 1e9;
      it.get.mtp = c.have.includes("mtp") ? 0 : it.parts.mtp;
    }
    if (!it.images && c.choices.images) {
      it.images = true;
      it.parts.images = c.parts.images * 1e9;
      it.get.images = c.have.includes("images") ? 0 : it.parts.images;
    }
  }
  for (const q of g.quants) {
    out.push({q, also: [], id: q.id, ...madeBy(q.quant), ok: q.can_switch, why: q.why || "set it up from Add a model", ...ownOf(q),
              engine: q.engine, llama: (q.engines || {}).llama || null, images: q.choices.images, parts: q.parts, get: {}});
  }
  // (one to download starts from what the model is set to now)
  const like = g.head && ownOf(g.head).now;
  for (const c of [...g.cat].sort((x, y) => (x.parts.model || 0) - (y.parts.model || 0))) {
    const b = (x) => (x ? x * 1e9 : null), parts = {model: b(c.parts.model), mtp: b(c.parts.mtp), images: b(c.parts.images)};
    const get = {model: parts.model};
    for (const k of ["mtp", "images"]) if (parts[k]) get[k] = c.have.includes(k) ? 0 : parts[k];
    out.push({c, also: [], id: c.key, ...madeBy(c.quant || String(c.name).split(" · ").slice(1).join(" · ")), ok: true, why: null, llama: null,
              draft: c.choices.draft, images: c.choices.images, parts, get,
              now: {draft: !c.choices.draft.length ? null : like && c.choices.draft.includes(like.draft) ? like.draft : "mtp",
                    images: c.choices.images && (!like || !g.head.choices.images || like.images)}});
  }
  // (the one the setup recommends for this PC, here or to download)
  const own = C.filter((c) => c.family === g.family && (g.family !== "qwen" || g.model === c.model)), best = own.find((c) => c.recommended);
  for (const it of out) {
    const key = it.m ? it.m.key : it.id;
    it.best = !!best && best.key === key;
    it.note = (own.find((c) => c.key === key) || {}).note || "";
  }
  return out;
}

// ------------------------------------------------------------------ what is picked
export const PICKS = {};   // {a model's key: {id, engine, draft, llamaDraft, images}}: what was chosen and not loaded yet

// a model's pick: the quant (the one it runs, else the one used last, else the setup's own), the engine, and the drafter and
// images chosen for it - else as it is set on that engine (each has its own drafter)
export function pickOf(g) {
  const p = PICKS[g.key] || {}, base = g.items.find((x) => x.m && (x.m === g.head || x.also.includes(g.head))) 
    || g.items.find((x) => x.c && x.best) || g.items.find((x) => x.c && x.c === g.cat[0]) || g.items[0];   // (none here: the recommended one, else the catalog's first)
  const it = g.items.find((x) => x.id === p.id) || base;
  if (!it) return null;
  const engine = it.llama && (p.engine === "mantissa" || (p.engine === "llama" && !it.llama.why)) ? p.engine : it.engine;
  const onLlama = engine === "llama", {draft: drafts, now} = onLlama && it.llama ? it.llama : it;
  const own = it.draft.includes(p.draft) ? p.draft : it.now.draft;
  const draft = !(onLlama && it.llama) ? own : drafts.includes(p.llamaDraft) ? p.llamaDraft : now.draft;
  const images = it.images ? p.images ?? now.images : false;
  const set = {...(engine !== it.engine ? {engine} : {}), ...(drafts.length && draft !== now.draft ? {draft} : {}),
               ...(it.images && images !== now.images ? {images} : {})};
  const w = weigh(it, draft, images);
  // (bytes still to download for it: null when all of it is here)
  const need = Object.entries(it.get).filter(([k]) => k === "model" || (k === "mtp" ? draft === "mtp" : images)).map(([, b]) => b);
  return {it, engine, onLlama, drafts, draft, own, images, set, w, base, need: need.length ? need.reduce((a, b) => a + b, 0) : null,
          touched: it !== base || Object.keys(set).length > 0};
}
function setPick(g, patch) {
  PICKS[g.key] = {...PICKS[g.key], ...patch};
  emit();
}
const setDraft = (g, p, draft) => setPick(g, p.onLlama && p.it.llama ? {llamaDraft: draft} : {draft});
const dropPick = (g) => { delete PICKS[g.key]; emit(); };

// each part as it is shown, in GB with one decimal, and their sum: what is added up is what is read (23.2 + 3.5 + 3.3)
const gb = (b) => Math.round((b || 0) / 1e8) / 10;
const DRAFT_PART = {mtp: "mtp", dflash2: "dflash2", dflash: "dflash2", auto: "dflash2"};   // (Auto takes both; Qwen's MTP is in the model's files)
export function weigh(it, draft, images) {
  const d = gb(it.parts[DRAFT_PART[draft]]), i = images ? gb(it.parts.images) : 0;
  const parts = [{id: "model", label: "Model", gb: gb(it.parts.model)}, {id: "draft", label: draft === "auto" ? "DFlash 2" : draftName(draft), gb: d},
                 {id: "images", label: "Images", gb: i}].filter((p) => p.gb > 0);
  return {parts, total: Math.round(parts.reduce((a, p) => a + p.gb, 0) * 10) / 10};
}
export const gbText = (n) => `${fmt(n, 1)} GB`;

const DRAFTS = {auto: "Auto", dflash2: "DFlash 2", dflash: "DFlash", mtp: "MTP", none: "Off"};
export const draftName = (d) => DRAFTS[d] || "None";
// "Gyro-S · MTP · Images on": a model's setup in a line
const setupLine = (p) => [p.it.name, p.onLlama && p.it.llama ? "llama.cpp" : null,
  p.drafts.length ? (p.draft === "none" ? "No drafting" : draftName(p.draft)) : null,
  p.it.images ? `Images ${p.images ? "on" : "off"}` : null].filter(Boolean).join(" · ");

// ------------------------------------------------------------------ loading it
async function loadPick(g, p) {
  const {it, set} = p, run = it.m && it.m.running;
  if (run && !Object.keys(set).length) { loadOrUnload("load"); return; }
  const name = `${g.name} ${it.name}`;
  if (MS.data.restarts && await answering()) {
    if (!(await confirmDialog(`Load ${esc(name)}?`, "<p>An answer is being written. Loading stops it.</p>", "Stop and load"))) return;
  }
  let out;
  try {
    out = await api("api/models/switch", {method: "POST",
      body: {...(it.q ? {quant: it.q.id} : {file: it.m.file}), ...(Object.keys(set).length ? {settings: set} : {})}});
  } catch (e) {
    toast("error", `${name} did not load`, e.message, 8000);
    return;
  }
  if (out.restarts) { watchRestart({why: "switch", file: out.to, name}); return; }   // (the pick stays: it is what loads)
  dropPick(g);
  toast("success", "Saved as the next model", `${name} starts the next time Mantissa starts.`, 8000);
  loadModels();
}
const getPick = (p) => (p.it.add ? addDrafter(p.it.add) : startPull(p.it.c, {...(p.it.draft.length ? {draft: p.own === "none" ? "none" : "mtp"} : {}), ...(p.it.images ? {images: p.images} : {})}));

// the button's word, the line beside it (`said`: the Models page says it above its list), and what stops it now
function actionOf(g, p) {
  const {it, need} = p, r = MS.restart, P = MS.cat && MS.cat.pull, run = !!(it.m && it.m.running), same = !Object.keys(p.set).length;
  const mine = P && P.model === (it.c ? it.c.id : it.add) && (pulling(P) || P.state === "error") ? P : null;
  if (r) return {word: r.why === "switch" ? "Loading…" : "Load", off: true, said: true,
                 note: r.why === "switch" ? `${r.name}, a few minutes.` : "Mantissa is restarting."};
  if (!it.ok) return {word: "Load", off: true, warn: true, note: it.m ? `It can't start: ${it.why}.` : `${it.why[0].toUpperCase()}${it.why.slice(1)}.`};
  if (mine && pulling(mine)) return {pull: mine};
  if (run && same && MS.data.loaded && !busyWord()) return {inUse: true};
  if (busyWord() || isTuning()) return {word: "Load", off: true, note: busyWord() || "Tuning…"};
  if (pulling(P)) return {word: need == null ? "Load" : "Download", off: true, note: "Waits for the download running."};
  if (need != null) {
    const what = it.get.model ? `${it.name}` : [p.draft === "mtp" && it.get.mtp != null ? "MTP" : null, p.images && it.get.images != null ? "the image encoder" : null].filter(Boolean).join(" and ");
    return {word: gb(need) ? `Download ${gbText(gb(need))}` : "Set it up", icon: "download", run: () => getPick(p), warn: !!mine || !!(it.get.model && it.c.warn),
            note: mine ? `It stopped: ${mine.error}` : it.get.model ? it.c.warn || "Then load it from here." : `Adds ${what}, then load it from here.`};
  }
  if (p.onLlama && it.llama && S.engines && !S.engines.llama.installed) {   // (llama.cpp itself first)
    const st = llamaState(), failed = st && st.state === "failed";
    if (st && st.state === "updating") return {llama: st};
    return {word: "Download llama.cpp", icon: "download", run: updateLlama, warn: failed,
            note: failed ? `It stopped: ${st.error}` : "About 0.7 GB, then load it from here."};
  }
  const next = !MS.data.restarts, on = {llama: "on llama.cpp", mantissa: "on Mantissa Engine"}[p.set.engine];
  return {word: next ? "Start it next" : on ? `${run ? "Reload" : "Load"} ${on}` : run && !same ? "Reload with these" : "Load", run: () => loadPick(g, p),
          note: next ? "It applies from the next start." : run ? (same ? "Loads in a few minutes." : "The model reloads, a few minutes.")
            : "Takes a few minutes. Your chats stay."};
}

// ------------------------------------------------------------------ the pieces
// a list of choices, one picked: a radio group whose rows are drawn by `row` (the arrow keys move the choice; `off`: one
// that can't be picked; `bar`: a line between them that is no choice)
function Radios({label, by, value, options, onChange, cls = "", row, after}) {
  const keys = (e) => {
    const d = {ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1}[e.key];
    if (!d || !e.target.matches('[role="radio"]')) return;
    e.preventDefault();
    e.stopPropagation();
    const root = e.currentTarget, can = options.filter((o) => !o.off && !o.bar), i = can.findIndex((o) => o.id === value);
    onChange(can[(i + d + can.length) % can.length].id);
    setTimeout(() => { const b = root.querySelector('[aria-checked="true"]'); if (b) b.focus(); }, 0);
  };
  const none = !options.some((o) => o.id === value), first = options.find((o) => !o.bar);
  return html`<div class=${`pick-list ${cls}`} role="radiogroup" aria-label=${label} aria-labelledby=${by} onKeyDown=${keys}>
    ${options.map((o) => o.bar ? html`<div class="pick-line-of" key=${o.id}>${o.bar}</div>` : html`<div class=${`pick-row${o.id === value ? " is-on" : ""}${o.cls || ""}`} role="presentation" key=${o.id}>
      <button type="button" role="radio" aria-checked=${String(o.id === value)} class="pick-row__btn" disabled=${!!o.off}
        tabIndex=${o.id === value || (none && o === first) ? 0 : -1} onClick=${() => onChange(o.id)}>
        <span class="pick-dot" aria-hidden="true"></span>${row(o)}</button>${after ? after(o) : null}</div>`)}</div>`;
}
const Weight = ({n, plus}) => (n ? html`<span class="pick-gb num">${plus ? "+" : ""}<${Mn} v=${n} d=${1} unit="GB"/></span>` : null);

// the quants to download by their level, the smallest first: [{id: "Q2", items (the one to suggest first), best (the
// recommended one is in it), badge (it says so), warn (what every file of it runs into on this PC, or null)}]
function levelsOf(items) {
  const by = new Map();
  for (const x of items) {
    const id = x.c.level || "Other";
    if (!by.has(id)) by.set(id, []);
    by.get(id).push(x);
  }
  const bits = (id) => (/^Q\d/.test(id) ? +id.slice(1) : id === "Other" ? 99 : 16);
  const first = (x) => (x.best ? 0 : x.c.group === "model" ? 1 : x.c.tested ? 2 : 3) + (x.c.warn ? 4 : 0);   // ("model": the setup's own choice)
  return [...by].sort((a, b) => bits(a[0]) - bits(b[0])).map(([id, xs]) => ({id, best: xs.some((x) => x.best), badge: xs.some(praised),
    items: [...xs].sort((a, b) => first(a) - first(b) || gb(a.parts.model) - gb(b.parts.model)),
    warn: xs.every((x) => x.c.warn) ? xs[0].c.warn : null}));
}
export const span = (xs) => {   // ("26.8–38.3 GB")
  const n = xs.map((x) => gb(x.parts.model)).filter(Boolean), lo = Math.min(...n), hi = Math.max(...n);
  return !n.length ? "" : lo === hi ? gbText(lo) : `${fmt(lo, 1)}–${gbText(hi)}`;
};
const praised = (x) => x.best && !(x.c && x.c.warn);   // (never "Recommended" beside "Much slower": the pick stays, without the word)
const shortWarn = (w) => w.split(/ on this PC:|: /)[0];   // ("Slower on this PC: it needs 48 GB of RAM.": "Slower")
const FEW = 3;   // (a level with this many files shows them all)

// the quants: those on this PC, then those to download, a line a level: open, its first file and the others behind Show all
function QuantList({g, p, small}) {
  const P = MS.cat && MS.cat.pull, L = MS.levels[g.key] || {};
  const here = g.items.filter((x) => x.m || x.q), away = small ? [] : g.items.filter((x) => !x.m && !x.q);
  const mine = (x) => !!(P && x.c && P.model === x.c.id && pulling(P));
  const levels = levelsOf(away);
  const isOpen = (l) => L[l.id] ?? (l.items.some((x) => x === p.it || mine(x)) || (g.avail && l.best));
  const set = (id, v) => { MS.levels = {...MS.levels, [g.key]: {...L, [id]: v}}; emit(); };
  const state = (x) => {
    if (x.m && x.m.running && !MS.restart) return html`<span class="pick-tag is-on">In use</span>`;
    if (!x.ok) return html`<span class="pick-tag is-warn">${x.m ? (/^its model files/.test(x.why || "") ? "Files missing" : "Incomplete") : "Not set up"}</span>`;
    if (mine(x)) return html`<span class="pick-tag">${pullPct(P) != null ? `${Math.round(pullPct(P))}%` : "Downloading…"}</span>`;
    if (!x.m && !x.q) return x.c.warn ? html`<span class="pick-tag is-warn" title=${x.c.warn}>${shortWarn(x.c.warn)}</span>` : null;
    return x.m && x.m.used && !small ? html`<span class="pick-tag">used ${relTime(x.m.used * 1000).replace("Yesterday", "yesterday")}</span>` : null;
  };
  const best = () => html`<span class="pick-tag is-best" title="The setup's pick for this PC">Recommended</span>`;
  const ran = (x) => (x.c && !x.m && !x.q ? html`<span title=${x.c.tested ? "Run with Mantissa on a real PC" : "Mantissa reads its format, nobody ran it here yet"}>${x.c.tested ? "tested" : "not tested"}</span>` : null);
  const tested = (x) => (ran(x) && x.note ? html`${ran(x)} · ${x.note}` : ran(x) || x.note || null);
  const row = ({x}) => html`<span class="pick-row__text"><code title=${(x.m && x.m.source) || undefined}>${x.name}</code>${small ? null
      : html`<small>${x.by ? `by ${x.by}` : null}${x.by && tested(x) ? " · " : null}${tested(x)}</small>`}</span>
    ${praised(x) && !small ? best() : null}${state(x)}<${Weight} n=${gb(x.parts.model)}/>`;
  const also = ({x}) => (small || !x ? null : x.also.map((m) => html`<div class="pick-also" key=${m.file}>
    <span>Also set up in <code>${m.file}</code></span><${RowMenu} m=${m} load/></div>`));
  const rows = (xs, cls = "") => xs.map((x) => ({id: x.id, x, cls}));
  const head = (l) => {
    const open = isOpen(l), n = l.items.length;
    return {id: `level:${l.id}`, bar: html`<button type="button" class="pick-level" aria-expanded=${String(open)} onClick=${() => set(l.id, !open)}>
      <${Icon} name="chevron-right" sm cls=${open ? "is-open" : ""}/><b>${l.id}</b><small>${n} ${n === 1 ? "quant" : "quants"}</small>
      ${l.badge && !open ? best() : null}${l.warn ? html`<span class="pick-tag is-warn" title=${l.warn}>${shortWarn(l.warn)}</span>` : null}
      <span class="pick-gb num">${span(l.items)}</span></button>`};
  };
  const body = (l) => {
    if (!isOpen(l)) return [];
    const all = L[`${l.id}:all`] || l.items.length <= FEW, shown = l.items.filter((x, i) => all || !i || x === p.it || mine(x));
    const more = l.items.length > shown.length;
    return [...rows(shown, " is-away"), ...(more ? [{id: `more:${l.id}`, bar: html`<button type="button" class="pick-all" onClick=${() => set(`${l.id}:all`, true)}>Show all ${l.items.length}</button>`}] : [])];
  };
  const list = (options, cls) => html`<${Radios} by=${`pick-q-${g.key}`} label=${small ? "Quant" : undefined} value=${p.it.id} row=${row} after=${also} cls=${cls}
      options=${options} onChange=${(id) => setPick(g, {id})}/>`;
  return html`${here.length ? list(rows(here), small ? "pick-list--small" : "") : null}
    ${levels.length ? html`${here.length ? html`<h4 class="pick-sub">To download</h4>` : null}${list(levels.flatMap((l) => [head(l), ...body(l)]), "pick-list--levels")}` : null}`;
}

// the engines a model can run on, the one Mantissa takes by itself first
const ENGINES = [{id: "mantissa", icon: "mantissa", name: "Mantissa Engine", line: "Made for this model.", moe: "Made for mixture-of-experts models."},
                 {id: "llama", icon: "box", name: "llama.cpp", line: "Usually slower unless the whole model fits in VRAM."}];
const DRAFT_LINES = {auto: "Uses whichever is faster as it writes.", dflash2: "Guesses whole blocks. Best on JSON and tables.",
  mtp: "Guesses the next words, so answers come faster.", none: "The model writes on its own."};
// what the app doesn't offer yet for a model that has it: Inkling's drafter
export const notYet = (family) => ({draft: family === "ik2"});
export const noDraft = (family, model) => (notYet(family).draft ? "Mantissa can't draft with this model yet." : "This model has no drafter.");
// (a model whose images the setup can add, set up without them: Qwen4, Qwen3.8, Inkling)
const withImages = (family, model) => family === "ik2" || /^qwen(4|3\.8)-/.test(model);
export const noImages = (family, model, textOnly) => (withImages(family, model) && !textOnly ? "Set up without images." : "This model reads text only.");
const draftLine = (p, d) => (p.onLlama && d !== "none" ? "Helps most when the whole model fits in VRAM." : DRAFT_LINES[d]);
const Default = () => html`<span class="pick-tag">Default</span>`;
const draftGb = (it, d) => gb(it.parts[DRAFT_PART[d]]);

// what loading it takes: a bar with each part's share, the parts and their sum, then the button
function PickBar({g, p, small}) {
  const a = actionOf(g, p), w = p.w;
  const sum = `${w.parts.map((x) => `${x.label} ${gbText(x.gb)}`).join(", ")}: ${gbText(w.total)}`;
  const l = a.llama, dl = a.pull ? {name: p.it.name, pct: pullPct(a.pull), text: pullText(a.pull)}
    : l ? {name: "llama.cpp", pct: l.total ? ((l.file - 1 + l.got / l.total) / l.files) * 100 : null,
           text: l.total ? `Downloading llama.cpp, ${fmt(l.got / 1e6)} of ${fmt(l.total / 1e6)} MB, file ${l.file} of ${l.files}` : "Downloading llama.cpp…"} : null;
  return html`<div class=${`pick-bar${small ? " pick-bar--small" : ""}`}>
    <div class="pick-sum" role="img" aria-label=${sum}>
      <span class="pick-total"><${Mn} v=${w.total} d=${1} unit="GB"/></span>
      <span class="pick-stack">${w.parts.map((x) => html`<i key=${x.id} class=${`is-${x.id}`} style=${`flex-grow:${x.gb}`}></i>`)}</span>
      <span class="pick-legend num">${w.parts.map((x) => html`<span key=${x.id} class=${`is-${x.id}`}>${x.label} ${fmt(x.gb, 1)}</span>`)}</span>
    </div>
    <div class="pick-go">${dl ? html`<span class="mdl-prog"><span class="mdl-prog__bar" role="progressbar" aria-valuemin="0" aria-valuemax="100"
          aria-valuenow=${dl.pct == null ? undefined : dl.pct} aria-label=${`Downloading ${dl.name}`}><i style=${`width:${dl.pct == null ? 4 : dl.pct}%`}></i></span>
          <span class="mdl-prog__txt num">${dl.text}</span></span>
        ${a.pull ? html`<button type="button" class="btn btn--secondary" onClick=${cancelPull}>Cancel</button>` : null}`
      : a.inUse ? html`<span class="pick-inuse"><${Icon} name="check" sm/>In use</span>`
      : html`<span class=${`pick-note${a.warn ? " is-warn" : ""}`} role="status">${a.said && !small ? null : a.note}</span>
        ${p.touched && !MS.restart ? html`<button type="button" class="btn btn--ghost" onClick=${() => dropPick(g)}>Undo</button>` : null}
        <button type="button" class="btn btn--primary" disabled=${!!a.off} onClick=${a.run}>${a.icon ? html`<${Icon} name=${a.icon} sm/>` : null}${a.word}</button>`}</div>
  </div>`;
}

// ------------------------------------------------------------------ the Models page: an open model's body
export function Picker({g}) {
  const p = pickOf(g);
  if (!p) return null;
  const it = p.it, id = (k) => `pick-${k}-${g.key}`;
  return html`<div class="pick">
    <div class="pick-cols">
      <section class="pick-sec"><h3 id=${id("q")}>Quant</h3><${QuantList} g=${g} p=${p}/></section>
      <div class="pick-side">
        ${it.llama ? html`<section class="pick-sec"><h3 id=${id("e")}>Engine</h3>
          <${Radios} by=${id("e")} value=${p.engine} options=${ENGINES.map((e) => ({...e, off: e.id === "llama" && it.llama.why}))} onChange=${(engine) => setPick(g, {engine})}
              row=${(e) => html`<span class="pick-row__text"><b class="pick-eng"><${Icon} name=${e.icon} sm/>${e.name}</b><small>${e.off || (g.family === "moe" && e.moe) || e.line}</small></span>
                ${e.id === "mantissa" ? html`<${Default}/>` : null}`}/></section>` : null}
        <section class="pick-sec"><h3 id=${id("d")}>Drafting</h3>
          ${p.drafts.length > 1 ? html`<${Radios} by=${id("d")} value=${p.draft} options=${p.drafts.map((d) => ({id: d}))} onChange=${(d) => setDraft(g, p, d)}
              row=${({id: d}) => html`<span class="pick-row__text"><b>${draftName(d)}</b><small>${draftLine(p, d)}</small></span>
                ${p.onLlama && d === p.drafts[0] ? html`<${Default}/>` : null}<${Weight} n=${draftGb(it, d)} plus/>`}/>`
            : html`<p class="pick-none">${p.onLlama && it.llama && it.draft.length > 1 ? "No drafting for this model on llama.cpp." : noDraft(g.family, g.model)}</p>`}</section>
        <section class="pick-sec"><h3 id=${id("i")}>Images</h3>
          ${it.images ? html`<${Radios} by=${id("i")} value=${p.images ? "on" : "off"} options=${[{id: "on"}, {id: "off"}]} onChange=${(v) => setPick(g, {images: v === "on"})}
              row=${({id: v}) => html`<span class="pick-row__text"><b>${v === "on" ? "On" : "Off"}</b><small>${v === "on" ? "Reads the pictures you attach." : "Reads text only."}</small></span>
                ${v === "on" ? html`<${Weight} n=${gb(it.parts.images)} plus/>` : null}`}/>`
            : html`<p class="pick-none">${noImages(g.family, g.model, !it.m || it.m.choices.text_only)}</p>`}</section>
      </div>
    </div>
    <${PickBar} g=${g} p=${p}/>
  </div>`;
}

// ------------------------------------------------------------------ the chat's model menu: the models here, the one open with its choices
export function PickList() {
  const [open, setOpen] = useState(undefined), D = MS.data;   // (undefined: the running one; null: none)
  const list = useRef(null);
  if (!D) return html`<p class="pick-none pick-none--menu" role="status">${MS.err || "Reading the models…"}</p>`;
  const gs = groupsOf(D).filter((g) => g.items.some((x) => x.m || x.q));
  const on = open === undefined ? (gs.find((g) => g.head && g.head.running) || {}).key : open;
  const toggle = (g) => {
    setOpen(on === g.key ? null : g.key);
    setTimeout(() => { const el = list.current && list.current.querySelector(".is-open"); if (el) el.scrollIntoView({block: "nearest"}); }, 0);
  };
  if (!gs.length) return html`<p class="pick-none pick-none--menu">No model here yet. Download one from All models.</p>`;
  return html`<div class="pick-menu" ref=${list}>${gs.map((g) => {
    const p = pickOf(g), it = p.it, is = g.key === on, run = g.head && g.head.running;
    return html`<div class=${`pick-model${is ? " is-open" : ""}`} key=${g.key}>
      <button type="button" class="pick-model__line" aria-expanded=${String(is)} onClick=${() => toggle(g)}>
        <${ModelLogo} model=${g.head ? g.head.model : g.model} size=${28}/>
        <span class="pick-model__text"><b>${g.name}</b><small>${setupLine(p)}</small></span>
        ${run ? html`<i class="pick-model__dot" role="img" aria-label="Running" title="Running"></i>` : null}
        <${Icon} name="chevron" sm cls=${`chev mdl-chev${is ? "" : " is-closed"}`}/></button>
      ${is ? html`<div class="pick-model__body">
        <${QuantList} g=${g} p=${p} small/>
        ${it.llama && !it.llama.why ? html`<div class="pick-line"><span>Engine</span>
          <${Seg} label="Engine" value=${p.engine} options=${ENGINES.map((e) => ({id: e.id, label: e.id === "llama" ? e.name : "Mantissa", title: e.line}))}
            onChange=${(engine) => setPick(g, {engine})}/></div>` : null}
        ${p.drafts.length > 1 ? html`<div class="pick-line"><span>Drafting</span><${Weight} n=${draftGb(it, p.draft)} plus/>
          <${Seg} label="Drafting" value=${p.draft} options=${p.drafts.map((d) => ({id: d, label: draftName(d), title: draftLine(p, d)}))}
            onChange=${(d) => setDraft(g, p, d)}/></div>` : null}
        ${it.images ? html`<div class="pick-line"><span>Images</span>${p.images ? html`<${Weight} n=${gb(it.parts.images)} plus/>` : null}
          <${Switch} label="Images" on=${p.images} onChange=${(images) => setPick(g, {images})}/></div>` : null}
        <${PickBar} g=${g} p=${p} small/></div>` : null}</div>`;
  })}</div>`;
}
