// serve/web/picker.js - choosing a model: its quant, what drafts with it and whether it reads images, each with what it
// weighs, and the whole added up.  One button loads the three together (POST /api/models/switch {file or quant,
// settings}) or downloads what is not here yet (POST /api/pull {model, options}).  The Models page shows it as an open
// model's body (Picker), the chat in its model menu (PickList).  What is picked waits in PICKS until it is loaded, the
// same in both places.
import {html, useRef, useState} from "./preact.js";
import {api, esc, fmt, modelName, relTime} from "./lib.js";
import {confirmDialog, emit, toast} from "./state.js";
import {Icon, ModelLogo, Seg, Switch} from "./ui.js";
import {Mn} from "./monitor.js";
import {MS, RowMenu, answering, busyWord, cancelPull, isTuning, loadModels, loadOrUnload, pullPct, pullText, pulling, shownOf,
        startPull, watchRestart} from "./models.js";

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
  // (Qwen4's own group: the one the catalog's Qwen quants go under - another model of the Qwen4 engine, such as
  //  Qwen3.8-Flash-Next, has a group of its own)
  const home = (fam) => gs.find((x) => x.family === fam && (fam !== "qwen" || /^qwen4-/.test(x.model)))
    || (fam === "qwen" ? null : gs.find((x) => x.family === fam));
  for (const q of D.quants || []) {                    // (downloaded Qwen quants: their model's config runs them)
    let g = gs.find((x) => x.family === "qwen" && x.model === q.model)
      || (/^qwen4-/.test(q.model) ? home("qwen") : null);
    if (!g) gs.push(g = {family: "qwen", model: q.model, shown: q.shown, cfgs: [], quants: [], cat: []});
    g.quants.push(q);
  }
  const C = (MS.cat && MS.cat.models) || [];
  for (const c of C) {                                 // (a model the setup offers and none of it here: to download)
    if (home(c.family) || c.installed) continue;
    if (c.group === "model") gs.push({family: c.family, model: c.model || c.id, cfgs: [], quants: [], cat: [], avail: true});
    else if (c.family === "qwen") gs.push({family: "qwen", model: "qwen4-35b-a3b", cfgs: [], quants: [], cat: [], avail: true});
  }
  for (const g of gs) {
    g.head = g.cfgs.find((m) => m.running) || [...g.cfgs].sort((x, y) => (y.used || 0) - (x.used || 0))[0] || null;
    g.key = `${g.family}:${g.model}`;
    g.name = g.head ? shownOf(g.head) : g.shown || modelName(g.model);
    const have = new Set([...g.cfgs.map((m) => m.key), ...g.quants.map((q) => q.id)].filter(Boolean));
    g.cat = g === home(g.family) ? C.filter((c) => c.family === g.family && !c.installed && !have.has(c.key)) : [];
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

// of two configs of the same files, the one the picker shows: the running one, one that can start, the setup's own, the
// one with more to choose, the one used last
const rank = (m) => [m.running, m.ok, !!m.written, m.choices.draft.length + (m.choices.images ? 1 : 0), m.used || 0].map(Number);
const before = (a, b) => { const x = rank(a), y = rank(b), i = x.findIndex((v, j) => v !== y[j]); return i >= 0 && x[i] > y[i]; };

// A model's quants, each once: {id, name, by, m | q | c (its config, a downloaded Qwen quant, or the catalog's entry), also
// (other configs of the same files), draft (the drafters it can run with), images (whether it can read them), now (how it is
// set, or would be), parts (bytes of each part), get (bytes of the parts not on this PC), ok, why}
function itemsOf(g, C) {
  const out = [];
  for (const m of g.cfgs) {
    const twin = out.find((x) => m.weights && x.m.weights === m.weights);
    if (!twin) out.push({m, also: []});
    else if (before(m, twin.m)) { twin.also.push(twin.m); twin.m = m; } else twin.also.push(m);
  }
  for (const it of out) {
    const m = it.m, clash = out.some((x) => x !== it && (x.m.key || x.m.quant) === (m.key || m.quant));
    Object.assign(it, madeBy(m.quant), {id: clash ? m.file : m.key || m.quant, ok: m.ok, why: m.missing, draft: m.choices.draft,
      images: m.choices.images, now: {draft: m.settings.draft || null, images: !!m.settings.images}, parts: {...m.parts}, get: {}});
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
    out.push({q, also: [], id: q.id, ...madeBy(q.quant), ok: q.can_switch, why: q.why || "set it up from Add a model", draft: q.choices.draft,
              images: q.choices.images, now: {draft: q.settings.draft || null, images: !!q.settings.images}, parts: q.parts, get: {}});
  }
  // (one to download starts from what the model is set to now)
  const like = g.head && g.head.settings;
  for (const c of [...g.cat].sort((x, y) => (x.parts.model || 0) - (y.parts.model || 0))) {
    const b = (x) => (x ? x * 1e9 : null), parts = {model: b(c.parts.model), mtp: b(c.parts.mtp), images: b(c.parts.images)};
    const get = {model: parts.model};
    for (const k of ["mtp", "images"]) if (parts[k]) get[k] = c.have.includes(k) ? 0 : parts[k];
    out.push({c, also: [], id: c.key, ...madeBy(c.quant || String(c.name).split(" · ").slice(1).join(" · ")), ok: true, why: null,
              draft: c.choices.draft, images: c.choices.images, parts, get,
              now: {draft: !c.choices.draft.length ? null : like && c.choices.draft.includes(like.draft) ? like.draft : "mtp",
                    images: c.choices.images && (!like || !g.head.choices.images || like.images)}});
  }
  return out;
}

// ------------------------------------------------------------------ what is picked
export const PICKS = {};   // {a model's key: {id, draft, images}}: what was chosen and not loaded yet

// a model's pick: the quant (the one it runs, else the one used last, else the setup's own), and the drafter and images chosen for it - else
// as it is set
export function pickOf(g) {
  const p = PICKS[g.key] || {}, base = g.items.find((x) => x.m && (x.m === g.head || x.also.includes(g.head))) 
    || g.items.find((x) => x.c && x.c === g.cat[0]) || g.items[0];   // (none here: the one the catalog lists first)
  const it = g.items.find((x) => x.id === p.id) || base;
  if (!it) return null;
  const draft = it.draft.includes(p.draft) ? p.draft : it.now.draft, images = it.images ? p.images ?? it.now.images : false;
  const set = {...(it.draft.length && draft !== it.now.draft ? {draft} : {}), ...(it.images && images !== it.now.images ? {images} : {})};
  const w = weigh(it, draft, images);
  // (bytes still to download for it: null when all of it is here)
  const need = Object.entries(it.get).filter(([k]) => k === "model" || (k === "mtp" ? draft === "mtp" : images)).map(([, b]) => b);
  return {it, draft, images, set, w, base, need: need.length ? need.reduce((a, b) => a + b, 0) : null,
          touched: it !== base || Object.keys(set).length > 0};
}
function setPick(g, patch) {
  PICKS[g.key] = {...PICKS[g.key], ...patch};
  emit();
}
const dropPick = (g) => { delete PICKS[g.key]; emit(); };

// each part as it is shown, in GB with one decimal, and their sum: what is added up is what is read (23.2 + 3.5 + 3.3)
const gb = (b) => Math.round((b || 0) / 1e8) / 10;
const DRAFT_PART = {mtp: "mtp", dflash2: "dflash2", auto: "dflash2"};   // (Auto takes both; Qwen's MTP is in the model's files)
export function weigh(it, draft, images) {
  const d = gb(it.parts[DRAFT_PART[draft]]), i = images ? gb(it.parts.images) : 0;
  const parts = [{id: "model", label: it.name, gb: gb(it.parts.model)}, {id: "draft", label: DRAFT_PART[draft] === "dflash2" ? "DFlash 2" : "MTP", gb: d},
                 {id: "images", label: "Images", gb: i}].filter((p) => p.gb > 0);
  return {parts, total: Math.round(parts.reduce((a, p) => a + p.gb, 0) * 10) / 10};
}
export const gbText = (n) => `${fmt(n, 1)} GB`;

const DRAFTS = {auto: "Auto", dflash2: "DFlash 2", mtp: "MTP", none: "Off"};
export const draftName = (d) => DRAFTS[d] || "None";
// "Gyro-S · MTP · Images on": a model's setup in a line
export const setupLine = (it, draft, images) => [it.name, it.draft.length ? (draft === "none" ? "No drafting" : draftName(draft)) : null,
  it.images ? `Images ${images ? "on" : "off"}` : null].filter(Boolean).join(" · ");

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
const getPick = (p) => startPull(p.it.c, {...(p.it.draft.length ? {draft: p.draft === "none" ? "none" : "mtp"} : {}), ...(p.it.images ? {images: p.images} : {})});

// the button's word, the line beside it (`said`: the Models page says it above its list), and what stops it now
function actionOf(g, p) {
  const {it, need} = p, r = MS.restart, P = MS.cat && MS.cat.pull, run = !!(it.m && it.m.running), same = !Object.keys(p.set).length;
  const mine = P && it.c && P.model === it.c.id && (pulling(P) || P.state === "error") ? P : null;
  if (r) return {word: r.why === "switch" ? "Loading…" : "Load", off: true, said: true,
                 note: r.why === "switch" ? `${r.name}, a few minutes.` : "Mantissa is restarting."};
  if (!it.ok) return {word: "Load", off: true, warn: true, note: it.m ? `It can't start: ${it.why}.` : `${it.why[0].toUpperCase()}${it.why.slice(1)}.`};
  if (mine && pulling(mine)) return {pull: mine};
  if (run && same && MS.data.loaded && !busyWord()) return {inUse: true};
  if (busyWord() || isTuning()) return {word: "Load", off: true, note: busyWord() || "Tuning…"};
  if (pulling(P)) return {word: need == null ? "Load" : "Download", off: true, note: "Waits for the download running."};
  if (need != null) {
    const what = it.get.model ? `${it.name}` : [p.draft === "mtp" && it.get.mtp != null ? "MTP" : null, p.images && it.get.images != null ? "the image encoder" : null].filter(Boolean).join(" and ");
    return {word: gb(need) ? `Download ${gbText(gb(need))}` : "Set it up", icon: "download", run: () => getPick(p), warn: !!mine,
            note: mine ? `It stopped: ${mine.error}` : it.get.model ? "Then load it from here." : `Adds ${what}, then load it from here.`};
  }
  const next = !MS.data.restarts;
  return {word: next ? "Start it next" : run && !same ? "Reload with these" : `Load ${it.name}`, run: () => loadPick(g, p),
          note: next ? "It applies from the next start." : run ? (same ? "Loads in a few minutes." : "The model reloads, a few minutes.")
            : "Takes a few minutes. Your chats stay."};
}

// ------------------------------------------------------------------ the pieces
// a list of choices, one picked: a radio group whose rows are drawn by `row` (the arrow keys move the choice)
function Radios({label, by, value, options, onChange, cls = "", row, after}) {
  const keys = (e) => {
    const d = {ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1}[e.key];
    if (!d || !e.target.matches('[role="radio"]')) return;
    e.preventDefault();
    e.stopPropagation();
    const root = e.currentTarget, i = options.findIndex((o) => o.id === value);
    onChange(options[(i + d + options.length) % options.length].id);
    setTimeout(() => { const b = root.querySelector('[aria-checked="true"]'); if (b) b.focus(); }, 0);
  };
  const none = !options.some((o) => o.id === value);
  return html`<div class=${`pick-list ${cls}`} role="radiogroup" aria-label=${label} aria-labelledby=${by} onKeyDown=${keys}>
    ${options.map((o) => html`<div class=${`pick-row${o.id === value ? " is-on" : ""}${o.cls || ""}`} role="presentation" key=${o.id}>
      <button type="button" role="radio" aria-checked=${String(o.id === value)} class="pick-row__btn"
        tabIndex=${o.id === value || (none && o === options[0]) ? 0 : -1} onClick=${() => onChange(o.id)}>
        <span class="pick-dot" aria-hidden="true"></span>${row(o)}</button>${after ? after(o) : null}</div>`)}</div>`;
}
const Weight = ({n, plus}) => (n ? html`<span class="pick-gb num">${plus ? "+" : ""}<${Mn} v=${n} d=${1} unit="GB"/></span>` : null);

// the quants: those on this PC, then those to download, folded away
function QuantList({g, p, small}) {
  const P = MS.cat && MS.cat.pull;
  const here = g.items.filter((x) => x.m || x.q), away = g.items.filter((x) => !x.m && !x.q);
  const mine = (x) => P && x.c && P.model === x.c.id && pulling(P);
  const open = g.avail || !!MS.moreQ[g.key];
  const shown = small ? here : [...here, ...away.filter((x) => open || mine(x) || x === p.it)];
  const state = (x) => {
    if (x.m && x.m.running && !MS.restart) return html`<span class="pick-tag is-on">In use</span>`;
    if (!x.ok) return html`<span class="pick-tag is-warn">${x.m ? (/^its model files/.test(x.why || "") ? "Files missing" : "Incomplete") : "Not set up"}</span>`;
    if (mine(x)) return html`<span class="pick-tag">${pullPct(P) != null ? `${Math.round(pullPct(P))}%` : "Downloading…"}</span>`;
    if (!x.m && !x.q) return html`<${Icon} name="download" sm cls="pick-get"/>`;
    return x.m && x.m.used && !small ? html`<span class="pick-tag">used ${relTime(x.m.used * 1000).replace("Yesterday", "yesterday")}</span>` : null;
  };
  const row = ({x}) => html`<span class="pick-row__text"><code>${x.name}</code>${x.by && !small ? html`<small>by ${x.by}</small>` : null}</span>
    ${state(x)}<${Weight} n=${gb(x.parts.model)}/>`;
  const also = ({x}) => (small ? null : x.also.map((m) => html`<div class="pick-also" key=${m.file}>
    <span>Also set up in <code>${m.file}</code></span><${RowMenu} m=${m} load/></div>`));
  const more = away.filter((x) => !shown.includes(x)).length;
  return html`<${Radios} by=${`pick-q-${g.key}`} label=${small ? "Quant" : undefined} value=${p.it.id} row=${row} after=${also} cls=${small ? "pick-list--small" : ""}
      options=${shown.map((x) => ({id: x.id, x, cls: x.m || x.q ? "" : " is-away"}))} onChange=${(id) => setPick(g, {id})}/>
    ${!small && !g.avail && (more || open) && away.length ? html`<button type="button" class="btn btn--ghost btn--sm pick-more" aria-expanded=${String(open)}
      onClick=${() => { MS.moreQ = {...MS.moreQ, [g.key]: !open}; emit(); }}><${Icon} name="chevron-right" sm cls=${open ? "is-open" : ""}/>${
      open ? "Hide the quants to download" : `${more} more to download`}</button>` : null}`;
}

const DRAFT_LINES = {auto: "Uses whichever is faster as it writes.", dflash2: "Guesses whole blocks. Best on JSON and tables.",
  mtp: "Guesses the next words, so answers come faster.", none: "The model writes on its own."};
const draftGb = (it, d) => gb(it.parts[DRAFT_PART[d]]);

// what loading it takes: a bar with each part's share, the parts and their sum, then the button
function PickBar({g, p, small}) {
  const a = actionOf(g, p), w = p.w;
  const sum = `${w.parts.map((x) => `${x.label} ${gbText(x.gb)}`).join(", ")}: ${gbText(w.total)}`;
  const pct = a.pull ? pullPct(a.pull) : null;
  return html`<div class=${`pick-bar${small ? " pick-bar--small" : ""}`}>
    <div class="pick-sum" role="img" aria-label=${sum}>
      <span class="pick-total"><${Mn} v=${w.total} d=${1} unit="GB"/></span>
      <span class="pick-stack">${w.parts.map((x) => html`<i key=${x.id} class=${`is-${x.id}`} style=${`flex-grow:${x.gb}`}></i>`)}</span>
      <span class="pick-legend num">${w.parts.map((x) => html`<span key=${x.id} class=${`is-${x.id}`}>${x.label} ${fmt(x.gb, 1)}</span>`)}</span>
    </div>
    <div class="pick-go">${a.pull ? html`<span class="mdl-prog"><span class="mdl-prog__bar" role="progressbar" aria-valuemin="0" aria-valuemax="100"
          aria-valuenow=${pct == null ? undefined : pct} aria-label=${`Downloading ${p.it.name}`}><i style=${`width:${pct == null ? 4 : pct}%`}></i></span>
          <span class="mdl-prog__txt num">${pullText(a.pull)}</span></span>
        <button type="button" class="btn btn--secondary" onClick=${cancelPull}>Cancel</button>`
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
        <section class="pick-sec"><h3 id=${id("d")}>Drafting</h3>
          ${it.draft.length > 1 ? html`<${Radios} by=${id("d")} value=${p.draft} options=${it.draft.map((d) => ({id: d}))} onChange=${(draft) => setPick(g, {draft})}
              row=${({id: d}) => html`<span class="pick-row__text"><b>${draftName(d)}</b><small>${DRAFT_LINES[d]}</small></span>
                <${Weight} n=${draftGb(it, d)} plus/>`}/>`
            : html`<p class="pick-none">This model has no drafter.</p>`}</section>
        <section class="pick-sec"><h3 id=${id("i")}>Images</h3>
          ${it.images ? html`<${Radios} by=${id("i")} value=${p.images ? "on" : "off"} options=${[{id: "on"}, {id: "off"}]} onChange=${(v) => setPick(g, {images: v === "on"})}
              row=${({id: v}) => html`<span class="pick-row__text"><b>${v === "on" ? "On" : "Off"}</b><small>${v === "on" ? "Reads the pictures you attach." : "Reads text only."}</small></span>
                ${v === "on" ? html`<${Weight} n=${gb(it.parts.images)} plus/>` : null}`}/>`
            : html`<p class="pick-none">${it.m && it.m.family === "qwen" && !it.m.choices.text_only ? "Set up without images." : "This model reads text only."}</p>`}</section>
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
        <span class="pick-model__text"><b>${g.name}</b><small>${setupLine(it, p.draft, p.images)}</small></span>
        ${run ? html`<i class="pick-model__dot" role="img" aria-label="Running" title="Running"></i>` : null}
        <${Icon} name="chevron" sm cls=${`chev mdl-chev${is ? "" : " is-closed"}`}/></button>
      ${is ? html`<div class="pick-model__body">
        <${QuantList} g=${g} p=${p} small/>
        ${it.draft.length > 1 ? html`<div class="pick-line"><span>Drafting</span><${Weight} n=${draftGb(it, p.draft)} plus/>
          <${Seg} label="Drafting" value=${p.draft} options=${it.draft.map((d) => ({id: d, label: draftName(d), title: DRAFT_LINES[d]}))}
            onChange=${(draft) => setPick(g, {draft})}/></div>` : null}
        ${it.images ? html`<div class="pick-line"><span>Images</span>${p.images ? html`<${Weight} n=${gb(it.parts.images)} plus/>` : null}
          <${Switch} label="Images" on=${p.images} onChange=${(images) => setPick(g, {images})}/></div>` : null}
        <${PickBar} g=${g} p=${p} small/></div>` : null}</div>`;
  })}</div>`;
}
