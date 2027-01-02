// serve/web/sidebar.js - the sidebar (new chat, search, Models, Monitor, Settings; the chats: pinned, in folders, then by day;
// the model's status), a chat's ⋯ menu, and the search dialog (Ctrl K).
import {html, useEffect, useMemo, useRef, useState} from "./preact.js";
import {GIB, MOD, coarse, ctxfmt, dayGroup, fmt, fullNameOf, gb, nameOf, quantOf, relTime, store, tokfmt} from "./lib.js";
import {S, covering, emit} from "./state.js";
import {newerLlama, tuneLeft} from "./server.js";
import {chatInstructions, chatTitle, ctxMeter, deleteChat, exportChat, moveToFolder, newChat, newFolder, openChat, pinChat,
        renameChat, renameFolder, deleteFolder, toggleFolder, canCompact, compactChat} from "./chats.js";
import {findCommands, knowSettings} from "./commands.js";
import {shownText} from "./choices-core.js";
import {hasNote, toggleNote} from "./worknote.js";
import {noteOpen} from "./preview.js";
import {Icon, Kbd, MantissaMark, Menu, MenuItem, MenuLabel, MenuSep, ModelLogo, trapTab} from "./ui.js";

export const showView = (v) => { S.view = v; S.drawer = false; emit(); };
export const openSettings = (section = "general") => { S.settings = section; S.drawer = false; emit(); };
export const setSide = (open) => { S.sideOpen = open; store.set("side-open", open); emit(); };

// ------------------------------------------------------------------ the model's status, in words and a tone
// plain: the state alone - on the Monitor, whose hero and Context card show the speed and the context (every figure once)
export function status(plain = false) {
  const m = S.metrics, live = (m && m.live) || {};
  const ctx = S.health.max_context ? `${ctxfmt(S.health.max_context)} context` : "";
  const answering = live.state === "reading" || live.state === "generating";
  // (gone because the user asked for it: a switch, new engine settings, Turbo; the answer being written finishes first)
  if ((S.restart || (S.turbo && S.turbo.restarting)) && (S.conn === "down" || !answering)) return {tone: "info", text: "Restarting"};
  if (S.conn === "down" && !S.updateWatch) return {tone: "danger", text: "Server not reachable"};
  if (S.conn === "key") return {tone: "warn", text: "API key needed"};
  if (S.updateWatch) return {tone: "info", text: "Updating"};
  if (S.reload) return {tone: "info", text: "Reloading"};
  if (!m) return {tone: "muted", text: "Connecting…"};
  if (live.tuning && !answering) {                 // (the answer before it finishes first)
    const left = tuneLeft(live.tuning);
    return {tone: "info", text: left ? `Tuning · ${left}` : "Tuning", word: "Tuning", fig: left};
  }
  if (live.queued > 0) return {tone: "warn", text: `${live.queued} queued`};
  if (live.state === "reading") {
    const pct = live.prompt_total && !plain ? Math.round((100 * live.prompt_read) / live.prompt_total) : null;
    return {tone: "info", text: pct != null ? `Reading · ${pct}%` : "Reading", word: "Reading", fig: pct != null ? `${pct}%` : ""};
  }
  if (live.state === "generating") {
    const many = live.active > 1 && !plain ? ` · ${live.active} at once` : "";   // (--parallel: answers written together)
    const fig = live.tok_s && !plain ? `${fmt(live.tok_s, 1)} tok/s` : "";
    return {tone: "accent", text: (fig ? `Writing · ${fig}` : "Writing") + many, word: "Writing", fig: fig + many};
  }
  // (the Benchmark page's rounds: serve/benchmark.py)
  if (live.measuring && !live.loading) return {tone: "accent", text: "Measuring", word: "Measuring", fig: ""};
  if (live.loading) {
    const pct = live.load_pct != null && !plain ? `${live.load_pct}%` : "";
    return {tone: "info", text: pct ? `Loading · ${pct}` : "Loading the model", word: "Loading", fig: pct};
  }
  // (unloaded - Mantissa for Windows starts so, or the Models page's Unload: the first message loads it)
  if (live.state === "unloaded") return {tone: "muted", text: "Not loaded", word: "Not loaded", fig: ""};
  // (idle and connected: Ready, as the new chat's box and the model's menu say it - one word for one state)
  return {tone: "ok", text: ["Ready", plain ? "" : ctx].filter(Boolean).join(" · "), word: "Ready", fig: plain ? "" : ctx};
}

// ------------------------------------------------------------------ a chat's ⋯ menu (in the sidebar and the header)
export function ChatMenuItems({c, close}) {
  const run = (f) => () => { close(); f(); };
  if (!c.messages.length) {
    return html`<${MenuItem} icon="notebook-pen" label="Instructions for this chat" onClick=${run(() => chatInstructions(c))}/>`;
  }
  return html`
    <${MenuItem} icon=${c.pinned ? "pin-off" : "pin"} label=${c.pinned ? "Unpin" : "Pin"} onClick=${run(() => pinChat(c, !c.pinned))}/>
    <${MenuSep}/>
    <${MenuLabel}>Move to folder<//>
    ${S.folders.map((f) => html`<${MenuItem} key=${f.id} icon="folder" label=${f.name} checked=${c.folder === f.id}
      onClick=${run(() => moveToFolder(c, c.folder === f.id ? null : f.id))}/>`)}
    <${MenuItem} icon="folder-plus" label="New folder" onClick=${run(() => newFolder(c))}/>
    ${c.folder ? html`<${MenuItem} icon="folder-minus" label="Take out of the folder" onClick=${run(() => moveToFolder(c, null))}/>` : null}
    <${MenuSep}/>
    <${MenuItem} icon="edit" label="Rename" onClick=${run(() => renameChat(c))}/>
    <${MenuItem} icon="notebook-pen" label="Instructions" onClick=${run(() => chatInstructions(c))}/>
    ${c === S.current && S.view === "chat" && hasNote(c) ? html`<${MenuItem} icon="clipboard-list" label=${noteOpen() ? "Hide the work note" : "Work note"}
      onClick=${run(() => { S.drawer = false; toggleNote(); })}/>` : null}
    ${canCompact(c) ? html`<${MenuItem} icon="compact" label="Compact the chat" onClick=${run(() => compactChat(c))}/>` : null}
    <${MenuItem} icon="download" label="Export as Markdown" onClick=${run(() => exportChat(c))}/>
    <${MenuItem} icon="trash" label="Delete" danger onClick=${run(() => deleteChat(c))}/>`;
}

function ChatRow({c, indent}) {
  const [open, setOpen] = useState(false);
  const btn = useRef(null);
  const close = () => { setOpen(false); if (btn.current) btn.current.focus(); };   // (a dialog then returns here)
  const cur = c === S.current && S.view === "chat";
  const writing = S.busy && S.busy.chat === c;
  return html`<div class=${`row${cur ? " is-current" : ""}${open ? " is-menu" : ""}`} data-chat=${c.id} data-in=${c.folder || ""}
      draggable=${!coarse()} onDragStart=${(e) => pickUp(e, c)} onDragEnd=${letGo}>
    <button type="button" class=${`row__open${indent ? " row__open--in" : ""}`} title=${chatTitle(c)} aria-current=${cur ? "page" : undefined}
      onClick=${() => openChat(c)}>${chatTitle(c)}</button>
    ${writing ? html`<span class="row__end"><span class="row__live" title="An answer is being written" aria-label="Writing"></span></span>`
      : S.waits.includes(c) ? html`<span class="row__end row__pin" title="Waiting for its turn"><${Icon} name="clock" sm/></span>`
      : c.pinned ? html`<span class="row__end row__pin" title="Pinned"><${Icon} name="pin" sm/></span>`
      : c.named === "fork" ? html`<span class="row__end row__pin" title="Fork"><${Icon} name="fork" sm/></span>` : null}
    <button type="button" ref=${btn} class="row__more" aria-label=${`Options for ${chatTitle(c)}`} aria-haspopup="menu"
      aria-expanded=${String(open)} onClick=${() => setOpen(!open)}><${Icon} name="ellipsis" sm/></button>
    <${Menu} open=${open} onClose=${() => setOpen(false)} anchor=${btn} label="Chat options" width=${240}>
      <${ChatMenuItems} c=${c} close=${close}/>
    <//>
  </div>`;
}

// a chat dragged: onto a folder it goes in it, onto the chats by day it leaves the one it is in.  Its ⋯ menu does the same.
const DRAG = {chat: null};
function pickUp(e, c) {
  DRAG.chat = c;
  e.dataTransfer.effectAllowed = "move";
  e.dataTransfer.setData("text/plain", chatTitle(c));
  e.currentTarget.classList.add("is-dragged");
}
const letGo = (e) => { DRAG.chat = null; e.currentTarget.classList.remove("is-dragged"); };
// the folder under the pointer: its row, a chat of its own, its "Empty" - "" for the chats by day, null where a chat can't go
function dropAt(e) {
  const el = e.target.closest("[data-folder], [data-in]"), c = DRAG.chat;
  if (!c || !el) return null;
  const id = el.dataset.folder || el.dataset.in;
  return id === (c.folder || "") ? null : id;
}

function FolderRow({f, n, over}) {
  const [open, setOpen] = useState(false);
  const btn = useRef(null);
  const expanded = !!S.folderOpen[f.id];
  return html`<div class=${`row row--folder${open ? " is-menu" : ""}${over ? " is-over" : ""}`} data-folder=${f.id}>
    <button type="button" class="row__open row__folder" aria-expanded=${String(expanded)} onClick=${() => toggleFolder(f.id)}>
      <${Icon} name="chevron" sm cls=${expanded ? "chev" : "chev is-closed"}/><${Icon} name="folder" sm/>
      <span class="row__name">${f.name}</span><span class="row__count">${n}</span></button>
    <button type="button" ref=${btn} class="row__more" aria-label=${`Options for the folder ${f.name}`} aria-haspopup="menu"
      aria-expanded=${String(open)} onClick=${() => setOpen(!open)}><${Icon} name="ellipsis" sm/></button>
    <${Menu} open=${open} onClose=${() => setOpen(false)} anchor=${btn} label="Folder options" width=${220}>
      <${MenuItem} icon="edit" label="Rename" onClick=${() => { setOpen(false); btn.current.focus(); renameFolder(f); }}/>
      <${MenuItem} icon="trash" label="Delete folder" danger onClick=${() => { setOpen(false); btn.current.focus(); deleteFolder(f); }}/>
    <//>
  </div>`;
}

function ChatList() {
  const chats = S.chats;
  const pinned = chats.filter((c) => c.pinned);
  const byFolder = {};
  // (a folder lists all its chats - a pinned one under Pinned too, so a folder it was just moved to is not "Empty")
  for (const c of chats) if (c.folder) (byFolder[c.folder] = byFolder[c.folder] || []).push(c);
  const known = new Set(S.folders.map((f) => f.id));
  const rest = chats.filter((c) => !c.pinned && !(c.folder && known.has(c.folder)));
  const groups = [];
  for (const c of rest) {
    const g = dayGroup(c.updated);
    if (!groups.length || groups[groups.length - 1].label !== g) groups.push({label: g, chats: []});
    groups[groups.length - 1].chats.push(c);
  }
  const [over, setOver] = useState(null);
  const drag = (e) => {
    const at = dropAt(e);
    if (at !== over) setOver(at);
    if (at != null) { e.preventDefault(); e.dataTransfer.dropEffect = "move"; }
  };
  const drop = (e) => {
    const at = dropAt(e);
    setOver(null);
    if (at != null) { e.preventDefault(); moveToFolder(DRAG.chat, at || null); }
  };
  return html`<div class="side__list" aria-label="Chats" onDragOver=${drag} onDrop=${drop} onDragEnd=${() => setOver(null)}
      onDragLeave=${(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setOver(null); }}>
    ${pinned.length ? html`<div class="side__label">Pinned</div>${pinned.map((c) => html`<${ChatRow} key=${c.id} c=${c}/>`)}` : null}
    <div class="side__label side__label--row"><span>Folders</span>
      <button type="button" class="icon-btn icon-btn--sm" aria-label="New folder" title="New folder" onClick=${() => newFolder()}>
        <${Icon} name="plus" sm/></button></div>
    ${S.folders.length ? null : html`<div class="side__note">Keep chats together: add a folder with +.</div>`}
    ${S.folders.map((f) => {
      const inIt = byFolder[f.id] || [];
      return html`<${FolderRow} key=${f.id} f=${f} n=${inIt.length} over=${over === f.id}/>
        ${S.folderOpen[f.id] ? (inIt.length ? inIt.map((c) => html`<${ChatRow} key=${c.id} c=${c} indent/>`)
                                             : html`<div class="side__note side__note--in" data-folder=${f.id}>Empty. ${coarse() ? "Move a chat here from its ⋯ menu." : "Drag a chat here."}</div>`) : null}`;
    })}
    ${groups.map((g) => html`<div class="side__label" data-in="">${g.label}</div>${g.chats.map((c) => html`<${ChatRow} key=${c.id} c=${c}/>`)}`)}
    ${chats.length ? null : html`<div class="side__note">Your chats appear here. They stay in this browser.</div>`}
  </div>`;
}

// the open chat's context: what the header's meter shows, in its figures (2.6K there, so not 2.7k here) - this chat, or
// the request being answered: what it read in blue, what it wrote in coral - as a bar under the model's state
function CtxBar() {
  const c = ctxMeter();
  if (!c) return null;
  const wrote = c.wrote || 0;
  const w = (n) => `width:${Math.max(0, Math.min(100, (100 * n) / c.max))}%`;
  return html`<span class=${`status-card__meter${c.level ? ` is-${c.level}` : ""}`} title=${c.title}>
    <span class="status-card__bar" aria-hidden="true"><i class="is-read" style=${w(c.tokens - wrote)}></i>${wrote ? html`<i class="is-wrote" style=${w(wrote)}></i>` : null}</span>
    <span class="status-card__fig"><span>Context <b>${c.approx ? "≈" : ""}${tokfmt(c.tokens)}</b> / ${ctxfmt(c.max)}</span>
      <span>${fmt(c.pct, c.pct < 10 ? 1 : 0)}%</span></span></span>`;
}

// the memory under the context: VRAM (Mantissa's share, other programs' hatched), RAM, and the experts that live on the
// SSD alone (only while some do) - all from /metrics, which the page reads anyway; off the Monitor, whose cards show them
const pct = (a, b) => (b ? Math.max(0, Math.min(100, (100 * a) / b)) : 0);
function MemRow({k, label, used, total, unit = "GB", tail = "", parts, tone = "", title}) {
  const p = pct(used, total);
  return html`<span class=${`status-card__meter mem${tone ? ` is-${tone}` : ""}`} data-k=${k} title=${title || undefined}>
    <span class="status-card__bar" aria-hidden="true">${parts.map(([cls, n]) => n > 0
      ? html`<i class=${cls} style=${`width:${pct(n, total)}%`}></i>` : null)}</span>
    <span class="status-card__fig"><span>${label} <b>${fmt(used, 1)}</b> / ${fmt(total, total >= 10 ? 0 : 1)} ${unit}${tail}</span>
      <span>${fmt(p, 0)}%</span></span></span>`;
}
export function memRows(m) {
  if (!m) return [];
  const hw = m.hardware || {}, eng = m.engine || {}, rows = [];
  // VRAM: the GPU map's parts when the engine reports them (other programs told apart), else NVML's memory in use
  const map = m.gpu_map || [];
  if (map.length) {
    const total = map.reduce((a, g) => a + (g.total || 0), 0);
    const used = map.reduce((a, g) => a + Math.max(0, (g.total || 0) - (g.free || 0)), 0);
    const other = Math.min(used, map.reduce((a, g) => a + ((g.parts || {}).other || 0), 0));
    if (total > 0) rows.push({key: "vram", label: "VRAM", used: used / GIB, total: total / GIB,
      parts: [["is-own", (used - other) / GIB], ["is-other", other / GIB]],
      title: other >= 0.1 * GIB ? `${gb(other)} GB used by other programs` : ""});
  } else if (hw.gpu_mem_total) {
    rows.push({key: "vram", label: "VRAM", used: (hw.gpu_mem_used || 0) / GIB, total: hw.gpu_mem_total / GIB,
               parts: [["is-own", (hw.gpu_mem_used || 0) / GIB]], title: ""});
  }
  if (hw.ram_total) {
    const used = (hw.ram_used || 0) / GIB, total = hw.ram_total / GIB;
    rows.push({key: "ram", label: "RAM", used, total, parts: [["is-ram", used]], tone: used / total > 0.9 ? "warn" : "",
               title: eng.ram_gb ? `${fmt(+eng.ram_gb, 1)} GB pinned for experts` : ""});
  }
  // the SSD: the experts' GB with no home in VRAM or RAM, over all of the model's experts
  const n = (m.tiers && m.tiers.now) || {};
  const num = (x) => (typeof x === "number" && Number.isFinite(x) ? x : 0);
  const disk = num(n.disk_gb);
  if (disk > 0) {
    const all = num(n.vram_gb) + num(n.ram_gb) + disk;
    const free = m.storage && m.storage.free;
    rows.push({key: "ssd", label: "SSD", used: disk, total: all, tail: " of experts", parts: [["is-ssd", disk]],
               title: `Experts read from the model file${free ? `. ${gb(free, 0)} GB free on its drive.` : "."}`});
  }
  return rows;
}
function MemBars() {
  const rows = memRows(S.metrics);
  if (!rows.length) return null;
  return html`<span class="status-card__mem">${rows.map((r) => html`<${MemRow} key=${r.key} k=${r.key} ...${r}/>`)}</span>`;
}

function StatusCard() {
  const st = status(S.view === "monitor");
  const name = fullNameOf(S.health), quant = quantOf(S.health);
  const bar = S.view === "monitor" ? null : html`<${CtxBar}/>`;   // (the Monitor's Context card shows it)
  const mem = S.view === "monitor" ? null : html`<${MemBars}/>`;  // (and its hardware cards the memory)
  // (with the bar, the context's size is on it: the state line keeps the state and its figure)
  const fig = st.word ? (st.word === "Ready" && ctxMeter() && S.view !== "monitor" ? "" : st.fig) : "";
  return html`<div class="side__foot">
    <button type="button" class="status-card" onClick=${() => showView("monitor")} aria-label=${`${name}, ${st.text}. Open the Monitor`}>
      <span class="status-card__top"><${ModelLogo} model=${S.health.model} size=${34}/>
        <span class="status-card__text"><b title=${S.health.model_label || S.health.model}>${nameOf(S.health)}</b>
          ${quant ? html`<span class="status-card__quant">${quant}</span>` : null}
          <span class=${`status status--${st.tone}`}><i class="status__dot"></i>${st.word
            ? html`<span class="status__word">${st.word}</span>${fig ? html`<span class="status__fig">${fig}</span>` : null}` : st.text}</span></span>
        <${Icon} name="chevron-right" sm/></span>
      ${bar}${mem}
    </button></div>`;
}

const inModels = () => S.view === "models" || S.view === "benchmark";   // (the Benchmark page opens from Models)

// drawer: the phone's chats (app.js's PhonePush), in the page whether open or not - shut, nothing in them is reached
export function Sidebar({drawer, open}) {
  const newer = (S.update && S.update.newer && !S.updateWatch) || !!newerLlama();
  const head = useRef(null), nav = useRef(null);
  const shown = drawer && open;
  useEffect(() => {   // the phone's chats: the keyboard goes into them, and back to the Chats button when they close
    if (!shown) return;
    const b = head.current && head.current.querySelector("button");
    if (b) b.focus({preventScroll: true});
    return () => {
      const a = document.activeElement;            // (unless it went somewhere since: a chat's message box)
      if (a && a !== document.body && !(nav.current && nav.current.contains(a))) return;
      const back = document.querySelector('.push__main .chat-head--float button[aria-label="Chats"]');
      if (back) back.focus({preventScroll: true});
    };
  }, [shown]);
  return html`<nav ref=${nav} class=${`side${drawer ? " side--drawer" : ""}`} aria-label="Mantissa" role=${shown ? "dialog" : undefined}
    aria-modal=${shown ? "true" : undefined} inert=${drawer && !open}>
    <div class="side__head" ref=${head}>
      <span class="side__brand"><${MantissaMark}/><span>Mantissa</span></span>
      ${drawer
        ? html`<button type="button" class="icon-btn" aria-label="Close the chats" onClick=${() => { S.drawer = false; emit(); }}><${Icon} name="close"/></button>`
        : html`<button type="button" class="icon-btn" aria-label="Close the sidebar" title="Close the sidebar" onClick=${() => setSide(false)}>
            <${Icon} name="panel-left"/></button>`}
    </div>
    <button type="button" class="nav-item nav-item--new" onClick=${newChat}><span class="nav-item__plus"><${Icon} name="plus" sm/></span>
      <span>New chat</span><${Kbd} k=${`${MOD} ⇧ O`}/></button>
    <button type="button" class="nav-item nav-item--search" onClick=${() => { S.search = true; S.drawer = false; emit(); }}>
      <${Icon} name="search"/><span>Search chats</span><${Kbd} k=${`${MOD} K`}/></button>
    <button type="button" class=${`nav-item${inModels() ? " is-current" : ""}`} aria-current=${inModels() ? "page" : undefined}
      onClick=${() => showView("models")}><${Icon} name="boxes"/><span>Models</span></button>
    <button type="button" class=${`nav-item${S.view === "monitor" ? " is-current" : ""}`} aria-current=${S.view === "monitor" ? "page" : undefined}
      onClick=${() => showView("monitor")}><${Icon} name="activity"/><span>Monitor</span></button>
    <button type="button" class="nav-item" onClick=${() => openSettings(newer ? "about" : "general")}>
      <${Icon} name="settings"/><span>Settings</span><${Kbd} k=${`${MOD} ,`}/>
      ${newer ? html`<i class="nav-item__dot" title="A new version is available"></i>` : null}</button>
    <${ChatList}/>
    <${StatusCard}/>
  </nav>`;
}

// the sidebar closed, on a wide screen: a narrow rail with its buttons and the model's logo, its state a dot
export function Rail() {
  const newer = (S.update && S.update.newer && !S.updateWatch) || !!newerLlama();
  const st = status(S.view === "monitor"), name = fullNameOf(S.health), state = `${name}, ${st.text}`;
  const item = ({icon, label, view, cls = "", dot, onClick}) => {
    const cur = !!view && (view === "models" ? inModels() : S.view === view);
    return html`<button type="button" class=${`nav-item ${cls}${cur ? " is-current" : ""}`} aria-current=${cur ? "page" : undefined} aria-label=${label}
      title=${label} onClick=${onClick || (() => showView(view))}><${Icon} name=${icon}/>${dot ? html`<i class="nav-item__dot"></i>` : null}</button>`;
  };
  return html`<nav class="side side--rail" aria-label="Mantissa">
    <button type="button" class="icon-btn side__open" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
    ${item({icon: "plus", label: "New chat", cls: "nav-item--new", onClick: newChat})}
    ${item({icon: "search", label: "Search chats", cls: "nav-item--search", onClick: () => { S.search = true; emit(); }})}
    ${item({icon: "boxes", label: "Models", view: "models"})}
    ${item({icon: "activity", label: "Monitor", view: "monitor"})}
    ${item({icon: "settings", label: newer ? "Settings, a new version is available" : "Settings", dot: newer, onClick: () => openSettings(newer ? "about" : "general")})}
    <button type="button" class="rail-model" aria-label=${`${state}. Open the Monitor`} title=${state} onClick=${() => showView("monitor")}>
      <${ModelLogo} model=${S.health.model} size=${30}/><span class=${`status status--${st.tone}`}><i class="status__dot"></i></span></button>
  </nav>`;
}

// ------------------------------------------------------------------ search (Ctrl K)
// a message as plain words: a code fence's language tag and the Markdown's marks go (`csv`, ```py, ## , **, > , |)
export const plainText = (t) => (t || "").replace(/```[\w+-]*/g, " ").replace(/<\/?think>/g, " ").replace(/[#*`>|~]+|__+/g, " ")
  .replace(/(^|\s)-{1,}(?=\s)/g, " ").replace(/\s+/g, " ").trim();
function snippet(c, q) {
  const title = chatTitle(c);
  if (q) {
    for (const m of c.messages) {
      const t = plainText(m.text), i = t.toLowerCase().indexOf(q);
      if (i >= 0 && t !== title) return (i > 30 ? "…" : "") + t.slice(Math.max(0, i - 30), i + 90);
    }
  }
  const a = c.messages.find((m) => m.role === "assistant" && m.text);
  return [relTime(c.updated), a ? plainText(shownText(a.text)).slice(0, 90) : ""].filter(Boolean).join(" · ");
}
// with words typed: the settings and the things to do they name first (commands.js), then the chats, then what only
// their other words found
export function SearchDialog() {
  const [q, setQ] = useState("");
  const [sel, setSel] = useState(0);
  const box = useRef(null), input = useRef(null);
  useEffect(() => { setTimeout(() => input.current && input.current.focus(), 0); knowSettings(); }, []);
  const ql = q.trim().toLowerCase();
  const chats = useMemo(() => (ql ? S.chats.filter((c) => chatTitle(c).toLowerCase().includes(ql) ||
    c.messages.some((m) => (m.text || "").toLowerCase().includes(ql))) : S.chats).slice(0, 50)
    .map((c) => ({group: "Chats", key: c.id, icon: c.pinned ? "pin" : c.folder ? "folder" : "chat", label: chatTitle(c), sub: snippet(c, ql),
                  run: () => openChat(c)})), [ql, S.chats.length]);
  const {named, others} = useMemo(() => findCommands(ql), [ql, S.app, S.thinkBudget]);
  const found = [...named, ...chats, ...others];
  const close = () => { S.search = false; emit(); };
  const go = (x) => { close(); x.run(); };
  const keys = (e) => {
    if (e.key === "Escape") { e.stopPropagation(); close(); }
    else if (e.key === "ArrowDown") { e.preventDefault(); setSel(Math.min(found.length - 1, sel + 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setSel(Math.max(0, sel - 1)); }
    else if (e.key === "Enter" && found[sel]) { e.preventDefault(); go(found[sel]); }
    else if (e.key === "Tab") trapTab(e, box.current);
  };
  useEffect(() => {
    const el = box.current && box.current.querySelector(`[data-i="${sel}"]`);
    if (el) el.scrollIntoView({block: sel ? "nearest" : "end"});
  }, [sel]);
  return html`<div ref=${covering} class="dialog-scrim dialog-scrim--top" onPointerDown=${(e) => { if (e.target === e.currentTarget) close(); }}>
    <div ref=${box} class="dialog search" role="dialog" aria-modal="true" aria-label="Search" onKeyDown=${keys}>
      <div class="search__bar"><${Icon} name="search"/>
        <input ref=${input} class="search__input" placeholder="Search chats, settings and actions" aria-label="Search chats, settings and actions" value=${q}
          role="combobox" aria-expanded="true" aria-controls="search-results" aria-activedescendant=${found[sel] ? `sr-${sel}` : undefined}
          onInput=${(e) => { setQ(e.target.value); setSel(0); }}/>
        <button type="button" class="icon-btn" aria-label="Close" onClick=${close}><${Icon} name="close"/></button></div>
      <div class="search__results" id="search-results" role="listbox" aria-label="Results">
        ${!ql ? html`<button type="button" class="search__item search__item--new" onClick=${() => { close(); newChat(); }}>
          <${Icon} name="new-chat"/><span>New chat</span></button>` : null}
        ${found.map((x, i) => html`${ql && (!i || found[i - 1].group !== x.group) ? html`<div class="search__group" role="presentation">${x.group}</div>` : null}
          <button type="button" key=${x.key} id=${`sr-${i}`} data-i=${i} role="option" aria-selected=${String(i === sel)}
          class=${`search__item${i === sel ? " is-sel" : ""}`} onClick=${() => go(x)} onPointerMove=${() => sel !== i && setSel(i)}>
          <${Icon} name=${x.icon}/>
          <span class="search__text"><b>${x.label}</b><span>${x.sub}</span></span></button>`)}
        ${found.length ? null : html`<p class="search__none">${ql ? "Nothing matches." : "No chats yet."}</p>`}
      </div>
    </div></div>`;
}
