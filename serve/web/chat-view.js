// serve/web/chat-view.js - the chat: its header (the model menu, the context meter, the chat's ⋯ menu), the messages
// (an answer is painted in place while it streams), the message box with its thinking speedometer, and a new chat's
// greeting: the box with the model that answers it on top, and ideas to start from.
import {Component, html, useEffect, useLayoutEffect, useRef, useState} from "./preact.js";
import {SPRITE, api, coarse, ctxfmt, dayLabel, esc, filesOf, fmt, fullNameOf, here, isPhone, nameOf, remote, timeStr, tokfmt} from "./lib.js";
import {DEFAULTS, LEVELS, P, PRESET_NAMES, S, confirmDialog, copyText, emit, isBinaryThinking, openDialog, presetOf,
        savePrefs, thinkPill, thinkTitles, toast} from "./state.js";
import {loadCtxInfo, mcpOn, tuneLeft, tuningNow, webOn, zimReady} from "./server.js";
import {addFiles, answerLast, canCompact, cancelEdit, chatView, compactChat, ctxMeter, editMessage, focusInput, newChat, painters, queueOf, unqueue,
        regenerate, regenerateAt, showVersion, versionsOf, chatTitle, renameChat, pasteLong, unpaste, forkChat, deleteMessage, removeAttachment, resumePending, saveChat, markPlace, scrollDown, send, setThinking, stopAnswer, thinkingOf, updateCtxMeter, readingHere, RATE_WINDOW_MS,
        MODES, modeOf, openPlan, pickChoice, sendNow, setMode, takeBack, waiting} from "./chats.js";
import {setIncognito} from "./chats.js";
import {markdown, onCodeClick, patchHtml, streamingMarkdown} from "./md.js";
import {askHtml, copiesHtml, errorHtml, inTrace, madeHtml, noteHtml, paintTrace, phasesOf, planHtml, secondsText, stuckHtml,
        toolHtml, traceClick} from "./trace.js";
import {ChatMenuItems, openSettings, plainText, showView, status} from "./sidebar.js";
import {autoPreview, noteOpen, openPreview, previewOpen, togglePreview} from "./preview.js";
import {hasNote, toggleNote} from "./worknote.js";
import {noteText} from "./worknote-core.js";
import {MS, RunningContext, loadCatalog, loadModels} from "./models.js";
import {PickList} from "./picker.js";
import {callSafe, guardOn, noteInput, suspectHtml, suspectSig} from "./guard.js";
import {CODING_IDEAS} from "./turbo-core.js";
import {Gauge, Icon, Menu, MenuItem, MenuLabel, MenuSep, ModelLogo, useDismiss} from "./ui.js";
import {PictureGrid, Viewer, docOf, groups, openViewer} from "./attachments.js";
import {choiceAt, choicesSig, paintChoices} from "./choices.js";
import {isQuiet, shownText} from "./choices-core.js";
import {ReplyHost, said} from "./reply.js";

// ------------------------------------------------------------------ the header
function MeterRing({c}) {
  const pct = Math.max(c.pct, 1.5);
  return html`<svg class="meter__ring" viewBox="0 0 20 20" aria-hidden="true"><circle class="meter__track" cx="10" cy="10" r="8"/>
    <circle class="meter__fill" cx="10" cy="10" r="8" pathLength="100" stroke-dasharray=${`${pct.toFixed(1)} 100`}/></svg>`;
}
// (the size a tone lower: "1.0K / 32K", the tokens are what moves)
function Meter({c}) {
  return html`<span class=${`meter num${c.level ? ` meter--${c.level}` : ""}`} title=${c.title} role="img" aria-label=${c.title}>
    <${MeterRing} c=${c}/>${c.approx ? "≈" : ""}${tokfmt(c.tokens)}<small>/ ${ctxfmt(c.max)}</small></span>`;
}

// the model's state as a badge: Ready (idle and connected), else what it is doing (the sidebar's words: status())
function modelState() {
  const st = status(true);
  return {ready: st.word === "Ready", text: st.text, tone: st.tone};
}
const StateBadge = ({s}) => html`<span class=${`badge badge--${s.tone}`}><i class="badge__dot"></i>${s.text}</span>`;
// the last answer's speed, when this model has written one since the server started (null before: never a made-up one)
function lastSpeed() {
  const last = S.metrics && (S.metrics.requests || [])[0];
  return last && last.decode_tok_s ? last.decode_tok_s : null;
}

// the model menu: the model and its state, the context used and the last answer's speed, the models on this PC with the
// quant, drafter and images each is loaded with (picker.js), the context size of the one running, changed right there,
// then the sampling and the Models page
function ModelMenu({open, close, anchor}) {
  const h = S.health, preset = presetOf(P), c = ctxMeter(), tok = lastSpeed(), asks = !!S.dialog;
  const [size, setSize] = useState(false), sized = useRef(null);   // (the context size's row, open)
  useEffect(() => {
    if (!open) return;
    setSize(false);
    loadCtxInfo();                                     // (the range, and the memory free now)
    loadModels();
    if (!MS.cat) loadCatalog();                        // (each quant's maker, and the parts it can still download)
  }, [open]);
  useEffect(() => { if (open && asks) close(); }, [asks]);   // (a question the menu asked: it opens under a menu)
  useEffect(() => { if (size && sized.current) sized.current.scrollIntoView({block: "nearest"}); }, [size]);
  const go = (s) => () => { close(); openSettings(s); };
  const row = (icon, label, sub, onClick) => html`<button type="button" class="menu__item" onClick=${onClick}>
    <${Icon} name=${icon} sm/><span class="menu__label">${label}</span><span class="menu__sub num">${sub}</span>
    <${Icon} name="chevron-right" sm cls="model-menu__chev"/></button>`;
  return html`<${Menu} open=${open} onClose=${close} anchor=${anchor} label="Model" align="left" cls="model-menu" width=${400} role="dialog">
    <div class="model-menu__card"><${ModelLogo} model=${h.model} size=${44}/>
      <span><span class="model-menu__name"><b>${nameOf(h)}</b><${StateBadge} s=${modelState()}/></span>
        <span class="model-menu__sub">${filesOf(h) || h.model} · ${here("on this machine", "on your PC")}${h.version ? ` · v${h.version}` : ""}</span></span></div>
    <div class="model-menu__stats num">
      <div class="stat-tile"><small>Context used</small>${c
        ? html`<b>${c.approx ? "≈" : ""}${tokfmt(c.tokens)}<span> of ${ctxfmt(c.max)}</span></b>
               <div class=${`stat-tile__bar${c.level ? ` is-${c.level}` : ""}`}><i style=${`width:${Math.max(c.pct, 2).toFixed(1)}%`}></i></div>`
        : html`<b>–<span>${h.max_context ? ` of ${ctxfmt(h.max_context)}` : ""}</span></b>`}</div>
      <div class="stat-tile"><small>Last answer</small><b>${tok ? html`${fmt(tok, 1)}<span> tok/s</span>` : "–"}</b></div>
    </div>
    <${PickList}/>
    <div class=${`model-menu__size${size ? " is-open" : ""}`} ref=${sized}>
      <button type="button" class="menu__item" aria-expanded=${String(size)} onClick=${() => setSize(!size)}>
        <${Icon} name="layers" sm/><span class="menu__label">Context size</span><span class="menu__sub num">${h.max_context ? ctxfmt(h.max_context) : "–"}</span>
        <${Icon} name="chevron" sm cls=${`chev model-menu__chev${size ? "" : " is-closed"}`}/></button>
      ${size ? html`<div class="model-menu__ctx"><${RunningContext} id="menu-ctx" small/></div>` : null}</div>
    ${canCompact() ? row("compact", "Compact the chat", "", () => { close(); compactChat(); }) : null}
    ${row("sliders", "Sampling", preset ? PRESET_NAMES[preset] : "Custom", go("chat"))}
    ${row("box", "All models", "", () => { close(); showView("models"); })}
  <//>`;
}

// the incognito switch, left of the ⋯ menu: on, the chat is not saved and goes when it is left
// (only a new chat can become one: a chat already started stays saved)
function IncognitoBtn({cls}) {
  const on = !!S.current.incognito;
  if (!on && S.current.messages.length) return null;
  return html`<button type="button" class=${`${cls} incognito-btn${on ? " is-on" : ""}`} aria-pressed=${String(on)}
    aria-label="Incognito chat" title=${on ? "Incognito. Click to save this chat." : "Incognito: don't save this chat"}
    onClick=${() => setIncognito()}><${Icon} name="incognito"/></button>`;
}

// (empty: a new chat - the message box says which model answers, so no model button up here).  The model and its context
// are one capsule: the context is the model's.
function Header({empty}) {
  const [model, setModel] = useState(false), [opts, setOpts] = useState(false);
  const mBtn = useRef(null), oBtn = useRef(null);
  const name = nameOf(S.health);
  const c = empty ? null : ctxMeter();
  const shut = () => { setOpts(false); if (oBtn.current) oBtn.current.focus(); };
  if (isPhone()) {
    // (the same capsule as on a computer: the model's logo and name, then its context)
    return html`<header class="chat-head chat-head--float">
      <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
      ${empty ? html`<span></span>` : html`<span class="head-cap head-cap--phone">
        <button type="button" ref=${mBtn} class=${`head-cap__model${model ? " is-open" : ""}`} aria-haspopup="dialog" aria-expanded=${String(model)}
          onClick=${() => setModel(!model)}><${ModelLogo} model=${S.health.model} size=${26}/>
          <span class="head-cap__name">${name}</span><${Icon} name="chevron" sm/></button>
        ${c ? html`<span class="head-cap__rule" aria-hidden="true"></span><${Meter} c=${c}/>` : null}</span>`}
      <span class="chat-head__right"><${IncognitoBtn} cls="glass-btn"/>
        <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button>
        <button type="button" ref=${oBtn} class="glass-btn" aria-label="Chat options" aria-haspopup="menu" aria-expanded=${String(opts)}
          onClick=${() => setOpts(!opts)}><${Icon} name="ellipsis"/></button></span>
      <${Menu} open=${opts} onClose=${() => setOpts(false)} anchor=${oBtn} label="Chat options" width=${270} cls="menu--chat">
        ${empty ? null : html`<${MenuLabel}>${chatTitle(S.current)}<//>
          <${MenuItem} icon="panel-right" label="Preview" onClick=${() => { shut(); togglePreview(); }}/>`}
        <${ChatMenuItems} c=${S.current} close=${shut}/>
      <//>
      ${empty ? null : html`<${ModelMenu} open=${model} close=${() => setModel(false)} anchor=${mBtn}/>`}
    </header>`;
  }
  return html`<header class="chat-head">
    <div class="chat-head__left">
      ${empty ? null : html`<span class="anchor head-cap">
        <button type="button" ref=${mBtn} class=${`head-cap__model${model ? " is-open" : ""}`} aria-haspopup="dialog" aria-expanded=${String(model)}
          title=${S.health.model} onClick=${() => setModel(!model)}><${ModelLogo} model=${S.health.model} size=${28}/>
          <span class="head-cap__name">${name}</span><${Icon} name="chevron" sm/></button>
        ${c ? html`<span class="head-cap__rule" aria-hidden="true"></span><${Meter} c=${c}/>` : null}
        <${ModelMenu} open=${model} close=${() => setModel(false)} anchor=${mBtn}/>
      </span>
      <span class="chat-head__name"><button type="button" class="chat-head__title" title="Rename this chat" onClick=${() => renameChat(S.current)}>${chatTitle(S.current)}</button></span>`}
    </div>
    <div class="chat-head__right">
      ${!empty && (hasNote() || noteOpen()) ? html`<button type="button" class="icon-btn" aria-label="Work note" title="Work note" aria-pressed=${String(noteOpen())}
        onClick=${toggleNote}><${Icon} name="clipboard-list"/></button>` : null}
      ${empty ? null : html`<button type="button" class="icon-btn" aria-label="Preview" title="Preview" aria-pressed=${String(previewOpen())}
        onClick=${togglePreview}><${Icon} name="panel-right"/></button>`}
      <${IncognitoBtn} cls="icon-btn"/>
      <span class="anchor">
        <button type="button" ref=${oBtn} class="icon-btn" aria-label="Chat options" title="Chat options" aria-haspopup="menu"
          aria-expanded=${String(opts)} onClick=${() => setOpts(!opts)}><${Icon} name="ellipsis"/></button>
        <${Menu} open=${opts} onClose=${() => setOpts(false)} anchor=${oBtn} label="Chat options" width=${250}>
          <${ChatMenuItems} c=${S.current} close=${shut}/>
        <//>
      </span>
    </div>
  </header>`;
}

// ------------------------------------------------------------------ messages
// A question drawn as Markdown and TeX once sent, as Lumo does, with what would make a card in an answer kept as the text
// it was: a task list stays bullets, an image line text (never fetched), an alert a quote, a ```mantissa-… block code.
// An invisible mark goes before what the cards look for, outside code blocks, and leaves the drawn text after.
const NOT_A_CARD = "\u2060";
export function plainQuestion(text) {
  let fence = 0;
  return text.replace(/\r\n?/g, "\n").split("\n").map((line) => {
    const mark = /^([ \t]*)(`{3,})(.*)$/.exec(line);
    if (mark && !fence) { fence = mark[2].length; return `${mark[1]}${mark[2]}${NOT_A_CARD}${mark[3]}`; }
    if (mark && mark[2].length >= fence && !mark[3].trim()) { fence = 0; return line; }
    if (fence) return line;
    return line.replace(/^(\s*)(?=!\[)/, `$1${NOT_A_CARD}`).replace(/^(\s*>\s*)(?=\[!)/, `$1${NOT_A_CARD}`)
      .replace(/^(\s*)(?=(?:\*\*)?\[!)/, `$1${NOT_A_CARD}`).replace(/^(\s*[-*+][ \t]+)(?=\[[ xX]\])/, `$1${NOT_A_CARD}`);
  }).join("\n");
}
const questionHtml = (m) => {
  if (m._qh && m._qh.text === m.text) return m._qh.html;
  const html = markdown(plainQuestion(m.text), false, `q${m.id}`).split(NOT_A_CARD).join("");
  Object.defineProperty(m, "_qh", {value: {text: m.text, html}, enumerable: false, writable: true, configurable: true});
  return html;
};
// "It's safe" on a message's or an answer's suspicious text (guard.js): the chat no longer asks because of it
function markSafe(m) {
  callSafe(S.current, m);
  emit();
  saveChat(S.current);
  updateCtxMeter();
}
// (drawn again only when it changed: the page repaints at every key typed and every poll, and a long chat's hundreds of
//  messages were each built again every time)
class UserMsg extends Component {
  shouldComponentUpdate(np) {
    const p = this.props;
    return np.m !== p.m || np.i !== p.i || np.text !== p.text || np.files !== p.files || np.images !== p.images || np.busy !== p.busy || np.suspect !== p.suspect;
  }
  render({m, i, busy, suspect}) { return html`<${UserBubble} m=${m} i=${i} busy=${busy} suspect=${suspect}/>`; }
}
function UserBubble({m, i, busy, suspect}) {
  const [copied, setCopied] = useState(false);
  const copy = () => { copyText(m.text, true); setCopied(true); setTimeout(() => setCopied(false), 1500); };
  return html`<div class="you" data-id=${m.id}>
    ${(m.files || []).length || (m.images || []).length ? html`<${SentFiles} m=${m}/>` : null}
    ${m.text ? html`<div class="you__bubble prose you__md" dangerouslySetInnerHTML=${{__html: questionHtml(m)}}></div>` : null}
    ${suspect ? html`<div class="you__suspect" onClick=${(e) => { if (e.target.closest("[data-a=suspect-safe]")) markSafe(m); }}
      dangerouslySetInnerHTML=${{__html: suspectHtml(S.current, m)}}></div>` : null}
    <div class="you__actions"><span class="you__time">${m.time ? timeStr(m.time) : ""}</span>
      <button type="button" class="icon-btn icon-btn--sm" aria-label="Edit and send again" title="Edit" onClick=${() => editMessage(i)}><${Icon} name="edit" sm/></button>
      <button type="button" class="icon-btn icon-btn--sm" aria-label="Copy" title="Copy" onClick=${copy}><${Icon} name=${copied ? "check" : "copy"} sm/></button>
      <button type="button" class="icon-btn icon-btn--sm" aria-label="Delete this message" title="Delete" hidden=${busy} onClick=${() => deleteMessage(m)}><${Icon} name="trash" sm/></button>
    </div></div>`;
}

// the answer's text with the tool blocks it called while writing it, where it called them, and the blocks of the
// stretches it thought again after writing, where it did (a model that thinks: its tools are in those traces, trace.js)
function answerHtml(m, streaming) {
  // the copies its tools changed, under it, wherever the calls were made (serve/workspace.py)
  // (the files it made once the answer is done, all of them when its "+N" was clicked)
  const shown = previewOpen() && S.preview.path ? S.preview.path : null;
  const copies = (streaming ? "" : madeHtml(m, madeAll.has(m), shown, !remote)) + (m.tools || []).map((t, k) => copiesHtml(t, k)).join("");
  const asks = (m.tools || []).map((t, k) => askHtml(t, k)).join("");   // (a command waiting for a click, last)
  // (in Chat, the last answer's plan not started yet: Start with Ask, Start with Run)
  const c = S.current, last = c.messages[c.messages.length - 1] === m;
  const start = !streaming && last && !S.busy && modeOf(c) === "chat" && openPlan(c) === m.plan &&
    (m.plan || []).every((s) => s.status === "pending");
  const limit = !streaming && last && !S.busy && m.limit && !m.error
    ? `<div class="ask ask--limit"><div class="ask__foot"><span class="ask__note">${m.limitWhy === "repeat" ? "It stopped because it kept repeating the same step." : `It stopped after ${m.limit} rounds of tools.`}</span>` +
      `<button type="button" class="btn btn--sm btn--secondary" data-a="limit-go">Continue</button></div></div>` : "";
  // (two copies or more changed, not put back yet: one review for all of them)
  const left = streaming ? [] : copiesLeft(m);
  const review = left.length > 1 ? `<div class="review-bar"><span>${left.length} copies changed. Your files stay as they are until you put them back.</span>` +
    `<button type="button" class="btn btn--sm btn--secondary" data-a="review">Review and put back…</button></div>` : "";
  return planHtml(m, start) + answerText(m, streaming) + (copies ? `<div class="copies">${review}${copies}</div>` : "") +
    suspectHtml(c, m) + asks +
    stuckHtml(m, streaming) + limit;
}
function answerText(m, streaming) {
  // (the plan's own calls are its card, not rows; the server's notes sit where they were made, among the tools)
  // (a stretch of thinking after the first: an empty box here, painted by Answer.update like the first - md.js' patchHtml
  //  keeps it, by its data-keep, while the text around it grows)
  const items = [...(m.tools || []).map((t, k) => [t, k]).filter(([t]) => !inTrace(m, t) && !t.plan),
                 ...(m.notes || []).map((n) => [n, -1]),
                 ...phasesOf(m).slice(1).map((ph) => [ph, -2])].sort((a, b) => (a[0].at || 0) - (b[0].at || 0));
  const scope = `a${m.id || m.time || ""}`;   // (the answer's cards keep their own state: md.js markdown)
  if (!items.length) return streaming ? streamingMarkdown(m, scope) : markdown(shownText(m.text || ""), false, scope);
  let out = "", pos = 0;
  for (const [t, k] of items) {
    const at = Math.min(Math.max(t.at || 0, pos), m.text.length);
    if (at > pos) out += markdown(shownText(m.text.slice(pos, at)), false, `${scope}.${pos}`);
    pos = at;
    out += k === -2 ? `<div class="think" data-ph="${t.k}" data-keep="ph${t.k}" hidden></div>`
      : k < 0 ? noteHtml(t) : `<div class="tool-solo">${toolHtml(t, k)}</div>`;
  }
  return out + markdown(shownText(m.text.slice(pos), streaming), streaming, `${scope}.${pos}`);
}
// the numbers of the parts of an answer being written, "<b>698</b> tokens · <b>44</b> tok/s": the figures in mono, the
// units a tone lower
const numsHtml = (text) => text.split(" · ").map((p) => {
  const x = /^([\d.,\s]+[KM]?)\s+(.*)$/.exec(p);
  return x ? `<span class="nu"><b>${esc(x[1])}</b> ${esc(x[2])}</span>` : `<span class="nu">${esc(p)}</span>`;
}).join(`<i class="sep" aria-hidden="true"></i>`);

// the copies an answer changed and that aren't back over their originals yet: [tool, its index, copy, original]
function copiesLeft(m) {
  const seen = new Map();
  (m.tools || []).forEach((t, k) => {
    for (const [kind, copy, original] of t.files || []) {
      if (kind === "edited" && original && !(t.put || {})[copy]) seen.set(copy, [t, k, copy, original]);
    }
  });
  for (const t of m.tools || []) for (const c of Object.keys(t.put || {})) seen.delete(c);
  return [...seen.values()];
}
// a copy over its original (the server saves the original first); one changed since the copy was made: asked first
async function putBack(chat, copy) {
  let r = await api("api/files/put_back", {method: "POST", body: {chat: chat.id, path: copy}});
  if (r.conflict) {
    const yes = await confirmDialog("The original changed", `<p>${esc(r.original)} was edited after the copy was made. ` +
      "Writing the copy over it loses those edits; the original is saved first.</p>", "Write it anyway", true);
    if (!yes) return null;
    r = await api("api/files/put_back", {method: "POST", body: {chat: chat.id, path: copy, force: true}});
  }
  return r;
}
// every copy an answer changed, in one dialog: a box each, its changes on a click, then the ones ticked put back
async function openReview(m, repaint) {
  const chat = [S.current, ...S.chats].find((c) => c && c.messages.includes(m));
  const left = copiesLeft(m);
  if (!chat || !left.length) return;
  const node = document.createElement("div");
  node.className = "review";
  node.innerHTML = `<p class="review__intro">Tick the copies to write over your files. Each original is saved first.</p>` +
    left.map(([, , copy, original], i) => `<div class="review__row" data-i="${i}"><label class="review__pick">` +
      `<input type="checkbox" checked><span class="review__name" title="${esc(original)}">${esc(copy)}</span></label>` +
      `<button type="button" class="btn btn--sm btn--ghost" data-a="diff">Show changes</button>` +
      `<pre class="tool__pre copy__diff" hidden></pre></div>`).join("");
  node.addEventListener("click", async (e) => {
    const b = e.target.closest("[data-a=diff]");
    if (!b) return;
    const row = b.closest(".review__row"), pre = row.querySelector("pre"), [, , copy] = left[+row.dataset.i];
    if (!pre.hidden) { pre.hidden = true; b.textContent = "Show changes"; return; }
    if (!pre.dataset.done) {
      try {
        const d = await api("api/files/diff", {method: "POST", body: {chat: chat.id, path: copy}});
        pre.innerHTML = (d.lines || []).map((l) => {
          const c = l[0] === "+" ? "add" : l[0] === "-" ? "del" : "";
          return `<span class="copy__line${c ? ` copy__line--${c}` : ""}">${esc(l === "…" ? "…" : l.slice(1)) || " "}</span>`;
        }).join("") || "No changes.";
      } catch (err) { pre.textContent = err.message; }
      pre.dataset.done = "1";
    }
    pre.hidden = false;
    b.textContent = "Hide changes";
  });
  const run = async () => {
    const picked = [...node.querySelectorAll(".review__row")].filter((r) => r.querySelector("input").checked).map((r) => left[+r.dataset.i]);
    let n = 0;
    for (const [t, , copy] of picked) {
      try {
        const r = await putBack(chat, copy);
        if (!r) continue;
        t.put = {...(t.put || {}), [copy]: true};
        n++;
      } catch (err) { toast("error", `${copy} not written`, err.message); }
    }
    if (n) toast("success", n === 1 ? "1 file written" : `${n} files written`);
    saveChat(chat);
    repaint();
  };
  openDialog({title: "Review and put back", node, wide: true,
              actions: [{label: "Cancel"}, {label: "Put back the ticked ones", primary: true, run}]});
}

// A file the model made in the chat's folder, opened from its card: in the Preview beside the chat (preview.js), where
// a page runs, a picture shows and a script runs on a click
const madeAll = new WeakSet();     // the answers whose every file is shown
function openMade(m, name) {
  const chat = [S.current, ...S.chats].find((c) => c && c.messages.includes(m));
  if (chat) openPreview(chat.id, name);
}
async function revealMade(m, name) {
  const chat = [S.current, ...S.chats].find((c) => c && c.messages.includes(m));
  if (!chat) return;
  try { await api("api/files/reveal", {method: "POST", body: {chat: chat.id, path: name}}); }
  catch (e) { toast("error", "Can't open the folder", e.message); }
}

// about how tall an answer's text is, for the scrollbar until it is first on screen (app.css, content-visibility):
// some 95 characters a line, a line 24 px, each line of its text at least one
const estHeight = (m) => Math.max(24, 24 * m.text.split("\n").reduce((n, l) => n + (l ? Math.ceil(l.length / 95) : 0), 0)) | 0;

// An answer: painted in place (it repaints up to every frame while it streams), not re-rendered by the page
class Answer extends Component {
  constructor() {
    super();
    this.sig = "";
    this.paint = () => this.update(this.props, true);
    // the reasoning's box: open it, close it, hide the live text, follow it again - and the keyboard follows
    // (the first stretch's box above the text, a later one's in it)
    this.onThink = (e) => {
      const el = e.target.closest(".think");
      if (!el) return false;
      const to = traceClick(e, this.props.m, el);
      if (to === null) return true;
      this.paint();
      const f = el.querySelector(to);
      if (f) f.focus({preventScroll: true});
      return true;
    };
    // the error's buttons: Try again (a lost connection is taken up again; anything else asks again), Copy error
    this.onBody = (e) => {
      if (this.onThink(e)) return;
      const b = e.target.closest("[data-a]");
      if (!b) return;
      const m = this.props.m;
      if (b.dataset.a === "copy-diff" || b.dataset.a === "copy-put") { this.onCopy(b); return; }
      if (b.dataset.a === "made-open") { openMade(m, b.dataset.made); return; }
      if (b.dataset.a === "made-reveal") { revealMade(m, b.dataset.made); return; }
      if (b.dataset.a.startsWith("ask-")) { this.onAsk(b); return; }
      if (b.dataset.a === "suspect-safe") { markSafe(m); this.paint(); return; }
      if (b.dataset.a === "plan-ask" || b.dataset.a === "plan-run") {   // the plan written in Chat, started
        setMode(b.dataset.a.slice(5));
        sendNow("Go ahead with the plan.");
        return;
      }
      if (b.dataset.a === "pick") { pickChoice(m, ...choiceAt(this.body, b)); return; }
      if (b.dataset.a === "diagram-fix") { sendNow(`The diagram can't be drawn: ${b.parentElement.dataset.why}\nWrite it again, in a mermaid block, with every label in double quotes.`); return; }
      if (b.dataset.a === "limit-go") { sendNow("Continue."); return; }
      if (b.dataset.a === "review") { openReview(m, this.paint); return; }
      if (b.dataset.a === "stuck-go") { m.stuckSeen = true; this.paint(); return; }
      if (b.dataset.a === "stuck-hint") { m.stuckSeen = true; stopAnswer(); focusInput(); return; }
      if (b.dataset.a === "made-more") { if (madeAll.has(m)) madeAll.delete(m); else madeAll.add(m); this.paint(); return; }
      if (b.dataset.a === "copy-error") copyText(m.error || "", true);
      else if (b.dataset.a === "retry") { if (m.lost && m.pending && m.job) resumePending(true); else regenerate(); }
    };
    // a command's card: the user's answer to the server, which runs it (or tells the model it may not)
    this.onAsk = async (b) => {
      const m = this.props.m, t = m.tools && m.tools[+b.closest("[data-tool]").dataset.tool];
      const chat = [S.current, ...S.chats].find((c) => c && c.messages.includes(m));
      if (!t || !t.ask || !chat || t.ask.sent) return;
      const answer = b.dataset.a.slice(4);
      t.ask.sent = answer;
      if ((answer === "once" || answer === "chat") && !t._r) t._r = performance.now();
      this.paint();
      try { await api("api/files/answer", {method: "POST", body: {chat: chat.id, path: t.id, answer}}); }
      catch (e) { t.ask.sent = null; this.paint(); toast("error", "Not sent", e.message); }
    };
    // a copy the model changed in the chat's folder: its differences, and the copy written over its original (a click)
    this.onCopy = async (b) => {
      const box = b.closest("[data-copy]"), m = this.props.m;
      const t = m.tools && m.tools[+box.dataset.tool], copy = box.dataset.copy;
      // (the open chat first: an incognito one is in no list)
      const chat = [S.current, ...S.chats].find((c) => c && c.messages.includes(m));
      if (!t) return;
      t.diffs = t.diffs || {};
      if (!chat) { t.diffs[copy] = {open: true, error: "This chat isn't open any more: open it again to see its copies."}; this.paint(); return; }
      if (b.dataset.a === "copy-diff") {
        const d = t.diffs[copy];
        if (d && d.lines) { d.open = !d.open; this.paint(); return; }
        try {
          t.diffs[copy] = {...await api("api/files/diff", {method: "POST", body: {chat: chat.id, path: copy}}), open: true};
        } catch (e) {
          t.diffs[copy] = {open: true, error: e.message};
        }
        this.paint();
        return;
      }
      b.disabled = true;
      try {
        const r = await putBack(chat, copy);
        if (!r) { b.disabled = false; return; }
        t.put = {...(t.put || {}), [copy]: true};
        if (t.diffs[copy]) t.diffs[copy] = {...t.diffs[copy], open: false, lines: null};
        toast("success", "Written over the original", r.original);
        saveChat(chat);
      } catch (e) {
        toast("error", "Not written", e.message);
      }
      b.disabled = false;
      this.paint();
    };
    // the answer's numbers on its bar: hovered or focused, their details open above them, or below when the
    // chat has no room above
    this.place = () => {
      const el = this.speedEl, pop = el && el.querySelector(".speed-details"), sc = chatView.el;
      if (!pop || !sc) return;
      const room = el.getBoundingClientRect().top - sc.getBoundingClientRect().top;
      el.classList.toggle("below", room < pop.offsetHeight + 12);
    };
    this.version = (d) => { const v = versionsOf(this.props.m); if (v) showVersion(this.props.m, v.i + d); };
    this.copy = () => {
      copyText(shownText(this.props.m.text).trim(), true);
      const use = this.base.querySelector("[data-a=copy] use");
      use.setAttribute("href", `${SPRITE}#i-check`);
      setTimeout(() => use.setAttribute("href", `${SPRITE}#i-copy`), 1500);
    };
  }
  componentDidMount() { painters.set(this.props.m, this.paint); this.update(this.props, true); }
  componentWillUnmount() {
    if (painters.get(this.props.m) === this.paint) painters.delete(this.props.m);
    clearInterval(this.clock);
  }
  shouldComponentUpdate(np) {
    if (np.m !== this.props.m) return true;
    this.update(np, false);
    return false;
  }
  componentDidUpdate(pp) {
    if (pp.m === this.props.m) return;
    if (painters.get(pp.m) === this.paint) painters.delete(pp.m);
    painters.set(this.props.m, this.paint);
    this.update(this.props, true);
  }
  showActions(m, streaming) {
    // (its question answered with a click: the answer goes on right under the card, one bar for both)
    const ms = S.current.messages, v = versionsOf(m), joined = isQuiet(ms, ms.indexOf(m) + 1);
    const acts = this.acts, key = `${streaming}|${!m.text}|${!!S.busy}|${!!m.error}|${joined}|${v ? `${v.i}/${v.n}` : ""}`;
    if (acts._key === key) return;
    acts._key = key;
    acts.querySelector("[data-a=copy]").hidden = streaming || !m.text;
    const [before, count, after] = this.vers.children;   // (written again: "‹ 2/3 ›")
    this.vers.hidden = !v || !!S.busy;
    if (v) {
      count.textContent = `${v.i + 1}/${v.n}`;
      count.title = `Answer ${v.i + 1} of ${v.n}`;
      before.disabled = v.i === 0;
      after.disabled = v.i === v.n - 1;
    }
    // (when nothing runs, and not under an error, which has its own Try again; an earlier answer asks first)
    acts.querySelector("[data-a=regen]").hidden = streaming || !!S.busy || !!m.error;
    acts.querySelector("[data-a=fork]").hidden = streaming || !!S.busy;
    acts.querySelector("[data-a=delete]").hidden = streaming || !!S.busy;
    acts.hidden = streaming || joined;
  }
  update({m, last}, force) {
    if (!this.base) return;
    const streaming = !!S.busy && S.busy.msg === m;
    // (while it streams, its clock ticks on between tokens: a tool running, the prompt being read)
    if (streaming && !this.clock) this.clock = setInterval(() => this.paint(), 500);
    if (!streaming && this.clock) { clearInterval(this.clock); this.clock = null; }
    if (streaming && S.busy.chat) autoPreview(S.busy.chat.id, m);   // (a page made: the Preview opens on it)
    const live = (S.metrics && S.metrics.live) || {};
    // reading the prompt, or a tool's results: what the last poll said, unless a token came after it was sent - the
    // poll is a second old at most, and "Reading the results" stayed over the first lines of the next round
    const reading = streaming && live.state === "reading" && !(m._tokAt > S.metricsAt);
    const sig = [m.text.length, (m.reasoning || "").length, (m.tools || []).map((t) => `${t.state}${t.open ? 1 : 0}${t.result != null ? 1 : 0}`).join(),
                 m.error, m.meta, m.stopped, streaming, last, last && !!S.busy, P.show, previewOpen() ? S.preview.path : "",
                 m.plan ? JSON.stringify(m.plan) : "", (m.notes || []).length, m.stuckSeen, m.limit, last && modeOf(), suspectSig(S.current, m), m.nth, (m.others || []).length,
                 (m.tools || []).map((t) => `${t.ask ? (t.ask.sent || "a") : ""}${t.stuck ? "s" : ""}${Object.keys(t.put || {}).length}`).join(),
                 choicesSig(m),
                 streaming ? `${Math.floor(performance.now() / 250)}${live.prompt_read}${reading ? "r" : ""}` : ""].join("|");
    // (another answer starting or ending changes an earlier one's buttons only, never its text: drawing the Markdown of
    //  every answer again froze a long chat for up to a second at each message sent)
    this.showActions(m, streaming);
    if (!force && sig === this.sig) return;
    this.sig = sig;
    // the reasoning: a card while it thinks, then a capsule that opens to its trace (trace.js)
    const lv = LEVELS.find((l) => l.id === m.level);
    const tok = streaming ? thinkTokens(m) : null, phases = phasesOf(m), now = phases[phases.length - 1];
    // (a later stretch's clock and tokens count from where it began)
    const o = (ph) => ({
      streaming, show: P.show, level: lv && lv.id !== "none" && lv.id !== "on" ? lv : null,
      live: tok && {tokens: tok.n - (ph.p._n0 || 0), rate: tok.rate,
                    secs: (ph.p._t0 || m._th0) ? (performance.now() - (ph.p._t0 || m._th0)) / 1000 : null},
      reading: reading ? {tokens: live.prompt_total || live.prompt_tokens,
        pct: live.prompt_total ? (100 * (live.prompt_read || 0)) / live.prompt_total : null} : null,
      // (a message sent with the model unloaded waits for its load: that, not the prompt, is what it waits for)
      // (or, sent while Tune for this PC runs, for its end)
      loading: streaming && tuningNow() ? {title: "Waiting for the tuning", nums: tuneLeft(tuningNow())}
        : streaming && live.loading && live.state !== "reading" && live.state !== "generating" ? {pct: live.load_pct} : null,
      // (its reader is back in the reasoning: the chat doesn't follow the answer down and take it away from them)
      stay: () => { chatView.follow = false; }});
    const state = paintTrace(this.det, m, o(phases[0]), phases[0]);
    const body = this.body;
    const thinking = state === "live" || state === "wait";
    // (while it thinks, its plan already shows: the steps it does there tick off as they go)
    // (and a command or tool waiting for a click: asked while it thinks, its card must show then too, or the call
    //  waits on a card nobody sees)
    let html = !m.text && streaming && thinking ? planHtml(m, false) + suspectHtml(S.current, m) + (m.tools || []).map((t, k) => askHtml(t, k)).join("")
      : answerHtml(m, streaming);
    // an answer stopped, or cut off, before its text says so - and an error goes under what was written, not over it
    if (m.stopped && !m.text && !m.error) {
      html += `<p class="answer__note">${m.reasoning ? "Stopped while thinking. Nothing was written." : "Stopped before it wrote anything."}</p>`;
    }
    if (m.error) html += errorHtml(m, last && !S.busy);
    if (!streaming) body.style.setProperty("--est-h", `${estHeight(m)}px`);
    body.classList.toggle("is-last", !!last);
    patchHtml(body, html);
    paintChoices(body, m);
    for (const el of body.querySelectorAll(":scope > .think[data-ph]")) {
      const ph = phases[+el.dataset.ph];
      if (ph) paintTrace(el, m, o(ph), ph);
    }
    // (thinking again after it has written: its card is under the text, so no caret and no line under the answer)
    const late = streaming && now.k > 0 && !m.text.slice(now.at).trim();
    body.classList.toggle("is-streaming", streaming && !!m.text && !late);   // (no caret while it thinks)
    // "Writing · 698 tokens · 44 tok/s" under the answer being written (the speed right now; the mean once done)
    // (and "Reading · 76%" while it reads the results of a tool it called in the text)
    const rd = !m.error && m.text && reading ? live : null;
    const ls = rd ? `${rd.prompt_total ? `${fmt(100 * (rd.prompt_read || 0) / rd.prompt_total)}%` : ""}`
      : streaming && !m.error && m.text && !late ? liveSpeed(m) : null, line = this.liveEl;
    line.hidden = ls == null || late;
    const word = rd ? "Reading" : "Writing";
    if (line._w !== word) { line._w = word; line.querySelector(".reply-speed__word").textContent = word; }
    if (ls != null && line._t !== ls) { line._t = ls; line.lastChild.innerHTML = rd ? esc(ls) : numsHtml(ls); }
    const acts = this.acts;
    // (a stop stays in sight - on the reasoning's capsule when there is one -, and so does the tool rounds' limit; the
    //  numbers go on the bar, their details on hover)
    acts.querySelector(".answer__meta").textContent = streaming ? "" :
      m.limit ? (m.limitWhy === "repeat" ? "Stopped repeating the same step" : `Stopped at the limit of ${m.limit} tool rounds`) : m.stopped && m.text ? "Stopped" : "";
    // (an earlier answer's bar shows on hover or focus, the last one's always; "Stopped" always: app.css)
    acts.classList.toggle("is-older", !last && !acts.querySelector(".answer__meta").textContent);
    const sp = streaming ? null : speedView(m), el = this.speedEl;
    el.hidden = !sp;
    const key = sp ? JSON.stringify(sp) : "";
    if (sp && el.dataset.key !== key) {
      el.dataset.key = key;
      // "2 min ago · 6,911 tokens · 56 tok/s", plain text after the buttons (the age kept current by tickAges)
      el.firstChild.innerHTML = `${m.time ? `<span class="msg-speed-ago" data-t="${m.time}">${esc(agoText(m.time))}</span> · ` : ""}${esc(sp.text)}`;
      el.lastChild.replaceChildren(...sp.rows.map((r) => {
        if (!r) { const d = document.createElement("div"); d.className = "speed-rule"; return d; }
        const d = document.createElement("div"), a = document.createElement("span"), b = document.createElement("span");
        d.className = "speed-row";
        a.textContent = r[0];
        b.textContent = r[1];
        d.append(a, b);
        return d;
      }));
    }
  }
  render() {
    return html`<article class="answer" data-id=${this.props.m.id}>
      <div class="think" hidden ref=${(e) => { this.det = e; }} onClick=${this.onThink}></div>
      <div class="answer__body prose" ref=${(e) => { this.body = e; }} onClick=${this.onBody}></div>
      <div class="reply-speed live" hidden title="Speed over the last few seconds. The average shows when the answer is done." ref=${(e) => { this.liveEl = e; }}><span class="spin" aria-hidden="true"></span><span class="reply-speed__word">Writing</span><span class="reply-speed__nums num"></span></div>
      <div class="answer__actions" ref=${(e) => { this.acts = e; }}>
        <span class="versions" hidden ref=${(e) => { this.vers = e; }}>
          <button type="button" class="icon-btn icon-btn--sm" aria-label="The answer before" title="The answer before" onClick=${() => this.version(-1)}><${Icon} name="chevron-right" sm/></button>
          <span class="num"></span>
          <button type="button" class="icon-btn icon-btn--sm" aria-label="The answer after" title="The answer after" onClick=${() => this.version(1)}><${Icon} name="chevron-right" sm/></button></span>
        <button type="button" class="icon-btn icon-btn--sm" data-a="copy" aria-label="Copy the answer" title="Copy" onClick=${this.copy}><${Icon} name="copy" sm/></button>
        <button type="button" class="icon-btn icon-btn--sm" data-a="regen" aria-label="Write this answer again" title="Regenerate" onClick=${() => regenerateAt(this.props.m)}><${Icon} name="refresh" sm/></button>
        <button type="button" class="icon-btn icon-btn--sm" data-a="fork" aria-label="A new chat with the messages up to here" title="Fork" onClick=${() => forkChat(this.props.m)}><${Icon} name="fork" sm/></button>
        <button type="button" class="icon-btn icon-btn--sm" data-a="delete" aria-label="Delete this message" title="Delete" onClick=${() => deleteMessage(this.props.m)}><${Icon} name="trash" sm/></button>
        <span class="msg-speed num" tabIndex="0" hidden ref=${(e) => { this.speedEl = e; }} onMouseEnter=${this.place} onFocus=${this.place}><span
          class="msg-speed-text"></span><div class="speed-details" role="tooltip"></div></span>
        <span class="answer__meta"></span></div>
    </article>`;
  }
}

// ------------------------------------------------------------------ an answer's tokens and speed
// (the thousands always grouped: "5,120 tokens" - toLocaleString leaves a 4-digit figure ungrouped in Italian)
const tokensText = (n) => `${Math.round(n).toLocaleString(undefined, {useGrouping: "always"})} tokens`;
// how long ago an answer was written: "now", "2 min ago", "1 h ago", then the day and time
function agoText(t) {
  const s = (Date.now() - t) / 1000;
  if (s < 60) return "now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(t).toLocaleString([], {day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"});
}
// the bars' ages, kept current while the page is open (a minute's tick is enough for "min ago")
setInterval(() => {
  for (const e of document.querySelectorAll(".msg-speed-ago[data-t]")) {
    const t = agoText(+e.dataset.t);
    if (e.textContent !== t) e.textContent = t;
  }
}, 20000);
// "44 tok/s" (a decimal under 10), or null while it would mean nothing (under half a second, a single token)
function rateText(sp) {
  const r = sp.rate || (sp.secs >= 0.5 && sp.tokens >= 2 ? sp.tokens / sp.secs : null);
  return r ? `${fmt(r, r < 10 ? 1 : 0)} tok/s` : null;
}
// the answer being written: how fast right now, not its mean so far - the engine's live rate when it is the one answer
// running, else the stream's tokens over its last few seconds (chats.js keeps them in m._w); null under half a second
// of samples or a single token. The whole answer's mean is the bar's figure once it is done.
function liveRate(m, one, live) {
  if (one && live.tok_s) return live.tok_s;
  const w = m._w;
  if (!w || w.length < 2) return null;
  const [t0, n0] = w[0], [t1, n1] = w[w.length - 1], now = performance.now();
  // (a pause, a tool running: the window runs on to now, so the figure falls instead of holding its last value, and
  //  goes once nothing has been written for the whole window)
  if (now - t1 > RATE_WINDOW_MS) return null;
  const secs = (Math.max(t1, Math.min(now, t0 + RATE_WINDOW_MS)) - t0) / 1000;
  return secs >= 0.5 && n1 - n0 >= 1 ? (n1 - n0) / secs : null;
}
// the answer being written: its tokens so far (the engine's count when it is the one answer running, else the stream's)
// and how fast right now; null before the first token
function liveSpeed(m) {
  const live = (S.metrics && S.metrics.live) || {}, one = live.state === "generating" && (live.active || 1) === 1;
  const n = one && live.generated ? Math.max(live.generated, m._n || 0) : m._n;
  if (!n) return null;
  const r = liveRate(m, one, live);
  return r ? `${tokensText(n)} · ${fmt(r, r < 10 ? 1 : 0)} tok/s` : tokensText(n);
}
// the reasoning being written: its tokens so far (the engine's count while it is the one answer running and nothing
// else is written yet, else the stream's) and how fast right now - for the live card
function thinkTokens(m) {
  const live = (S.metrics && S.metrics.live) || {}, one = live.state === "generating" && (live.active || 1) === 1;
  const n = one && live.generated && !m.text ? Math.max(live.generated, m._nr || 0) : m._nr;
  if (!n) return null;
  return {n, rate: liveRate(m, one, live)};
}
// what the bar shows ("698 tokens · 44 tok/s") and the rows of its details: the reasoning and the answer, the speed;
// then the question read and the whole turn's time, under a rule. An answer saved before keeps its old line.
export function speedView(m) {
  const sp = m.speed;
  if (!sp) {
    // an answer saved before (its line: "7896 tokens · 58,9 tok/s · read 213 new prompt tokens in 0,9 s (208 reused) ·
    // 2 tool calls"): the same rows, from what that line kept - the reasoning and the whole time it never had
    const parts = (m.meta || "").split(" · ").filter((t) => t && !/^stopped/i.test(t));
    const n = parts.length && /^([\d.,\s]+) tokens$/.exec(parts[0]);
    if (!n) return null;
    const num = (t) => Number(t.replace(/[^\d]/g, ""));
    const r = parts[1] && /^([\d.,]+) tok\/s$/.exec(parts[1]);
    const rd = parts.map((t) => /^read ([\d.,\s]+) new prompt tokens in ([\d.,]+) s/i.exec(t)).find(Boolean);
    const tokens = num(n[1]), rateT = r ? `${r[1]} tok/s` : null;
    const rows = [["Answer", tokensText(tokens)]];
    if (rateT) rows.push(["Average speed", rateT]);
    if (rd) rows.push(null, ["Reading the question", `${tokensText(num(rd[1]))} · ${rd[2]} s`]);    // (null: the rule)
    return {text: rateT ? `${tokensText(tokens)} · ${rateT}` : tokensText(tokens), rows};
  }
  const rate = rateText(sp), reasoning = Math.min(sp.reasoning || 0, sp.tokens);
  const read = sp.promptSecs > 0 ? (sp.promptTokens != null ? `${tokensText(sp.promptTokens)} · ${secondsText(sp.promptSecs)}`
                                                              : secondsText(sp.promptSecs)) : null;
  const first = [reasoning > 0 ? ["Reasoning", tokensText(reasoning)] : null, ["Answer", tokensText(sp.tokens - reasoning)],
                 rate ? ["Average speed", rate] : null];
  const second = [read ? ["Reading the question", read] : null,
                  sp.totalSecs > 0 ? ["Total time", secondsText(sp.totalSecs)] : null];
  const rule = second.some(Boolean) ? [0] : [];
  return {text: rate ? `${tokensText(sp.tokens)} · ${rate}` : tokensText(sp.tokens),
          rows: [...first.filter(Boolean), ...rule.map(() => null), ...second.filter(Boolean)]};
}

function Thread() {
  const ms = S.current.messages;
  // a tool block: its open state lives in the message (the answer is rebuilt while it streams), so the click sets it
  const click = (e) => {
    onCodeClick(e);
    const sum = e.target.closest(".tool > summary");
    if (!sum) return;
    e.preventDefault();
    const id = sum.closest(".answer").dataset.id, m = ms.find((x) => x.id === id);
    const t = m && m.tools && m.tools[+sum.parentElement.dataset.tool];
    if (!t) return;
    t.open = !t.open;
    const f = painters.get(m);
    if (f) f();
  };
  // the day over a question asked on another day than the one before it - and over the first, once there is such a day
  const days = new Map();
  let day = null, first = null;
  for (const m of ms) {
    if (m.role !== "user" || !m.time) continue;
    const d = new Date(m.time).toDateString();
    if (!day) first = m;
    else if (d !== day && !m.mail) days.set(m.id, m.time);
    day = d;
  }
  if (days.size) days.set(first.id, first.time);
  const busy = !!(S.busy && S.busy.chat === S.current);
  const cp = S.current.compact, run = S.compacting && S.compacting.chat === S.current ? S.compacting : null;
  return html`<div class="thread" onClick=${click}>
    ${ms.map((m, i) => [days.has(m.id) ? html`<div key=${`day-${m.id}`} class="day-mark"><span title=${new Date(m.time).toLocaleString()}>${dayLabel(m.time)}</span></div>` : null,
                        isQuiet(ms, i) ? null   // (an option clicked: its card shows it)
                                           : m.role === "user" ? html`<${UserMsg} key=${m.id} m=${m} i=${i} text=${m.text} files=${m.files} images=${m.images} busy=${busy} suspect=${suspectSig(S.current, m)}/>`
                                           : html`<${Answer} key=${m.id} m=${m} last=${i === ms.length - 1} busy=${!!S.busy}/>`,
                        cp && cp.upto === i + 1 ? html`<${CompactMark} key=${`compact-${m.id}`} cp=${cp}/>` : null])}
    ${run ? html`<div class="compact-run" role="status"><span class="spin" aria-hidden="true"></span>${run.auto != null
      ? `Context at ${run.auto}%: compacting the chat${run.ended && !run.then ? "" : " before answering"}…` : "Compacting the chat…"}</div>` : null}
    ${busy || run ? null : html`<${Unanswered}/>`}
  </div>`;
}
// under a last question with no answer: what it waits for (another chat's answer), or a button that answers it
function Unanswered() {
  const ms = S.current.messages, m = ms[ms.length - 1], other = S.busy || S.compacting;
  if (!m || m.role !== "user" || S.editIndex != null || S.sending === S.current) return null;
  if (!waiting()) {
    return html`<button type="button" class="btn btn--secondary btn--sm unanswered" disabled=${!!S.reload} onClick=${() => answerLast()}>
      <${Icon} name="refresh" sm/>Answer</button>`;
  }
  return html`<div class="unanswered unanswered--wait" role="status"><span class="spin" aria-hidden="true"></span>
    <span>${other ? `Goes after the answer in “${chatTitle(other.chat)}”` : "Goes next"}</span>
    <button type="button" class="btn btn--ghost btn--sm" title="Put it back in the box" onClick=${() => takeBack()}>Take back</button></div>`;
}
// the line after the messages a summary stands for: what was said stays on screen, the model goes
// on from the summary, which opens under the line on a click
function CompactMark({cp}) {
  const [open, setOpen] = useState(false);
  return html`<div class="compact-mark">
    <div class="compact-mark__line"><span class="compact-mark__rule"></span>
      <button type="button" class="compact-mark__label" aria-expanded=${String(open)} title="Show the summary the model continues from"
        onClick=${() => setOpen(!open)}><${Icon} name="compact" sm/><span>Chat compacted</span><${Icon} name="chevron" sm cls=${open ? "is-open" : ""}/></button>
      <span class="compact-mark__rule"></span></div>
    ${open ? html`<div class="compact-mark__summary">${cp.summary}${cp.note ? `\n\nWork note\n${noteText(cp.note)}` : ""}</div>` : null}
  </div>`;
}

// ------------------------------------------------------------------ the message box
let measureCtx = null;
function textWidth(t, el) {
  measureCtx = measureCtx || document.createElement("canvas").getContext("2d");
  const cs = getComputedStyle(el);
  measureCtx.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
  return measureCtx.measureText(t).width;
}

// the thinking level: the chip opens a small panel over it - the model's own levels side by side, a pill on the one set
// (that one only, state.js' thinkPill: a fill up to it read as every level before it chosen too), and a line on what it
// does.  A tap, a click or a drag along the levels sets another (one slider: the arrow keys, Home and End too); Escape
// or a click outside closes it.  It opens above the box, below it when the chat has no room above (a new chat's box, high on a short
// screen); on a phone it spans the box.
const LEVEL_LINE = {none: "No thinking first: the fastest.", on: "Slower, and more careful.",
                    minimal: "A quick check, almost as fast as off.",
                    low: "Enough for simple questions, and quick.", medium: "A balance between speed and care.",
                    high: "Careful, at a fair speed.", xhigh: "The most thorough, and the slowest.",
                    max: "The most thorough, and the slowest."};
function ThinkPanel({open, close, anchor, box}) {
  const ref = useRef(null), track = useRef(null), dragging = useRef(false);
  const [place, setPlace] = useState(null);
  useDismiss(open, close, ref, anchor);
  useLayoutEffect(() => {
    if (!open || !ref.current || !box.current || !anchor.current) { setPlace(null); return; }
    const b = box.current.getBoundingClientRect(), a = anchor.current.getBoundingClientRect(), h = ref.current.offsetHeight;
    const sc = box.current.closest(".chat__scroll") || box.current.closest(".chat"), s = sc ? sc.getBoundingClientRect() : {top: 0, bottom: innerHeight};
    const above = b.top - Math.max(s.top, 0), below = Math.min(s.bottom, innerHeight) - b.bottom;
    setPlace({below: above < h + 16 && below > above, right: Math.max(0, Math.round(b.right - a.right))});
  }, [open]);
  useEffect(() => { if (place && track.current) track.current.focus({preventScroll: true}); }, [!!place]);
  if (!open || LEVELS.length < 2) return null;
  const level = thinkingOf(), pill = thinkPill(level), n = pill.n, li = pill.i, lv = LEVELS[li];
  const titles = thinkTitles();
  const set = (i) => { const l = LEVELS[Math.min(n - 1, Math.max(0, i))]; if (l.id !== thinkingOf()) setThinking(l.id); };
  const from = (x) => { const r = track.current.getBoundingClientRect(); return Math.floor(((x - r.left) / r.width) * n); };
  const down = (e) => { dragging.current = true; e.currentTarget.setPointerCapture(e.pointerId); set(from(e.clientX)); };
  const move = (e) => { if (dragging.current) set(from(e.clientX)); };
  const up = () => { dragging.current = false; };
  const keys = (e) => {
    const to = {ArrowRight: li + 1, ArrowUp: li + 1, ArrowLeft: li - 1, ArrowDown: li - 1, Home: 0, End: n - 1}[e.key];
    if (to == null) return;
    e.preventDefault();
    set(to);
  };
  const style = `--n:${n};${place && !isPhone() ? `--right:${place.right}px` : ""}${place ? "" : ";visibility:hidden"}`;
  return html`<div ref=${ref} class=${`think-pop${place && place.below ? " is-below" : ""}`} style=${style} role="dialog" aria-label="Thinking level">
    <div class="think-pop__head"><b>Thinking</b><span>For this chat</span></div>
    <div ref=${track} class="think-pop__track" role="slider" tabIndex="0" aria-label="Thinking level, for this chat" aria-valuemin="0"
      aria-valuemax=${n - 1} aria-valuenow=${li} aria-valuetext=${`${lv.name}: ${lv.desc}`}
      style=${`--i:${li}`} onPointerDown=${down} onPointerMove=${move} onPointerUp=${up} onPointerCancel=${up} onKeyDown=${keys}>
      <span class="think-pop__pill"></span>
      ${LEVELS.map((l, i) => html`<span class=${`think-pop__seg${i === li ? " is-sel" : ""}`} title=${titles[l.id]}>${l.name}</span>`)}
    </div>
    <p class="think-pop__line"><${Gauge} level=${level}/><span><b>${lv.desc}.</b> ${LEVEL_LINE[lv.id] || ""}${
      lv.id === DEFAULTS.thinking ? " This model's default." : ""}</span></p>
  </div>`;
}

// the chat's permissions: what its tools may do before they ask (serve/agent.py); a copy goes back only on a click
const MODE_INFO = {
  chat: {name: "Chat", title: "Reads and plans", hint: "It reads your files and makes a plan, never edits or runs."},
  ask: {name: "Ask", title: "Asks before leaving the copies", hint: "The internet and MCP tools that act wait for your click."},
  run: {name: "Run", get title() { return guardOn() ? "Asks only after suspicious text" : "Never asks"; },
        hint: "It may send what it read to a website."},
};
function ModeItems({after}) {
  const now = modeOf();
  return html`${MODES.map((id) => html`<button type="button" role="menuitemradio" aria-checked=${String(id === now)}
      class=${`menu__item mode-item mode-item--${id}`} onClick=${() => { setMode(id); if (after) after(); }}>
      <span class="mode-item__word">${MODE_INFO[id].name}</span>
      <span class="menu__label">${MODE_INFO[id].title}<span class="menu__hint">${MODE_INFO[id].hint}</span></span>
      ${id === now ? html`<${Icon} name="check" sm cls="menu__check"/>` : null}</button>`)}
    <p class="mode-foot">Your files change only when you put them back.</p>`;
}
function ModeMenu({open, close, anchor}) {
  return html`<${Menu} open=${open} onClose=${close} anchor=${anchor} label="Permissions" align="left" width=${330} cls="mode-menu" prefer="up">
    <${ModeItems} after=${close}/>
  <//>`;
}

// the permissions' list, beside their row in the + menu (on its right, or its left where there is no room)
function ModeFlyout({row, close}) {
  const ref = useRef(null);
  const [pos, setPos] = useState(null);
  useLayoutEffect(() => {
    const place = () => {
      if (!row.current || !ref.current) return;
      const r = row.current.getBoundingClientRect(), w = ref.current.offsetWidth, h = ref.current.offsetHeight;
      const right = r.right + 10 + w <= innerWidth - 8;
      setPos({left: right ? r.right + 10 : Math.max(8, r.left - w - 10), top: Math.max(8, Math.min(r.top - 6, innerHeight - h - 8))});
    };
    place();
    addEventListener("resize", place);
    return () => removeEventListener("resize", place);
  }, []);
  return html`<div ref=${ref} class="menu mode-fly" role="group" aria-label="Permissions"
    style=${pos ? `left:${pos.left}px;top:${pos.top}px` : "left:0;top:0;visibility:hidden"}><${ModeItems} after=${close}/></div>`;
}

function PlusMenu({open, close, anchor, pickFiles}) {
  const servers = (S.mcp.servers || []).length;
  const [perm, setPerm] = useState(false);
  const permRow = useRef(null);
  useEffect(() => { if (!open) setPerm(false); }, [open]);
  return html`<${Menu} open=${open} onClose=${close} anchor=${anchor} label="Add" align="left" width=${270} cls="plus-menu" prefer="up">
    <${MenuItem} icon="attach" label="Select file" onClick=${() => { close(); pickFiles(); }}/>
    ${S.health.web_search ? html`<${MenuSep}/>
      <button type="button" role="menuitemcheckbox" aria-checked=${String(!!P.web_search)} class="menu__item"
        onClick=${() => { savePrefs({web_search: !P.web_search}); updateCtxMeter(); }}>
        <${Icon} name="globe" sm/><span class="menu__label">Web search<span class="menu__hint">Bing and Wikipedia, read from ${here("this machine", "your PC")}</span></span>
        <span class="switch switch--sm" aria-hidden="true" data-on=${String(!!P.web_search)}><span class="switch__knob"></span></span></button>` : null}
    ${zimReady() ? html`${S.health.web_search ? null : html`<${MenuSep}/>`}<button type="button" role="menuitemcheckbox" aria-checked=${String(P.zim !== false)} class="menu__item"
        onClick=${() => { savePrefs({zim: P.zim === false}); updateCtxMeter(); }}>
        <${Icon} name="book" sm/><span class="menu__label">Offline library<span class="menu__hint">${P.web_search ? "when the web can't be reached" : "ZIM files on " + here("this machine", "your PC")}</span></span>
        <span class="switch switch--sm" aria-hidden="true" data-on=${String(P.zim !== false)}><span class="switch__knob"></span></span></button>` : null}
    <${MenuSep}/>
    <button type="button" ref=${permRow} role="menuitem" class=${`menu__item${perm ? " is-open" : ""}`} aria-haspopup="true" aria-expanded=${String(perm)}
      onClick=${() => setPerm(!perm)} onKeyDown=${(e) => { if (e.key === "ArrowRight") { e.preventDefault(); setPerm(true); } }}>
      <${Icon} name="shield" sm/><span class="menu__label">Permissions</span><span class="menu__sub">${MODE_INFO[modeOf()].name}</span><${Icon} name="chevron-right" sm/></button>
    ${perm ? html`<${ModeFlyout} row=${permRow} close=${close}/>` : null}
    ${servers ? html`<${MenuSep}/>
      <button type="button" role="menuitemcheckbox" aria-checked=${String(P.mcp !== false)} class="menu__item"
        onClick=${() => savePrefs({mcp: P.mcp === false})}>
        <${Icon} name="tool" sm/><span class="menu__label">MCP tools<span class="menu__hint">${S.mcp.tools ? `${fmt(S.mcp.tools)} tools the model may call` : "no server connected yet"}</span></span>
        <span class="switch switch--sm" aria-hidden="true" data-on=${String(P.mcp !== false)}><span class="switch__knob"></span></span></button>` : null}
  <//>`;
}

// an attachment as a card: its type (a picture: itself) and its size, a table's rows - all read from what is attached
// (a file the server read, a PDF: the size of its text, not of the file)
const bytes = (n) => (n < 1024 ? `${fmt(n)} B` : n < 1048576 ? `${fmt(n / 1024, n < 10240 ? 1 : 0)} KB` : `${fmt(n / 1048576, 1)} MB`);
const TEXT_EXT = /^(txt|md|csv|tsv|json|jsonl|ya?ml|toml|xml|html?|css|js|mjs|ts|tsx|jsx|py|rb|go|rs|c|h|cc|cpp|hpp|java|kt|cs|php|sh|sql|log|ini|cfg|conf|env|tex|r|swift|lua|pl)$/;
const attInfo = new WeakMap();
function attachInfo(a) {
  let i = attInfo.get(a);
  if (i) return i;
  const ext = ((a.name || "").match(/\.([a-z0-9]{1,5})(?:$| · )/i) || [])[1] || "";
  if (a.kind === "file") {
    const size = new TextEncoder().encode(a.text || "").length, lines = (a.text || "").split("\n").filter((l) => l.trim()).length;
    const text = TEXT_EXT.test(ext.toLowerCase());
    i = {size, badge: (ext || "txt").toUpperCase(), meta: [text ? bytes(size) : `${bytes(size)} of text`,
                                                    /^(csv|tsv)$/i.test(ext) && lines ? `${fmt(lines)} rows` : null].filter(Boolean).join(" · ")};
  } else {
    const m = /^data:([^;,]+)[^,]*,/.exec(a.url || ""), size = m ? Math.floor(((a.url.length - m[0].length) * 3) / 4) : 0;
    const type = m ? m[1].split("/")[1].replace(/^(x-|vnd\.).*/, "").replace("jpeg", "jpg").replace("svg+xml", "svg").toUpperCase() : "";
    i = {size, badge: type || (a.kind === "video" ? "VIDEO" : "IMAGE"), meta: [type || null, size ? bytes(size) : null].filter(Boolean).join(" · ") || (a.kind === "video" ? "Video" : "Picture")};
  }
  attInfo.set(a, i);
  return i;
}
// pages: a scanned PDF's pictures, one card for all of them (attachments.js); i: what the × removes (none in a sent
// message); a card with pictures opens them in the viewer
function FileCard({a, i, pages}) {
  const info = attachInfo(a), name = pages ? docOf(a) : a.name;
  const meta = pages ? `${pages.length} page${pages.length > 1 ? "s" : ""} · ${bytes(pages.reduce((n, p) => n + attachInfo(p).size, 0))}` : info.meta;
  const pics = pages || (a.url && a.kind !== "file" ? [a] : null);
  const back = a.pasted && i != null;             // (in the box: a click puts it there as text)
  const open = pics && pics.some((p) => p.url) ? () => openViewer(pics) : back ? () => unpaste(i) : null;
  return html`<span class=${`file-card${open ? " file-card--open" : ""}`}>
    ${a.kind === "image" && a.url ? html`<img class="file-card__thumb" src=${a.url} alt="" decoding="async"/>`
      : a.kind === "video" || a.kind === "image" ? html`<span class="file-card__badge"><${Icon} name="image" sm/></span>`
      : html`<span class="file-card__badge">${info.badge.slice(0, 4)}</span>`}
    <span class="file-card__text"><b title=${name}>${name}</b><small class="num">${pages && !pages.some((p) => p.url) ? "Scanned PDF" : meta}</small></span>
    ${open ? html`<button type="button" class="file-card__open" aria-label=${back ? `Put ${name} in the box` : `Open ${name}`} title=${back ? "Put it in the box" : "Open"} onClick=${open}></button>` : null}
    ${i != null ? html`<button type="button" class="file-card__x" aria-label=${`Remove ${name}`} title="Remove" onClick=${() => removeAttachment(i)}><${Icon} name="close" sm/></button>` : null}
  </span>`;
}
// a file being read by the server (a PDF, a Word file): its card waits there, so a slow one is not dropped again
function ReadingCard({r}) {
  return html`<span class="file-card is-reading" role="status">
    <span class="file-card__badge"><span class="spin" aria-hidden="true"></span></span>
    <span class="file-card__text"><b title=${r.name}>${r.name}</b><small>Reading…</small></span>
  </span>`;
}
// the composer's cards: a PDF's pages as one, the files being read after them
function ComposerFiles() {
  return html`<div class="composer__files">
    ${groups(S.attachments).map((g) => g.doc ? html`<${FileCard} a=${g.items[0].a} i=${g.items.map((x) => x.i)} pages=${g.items.map((x) => x.a)}/>`
                                             : html`<${FileCard} a=${g.items[0].a} i=${g.items[0].i}/>`)}
    ${readingHere().map((r) => html`<${ReadingCard} r=${r}/>`)}
  </div>`;
}
// a sent message's attachments: its files and PDFs as cards, its pictures and videos as a grid that opens the viewer
function SentFiles({m}) {
  const cards = [...(m.files || []).map((a) => ({a})), ...groups(m.images).filter((g) => g.doc || !g.items[0].a.url)
    .map((g) => (g.doc ? {a: g.items[0].a, pages: g.items.map((x) => x.a)} : {a: g.items[0].a}))];
  const pics = (m.images || []).filter((a) => a.url && !docOf(a));
  return html`<div class="you__files">
    ${cards.length ? html`<div class="you__cards">${cards.map((c) => html`<${FileCard} a=${c.a} pages=${c.pages}/>`)}</div>` : null}
    <${PictureGrid} items=${pics}/>
  </div>`;
}

// a new chat's box has the model on top of it, one object: who answers (its state, context, images, the last answer's
// speed), and Switch model.  Narrow (a phone), its name over a line of the facts.
function ModelStrip() {
  const h = S.health || {}, s = modelState(), tok = lastSpeed();
  const [open, setOpen] = useState(false), btn = useRef(null);
  const name = fullNameOf(h) || "The model";
  return html`<div class="cstrip" role="group" aria-label="The model">
    <${ModelLogo} model=${h.model} size=${36} cls="cstrip__logo"/>
    <span class="cstrip__text">
      <b class="cstrip__name" title=${h.model_label || h.model || ""}>${name}</b>
      <span class="cstrip__line" role="status"><${StateBadge} s=${s}/>
        ${h.max_context || tok || h.model ? html`<span class="cstrip__facts num">
          ${h.max_context ? html`<span class="cstrip__fact"><b>${ctxfmt(h.max_context)}</b><span class="cstrip__wide"> context</span></span>` : null}
          ${h.model ? html`<span class="cstrip__fact cstrip__wide">Images <b>${h.images ? "on" : "off"}</b></span>` : null}
          ${tok ? html`<span class="cstrip__fact" title="The last answer's average speed"><b>${fmt(tok, tok < 10 ? 1 : 0)}</b> tok/s</span>` : null}
        </span>` : null}</span>
    </span>
    <button type="button" ref=${btn} class="cstrip__switch" aria-haspopup="dialog" aria-expanded=${String(open)} onClick=${() => setOpen(!open)}
      aria-label="Switch model"><${Icon} name="swap" sm/><span>Switch<span class="cstrip__wide"> model</span></span></button>
    <${ModelMenu} open=${open} close=${() => setOpen(false)} anchor=${btn}/>
  </div>`;
}

const FIELD_MIN = 240;      // a narrower text field goes on a row of its own, over the buttons (a wide Preview beside the chat)
// strip: a new chat's box (the model on top, the text over its buttons)
function Composer({strip}) {
  const ta = useRef(null), box = useRef(null), file = useRef(null), plusBtn = useRef(null), thinkBtn = useRef(null), modeBtn = useRef(null);
  const [tall, setTall] = useState(false), [plus, setPlus] = useState(false), [think, setThink] = useState(false);
  const [modes, setModes] = useState(false), [hideWord, setHideWord] = useState(false);
  // one: the text field's width on one row, measured there with the box's width then
  const one = useRef({field: 0, box: 0}), wordW = useRef(0), [boxW, setBoxW] = useState(0);
  const text = S.draft;
  const mine = (S.busy && S.busy.chat === S.current) || (S.compacting && S.compacting.chat === S.current);
  // (another chat answers: a question sent here goes after it)
  const canSend = (text.trim() || S.attachments.length) && !mine && !S.reload && !readingHere().length;
  // (while this chat answers, a text in the box waits for the answer's next step: Send queues it, Esc still stops)
  const canQueue = !!(S.busy && S.busy.chat === S.current && !S.busy.stopping && text.trim() && !S.attachments.length && S.editIndex == null);
  // (compacting this chat: a question typed meanwhile goes once it is done)
  const canAfter = !!(!S.busy && S.compacting && S.compacting.chat === S.current && !S.compacting.then
                      && (text.trim() || S.attachments.length) && S.editIndex == null);
  const queue = queueOf();
  // (the box's width: the Preview's edge dragged, the sidebar closed, the window's size)
  useLayoutEffect(() => {
    const look = () => { if (box.current) setBoxW(box.current.clientWidth); };
    const ro = new ResizeObserver(look);
    look();
    ro.observe(box.current);
    return () => ro.disconnect();
  }, []);
  useLayoutEffect(() => {
    const t = ta.current;
    if (!t) return;
    // (the permissions' word, on one row: the text takes its place once it reaches it)
    if (modeBtn.current && !hideWord) wordW.current = modeBtn.current.offsetWidth + 8;
    if (!tall) one.current = {field: t.clientWidth - 8 - (hideWord ? wordW.current : 0), box: boxW};
    const field = one.current.field + boxW - one.current.box;   // (tall: the room it would have on one row, as the box is now)
    const w = text ? textWidth(text, t) : 0;
    // (tall: files, a second line, a text wider than the field - or a field too narrow for its placeholder)
    const need = !!strip || S.attachments.length > 0 || readingHere().length > 0 || text.includes("\n") ||
      w > field + wordW.current || field < (isPhone() ? 120 : FIELD_MIN);
    if (need !== tall) { setTall(need); return; }
    const hide = !tall && w > field;
    if (hide !== hideWord) { setHideWord(hide); return; }
    t.style.height = "auto";
    t.style.height = `${Math.min(t.scrollHeight, Math.round(innerHeight * 0.4))}px`;
  }, [text, S.attachments.length, readingHere().length, tall, strip, hideWord, boxW]);   // (not on every repaint: the chat below must not jump while it streams)
  const plain = useRef(false);                     // (Ctrl Shift V: a long text goes in the box as it is)
  const keydown = (e) => {
    plain.current = e.shiftKey && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "v";
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229 && !coarse()) { e.preventDefault(); send(); }
  };
  const paste = (e) => {
    const got = e.clipboardData, asText = plain.current;
    plain.current = false;
    if (!got) return;
    // (images off: said, unless the same copy has text too, as a spreadsheet's does)
    const files = S.health.images || !got.getData("text/plain") ? [...(got.files || [])].filter((f) => f.type.startsWith("image/")) : [];
    if (files.length) { e.preventDefault(); addFiles(files); return; }
    if (!asText && pasteLong(got.getData("text/plain"))) e.preventDefault();
  };
  const hasThink = LEVELS.length >= 2, level = thinkingOf();
  const lv = hasThink ? (LEVELS.find((l) => l.id === level) || LEVELS[0]) : null;
  return html`<div class="composer-wrap">
    ${queue.length ? html`<div class="queue" role="list" aria-label="Messages waiting">${queue.map((q) => html`<div key=${q.id} class="queue__row" role="listitem"
        title="Enters at the next step, or as soon as this answer ends">
        <span class="queue__label"><${Icon} name="clock" sm/>At the next step</span>
        <span class="queue__text">${said(q.text)}</span>
        <button type="button" class="icon-btn icon-btn--sm" aria-label="Edit" title="Edit" onClick=${() => unqueue(S.current, q, true)}><${Icon} name="edit" sm/></button>
        <button type="button" class="icon-btn icon-btn--sm" aria-label="Remove" title="Remove" onClick=${() => unqueue(S.current, q, false)}><${Icon} name="close" sm/></button>
      </div>`)}</div>` : null}
    ${S.current.incognito ? html`<div class="private-bar" role="status"><${Icon} name="incognito" sm/>
      <span><b>Incognito chat.</b> It's deleted when you leave it.</span></div>` : null}
    ${S.editIndex != null ? html`<div class="edit-bar"><${Icon} name="edit" sm/><span>Editing: sending replaces the answers after it.</span>
      <button type="button" class="btn btn--secondary btn--sm" onClick=${() => cancelEdit()}>Cancel</button></div>` : null}
    <form ref=${box} class=${`composer${tall ? " is-tall" : ""}${strip ? " has-strip" : ""}`} onSubmit=${(e) => { e.preventDefault(); send(); }}>
      ${strip ? html`<${ModelStrip}/>` : null}
      ${S.attachments.length || readingHere().length ? html`<${ComposerFiles}/>` : null}
      <span class="anchor composer__plus">
        <button type="button" ref=${plusBtn} class="composer__btn" aria-label="Add files, images and tools" title="Add files, images and tools"
          aria-haspopup="menu" aria-expanded=${String(plus)} onClick=${() => setPlus(!plus)}><${Icon} name="plus"/></button>
        <${PlusMenu} open=${plus} close=${() => setPlus(false)} anchor=${plusBtn} pickFiles=${() => file.current.click()}/>
      </span>
      <input type="file" ref=${file} multiple hidden onChange=${(e) => { addFiles(e.target.files); e.target.value = ""; focusInput(); }}/>
      <textarea id="composer-input" ref=${ta} class="composer__input" rows="1" placeholder="Ask anything" aria-label="Ask anything"
        value=${text} onInput=${(e) => { noteInput(S.draft, e.target.value); S.draft = e.target.value; emit(); updateCtxMeter(); }} onKeyDown=${keydown} onPaste=${paste}></textarea>
      <div class="composer__tools">
        <span class=${`anchor mode-anchor${hideWord ? " is-hidden" : ""}`}>
          <button type="button" ref=${modeBtn} class=${`mode-word mode-word--${modeOf()}`} aria-haspopup="menu" aria-expanded=${String(modes)}
            aria-label=${`Permissions: ${MODE_INFO[modeOf()].name}. Change them`} title=${MODE_INFO[modeOf()].title}
            onClick=${() => setModes(!modes)}>${MODE_INFO[modeOf()].name}</button>
          <${ModeMenu} open=${modes} close=${() => setModes(false)} anchor=${modeBtn}/>
        </span>
        ${hasThink ? html`<button type="button" ref=${thinkBtn} class=${`think-chip${think ? " is-open" : ""}`} aria-haspopup="dialog" aria-expanded=${String(think)}
          aria-label=${`Thinking: ${lv.name}. Change it`} title=${isBinaryThinking() ? "Think before answering" : "How long the model thinks"} onClick=${() => setThink(!think)}>
          <${Gauge} level=${level}/><span class="think-chip__word">Thinking</span><b>${lv.name}</b></button>` : null}
        ${canQueue ? html`<button key="queue" type="submit" class="send" aria-label="Send at the next step" title="Send at the next step (Enter)"><${Icon} name="arrow-up"/></button>`
          : canAfter ? html`<button key="after" type="submit" class="send" aria-label="Send once compacted" title="Send once compacted (Enter)"><${Icon} name="arrow-up"/></button>`
          : mine ? html`<button key="stop" type="button" class="send send--stop" aria-label="Stop the answer (Esc)" title="Stop (Esc)" onClick=${stopAnswer}>
                   <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor"/></svg></button>`
               : html`<button key="send" type="submit" class="send" aria-label="Send" title="Send (Enter)" disabled=${!canSend}><${Icon} name="arrow-up"/></button>`}
      </div>
      ${hasThink ? html`<${ThinkPanel} open=${think} close=${() => setThink(false)} anchor=${thinkBtn} box=${box}/>` : null}
    </form>
    ${strip && !isPhone() ? null : html`<p class="composer-note">${note()}</p>`}
  </div>`;
}
function note() {
  if (S.hint) return S.hint;
  if (S.busy && S.busy.chat !== S.current && !waiting()) return "Another chat is answering. Your question goes next.";
  const where = here("Runs on this machine.", "Runs on your PC."), mode = modeOf();
  if (webOn()) return `${where} The model can search the web.`;
  if (S.health.mcp_tools && mcpOn()) return `${where} MCP tools can reach the web.`;
  if (P.files !== false && mode !== "chat")          // (its commands: serve/sandbox.py)
    return `${where} ${mode === "run" ? "It won't ask before using the internet." : "It asks before using the internet."}`;
  return remote ? where : `${where} Nothing leaves it.`;
}

// ------------------------------------------------------------------ a new chat: the model and the box, ideas
// ideas to start from: a tile each, what it asks for and a line of detail
const IDEAS = [
  {icon: "box", label: "A three.js scene in one HTML file", detail: "A lit crystal, slowly turning",
   q: "Write a single-file HTML page with a three.js scene: a slowly rotating, softly lit crystal on a dark background, with orbit controls."},
  {icon: "code", label: "Explain and improve some code", detail: "Step by step, then two fixes",
   q: "Explain step by step what this code does, then suggest two improvements:\n\n```\n\n```"},
  {icon: "tool", label: "Plan and write a small tool", detail: "Rename photos by the date taken",
   q: "Plan a small Python command-line tool that renames photos by the date they were taken. List the steps, then write it."},
  {icon: "thinking", label: "Explain a topic clearly", detail: "Mixture of experts, in five paragraphs",
   q: "Summarize the key ideas of mixture-of-experts language models for a curious engineer, in five short paragraphs."},
];
// (Turbo's coding ideas, turbo-core.js: their lines of detail)
const CODING_DETAIL = {"Write a Python function": "Merge overlapping intervals, with tests", "Fix a bug": "A median wrong for even lengths",
                       "A three.js scene in one HTML file": "A lit crystal, slowly turning", "Explain and improve some code": "Step by step, then two fixes"};
const useIdea = (q) => { S.draft = q; emit(); updateCtxMeter(); focusInput(); };

// a new chat: what are we building, the box with the model on top, and ideas to start from (a phone: the box stays at
// the bottom, by the thumb)
function Greeting({phone}) {
  return html`<div class=${`greeting${phone ? " greeting--phone" : ""}`}>
    <h1>What are we building today?</h1>
    ${phone ? null : html`<${Composer} strip/>`}
    <div class="ideas" role="list" aria-label="Ideas to start with">
      ${(S.turbo && S.turbo.on ? CODING_IDEAS : IDEAS).map((it) => html`<div role="listitem"><button type="button" class="idea" onClick=${() => useIdea(it.q)}>
        <span class="idea__icon"><${Icon} name=${it.icon}/></span><span class="idea__text"><b>${it.label}</b>${
          (it.detail || CODING_DETAIL[it.label]) ? html`<small>${it.detail || CODING_DETAIL[it.label]}</small>` : null}</span></button></div>`)}
    </div>
  </div>`;
}

// ------------------------------------------------------------------ the chat's questions, at its left edge
// a dash each, the one being read longer and in the accent; the pointer on them opens their list, and a click - on a
// dash or in the list - goes to one.  Only beside a chat long enough to scroll, with room left of its text.
const TURN_MARKS = 40;                           // the most dashes drawn: past it, one stands for a few questions
function Turns({scroller}) {
  const qs = S.current.messages.filter((m, i, ms) => m.role === "user" && !isQuiet(ms, i));
  const [now, setNow] = useState(-1), [room, setRoom] = useState(false), [open, setOpen] = useState(false);
  const box = useRef(null), list = useRef(null), out = useRef(0), landing = useRef(null);
  useEffect(() => {
    const s = scroller.current;
    let frame = 0;
    const look = () => {
      frame = 0;
      const t = s.querySelector(".thread"), els = s.querySelectorAll(".you");
      const top = s.getBoundingClientRect().top, side = t ? t.getBoundingClientRect().left + parseFloat(getComputedStyle(t).paddingLeft) - s.getBoundingClientRect().left : 0;
      setRoom(side >= 48 && s.scrollHeight > s.clientHeight + 40);
      // the last question at or above the top third - the last of all at the chat's end
      let a = 0, b = els.length;
      const line = s.scrollHeight - s.scrollTop - s.clientHeight < 8 ? Infinity : top + s.clientHeight / 3;
      while (a < b) { const k = (a + b) >> 1; if (els[k].getBoundingClientRect().top <= line) a = k + 1; else b = k; }
      setNow(Math.max(0, a - 1));
    };
    const ask = () => { if (!frame) frame = requestAnimationFrame(look); };
    const ro = new ResizeObserver(ask);
    ro.observe(s);
    if (s.firstElementChild) ro.observe(s.firstElementChild);
    s.addEventListener("scroll", ask, {passive: true});
    ask();
    return () => { ro.disconnect(); s.removeEventListener("scroll", ask); cancelAnimationFrame(frame); clearTimeout(out.current); };
  }, [S.current, qs.length > 1]);
  useEffect(() => {
    const el = open && list.current && list.current.children[now];
    if (el) list.current.scrollTop = el.offsetTop - list.current.clientHeight / 2;
  }, [open]);
  if (!room || qs.length < 2) return null;
  const go = (k) => {
    const s = scroller.current, el = s.querySelector(`.you[data-id="${qs[k].id}"]`);
    if (!el) return;
    chatView.follow = false;
    const off = () => el.getBoundingClientRect().top - s.getBoundingClientRect().top - 24;
    if (landing.current) landing.current.abort();
    const {signal} = landing.current = new AbortController();
    // (the answers passed on the way take their real height, app.css's content-visibility: put right on arrival, unless
    //  the reader scrolls meanwhile)
    let tries = 5;
    const land = () => requestAnimationFrame(() => requestAnimationFrame(() => {
      if (signal.aborted) return;
      if (Math.abs(off()) < 2 || !tries--) { landing.current.abort(); return; }
      const was = s.scrollTop;
      s.scrollTo({top: was + off(), behavior: "instant"});
      if (Math.abs(s.scrollTop - was) < 1) landing.current.abort(); else land();   // (the chat's end: no further)
    }));
    for (const t of ["wheel", "touchstart", "mousedown", "keydown"]) addEventListener(t, () => landing.current.abort(), {passive: true, signal});
    s.addEventListener("scrollend", land, {once: true, signal});
    s.scrollTo({top: s.scrollTop + off(), behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"});
  };
  const n = Math.min(qs.length, TURN_MARKS), markOf = (k) => Math.floor((k * n) / qs.length);
  const marks = (e) => {
    const k = e.target.dataset.k;
    if (k != null) { go(+k); return; }
    setOpen(true);                                // (the keyboard's click: into the list)
    if (!e.detail) setTimeout(() => list.current && list.current.children[now].focus(), 0);
  };
  const keys = (e) => {
    const at = [...list.current.children].indexOf(document.activeElement), d = {ArrowDown: 1, ArrowUp: -1}[e.key];
    if (e.key === "Escape" && open) { e.preventDefault(); e.stopPropagation(); setOpen(false); box.current.firstElementChild.focus(); }
    else if (d && at >= 0) { e.preventDefault(); const to = list.current.children[at + d]; if (to) to.focus(); }
  };
  return html`<nav ref=${box} class=${`turns${open ? " is-open" : ""}`} aria-label="Questions in this chat" onKeyDown=${keys}
    onPointerEnter=${() => { clearTimeout(out.current); setOpen(true); }}
    onPointerLeave=${() => { out.current = setTimeout(() => setOpen(false), 180); }}
    onFocusOut=${(e) => { if (!box.current.contains(e.relatedTarget) && !box.current.matches(":hover")) setOpen(false); }}>
    <button type="button" class="turns__marks" aria-label="Questions in this chat" aria-expanded=${String(open)} onClick=${marks}>
      ${Array.from({length: n}, (_, j) => html`<i data-k=${Math.ceil((j * qs.length) / n)} class=${markOf(now) === j ? "is-now" : ""}></i>`)}</button>
    <div ref=${list} class="turns__list">
      ${qs.map((m, k) => html`<button type="button" key=${m.id} tabIndex=${open ? 0 : -1} class=${k === now ? "is-now" : ""} aria-current=${k === now ? "true" : undefined}
        onClick=${() => go(k)}>${plainText(said(m.text)).slice(0, 120) || (m.files || []).map((f) => f.name).join(", ") || "Picture"}</button>`)}</div>
  </nav>`;
}

// ------------------------------------------------------------------ the page
export function ChatPage() {
  const scroller = useRef(null);
  const [jump, setJump] = useState(false), [drop, setDrop] = useState(false);
  const empty = !S.current.messages.length && S.editIndex == null;
  const phone = isPhone();
  useEffect(() => {
    const s = scroller.current;
    chatView.el = s;
    // (the arrow: whenever the chat does not follow and the end is out of sight)
    chatView.onJump = () => setJump(!!s && S.current.messages.length > 0
      && s.scrollHeight - s.scrollTop - s.clientHeight > (chatView.follow && !chatView.held ? 120 : 8));
    return () => { if (chatView.el === s) chatView.el = null; };
  });
  useEffect(() => { scrollDown(true); }, [S.current]);
  // (an answer takes its real height when it first comes near the screen: a chat at its end stays there.  Not at every
  //  change of height: a reasoning opened at the end must not scroll away from under the pointer)
  useEffect(() => {
    const s = scroller.current;
    const shown = (e) => { if (!e.skipped) scrollDown(); };
    s.addEventListener("contentvisibilityautostatechange", shown);
    return () => s.removeEventListener("contentvisibilityautostatechange", shown);
  }, []);
  // the chat follows a streaming answer down until its reader takes over - a wheel or a swipe up, or a finger (or the
  // mouse button) held on it - and again once they are back at the end or press the arrow.  (Only the reader's own
  // input stops it: a smooth scroll's first small steps used to count as "still at the end" and pulled it back down.)
  useEffect(() => {
    const s = scroller.current, gap = () => s.scrollHeight - s.scrollTop - s.clientHeight;
    const jump = () => { if (chatView.onJump) chatView.onJump(); };
    let downAt = 0, downTop = 0;
    const hold = () => { chatView.held = true; downAt = performance.now(); downTop = s.scrollTop; jump(); };
    const release = () => {
      if (!chatView.held) return;
      chatView.held = false;
      const tap = performance.now() - downAt < 350 && Math.abs(s.scrollTop - downTop) < 4;   // (a tap on a button)
      if (gap() < 8 || (tap && chatView.follow)) scrollDown(true);
      else { chatView.follow = false; jump(); }
    };
    const wheel = (e) => { if (e.deltaY < 0) { chatView.follow = false; jump(); } };
    const key = (e) => { if (!e.target.closest || !e.target.closest("input, textarea")) chatView.keyAt = performance.now(); };
    const opts = {passive: true}, ends = ["touchend", "touchcancel", "mouseup"];
    s.addEventListener("wheel", wheel, opts);
    addEventListener("keydown", key, opts);
    s.addEventListener("touchstart", hold, opts);
    s.addEventListener("mousedown", hold, opts);
    for (const t of ends) addEventListener(t, release, opts);
    return () => {
      s.removeEventListener("wheel", wheel, opts);
      removeEventListener("keydown", key, opts);
      s.removeEventListener("touchstart", hold, opts);
      s.removeEventListener("mousedown", hold, opts);
      for (const t of ends) removeEventListener(t, release, opts);
      chatView.held = false;
    };
  }, []);
  const onScroll = () => {
    const s = scroller.current, gap = s.scrollHeight - s.scrollTop - s.clientHeight;
    // moved up by its reader: keys, the scrollbar, the browser's search.  (As a message changes height the browser moves
    // the chat too, and that is nobody's scroll: the chat stopped following a new answer)
    const own = s.scrollHeight === chatView.height || chatView.held || performance.now() - chatView.keyAt < 1000;
    if (s.scrollTop < chatView.lastTop - 2 && gap >= 8) { if (own) chatView.follow = false; }
    else if (s.scrollTop > chatView.lastTop && gap < 8 && !chatView.held) chatView.follow = true;   // back down at the end
    markPlace(s);
    chatView.onJump();
  };
  const files = (e) => [...((e.dataTransfer || {}).types || [])].includes("Files");
  return html`<main class=${`chat${empty ? " chat--empty" : ""}`}
    onDragOver=${(e) => { if (!files(e)) return; e.preventDefault(); setDrop(true); }}
    onDragLeave=${(e) => { if (e.target === e.currentTarget || !e.currentTarget.contains(e.relatedTarget)) setDrop(false); }}
    onDrop=${(e) => { setDrop(false); if (!e.dataTransfer || !e.dataTransfer.files.length) return; e.preventDefault(); addFiles(e.dataTransfer.files); focusInput(); }}>
    <${Header} empty=${empty}/>
    <div class="chat__mid">
      <div class="chat__scroll" ref=${scroller} onScroll=${onScroll}>
        ${empty ? html`<${Greeting} phone=${phone}/>` : html`<${Thread}/>`}
      </div>
      ${empty || phone ? null : html`<${Turns} scroller=${scroller}/>`}
    </div>
    ${empty && !phone ? html`<p class="composer-note composer-note--foot">${note()}</p>` : html`<div class="chat__dock">
      ${jump && !empty ? html`<button type="button" class="jump" onClick=${() => scrollDown(true)} aria-label="Scroll to the latest">
        <${Icon} name="arrow-down" sm/></button>` : null}<${Composer} strip=${empty}/></div>`}
    <${Viewer}/>
    ${empty ? null : html`<${ReplyHost}/>`}
    ${drop ? html`<div class="drop" aria-hidden="true"><${Icon} name="attach" lg/><span>Drop files${S.health.images ? " or images" : ""} to attach them</span></div>` : null}
  </main>`;
}
