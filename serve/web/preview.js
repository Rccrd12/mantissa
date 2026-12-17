// serve/web/preview.js - the Preview beside the chat: what the model made in the chat's folder, seen and run.
// A page or a game opens live in a sandboxed frame (served by serve/preview.py from the chat's folder, under a random key,
// cut off from this page and its API) and reloads when its files change; a picture, Markdown and code are shown; a Python
// script runs in the sandbox on Run, its output and the pictures it made shown above it.  Opened from a file's card in an
// answer, from the header's button, or from a code block's Preview (its HTML in the same frame).
import {html, useEffect, useRef, useState} from "./preact.js";
import {api, isPhone, remote, store} from "./lib.js";
import {S, emit, toast} from "./state.js";
import {codeBlock, markdown, onCodeClick} from "./md.js";
import {Icon, Menu, MenuItem} from "./ui.js";

// the frame's sandbox: scripts, dialogs, the pointer lock games use; never this page's origin, never a new window
const SANDBOX = "allow-scripts allow-modals allow-pointer-lock allow-forms allow-downloads";
const PAGES = new Set(["html", "htm"]);
const PICTURES = new Set(["png", "jpg", "jpeg", "gif", "webp", "bmp", "ico", "avif", "svg"]);
const LANG = {py: "python", js: "javascript", mjs: "javascript", ts: "typescript", md: "markdown", sh: "bash", ps1: "powershell",
              yml: "yaml", htm: "html", rs: "rust", rb: "ruby", kt: "kotlin", cs: "csharp", h: "c", hpp: "cpp", txt: ""};
const MIN_W = 320, CHAT_MIN = 440;
const PV = {w: store.get("preview-w", 560), web: store.get("preview-web", true)};

const extOf = (p) => ((p || "").split("/").pop().match(/\.([^.]+)$/) || [, ""])[1].toLowerCase();
const baseOf = (p) => (p || "").split(/[\\/]/).pop();
const kindOf = (p) => { const e = extOf(p); return PAGES.has(e) ? "page" : PICTURES.has(e) ? "picture" : e === "md" ? "md" : e === "py" ? "script" : "code"; };
const iconOf = (k) => (k === "page" ? "globe" : k === "picture" ? "image" : k === "script" ? "play" : "code");

const TYPE = {page: "Page", picture: "Picture", md: "Markdown", script: "Python", code: "Code"};
const dismissed = new Set();       // the chats whose panel the user closed: it doesn't open by itself there again
export const previewAuto = () => store.get("preview-auto", true);
export function setPreviewAuto(on) { store.set("preview-auto", !!on); emit(); }

export function openPreview(chat, path) { dismissed.delete(chat); S.preview = {chat, path, at: Date.now()}; emit(); }
export function closePreview() {
  if (S.preview && S.preview.chat) dismissed.add(S.preview.chat);
  S.preview = null;
  emit();
}
// an answer being written made or changed a page or a picture: the panel opens on it by itself (Settings > General),
// unless the user closed it in this chat; a page it shows stays rather than give way to a picture
export function autoPreview(chat, m) {
  if (!chat || !previewAuto() || dismissed.has(chat) || isPhone()) return;
  const seen = m._pv || (Object.defineProperty(m, "_pv", {value: new Set(), enumerable: false}), m._pv);
  let pick = null;
  (m.tools || []).forEach((t, k) => {
    if (t.result == null || seen.has(k)) return;
    seen.add(k);
    for (const [kind, name] of t.files || []) {
      if (kind !== "created" && kind !== "edited") continue;
      const k2 = kindOf(name);
      if (k2 === "page" || (k2 === "picture" && (!pick || kindOf(pick) !== "page"))) pick = name;
    }
  });
  if (!pick) return;
  const now = S.preview && S.preview.chat === chat ? S.preview : null;
  if (now && (now.path === pick || (now.path && kindOf(now.path) === "page" && kindOf(pick) !== "page"))) return;
  S.preview = {chat, path: pick, at: Date.now()};
  emit();
}
export const previewOpen = () => !!(S.preview && S.current && S.preview.chat === S.current.id);
// the header's button: the panel closed again, or opened on the newest page (else the newest file) of the chat's folder
export async function togglePreview() {
  if (previewOpen()) { closePreview(); return; }
  const chat = S.current && S.current.id;
  let files = [];
  try { files = (await api("api/files/list", {method: "POST", body: {chat, path: ""}})).files || []; } catch (e) { /* none yet */ }
  const page = files.find((f) => kindOf(f.path) === "page") || files[0];
  openPreview(chat, page ? page.path : null);
}

// the frame's address, and the stamp that changes with the files beside it: the panel reloads
async function addressOf(chat, path) {
  return api("api/files/preview", {method: "POST", body: {chat, path, web: PV.web}});
}

export function PreviewPane() {
  const p = S.preview, phone = isPhone();
  const [doc, setDoc] = useState(null);      // {url, stamp, text, error}
  const [n, setN] = useState(0);             // reloads
  const [files, setFiles] = useState(null);
  const [menu, setMenu] = useState(false);
  const [web, setWeb] = useState(PV.web);
  const [run, setRun] = useState(null);      // {busy} | the answer of api/files/run
  const [w, setW] = useState(PV.w);
  const [drag, setDrag] = useState(false);
  const [full, setFull] = useState(false);
  const [flash, setFlash] = useState(0);     // a reload by itself: the Live dot lights up
  const fBtn = useRef(null), stampRef = useRef(null);
  // Escape leaves full screen first
  useEffect(() => {
    if (!full) return;
    const k = (e) => { if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); setFull(false); } };
    addEventListener("keydown", k, true);
    return () => removeEventListener("keydown", k, true);
  }, [full]);
  const kind = p.code != null ? "page" : p.path ? kindOf(p.path) : null;

  // the file: its address (and its text, shown as Markdown or code)
  useEffect(() => {
    let gone = false;
    setRun(null);
    if (p.code != null || !p.path) { setDoc(null); return; }
    (async () => {
      try {
        const a = await addressOf(p.chat, p.path);
        let text = null;
        if (kind === "md" || kind === "script" || kind === "code") {
          const f = await api("api/files/open", {method: "POST", body: {chat: p.chat, path: p.path}});
          text = f.text == null ? null : f.text;
          if (text == null) a.note = f.bytes > 2 * 1024 * 1024 ? "Too big to show here." : "Not a text file, so it can't be shown here.";
        }
        if (!gone) { stampRef.current = a.stamp; setDoc({...a, text}); }
      } catch (e) { if (!gone) setDoc({error: e.message}); }
    })();
    return () => { gone = true; };
  }, [p.chat, p.path, p.at, web]);
  // the files change (the model writes again, a script makes a picture): the page reloads, the text is read again
  useEffect(() => {
    if (p.code != null || !p.path) return;
    const t = setInterval(async () => {
      if (document.hidden) return;
      try {
        const s = (await api("api/files/stamp", {method: "POST", body: {chat: p.chat, path: p.path}})).stamp;
        if (stampRef.current && s !== stampRef.current) {
          stampRef.current = s;
          setFlash((x) => x + 1);
          if (kind === "page" || kind === "picture") setN((x) => x + 1);
          else { S.preview = {...p, at: Date.now()}; emit(); }
        }
      } catch (e) { /* the server is starting again: next time */ }
    }, 1500);
    return () => clearInterval(t);
  }, [p.chat, p.path, p.at]);

  const pick = async () => {
    if (menu) { setMenu(false); return; }
    try { setFiles((await api("api/files/list", {method: "POST", body: {chat: p.chat, path: ""}})).files || []); }
    catch (e) { setFiles([]); }
    setMenu(true);
  };
  const toggleWeb = () => { PV.web = !web; store.set("preview-web", PV.web); setWeb(PV.web); };
  const start = async () => {
    setRun({busy: true});
    try { setRun(await api("api/files/run", {method: "POST", body: {chat: p.chat, path: p.path}})); }
    catch (e) { setRun({not_started: e.message}); }
  };
  const stop = async () => {
    try { await api("api/files/run_stop", {method: "POST", body: {chat: p.chat, path: ""}}); }
    catch (e) { toast("error", "Can't stop it", e.message); }
  };
  const reveal = async () => {
    try { await api("api/files/reveal", {method: "POST", body: {chat: p.chat, path: p.path}}); }
    catch (e) { toast("error", "Can't open the folder", e.message); }
  };
  // the edge: dragged, the panel wider or narrower (the chat keeps room of its own)
  const grip = (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const right = e.currentTarget.parentElement.getBoundingClientRect().right;
    const side = document.querySelector(".side"), left = side ? side.getBoundingClientRect().right : 0;
    const max = () => Math.max(MIN_W, right - left - CHAT_MIN);
    const move = (ev) => { PV.w = Math.round(Math.min(max(), Math.max(MIN_W, right - ev.clientX))); setW(PV.w); };
    const up = () => { setDrag(false); store.set("preview-w", PV.w); removeEventListener("pointermove", move); removeEventListener("pointerup", up); };
    setDrag(true);
    addEventListener("pointermove", move);
    addEventListener("pointerup", up);
  };
  const keyGrip = (e) => {
    const d = e.key === "ArrowLeft" ? 24 : e.key === "ArrowRight" ? -24 : 0;
    if (!d) return;
    e.preventDefault();
    PV.w = Math.max(MIN_W, PV.w + d);
    setW(PV.w);
    store.set("preview-w", PV.w);
  };

  const src = doc && doc.url ? `${doc.url}?v=${n}` : null;
  const name = p.code != null ? "Code block" : p.path ? baseOf(p.path) : "Preview";
  let body;
  if (p.code != null) body = html`<iframe class="pv__frame" sandbox=${SANDBOX} srcdoc=${p.code} title="Preview" allow="fullscreen; autoplay"></iframe>`;
  else if (!p.path) body = html`<div class="pv__empty"><span class="pv__badge"><${Icon} name="panel-right" lg/></span>
    <b>Nothing to preview yet</b><p>Pages, pictures and scripts made in this chat show here.</p></div>`;
  else if (!doc) body = html`<div class="pv__empty"><span class="pv__spin" aria-hidden="true"></span></div>`;
  else if (doc.error) body = html`<div class="pv__empty"><span class="pv__badge is-bad"><${Icon} name="warning" lg/></span><p>${doc.error}</p></div>`;
  else if (kind === "page") body = html`<iframe key=${`${src}${web}`} class="pv__frame" sandbox=${SANDBOX} src=${src} title=${name} allow="fullscreen; autoplay"></iframe>`;
  else if (kind === "picture") body = html`<div class="pv__pic"><img src=${src} alt=${name}/></div>`;
  else if (doc.text == null) body = html`<div class="pv__empty"><p>${doc.note}</p></div>`;
  else if (kind === "md") body = html`<div class="pv__scroll"><div class="prose pv__prose" onClick=${onCodeClick} dangerouslySetInnerHTML=${{__html: markdown(doc.text, false, `pv${p.at}`)}}></div></div>`;
  else {
    const ext = extOf(p.path);
    body = html`<div class="pv__scroll">${kind === "script" && run ? html`<${RunOut} run=${run} root=${doc.root}/>` : null}
      <div class="prose pv__code" onClick=${onCodeClick} dangerouslySetInnerHTML=${{__html: codeBlock(ext in LANG ? LANG[ext] : ext, doc.text || "\n")}}></div></div>`;
  }
  const showWeb = kind === "page" && p.code == null;   // (a code block's HTML has no policy of its own: the web loads)
  const where = p.path && p.path.includes("/") ? p.path.slice(0, p.path.lastIndexOf("/")) : "";
  const live = (kind === "page" || kind === "picture") && p.code == null && doc && !doc.error;
  const ib = (icon, label, onClick, on) => html`<button type="button" class=${`pv__ib${on ? " is-on" : ""}`} aria-label=${label} title=${label}
    aria-pressed=${on == null ? undefined : String(!!on)} onClick=${onClick}><${Icon} name=${icon} sm/></button>`;
  return html`<aside class=${`pv${phone ? " pv--sheet" : ""}${full ? " pv--full" : ""}${drag ? " is-drag" : ""}`}
      style=${phone || full ? "" : `width:${w}px`} aria-label="Preview">
    ${phone || full ? null : html`<div class="pv__grip" role="separator" aria-orientation="vertical" aria-label="Preview width" tabindex="0"
      title="Drag to resize" onPointerDown=${grip} onKeyDown=${keyGrip}></div>`}
    <header class="pv__head">
      <span class="anchor pv__pick">
        <button type="button" ref=${fBtn} class="pv__file" aria-haspopup="menu" aria-expanded=${String(menu)} title=${p.path || name}
          disabled=${p.code != null} onClick=${pick}>
          <span class=${`pv__tile pv__tile--${kind || "none"}`}><${Icon} name=${kind ? iconOf(kind) : "panel-right"} sm/></span>
          <span class="pv__label"><span class="pv__name">${name}</span>
            <span class="pv__sub">${p.code != null ? "From the answer" : kind ? (where ? `${TYPE[kind]} · ${where}` : TYPE[kind]) : "This chat's files"}</span></span>
          ${p.code != null ? null : html`<${Icon} name="chevron" sm cls="pv__chev"/>`}</button>
        <${Menu} open=${menu} onClose=${() => setMenu(false)} anchor=${fBtn} label="Files" align="left" width=${300} cls="pv__menu">
          ${files && files.length ? files.map((f) => html`<${MenuItem} icon=${iconOf(kindOf(f.path))} label=${f.path} checked=${f.path === p.path}
              onClick=${() => { setMenu(false); openPreview(p.chat, f.path); }}/>`)
            : html`<div class="menu__heading">No files in this chat yet.</div>`}
        <//>
      </span>
      ${live ? html`<span class="pv__live" key=${flash} title="Reloads when its files change"><i></i>Live</span>` : null}
      <span class="pv__acts">
        ${kind === "script" && doc && !doc.error ? (run && run.busy
          ? html`<button type="button" class="btn btn--sm btn--secondary" onClick=${stop}><${Icon} name="stop" sm/>Stop</button>`
          : html`<button type="button" class="btn btn--sm btn--primary" title="Runs in the sandbox, in this chat's folder" onClick=${start}><${Icon} name="play" sm/>Run</button>`) : null}
        <span class="pv__tools">
          ${showWeb ? ib("globe", web ? "Internet on: libraries and pictures from the web load" : "Internet off: only this chat's files load", toggleWeb, web) : null}
          ${kind === "page" || kind === "picture" ? ib("refresh", "Reload", () => (p.code != null ? (S.preview = {...p, at: Date.now()}, emit()) : setN(n + 1))) : null}
          ${src && (kind === "page" || kind === "picture") ? html`<a class="pv__ib" href=${src} target="_blank" rel="noopener noreferrer"
            aria-label="Open in a new tab" title="Open in a new tab"><${Icon} name="external" sm/></a>` : null}
          ${p.path && !remote ? ib("folder", "Show in folder", reveal) : null}
          ${phone ? null : ib(full ? "minimize" : "maximize", full ? "Exit full screen" : "Full screen", () => setFull(!full))}
        </span>
        ${ib("close", "Close the preview", closePreview)}
      </span>
    </header>
    <div class="pv__body">${body}</div>
  </aside>`;
}

// a script's run: how it ended, what it printed, the pictures it made
function RunOut({run, root}) {
  if (run.busy) return html`<div class="pv__run"><div class="pv__run-head"><span class="pv__dot is-live"></span>Running in the sandbox…</div>
    <p class="pv__run-note">A window it opens shows on this PC.</p></div>`;
  const pics = (run.changed || []).filter((c) => PICTURES.has(extOf(c.path)));
  const head = run.not_started ? run.not_started : run.stopped ? "Stopped" : run.timed_out ? "Stopped at its time limit"
    : run.code === 0 ? `Done in ${(run.ms / 1000).toFixed(1)} s` : `Ended with exit code ${run.code}`;
  const bad = run.not_started || (run.code !== 0 && !run.stopped);
  return html`<div class="pv__run">
    <div class="pv__run-head"><span class=${`pv__dot${bad ? " is-bad" : " is-ok"}`}></span>${head}</div>
    ${run.output ? html`<pre class="pv__out">${run.output}</pre>` : run.not_started ? null : html`<p class="pv__run-note">It printed nothing.</p>`}
    ${pics.length ? html`<div class="pv__pics">${pics.map((c) => html`<img src=${`${root}${c.path.split("/").map(encodeURIComponent).join("/")}?t=${run.ms}`} alt=${c.path} title=${c.path}/>`)}</div>` : null}
  </div>`;
}
