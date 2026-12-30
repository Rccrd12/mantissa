// serve/web/attachments.js - what the chat shows of its attachments, apart from how they are read (chats.js): a scanned
// PDF's pages as one card, the pictures of a sent message as a grid of thumbnails, and the viewer a thumbnail opens.
// A PDF's pages stay one picture each underneath (the model reads them through the vision path as any picture); they
// are named "<file> · page <n>", which is what ties them together here, in old chats too.
import {html, useEffect, useRef} from "./preact.js";
import {S, emit} from "./state.js";
import {Icon, trapTab} from "./ui.js";

const PAGE = /^(.+) · page \d+$/;
// the file a picture is a page of, or null
export const docOf = (a) => (a && a.kind !== "file" && a.kind !== "video" && (PAGE.exec(a.name || "") || [])[1]) || null;

// the attachments in their order, a document's pages gathered where its first page is: [{doc, items: [{a, i}]}]
export function groups(list) {
  const out = [], docs = new Map();
  (list || []).forEach((a, i) => {
    const d = docOf(a), g = d && docs.get(d);
    if (g) { g.items.push({a, i}); return; }
    const n = {doc: d, items: [{a, i}]};
    if (d) docs.set(d, n);
    out.push(n);
  });
  return out;
}

// ------------------------------------------------------------------ the viewer: one picture (or video) at a time
export function openViewer(items, i = 0) {
  const shown = (items || []).filter((a) => a && a.url);
  if (!shown.length) return;
  S.viewer = {items: shown, i: Math.max(0, Math.min(i, shown.length - 1))};
  emit();
}
const closeViewer = () => { S.viewer = null; emit(); };
const step = (d) => {
  const v = S.viewer;
  if (!v || v.items.length < 2) return;
  S.viewer = {...v, i: (v.i + d + v.items.length) % v.items.length};
  emit();
};

export function Viewer() {
  const v = S.viewer, box = useRef(null), back = useRef(null);
  useEffect(() => {
    if (!v) return;
    back.current = document.activeElement;
    setTimeout(() => { const b = box.current && box.current.querySelector(".viewer__close"); if (b) b.focus(); }, 0);
    return () => { if (back.current && back.current.focus) back.current.focus(); };
  }, [!!v]);
  if (!v) return null;
  const a = v.items[v.i], many = v.items.length > 1;
  const keys = (e) => {
    if (e.key === "Escape") { e.stopPropagation(); closeViewer(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); step(-1); }
    else if (e.key === "ArrowRight") { e.preventDefault(); step(1); }
    else if (e.key === "Tab") trapTab(e, box.current);
  };
  return html`<div ref=${box} class="viewer" role="dialog" aria-modal="true" aria-label=${a.name || "Picture"} onKeyDown=${keys}
    onPointerDown=${(e) => { if (e.target === e.currentTarget || e.target.classList.contains("viewer__stage")) closeViewer(); }}>
    <div class="viewer__bar">
      <span class="viewer__name" title=${a.name}>${a.name || (a.kind === "video" ? "Video" : "Picture")}</span>
      ${many ? html`<span class="viewer__count num">${v.i + 1} / ${v.items.length}</span>` : null}
      <button type="button" class="icon-btn viewer__close" aria-label="Close" title="Close (Esc)" onClick=${closeViewer}><${Icon} name="close"/></button>
    </div>
    <div class="viewer__stage">
      ${a.kind === "video" ? html`<video key=${a.url} src=${a.url} controls autoplay></video>`
        : a.kind === "diagram" ? html`<img key=${a.url} class="is-diagram" src=${a.url} alt=${a.name} style=${`width:min(100%, ${Math.round(a.w * 2.4)}px, calc((100vh - 130px) * ${(a.w / a.h).toFixed(3)} + 40px))`}/>`
                           : html`<img key=${a.url} src=${a.url} alt=${a.name || "picture"}/>`}
    </div>
    ${many ? html`<button type="button" class="viewer__nav viewer__nav--prev" aria-label="Previous" title="Previous (←)" onClick=${() => step(-1)}>
        <${Icon} name="chevron-right"/></button>
      <button type="button" class="viewer__nav viewer__nav--next" aria-label="Next" title="Next (→)" onClick=${() => step(1)}>
        <${Icon} name="chevron-right"/></button>` : null}
  </div>`;
}

// ------------------------------------------------------------------ a sent message's pictures: a grid of thumbnails
const GRID_MAX = 8;   // past this many, the last tile says how many more the viewer holds
// size a standalone <video> to its real aspect ratio within 260x260 so the <button> wraps tightly with no empty band
function fitSingleVideo(e) {
  const v = e.currentTarget, w = v.videoWidth, h = v.videoHeight;
  if (!w || !h) return;
  const s = Math.min(260 / w, 260 / h, 1);
  v.style.width = `${Math.round(w * s)}px`;
  v.style.height = `${Math.round(h * s)}px`;
}
export function PictureGrid({items}) {
  if (!items.length) return null;
  const one = items.length === 1;
  const shown = items.length > GRID_MAX ? items.slice(0, GRID_MAX - 1) : items, more = items.length - shown.length;
  const cols = one ? 1 : Math.min(4, items.length > 4 && items.length <= 6 ? 3 : items.length);
  return html`<div class=${`pics${one ? " pics--one" : ""}`} style=${`--pics-cols:${cols}`}>
    ${shown.map((a, k) => html`<button type="button" class="pics__tile" aria-label=${`Open ${a.name || "picture"}`} title=${a.name}
        onClick=${() => openViewer(items, k)}>
        ${a.kind === "video" ? html`<video src=${a.url} preload="metadata" muted onLoadedMetadata=${one ? fitSingleVideo : undefined}></video><span class="pics__play" aria-hidden="true"></span>`
                             : html`<img src=${a.url} alt="" loading="lazy" decoding="async"/>`}</button>`)}
    ${more ? html`<button type="button" class="pics__tile pics__more" aria-label=${`Open the other ${more}`}
        onClick=${() => openViewer(items, shown.length)}>
        <img src=${items[shown.length].url} alt="" loading="lazy" decoding="async"/><span class="num">+${more}</span></button>` : null}
  </div>`;
}
