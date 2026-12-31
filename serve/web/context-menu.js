// serve/web/context-menu.js - Mantissa's own right-click menu, in place of the browser's: what it offers depends on what
// was clicked.  A text box: Cut, Copy, Paste, Select all.  Elsewhere, from the most precise part out: the text selected
// (Copy, Quote in the message), a link, a picture, a file the model made (Open, Show in folder), a code block, a message
// (Copy, Edit, Regenerate), an error (Try again), a file attached, a chat or a folder in the sidebar (the same items as
// its ⋯ menu), a model's row (its own ⋯ menu), and on empty space the app's own (New chat, Search, the sidebar, Settings,
// Reload).  Shift + right click still opens the browser's menu (Inspect), and a touch screen keeps its own long press.
//
// The menu never takes the keyboard's focus: a text box keeps its caret and its selection, so Cut and Paste act where the
// right click was.  The arrow keys and Enter move in it all the same (listened to on the window while it is open).
import {html, useEffect, useLayoutEffect, useRef, useState} from "./preact.js";
import {MOD, api, isPhone, remote} from "./lib.js";
import {S, copyText, emit, toast} from "./state.js";
import {chatById, deleteFolder, editMessage, focusInput, newChat, newFolder, regenerateAt, renameFolder, toggleFolder,
        updateCtxMeter} from "./chats.js";
import {ChatMenuItems, openSettings, setSide} from "./sidebar.js";
import {MenuItem, MenuSep} from "./ui.js";
import {shownText} from "./choices-core.js";
import {quoted} from "./reply.js";

const EDGE = 8;           // the room kept from the window's edges
let showMenu = null;      // the host's setter (one host, in app.js)

// ------------------------------------------------------------------ what was clicked
const FIELD_TYPES = /^(text|search|url|email|tel|password|number)$/;
function textField(el) {
  const f = el.closest("textarea, input");
  if (!f || f.disabled) return null;
  return f.tagName === "TEXTAREA" || FIELD_TYPES.test(f.type || "text") ? f : null;
}
function fieldSel(f) {
  try { return f.selectionEnd > f.selectionStart; } catch (e) { return false; }   // (number boxes have no selection)
}
const msgOf = (id) => {
  const ms = S.current.messages, i = ms.findIndex((m) => String(m.id) === String(id));
  return i < 0 ? null : {m: ms[i], i};
};
const kbd = (k) => (isPhone() ? undefined : k);
// the text selected, when the right click is on it (as the browser's own menu: a click elsewhere leaves it out)
function onSelection(x, y) {
  const s = getSelection();
  const text = s && s.rangeCount ? String(s).trim() : "";
  if (!text) return "";
  const near = (r) => x >= r.left - 4 && x <= r.right + 4 && y >= r.top - 4 && y <= r.bottom + 4;
  return [...s.getRangeAt(0).getClientRects()].some(near) ? text : "";
}

// the icons only this menu uses, added to the page's sprite (lib.js' inlineSprite) the first time it opens.
// Lucide v1.93.0 (ISC licence, lucide.dev; its notice: LICENSE.lucide.txt): scissors, clipboard-paste, text-select, text-quote.
const ICONS = {
  "cut": '<circle cx="6" cy="6" r="3"/><path d="M8.12 8.12 12 12"/><path d="M20 4 8.12 15.88"/><circle cx="6" cy="18" r="3"/><path d="M14.8 14.8 20 20"/>',
  "paste": '<path d="M12 14h8"/><path d="M16 4h2a2 2 0 0 1 2 2v2.37"/><path d="m17 17 3-3-3-3"/><path d="M8 4H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-.37"/><rect x="8" y="2" width="8" height="4" rx="1"/>',
  "select-all": '<path d="M14 21h1"/><path d="M14 3h1"/><path d="M19 3a2 2 0 0 1 2 2"/><path d="M21 14v1"/><path d="M21 19a2 2 0 0 1-2 2"/><path d="M21 9v1"/><path d="M3 14v1"/><path d="M3 9v1"/><path d="M5 21a2 2 0 0 1-2-2"/><path d="M5 3a2 2 0 0 0-2 2"/><path d="M7 12h10"/><path d="M7 16h6"/><path d="M7 8h8"/><path d="M9 21h1"/><path d="M9 3h1"/>',
  "quote": '<path d="M17 5H3"/><path d="M21 12H8"/><path d="M21 19H8"/><path d="M3 12v7"/>',
};
function addIcons() {
  const sprite = document.querySelector("#mt-sprite svg");
  if (!sprite || sprite.querySelector("#i-cut")) return;
  sprite.insertAdjacentHTML("beforeend", Object.entries(ICONS).map(([id, body]) => `<symbol id="i-${id}" viewBox="0 0 24 24"><g fill="none" ` +
    `stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" style="stroke-width:var(--st-icon-stroke,1.75)">${body}</g></symbol>`).join(""));
}

// the menu's sections for a right click at `t`, each a function of close() returning its items (null: nothing there)
function sectionsFor(t, x, y) {
  const field = textField(t);
  if (field) return [textBoxItems(field)];
  const out = [];
  const sel = onSelection(x, y);
  if (sel) out.push(selectionItems(sel));
  const a = t.closest("a[href]");
  if (a && !/^(#|javascript:)/i.test(a.getAttribute("href") || "")) out.push(linkItems(a));
  const img = t.closest("img");
  if (img && img.src && t.closest(".prose, .you__files, .preview")) out.push(imageItems(img));
  const made = t.closest('[data-a="made-open"][data-made]');
  if (made) out.push(madeItems(made));
  const more = t.closest('[data-a="made-more"]');
  if (more) out.push(group(item("folder", more.getAttribute("aria-expanded") === "true" ? "Show fewer files" : "Show every file", () => more.click())));
  const copyBox = t.closest(".copy[data-copy]");
  if (copyBox) out.push(copyBoxItems(copyBox));
  const err = t.closest(".msg-error");
  if (err) out.push(errorItems(err));
  const card = t.closest(".file-card");
  if (card) out.push(attachmentItems(card));
  const code = t.closest(".code");
  if (code && code.querySelector("pre")) out.push(codeItems(code));
  const answer = t.closest(".answer[data-id]"), you = t.closest(".you[data-id]");
  if (answer) { const x = msgOf(answer.dataset.id); if (x) out.push(answerItems(x.m, answer)); }
  if (you) { const x = msgOf(you.dataset.id); if (x) out.push(userItems(x.m, x.i)); }
  const row = t.closest(".row[data-chat]");
  if (row) { const c = chatById(row.dataset.chat); if (c) out.push((close) => html`<${ChatMenuItems} c=${c} close=${close}/>`); }
  const folder = t.closest(".row[data-folder]");
  if (folder) { const f = S.folders.find((x) => String(x.id) === folder.dataset.folder); if (f) out.push(folderItems(f)); }
  if (out.length) return out;
  // empty space: in a dialog (Settings, a confirmation) nothing; in the sidebar its own; elsewhere the app's
  if (t.closest('.dialog, .dialog-scrim, [role="dialog"]:not(.side)')) return [];
  if (t.closest(".side")) return [sidebarItems()];
  return [appItems(), group(reloadItem())];
}

// a model's row on the Models page: its own ⋯ menu (Engine settings, Details, Storage, Delete) opens at its button
function modelRowMenu(t) {
  if (S.view !== "models") return null;
  for (let el = t, k = 0; el && el !== document.body && k < 6; el = el.parentElement, k++) {
    if (el.closest('button, a, input, [role="menu"]')) continue;
    const b = el.querySelectorAll(".mdl-more");
    if (b.length === 1) return b[0];
    if (b.length > 1) return null;
  }
  return null;
}

// the chat an answer belongs to (the open one first: an incognito chat is in no list)
function chatOfAnswer(el) {
  const a = el.closest(".answer[data-id]");
  if (!a) return null;
  return [S.current, ...S.chats].find((c) => c && c.messages.some((m) => String(m.id) === a.dataset.id)) || null;
}

// an item: closes the menu first, then runs (a dialog it opens then gets the keyboard)
const item = (icon, label, run, more = {}) => (close) => html`<${MenuItem} icon=${icon} label=${label} kbd=${more.kbd}
  danger=${more.danger} disabled=${more.disabled} checked=${more.checked} sub=${more.sub} onClick=${() => { close(); run(); }}/>`;
const group = (...items) => (close) => items.filter(Boolean).map((f) => f(close));

function textBoxItems(f) {
  const has = fieldSel(f), empty = !f.value, ro = f.readOnly;
  const exec = (cmd) => () => { f.focus(); document.execCommand(cmd); };
  const paste = async () => {
    f.focus();
    let text = null;
    try { text = await navigator.clipboard.readText(); } catch (e) { /* not allowed here */ }
    if (text == null) { toast("info", `Press ${MOD}+V to paste`); return; }
    f.focus();
    // (as typed: the box's own onInput runs, and Ctrl+Z takes it back)
    if (!document.execCommand("insertText", false, text)) f.setRangeText(text, f.selectionStart, f.selectionEnd, "end");
  };
  return group(
    !ro && item("cut", "Cut", exec("cut"), {kbd: kbd(`${MOD} X`), disabled: !has}),
    item("copy", "Copy", exec("copy"), {kbd: kbd(`${MOD} C`), disabled: !has}),
    !ro && item("paste", "Paste", paste, {kbd: kbd(`${MOD} V`)}),
    item("select-all", "Select all", () => { f.focus(); f.select(); }, {kbd: kbd(`${MOD} A`), disabled: empty}),
  );
}

function selectionItems(text) {
  const at = getSelection().getRangeAt(0).commonAncestorContainer, inCode = !!(at.closest ? at : at.parentElement).closest("pre");
  const quote = () => {
    S.draft = `${S.draft ? `${S.draft.replace(/\s+$/, "")}\n\n` : ""}${quoted(text, inCode)}\n\n`;
    if (S.view !== "chat") S.view = "chat";
    emit();
    updateCtxMeter();
    focusInput();
  };
  return group(
    item("copy", "Copy", () => copyText(text), {kbd: kbd(`${MOD} C`)}),
    S.view === "chat" && !S.settings && item("quote", "Quote in the message", quote),
  );
}

function linkItems(a) {
  const href = a.href;
  return group(
    item("external", "Open link", () => a.click()),
    item("link", "Copy link", () => copyText(href)),
  );
}

async function copyImage(img) {
  try {
    const blob = await new Promise((ok, no) => {
      const c = document.createElement("canvas");
      c.width = img.naturalWidth; c.height = img.naturalHeight;
      c.getContext("2d").drawImage(img, 0, 0);
      c.toBlob((b) => (b ? ok(b) : no(new Error("empty"))), "image/png");
    });
    await navigator.clipboard.write([new ClipboardItem({"image/png": blob})]);
    toast("success", "Picture copied", "", 1800);
  } catch (e) {
    toast("warn", "The picture can't be copied here", "Save it instead.");
  }
}
function imageItems(img) {
  const save = () => {
    const a = document.createElement("a");
    a.href = img.src;
    a.download = (img.alt && img.alt !== "picture" ? img.alt : "mantissa-picture").replace(/[\\/:*?"<>|]+/g, "-");
    a.click();
  };
  return group(
    item("copy", "Copy picture", () => copyImage(img)),
    item("download", "Save picture", save),
  );
}

// a file the model made in the chat's folder (its card under the answer): the card's own click opens it
function madeItems(card) {
  const name = card.dataset.made, chat = chatOfAnswer(card);
  const reveal = async () => {
    try { await api("api/files/reveal", {method: "POST", body: {chat: chat.id, path: name}}); }
    catch (e) { toast("error", "Can't open the folder", e.message); }
  };
  // in its program on this PC (a script in an editor, never run); the card's own viewer where that can't be
  const launch = async () => {
    try { await api("api/files/launch", {method: "POST", body: {chat: chat.id, path: name}}); }
    catch (e) { card.click(); if (e.status !== 404) toast("info", "Shown in Mantissa instead", e.message); }
  };
  const near = !remote && chat;
  return group(
    near && item("external", "Open the file", launch),
    item("eye", near ? "Preview" : "Open the file", () => card.click()),
    near && item("folder", "Show in folder", reveal),
    item("copy", "Copy the name", () => copyText(name)),
  );
}
// a copy the model changed: its differences, and writing it over the original (its own buttons)
function copyBoxItems(box) {
  const diff = box.querySelector('[data-a="copy-diff"]'), put = box.querySelector('[data-a="copy-put"]');
  return group(
    diff && item("eye", diff.textContent.trim() || "Show changes", () => diff.click()),
    put && !put.disabled && item("swap", "Write it over the original", () => put.click()),
  );
}
function errorItems(box) {
  const retry = box.querySelector('[data-a="retry"]'), copy = box.querySelector('[data-a="copy-error"]');
  return group(
    retry && item("refresh", "Try again", () => retry.click()),
    copy && item("copy", "Copy error", () => copy.click()),
  );
}
// a file attached to the message box, before it is sent
function attachmentItems(card) {
  const x = card.querySelector(".file-card__x"), back = card.querySelector('.file-card__open[title="Put it in the box"]');
  return group(back && item("type", "Put it in the box", () => back.click()), x && item("trash", "Remove", () => x.click(), {danger: true}));
}

// a code block: its own buttons do the work (the same feedback: Copied, the Download toast, the preview)
function codeItems(block) {
  const btn = (sel) => block.querySelector(sel);
  const press = (sel) => () => { const b = btn(sel); if (b) b.click(); };
  const code = () => block.querySelector("pre code, pre").textContent;
  const lang = (block.dataset.lang || "").trim();
  return group(
    item("copy", lang ? `Copy the ${lang} code` : "Copy the code", btn("[data-code-copy]") ? press("[data-code-copy]") : () => copyText(code())),
    btn("[data-code-download]") && item("download", "Download", press("[data-code-download]")),
    btn("[data-code-wrap]") && item("wrap", "Wrap long lines", press("[data-code-wrap]"), {checked: block.classList.contains("is-wrapped")}),
    btn("[data-code-preview]") && item("eye", "Preview", press("[data-code-preview]")),
  );
}

function answerItems(m, el) {
  const regen = el.querySelector("[data-a=regen]");
  return group(
    m.text && item("copy", "Copy the answer", () => copyText(shownText(m.text).trim())),
    regen && !regen.hidden && item("refresh", "Regenerate", () => regenerateAt(m)),
  );
}
function userItems(m, i) {
  return group(
    m.text && item("copy", "Copy the message", () => copyText(m.text)),
    item("edit", "Edit and send again", () => editMessage(i), {disabled: !!S.busy}),
  );
}

function folderItems(f) {
  const open = !!S.folderOpen[f.id];
  return group(
    item(open ? "folder-minus" : "folder", open ? "Close" : "Open", () => toggleFolder(f.id)),
    item("edit", "Rename", () => renameFolder(f)),
    item("trash", "Delete folder", () => deleteFolder(f), {danger: true}),
  );
}

function sidebarItems() {
  return group(
    item("new-chat", "New chat", newChat, {kbd: kbd(`${MOD} ⇧ O`)}),
    item("folder-plus", "New folder", () => newFolder()),
    item("search", "Search chats", () => { S.search = true; emit(); }, {kbd: kbd(`${MOD} K`)}),
  );
}
function appItems() {
  const side = !isPhone();
  return group(
    item("new-chat", "New chat", newChat, {kbd: kbd(`${MOD} ⇧ O`)}),
    item("search", "Search chats", () => { S.search = true; emit(); }, {kbd: kbd(`${MOD} K`)}),
    side && item("panel-left", S.sideOpen ? "Hide the sidebar" : "Show the sidebar", () => setSide(!S.sideOpen), {kbd: kbd(`${MOD} ⇧ S`)}),
    item("settings", "Settings", () => openSettings(), {kbd: kbd(`${MOD} ,`)}),
  );
}
const reloadItem = () => item("refresh", "Reload", () => location.reload(), {kbd: kbd("F5")});

// ------------------------------------------------------------------ opening it
function onContextMenu(e) {
  if (e.shiftKey || e.defaultPrevented) return;                 // Shift: the browser's own menu
  if (e.pointerType === "touch" || (e.sourceCapabilities && e.sourceCapabilities.firesTouchEvents)) return;
  const t = e.target instanceof Element ? e.target : e.target && e.target.parentElement;
  if (!t || !showMenu) return;
  if (t.closest(".ctx-menu")) { e.preventDefault(); return; }
  if (t.closest("iframe, video")) return;                       // (a preview, a video: their own)
  e.preventDefault();
  const rowMenu = modelRowMenu(t);
  if (rowMenu) { showMenu(null); rowMenu.click(); return; }
  const sections = sectionsFor(t, e.clientX, e.clientY).filter(Boolean);
  addIcons();
  showMenu(sections.length ? {x: e.clientX, y: e.clientY, sections, key: Date.now()} : null);
}
document.addEventListener("contextmenu", onContextMenu);

export function ContextMenuHost() {
  const [m, setM] = useState(null);
  const ref = useRef(null);
  const active = useRef(-1);
  showMenu = setM;
  const close = () => setM(null);
  // placed at the pointer, below and right of it, flipped where there is no room
  useLayoutEffect(() => {
    if (!m || !ref.current) return;
    const el = ref.current, w = el.offsetWidth, h = el.offsetHeight;
    let left = m.x + w > innerWidth - EDGE ? m.x - w : m.x;
    let top = m.y + h > innerHeight - EDGE ? m.y - h : m.y;
    left = Math.max(EDGE, Math.min(left, innerWidth - w - EDGE));
    top = Math.max(EDGE, Math.min(top, innerHeight - h - EDGE));
    el.style.left = `${Math.round(left)}px`;
    el.style.top = `${Math.round(top)}px`;
    el.style.visibility = "";
    el.classList.toggle("menu--up", top < m.y);
    active.current = -1;
  }, [m]);
  useEffect(() => {
    if (!m) return;
    const items = () => (ref.current ? [...ref.current.querySelectorAll('[role^="menuitem"]:not([disabled])')] : []);
    const mark = (i) => {
      active.current = i;
      items().forEach((b, k) => b.classList.toggle("is-active", k === i));
    };
    const key = (e) => {
      const list = items(), n = list.length;
      if (!n && e.key !== "Escape") return;
      if (e.key === "Escape") close();
      else if (e.key === "ArrowDown") mark(active.current < 0 ? 0 : (active.current + 1) % n);
      else if (e.key === "ArrowUp") mark(active.current < 0 ? n - 1 : (active.current - 1 + n) % n);
      else if (e.key === "Home") mark(0);
      else if (e.key === "End") mark(n - 1);
      else if (e.key === "Enter" || e.key === " ") { if (active.current < 0) return; list[active.current].click(); }
      else if (e.key === "Tab") close();
      else return;
      if (e.key !== "Tab") { e.preventDefault(); e.stopPropagation(); }
    };
    const down = (e) => { if (ref.current && !ref.current.contains(e.target)) close(); };
    const move = (e) => { const b = e.target.closest && e.target.closest('[role^="menuitem"]'); if (b) mark(items().indexOf(b)); };
    const t = setTimeout(() => document.addEventListener("pointerdown", down, true), 0);
    document.addEventListener("keydown", key, true);
    addEventListener("blur", close);
    addEventListener("resize", close);
    addEventListener("scroll", close, true);
    const el = ref.current;
    el.addEventListener("pointermove", move);
    return () => {
      clearTimeout(t);
      document.removeEventListener("pointerdown", down, true);
      document.removeEventListener("keydown", key, true);
      removeEventListener("blur", close);
      removeEventListener("resize", close);
      removeEventListener("scroll", close, true);
      el.removeEventListener("pointermove", move);
    };
  }, [m]);
  if (!m) return null;
  const parts = [];
  m.sections.forEach((s, i) => {
    const out = s(close);
    if (out == null || (Array.isArray(out) && !out.length)) return;
    if (parts.length) parts.push(html`<${MenuSep} key=${`sep${i}`}/>`);
    parts.push(out);
  });
  if (!parts.length) return null;
  // (a press inside keeps the focus where it was: the text box Cut and Paste act on)
  return html`<div ref=${ref} key=${m.key} role="menu" aria-label="Context menu" class="menu ctx-menu"
    style="left:0;top:0;visibility:hidden" onMouseDown=${(e) => e.preventDefault()}>${parts}</div>`;
}
