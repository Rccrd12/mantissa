// serve/web/app.js - the Mantissa web app: the chat, the Monitor and Settings, built with Preact + htm (web/preact.js,
// local: the page needs nothing from the network).  The state lives in state.js; the server's side in server.js; the chats
// in chats.js.
import {html, render, useEffect, useRef, useState} from "./preact.js";
import {inlineSprite, isPhone} from "./lib.js";
import {S, applyScheme, applyTextSize, applyTheme, applyWidth, closeDialog, emit, takePlace, toast, useStore} from "./state.js";
import {announceEngines, announceUpdate, loadEngines, loadHealth, loadMcp, loadUpdate, loadZim, poll, whenHealth} from "./server.js";
import {startSync} from "./sync.js";
import "./read-ahead.js";
import {cancelEdit, chatById, chatView, focusInput, loadChats, newChat, newChatObj, openChat, resumePending, stopAnswer,
        takeBack, updateCtxMeter} from "./chats.js";
import {DialogHost, Toasts, trapTab} from "./ui.js";
import {UpdateCard} from "./update-card.js";
import {TuneCard} from "./tune-card.js";
import {ContextMenuHost} from "./context-menu.js";
import {Rail, SearchDialog, Sidebar, openSettings, setSide, showView} from "./sidebar.js";
import {ChatPage} from "./chat-view.js";
import {loadTurbo} from "./turbo.js";
import {installTips} from "./tip.js";
import {SettingsDialog} from "./settings.js";
import {MonitorPage} from "./monitor.js";
import {PreviewPane, noteOpen, previewOpen} from "./preview.js";
import {WorkNotePane} from "./worknote.js";
import {ModelsPage} from "./models.js";
import {BenchmarkPage} from "./benchmark.js";
import {notifyClicked} from "./notify.js";

applyTheme();
applyScheme();
applyTextSize();
applyWidth();

function App() {
  useStore();
  const phone = isPhone();
  useEffect(() => {
    // the address follows the view: #monitor, #models, #benchmark, #help, #settings (an old #about opens Settings' About)
    const want = S.view !== "chat" ? `#${S.view}` : S.settings === "help" ? "#help"
      : S.settings ? "#settings" : "";
    if (location.hash !== want) history.replaceState(null, "", want || location.pathname + location.search);
  });
  const page = S.view === "monitor" ? html`<${MonitorPage}/>` : S.view === "models" ? html`<${ModelsPage}/>`
    : S.view === "benchmark" ? html`<${BenchmarkPage}/>` : html`<${ChatPage}/>`;
  const preview = S.view === "chat" && previewOpen(), note = S.view === "chat" && noteOpen();
  return html`<div class=${`shell${preview || note ? " shell--pv" : ""}`}>
    ${phone ? html`<${PhonePush} page=${page}/>` : S.sideOpen ? html`<${Sidebar}/>` : html`<${Rail}/>`}
    ${phone ? null : page}
    ${preview ? html`<${PreviewPane}/>` : note ? html`<${WorkNotePane}/>` : null}
    ${S.settings ? html`<${SettingsDialog}/>` : null}
    ${S.search ? html`<${SearchDialog}/>` : null}
    <${UpdateCard}/>
    <${TuneCard}/>
    <${DialogHost}/>
    <${Toasts}/>
    <${ContextMenuHost}/>
  </div>`;
}

// a phone: the chats slide in from the left and push the page over (as ChatGPT's app), its edge left in view, dimmed; a
// tap there, a swipe to the left, Escape or × closes them.  Both stay in the page, so they slide back as well.
function PhonePush({page}) {
  const open = !!S.drawer;
  const [drag, setDrag] = useState(0);
  const touch = useRef(null);
  const close = () => { S.drawer = false; emit(); };
  const start = (e) => {
    touch.current = open && e.touches.length === 1 ? {x: e.touches[0].clientX, y: e.touches[0].clientY, on: false} : null;
  };
  const move = (e) => {
    const t = touch.current;
    if (!t) return;
    const dx = e.touches[0].clientX - t.x, dy = e.touches[0].clientY - t.y;
    if (!t.on) {
      if (Math.abs(dy) > 10 && Math.abs(dy) > Math.abs(dx)) { touch.current = null; return; }   // (a scroll)
      if (dx > -10) return;
      t.on = true;
    }
    setDrag(Math.min(0, dx));
  };
  const end = () => {
    const t = touch.current;
    touch.current = null;
    if (!t || !t.on) return;
    if (drag < -70) close();
    setDrag(0);
  };
  return html`<div class=${`push${open ? " is-open" : ""}${drag ? " is-drag" : ""}`} style=${drag ? `--push-drag:${drag}px` : ""}
      onTouchStart=${start} onTouchMove=${move} onTouchEnd=${end} onTouchCancel=${end}>
    <${Sidebar} drawer open=${open}/>
    <div class="push__main" inert=${open}>${page}</div>
    <button type="button" class="push__dim" tabindex="-1" aria-hidden="true" onClick=${close}></button>
  </div>`;
}

// ------------------------------------------------------------------ the keyboard
document.addEventListener("keydown", (e) => {
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.shiftKey && (e.key === "O" || e.key === "o")) { e.preventDefault(); newChat(); return; }
  if (mod && !e.shiftKey && (e.key === "k" || e.key === "K")) { e.preventDefault(); S.search = !S.search; emit(); return; }
  if (mod && e.key === ",") { e.preventDefault(); if (S.settings) S.settings = null; else openSettings(); emit(); return; }
  if (mod && e.shiftKey && (e.key === "S" || e.key === "s") && !isPhone()) { e.preventDefault(); setSide(!S.sideOpen); return; }
  if (e.key === "Tab" && S.drawer) { const d = document.querySelector(".side--drawer"); if (d) trapTab(e, d); return; }
  if (e.key !== "Escape" || e.defaultPrevented) return;
  // (menus, popovers and dialogs with the keyboard inside them close themselves first; this is Escape anywhere else)
  if (S.dialog) { closeDialog(); return; }
  if (S.search) { S.search = false; emit(); return; }
  if (S.settings) { S.settings = null; emit(); return; }
  if (S.drawer) { S.drawer = false; emit(); return; }
  if (S.editIndex != null) { cancelEdit(); return; }
  if (S.busy && S.busy.chat === S.current && S.view === "chat") stopAnswer();
  else if (S.view === "chat") takeBack();          // (a question waiting for another chat's answer)
});

// a phone turned into a tablet (or a window resized past the breakpoint) gets the other layout
let wasPhone = isPhone();
addEventListener("resize", () => { if (isPhone() !== wasPhone) { wasPhone = isPhone(); S.drawer = false; emit(); } });

// the phone's keyboard: the page fits the part of the screen above it.  (iOS Safari keeps the page as tall as the
// screen behind the keyboard and scrolls it, so the message box floated over a gap; the visual viewport is what shows)
const vv = window.visualViewport;
if (vv) {
  const root = document.documentElement;
  let frame = 0;
  const fit = () => {
    frame = 0;
    const a = document.activeElement;
    const typing = !!a && (a.isContentEditable || /^(TEXTAREA|INPUT|SELECT)$/.test(a.tagName));
    // (the screen's height too: on the Home screen the page itself shrinks above the keyboard, so only the screen
    //  says the keyboard is there - and the home indicator's room under the box is then a gap)
    const kb = typing && isPhone() && Math.max(root.clientHeight, screen.height) - vv.height > 200;
    root.classList.toggle("kb-open", kb);
    if (kb) {
      // (Safari scrolls the page up to show the box, and the page went up with it, the gap now above the keyboard:
      //  the page stays at its top, the box already sits on the keyboard)
      if (scrollX || scrollY) scrollTo(0, 0);
      root.style.setProperty("--vv-h", `${Math.round(vv.height)}px`);
      root.style.setProperty("--vv-top", `${Math.round(vv.offsetTop)}px`);
    } else {
      root.style.removeProperty("--vv-h");
      root.style.removeProperty("--vv-top");
    }
  };
  const ask = () => { if (!frame) frame = requestAnimationFrame(fit); };
  vv.addEventListener("resize", ask);
  vv.addEventListener("scroll", ask);
  addEventListener("focusin", ask);
  addEventListener("focusout", ask);
  addEventListener("scroll", () => { if (root.classList.contains("kb-open")) ask(); }, {passive: true});
}

// the address: #monitor, #models, #benchmark, #settings, #help, #about
const PAGES = ["monitor", "models", "benchmark"];
function route() {
  const h = location.hash.slice(1);
  if (PAGES.includes(h)) showView(h);
  else if (h === "settings" || h === "about" || h === "help") {
    S.view = PAGES.includes(S.view) ? S.view : "chat";
    openSettings(h === "settings" ? "general" : h);
  }
  else if (!h && PAGES.includes(S.view)) showView("chat");
}
addEventListener("hashchange", route);

// ------------------------------------------------------------------ start
// /?q=... a new chat with the question in the box (a shortcut): never sent by itself - a link from any site could
// otherwise make the model read this PC's files (Files is on by default) without a click
const startQuestion = new URLSearchParams(location.search).get("q");
if (startQuestion) history.replaceState(null, "", location.pathname + location.hash);
// the app always opens on the home: a #models, #monitor or #settings the window kept from the last time (a model
// switch restarts the server and the page with its address) is dropped, so a model not loaded yet no longer opens Models
// (after a restart this page asked for it goes back where it was instead: state.js reloadHere)
if (location.hash) history.replaceState(null, "", location.pathname + location.search);
const place = takePlace();
if (place) S.view = place.view;
S.current = newChatObj();
await inlineSprite();
render(html`<${App}/>`, document.getElementById("app"));
installTips();
if (!place) route();
whenHealth(() => updateCtxMeter());
if (place && place.settings) openSettings(place.settings);
loadChats().then(() => {
  const c = place && place.chat && !S.current.messages.length ? chatById(place.chat) : null;
  if (c) { openChat(c); S.view = place.view; emit(); }
  if (S.view === "chat" && !S.settings) focusInput(); startSync(); return loadHealth(); }).then(loadMcp).then(() => {
  loadZim();                                       // (the offline library, when the server has one)
  loadTurbo();                                     // (the Turbo button: on or off)
  loadUpdate().then((u) => announceUpdate(u));      // (Settings' dot, and the update card in the corner, when a new version is out)
  const engines = () => loadEngines().then(announceEngines);   // (the same for llama.cpp, the second engine)
  engines();
  setInterval(engines, 6 * 3600 * 1000);
  resumePending(true);
  if (startQuestion) {
    if (S.current.messages.length) openChat(newChatObj());
    S.draft = startQuestion;
    S.pasted = [startQuestion];                    // (a link's words, not the user's: guard.js)
    emit();
    updateCtxMeter();
    focusInput();
  }
});
poll();
window.mantissa = {S, chatView};   // for a look from the browser's console
// Mantissa for Windows' window (packaging/windows/app) calls this once a file the page saved is in Downloads: said here,
// in place of WebView2's own bubble.  `show`: the window's own link for Show in folder, which it runs, not loads.
window.mantissaApp = {
  downloaded(name, show) {
    toast("success", "Saved to Downloads", name, 6000, {label: "Show in folder", run: () => { location.href = show; }});
  },
  notifyClicked(tag) {
    notifyClicked(tag);
  },
};
