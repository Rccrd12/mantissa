// serve/web/settings.js - the Settings dialog, its pages in three groups: General (Appearance; Chat defaults:
// the running model - its context size, also on the Models page's Engine settings, and the port - sampling, thinking,
// shared with other apps; Global instructions; Model tools: the web search, the offline library, MCP), Connections (Use in
// other apps: the OpenAI and Anthropic base URLs, the model's name, the API key and the examples on one page, as in
// v1.1.52; Use on other devices: other devices, their sign-in and a QR code per address) and Mantissa (Usage: the tokens
// the models read and wrote, their speed, the last 30 days; Data and privacy; Help: what to do when something goes wrong,
// help.js; About and updates).  A change applies at once; the two that restart the model (the
// context size, the port) ask first.  Two panels on the ground: the list of pages, each
// with its state on the right (the theme, Custom, the servers, the answers counted, the version), and the open page, its
// title fixed above it; a value the user changed from the model's own carries a coral dot, the default and a way back.
// On a phone the dialog fills the screen and opens on the list of pages; a page has a way back to it.
import {html, useEffect, useRef, useState} from "./preact.js";
import {MOD, api, decimalText, fmt, gb, here, isPhone, modelName, nameOf, remote, store} from "./lib.js";
import {DEFAULTS, LEVELS, P, PENALTIES, PRESETS, PRESET_NAMES, S, confirmDialog, copyText, covering, emit, isBinaryThinking,
        presetOf, presetPatch, chatWidth, resetPrefs, savePrefs, setChatWidth, setTextSize, setTheme, textSize, themeChoice,
        thinkTitles, toast} from "./state.js";
import {confirmPort, loadAccess, loadApp, loadCtxInfo, loadMcp, loadPortInfo, loadShared, loadWebSearch, loadZim,
        reloadWhenBack, runSetup, speculationText,
        budgetError, loadEngines, loadThinkBudget, newerLlama, saveThinkBudget, loadTime, loadUpdate, updateLlama, saveShared, startUpdate, syncShared, webOn, zimOn} from "./server.js";
import {chatInstructions, clearBrowser, pasteAsFile, setPasteAsFile, updateCtxMeter} from "./chats.js";
import {guardOn} from "./guard.js";
import {codeBlock, onCodeClick} from "./md.js";
import {RunningContext, openModelSheet} from "./models.js";
import {pull as pullChats, syncOn} from "./sync.js";
import {TurboButton} from "./turbo.js";
import {canNotify, notifyOn, setNotify} from "./notify.js";
import {previewAuto, setPreviewAuto} from "./preview.js";
import {Gauge, Icon, Kbd, ModelLogo, Seg, Switch, trapTab} from "./ui.js";
import {qrSvg} from "./qr.js";
import {Help} from "./help.js";

const GROUPS = [
  {label: "General", items: [{id: "general", label: "Appearance", icon: "settings"},
                             {id: "chat", label: "Chat defaults", icon: "gauge"},
                             {id: "instr", label: "Global instructions", icon: "edit"},
                             {id: "tools", label: "Model tools", icon: "tool"}]},
  {label: "Connections", items: [{id: "connect", label: "Use in other apps", icon: "link"},
                                 {id: "phone", label: "Use on other devices", icon: "phone"}]},
  {label: "Mantissa", items: [{id: "usage", label: "Usage", icon: "activity"},
                              {id: "data", label: "Data and privacy", icon: "disk"},
                              {id: "help", label: "Help", icon: "help"},
                              {id: "about", label: "About and updates", icon: "info"}]},
];
const PAGES = Object.fromEntries(GROUPS.flatMap((g) => g.items).map((i) => [i.id, i]));
// other names a link or a hash may say: the Model page before the groups (its context size and port are on Chat
// defaults now), and the revamp's API pages (one page again: Use in other apps)
const OLD_IDS = {model: "chat", connection: "connect", openai: "connect", anthropic: "connect", savings: "usage", engines: "about"};
// what the search box finds a page by, besides its name: the settings on it
const FIND = {
  general: "theme dark light system look colours text size font bigger smaller chat width wide narrow show thinking keyboard shortcuts keys",
  chat: "model context size tokens port engine sampling presets thinking no thinking instant recommended exact level temperature top-p top-k " +
        "min-p max tokens seed penalties repetition frequency presence other apps shared api turbo budget compact summary long chats " +
        "unload idle free memory vram ram awake sleep standby long paste pasted file notifications notify alert preview",
  instr: "system prompt instructions new chats built-in formulas math cards",
  connect: "connect your tools api openai anthropic base url address key claude code curl sdk examples",
  phone: "phone mobile iphone android tablet wifi network lan remote tailscale qr code pin password api key sign in home screen https serve " +
         "files folder copies",
  tools: "mcp servers tools web search internet browse fetch pages search service api key tavily brave exa " +
         "offline library zim kiwix wikipedia",
  usage: "usage tokens read written cache speed tok/s answers chats days activity models reset",
  data: "data privacy clear delete chats browser",
  help: "help troubleshooting log problem slow speed crash memory out of memory load language chinese stutter lag bug report issue",
  about: "about version updates gpu cpu ram hardware setup again check folder engines llama.cpp llamacpp backend runtime dense models " +
         "qwen4 moe inkling mistral",
};
const matches = (id, q) => {
  const text = `${PAGES[id].label} ${FIND[id]}`.toLowerCase();
  return q.toLowerCase().split(/\s+/).filter(Boolean).every((w) => text.includes(w));
};

// the chat settings a section holds, and those of them the user changed from the running model's own (DEFAULTS: the
// model's recommended values, its run config's)
const SAMPLING = ["thinking", "temperature", "top_p", "top_k", "min_p"];
const LENGTH = ["max", "seed", ...PENALTIES];
const differs = (k) => {
  const v = P[k], d = DEFAULTS[k];
  return typeof d === "number" && v !== "" && v != null ? Math.abs(+v - d) > 1e-9 : String(v ?? "") !== String(d ?? "");
};
const changed = (keys) => keys.filter(differs);

// a page's state on the list's right: only what this page already knows (nothing rather than a guess)
const THEME_NAMES = {system: "System", dark: "Dark", light: "Light"};
function navState(id) {
  if (id === "general") return THEME_NAMES[themeChoice()] || "";
  if (id === "chat") return changed([...SAMPLING, ...LENGTH]).length ? "Custom" : "Default";
  if (id === "instr") return P.sys_default && (P.system || "").trim() ? "Set" : "None";
  if (id === "tools") {
    const n = (S.mcp.servers || []).length;
    if (webOn()) return "Web";
    if (zimOn()) return "Offline";
    return P.mcp === false ? "Off" : n ? `${n} server${n === 1 ? "" : "s"}` : "";
  }
  if (id === "usage") {
    const n = S.metrics && S.metrics.usage ? S.metrics.usage.tokens : 0;
    return n ? bigfmt(n) : "";
  }
  if (id === "phone") return phoneState();
  if (id === "data") { const n = S.chats.length; return `${fmt(n)} chat${n === 1 ? "" : "s"}`; }
  if (id === "about") return S.health.version ? `v${S.health.version}` : "";
  return "";
}

// a page's line under its title (fixed above the page, with its actions)
const INTRO = {
  general: () => "How Mantissa looks on this computer.",
  chat: () => `How ${nameOf(S.health)} answers. Each model has its own.`,
  instr: () => "Every new chat starts with these. Change one chat's from its ⋯ menu.",
  connect: () => "Use Mantissa from any OpenAI- or Anthropic-compatible app.",
  phone: () => "Open Mantissa on your phone or another computer, at home or away. No cloud in between.",
  tools: () => "Tools the model can use in this page's chat.",
  usage: () => "What your models read and wrote, and how fast.",
  data: () => syncOn() ? `Your chats are in this browser and on ${here("this machine", "your PC")}, for your other devices.`
    : `Your chats stay in this browser. ${here("This machine", "Your PC")} keeps copies of their files, and each answer for a day.`,
  help: () => "Fixes for the usual problems, and how to tell us when none works.",
  about: () => "Mantissa's version, its engines and this PC.",
};

// an inset group of rows: a caption above it (and what the section says on its right), a note under it
const Group = ({cap, extra, note, children, cls = ""}) => html`<section class="set-sec">
  ${cap || extra ? html`<div class="set-cap-row">${cap ? html`<span class="set-cap">${cap}</span>` : html`<span></span>`}${extra}</div>` : null}
  <div class=${`set-group ${cls}`}>${children}</div>${note ? html`<p class="set-foot-note">${note}</p>` : null}</section>`;

// a row: an optional icon tile, its name and a line under it, its control on the right
const Row = ({icon, label, sub, children, htmlFor, cls = ""}) => html`<div class=${`set-row ${cls}`}>
  ${icon ? html`<span class="set-tile" aria-hidden="true"><${Icon} name=${icon} sm/></span>` : null}
  <span class="set-row__text">${htmlFor ? html`<label for=${htmlFor}>${label}</label>` : html`<span class="set-row__label">${label}</span>`}
    ${sub ? html`<span class="set-row__sub">${sub}</span>` : null}</span>
  <span class="set-row__ctl">${children}</span></div>`;

// a few choices drawn as cards, bars ...: a radio group, the arrow keys move the choice (as ui.js' Seg)
function Choices({options, value, onChange, label, cls = "", item}) {
  const keys = (e) => {
    if (!["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    const root = e.currentTarget;
    const i = options.findIndex((o) => o.id === value), d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1;
    onChange(options[i < 0 ? 0 : (i + d + options.length) % options.length].id);
    setTimeout(() => { const b = root.querySelector('[aria-checked="true"]'); if (b) b.focus(); }, 0);
  };
  const none = !options.some((o) => o.id === value);   // (a custom value: the first choice takes the Tab stop)
  return html`<div class=${cls} role="radiogroup" aria-label=${label} onKeyDown=${keys}>
    ${options.map((o, i) => html`<button type="button" role="radio" aria-checked=${String(o.id === value)} title=${o.title}
      tabIndex=${o.id === value || (none && i === 0) ? 0 : -1} onClick=${() => onChange(o.id)}>${item(o, i)}</button>`)}</div>`;
}

// a value changed from the model's own: a coral dot before its name, and a way back to the model's
const Dot = () => html`<i class="set-dot" title="Changed from the model's default"></i>`;
const Undo = ({on, label, onClick}) => html`<button type="button" class=${`icon-btn icon-btn--sm set-undo${on ? " is-on" : ""}`}
  tabIndex=${on ? 0 : -1} aria-hidden=${on ? undefined : "true"} aria-label=${`${label}: back to the model's default`}
  title="Back to the model's default" onClick=${onClick}><${Icon} name="undo" sm/></button>`;
// a section's changes, on its caption's right: "Custom · 2 changes" and Reset (nothing while it is the model's own)
const Custom = ({keys, onReset}) => {
  const n = changed(keys).length;
  return n ? html`<span class="set-custom"><span class="set-custom__text"><i aria-hidden="true"></i>Custom · ${n} change${n === 1 ? "" : "s"}</span>
    <button type="button" class="btn btn--ghost btn--sm set-custom__reset" onClick=${onReset}>Reset</button></span>` : null;
};

// the engines by their INFO engine_kind
const ENGINES = {qwen: "Qwen path", ik2: "Inkling 2", "llama.cpp": "llama.cpp"};

// ------------------------------------------------------------------ General (Appearance)
// the themes as miniatures of the app: a sidebar and a page on the ground, the page's lines and its coral button.  Their
// colours are each theme's own (mantissa.css), whatever the theme on screen; System is half of each
const THEMES = [{id: "system", label: "System", sub: "Follows your computer"}, {id: "dark", label: "Dark", sub: "Grey, easy at night"},
                {id: "light", label: "Light", sub: "White panels"}];
const Mini = ({k, cut}) => html`<span class=${`mini mini--${k}${cut ? " mini--cut" : ""}`}>
  <span class="mini__side"><i></i><i></i></span><span class="mini__page"><i></i><i></i><i class="mini__send"></i></span></span>`;
const Thumb = ({k}) => html`<span class="thumb">${k === "system" ? html`<${Mini} k="dark"/><${Mini} k="light" cut/>` : html`<${Mini} k=${k}/>`}</span>`;
// "Show thinking as it's written", before and after: what a chat shows while the model thinks, and once it answers
// (trace.js: a bar a step, coral the one being written and a tool call)
const Trace = () => html`<span class="tprev__bars"><i style="height:7px"></i><i style="height:12px"></i><i class="is-on" style="height:4px"></i><i style="height:9px"></i>
  <i class="is-on" style="height:11px"></i></span>`;
const ThinkPreview = ({on}) => html`<div class="tprev" aria-hidden="true">
  <div class="tprev__row"><span class="tprev__when">While it thinks</span>
    ${on ? html`<span class="tprev__live">Thinking<b class="num">2.1 s</b><${Trace}/></span>
        <span class="tprev__text">The file has headers: use <code>DictReader</code> and skip the columns that aren't numbers<span class="tprev__caret"></span></span>`
      : html`<span class="tprev__live">Thinking<b class="num">2.1 s</b><${Trace}/></span>
        <span class="tprev__text tprev__text--off">Only its steps show until you click one.</span>`}</div>
  <div class="tprev__row"><span class="tprev__when">Once the answer starts</span>
    <span class="tprev__fold">Thought for 3.9 s<${Icon} name="chevron-right" sm/></span>
    <span class="tprev__text tprev__text--a">The standard library's <code>csv</code> module is enough.</span></div></div>`;
// a shortcut as keycaps, one a key
const Keys = ({k}) => html`<span class="keys">${k.split(" ").map((x) => html`<${Kbd} k=${x}/>`)}</span>`;
const SHORTCUTS = [["In a chat", [["Send", "Enter"], ["New line", "Shift Enter"], ["Stop the answer", "Esc"], ["Paste as plain text", `${MOD} Shift V`]]],
                   ["Anywhere", [["New chat", `${MOD} Shift O`], ["Search chats and settings", `${MOD} K`], ["Settings", `${MOD} ,`],
                                 ["Show or hide the sidebar", `${MOD} Shift S`]]]];
function General() {
  return html`<${Group} cap="Theme" cls="set-group--pad">
      <${Choices} cls="themes" label="Theme" value=${themeChoice()} onChange=${setTheme} options=${THEMES}
        item=${(o) => html`<${Thumb} k=${o.id}/><span class="themes__cap"><span class="themes__radio"></span>
          <span><b>${o.label}</b><span>${o.sub}</span></span></span>`}/><//>
    <${Group}>
    <${Row} icon="type" label="Text size" sub="The text and code in your chats.">
      <${Seg} label="Text size" value=${textSize()} onChange=${setTextSize}
        options=${[{id: "small", label: "Small"}, {id: "normal", label: "Normal"}, {id: "large", label: "Large"}]}/><//>
    ${isPhone() ? null : html`<${Row} icon="width" label="Chat width" sub="How wide messages and the message box are.">
      <${Seg} label="Chat width" value=${chatWidth()} onChange=${setChatWidth}
        options=${[{id: "narrow", label: "Narrow"}, {id: "normal", label: "Normal"}, {id: "wide", label: "Wide"}]}/><//>`}<//>
    <${Group}>
    <${Row} icon="thinking" label="Show thinking as it's written" sub="Folds away when the answer starts.">
      <${Switch} label="Show thinking as it's written" on=${P.show} onChange=${(v) => savePrefs({show: v})}/><//>
    <${ThinkPreview} on=${P.show}/><//>
    ${isPhone() ? null   /* (a phone: Enter is a new line and there are no shortcuts to list) */
      : html`<${Group} cap="Keyboard shortcuts" cls="set-group--keys">
      ${SHORTCUTS.map(([h, rows]) => html`<div class="keys__col"><span class="keys__head">${h}</span>
        ${rows.map(([w, k]) => html`<span class="keys__row"><span>${w}</span><${Keys} k=${k}/></span>`)}</div>`)}<//>`}`;
}

// ------------------------------------------------------------------ the running model and its context size (Chat defaults)
function ModelCtx() {
  const h = S.health, eng = (S.metrics && S.metrics.engine) || {};
  const engine = ENGINES[eng.engine_kind] || eng.engine_kind;
  return html`<${Group} cap="The running model">
    <div class="set-model"><${ModelLogo} model=${h.model} size=${44}/>
      <span class="set-model__text"><b>${nameOf(h)}</b>
        <span class="set-model__id">${[h.model, engine, h.version ? `Mantissa v${h.version}` : ""].filter(Boolean).join(" · ")}</span></span>
      ${S.ctxInfo ? html`<button type="button" class="btn btn--ghost btn--sm set-model__eng"
        title="More engine settings on the Models page."
        onClick=${() => { S.settings = null; openModelSheet("engine"); }}>Engine settings<${Icon} name="chevron-right" sm/></button>` : null}</div>
    <div class=${S.ctxInfo ? "set-block" : ""}><${RunningContext} id="set-ctx"/></div>
    <${Port}/><${IdleUnload}/><${KeepAwake}/><//>`;
}

// ------------------------------------------------------------------ after how long unused the model gives its memory back
// (for every model, kept by the server: serve/server.py set_idle_unload)
const IDLE = [[0, "Never"], [300, "5 min"], [900, "15 min"], [1800, "30 min"], [3600, "1 h"]];
function IdleUnload() {
  const [s, setS] = useState(null);
  useEffect(() => { api("api/idle-unload").then((r) => setS(r.seconds), () => {}); }, []);
  if (s == null) return null;                      // (an engine that can't, or an older server)
  const set = async (n) => {
    try { setS((await api("api/idle-unload", {method: "POST", body: {seconds: n}})).seconds); }
    catch (e) { toast("error", "Not changed", e.message, 6000); }
  };
  // (another time, set in the config by hand: beside the others)
  const options = IDLE.some(([n]) => n === s) ? IDLE : [...IDLE, [s, s < 120 ? `${s} s` : `${Math.round(s / 60)} min`]];
  return html`<${Row} icon="memory" cls="set-row--wrap" label="Free the memory when idle" sub="Your next message loads the model again.">
    <${Seg} label="Free the memory when idle" value=${s} onChange=${set} options=${options.map(([id, label]) => ({id, label}))}/><//>`;
}

// the PC doesn't go to sleep in the middle of an answer (Windows; kept by the server: serve/awake.py)
function KeepAwake() {
  const [on, setOn] = useState(null);
  useEffect(() => { api("api/keep-awake").then((r) => setOn(r.on), () => {}); }, []);
  if (on == null) return null;
  const set = async (v) => {
    try { setOn((await api("api/keep-awake", {method: "POST", body: {on: v}})).on); }
    catch (e) { toast("error", "Not changed", e.message, 6000); }
  };
  return html`<${Row} icon="moon" label="Keep the PC awake while it answers" sub="A long answer isn't cut off by sleep.">
    <${Switch} label="Keep the PC awake while it answers" on=${on} onChange=${set}/><//>`;
}

// the SSD space the long chats may take, so one reopens without being read again (kept by the server: serve/chat_files.py).
// Saved when the slider is let go: less space removes the chats' files over it at once
function ChatSpace() {
  const [r, setR] = useState(null), [gb, setGb] = useState(0);
  const got = (v) => { setR(v); setGb(v.gb); };
  useEffect(() => { api("api/chat-files").then(got, () => {}); }, []);
  if (!r || r.gb == null) return null;             // (an older server)
  const save = async (n) => {
    try { got(await api("api/chat-files", {method: "POST", body: {gb: n}})); }
    catch (e) { setGb(r.gb); toast("error", "Not changed", e.message, 6000); }
  };
  return html`<div class="set-slider" title="For Qwen4 and Mistral 5 Nano. The chat unused for longest makes room first.">
    <label for="set-chat-space" class="set-slider__text"><span class="set-row__label">Disk space for chats</span>
      <span class="set-row__sub">${gb ? `long chats reopen faster${r.used_gb ? `, ${r.used_gb} GB used now` : ""}`
                                      : "long chats are read again when reopened"}</span></label>
    <span class="set-slider__track"><input id="set-chat-space" type="range" class="range set-range" min="0" max=${r.max_gb} step="1" value=${gb}
      style=${`--p:${gb / r.max_gb}`} onInput=${(e) => setGb(+e.target.value)} onChange=${(e) => save(+e.target.value)}/></span>
    <output for="set-chat-space" class="set-slider__val num">${gb ? `${gb} GB` : "off"}</output></div>`;
}

// ------------------------------------------------------------------ the port (with the running model): a restart
function Port() {
  const [port, setPort] = useState("");
  useEffect(() => { if (S.portInfo) setPort(String(S.portInfo.port)); }, [S.portInfo && S.portInfo.port]);
  const pi = S.portInfo, pv = /^\d+$/.test(port.trim()) ? +port.trim() : null;
  const portChanged = pi && pv != null && pv !== pi.port;
  return html`${pi && pi.port && pi.saved ? html`
      <${Row} icon="link" label="Port" htmlFor="set-port" sub="Where this page and the API listen. Changing it restarts Mantissa.">
        <input id="set-port" class="input input--num set-num" inputmode="numeric" value=${port} onInput=${(ev) => setPort(ev.target.value)}/><//>
      ${portChanged ? html`<div class="callout callout--warn">
        <span>${pv < 1024 || pv > 65535 ? "Use a number from 1024 to 65535."
          : pi.restarts ? `Mantissa restarts on port ${pv}, ${loadTime()}. Update your apps' address too.`
                        : `Saved for the next start. Until then it stays on ${pi.port}.`}</span>
        ${pv >= 1024 && pv <= 65535 ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${() => confirmPort(pv)}>Move to ${pv}</button>` : null}
      </div>` : null}` : null}`;
}

// ------------------------------------------------------------------ Thinking budget (the model's run config; applies at once)
function ThinkBudget() {
  const tb = S.thinkBudget, [text, setText] = useState("");
  useEffect(() => { if (tb) setText(String(tb.budget)); }, [tb && tb.budget]);
  if (!tb || !tb.supported) return null;
  const bad = budgetError(text), changed = text.trim() !== String(tb.budget);
  return html`<div class="set-block">
    <label class="field"><span class="field__label">Thinking budget</span>
      <span class="set-row__sub">Max thinking tokens before the answer starts. 0 = no limit.${tb.saved ? "" : " Not saved: this server has no config."}</span>
      <span class="set-row__ctl"><input id="set-think-budget" class="input input--num set-num" inputmode="numeric" value=${text}
        aria-invalid=${changed && bad ? "true" : "false"} aria-label="Thinking budget in tokens"
        onInput=${(e) => setText(e.target.value.replace(/\D/g, ""))}
        onKeyDown=${(e) => { if (e.key === "Enter" && changed && !bad) saveThinkBudget(text); }}/>
      ${changed ? html`<button type="button" class="btn btn--primary btn--sm" disabled=${!!bad} onClick=${() => saveThinkBudget(text)}>Save</button>` : null}</span></label>
    ${changed && bad ? html`<span class="set-row__sub" role="alert">${bad}</span>` : null}</div>`;
}

// ------------------------------------------------------------------ Chat defaults (sampling)
// a change saves at once: a small "Saved" by the page's title says so, then fades (it keeps its room, so nothing moves;
// the status region stays, so a screen reader hears each save)
export const SAVED_MS = 1600;
function useSaved() {
  const [on, setOn] = useState(false), timer = useRef(null);
  useEffect(() => () => clearTimeout(timer.current), []);
  const flash = () => { setOn(true); clearTimeout(timer.current); timer.current = setTimeout(() => setOn(false), SAVED_MS); };
  return [on, flash];
}
const Saved = ({on}) => html`<span class=${`set-saved${on ? " is-on" : ""}`}>
  <span class="set-saved__mark" aria-hidden="true"><${Icon} name="check" sm/>Saved</span>
  <span class="set-saved__say" role="status" aria-live="polite">${on ? "Saved" : ""}</span></span>`;
// the presets' cards (PRESETS, state.js: each model's own, by its developer): what each is for, then its values
const PRESET_CARD = {
  thinking: {sub: "1.0 · top-p 0.95 · top-k 20",
             title: "Qwen's own settings with thinking on, the default"},
  instant: {sub: "0.7 · top-p 0.8 · presence 1.5",
            title: "Qwen's own settings with thinking off"},
  recommended: {sub: "1.0 · top-p 1.0",
                title: "The model's default settings"},
  exact: {sub: "temp 0 · same answer", title: "The same question always gets the same answer"}};
function presetSub(id) {
  const p = PRESETS[id];
  if (id === "recommended" && p) {
    const num = (v) => (Number.isInteger(+v) ? (+v).toFixed(1) : String(v));
    const parts = [num(p.temperature)];
    if (p.top_p != null) parts.push(`top-p ${num(p.top_p)}`);
    if (+p.top_k > 0) parts.push(`top-k ${p.top_k}`);
    if (+p.min_p > 0) parts.push(`min-p ${p.min_p}`);
    return parts.join(" · ");
  }
  return PRESET_CARD[id]?.sub || "";
}
const presetCards = () => Object.keys(PRESETS).map((id) => ({id, label: PRESET_NAMES[id], ...PRESET_CARD[id], sub: presetSub(id)}));
// the thinking level: a switch for on/off models (Gemma 4), bars that rise with effort for multi-level ones, hidden when
// the model does not think
function Thinking({set, reset}) {
  if (LEVELS.length < 2) return null;
  const titles = thinkTitles(), i = LEVELS.findIndex((l) => l.id === P.thinking), cur = LEVELS[i] || LEVELS[0];
  const own = LEVELS.find((l) => l.id === DEFAULTS.thinking), ch = differs("thinking");
  const choose = (id) => {
    set({thinking: id});
    if (S.current && !S.current.messages.length) S.current.thinking = id;   // (the new chat on screen starts there too)
  };
  if (isBinaryThinking()) {
    return html`<div class="set-row">
      <span class="set-row__text"><span class="set-row__label">${ch ? html`<${Dot}/>` : null}Thinking</span>
        <span class="set-row__sub">${ch && own ? `The model's default: ${own.name}. ` : ""}Whether new chats think before answering. Change it per chat in the message box.</span></span>
      <span class="set-row__ctl"><${Undo} on=${ch} label="Thinking" onClick=${() => reset(["thinking"])}/>
        <${Switch} label="Thinking" on=${cur.id === "on"} onChange=${(v) => choose(v ? "on" : "none")}/></span></div>`;
  }
  return html`<div class="set-think">
    <div class="set-think__head"><span class="set-row__text"><span class="set-row__label">${ch ? html`<${Dot}/>` : null}Thinking</span>
      <span class="set-row__sub">${ch && own ? `The model's default: ${own.name}. ` : ""}The level new chats start at. Change it per chat in the message box.</span></span>
      <span class="set-think__now"><${Undo} on=${ch} label="Thinking" onClick=${() => reset(["thinking"])}/>
        <${Gauge} level=${cur.id}/><b>${cur.name}</b><span>${cur.desc}</span></span></div>
    <${Choices} cls="set-meter" label="Thinking" value=${P.thinking} options=${LEVELS.map((l) => ({id: l.id, label: l.name, title: titles[l.id]}))}
      onChange=${choose}
      item=${(o, j) => html`<i class=${`set-meter__bar${j <= i ? " is-lit" : ""}`} style=${`--i:${j}`}></i><span>${o.label}</span>`}/></div>`;
}
// a slider: the track filled to its value, a tick under the model's default, the value in a box; changed from the
// model's own, a coral dot, the default written under its name and a way back
function Slider({r, set, reset}) {
  const id = `set-${r.k}`, ch = differs(r.k), at = (v) => Math.min(1, Math.max(0, (+v - r.min) / (r.max - r.min)));
  return html`<div class=${`set-slider${ch ? " is-changed" : ""}`}>
    <label for=${id} class="set-slider__text"><span class="set-row__label">${ch ? html`<${Dot}/>` : null}${r.label}</span>
      <span class="set-row__sub">${ch ? `the model's default: ${r.fmt(DEFAULTS[r.k])}` : r.hint}</span></label>
    <${Undo} on=${ch} label=${r.label} onClick=${() => reset([r.k])}/>
    <span class="set-slider__track" style=${`--d:${at(DEFAULTS[r.k])}`}>
      <input id=${id} type="range" class="range set-range" min=${r.min} max=${r.max} step=${r.step} value=${P[r.k]} disabled=${r.off}
        style=${`--p:${at(P[r.k])}`} onInput=${(e) => set({[r.k]: +e.target.value})}/>
      <i class="set-slider__def" title="The model's default"></i></span>
    <output for=${id} class="set-slider__val num">${r.fmt(P[r.k])}</output></div>`;
}
function ChatDefaults({flash}) {
  const greedy = +P.temperature === 0, preset = presetOf(P);
  const set = (patch) => { savePrefs(patch); syncShared(); flash(); };
  const reset = (keys) => { resetPrefs(keys); syncShared(); flash(); };   // (the model's own again)
  const sliders = [
    {k: "temperature", label: "Temperature", hint: "0 always picks the likeliest word", min: 0, max: 1.5, step: 0.05,
     fmt: (v) => (+v).toFixed(2)},
    {k: "top_p", label: "Top-p", hint: "keeps the likeliest words", min: 0.05, max: 1, step: 0.05, fmt: (v) => (+v).toFixed(2), off: greedy},
    {k: "top_k", label: "Top-k", hint: "0 is off", min: 0, max: 64, step: 1, fmt: (v) => (+v > 0 ? String(v) : "off"), off: greedy},
    {k: "min_p", label: "Min-p", hint: "drops far less likely words", min: 0, max: 0.5, step: 0.01,
     fmt: (v) => (+v > 0 ? (+v).toFixed(2) : "off"), off: greedy},
  ];
  const share = async (on) => {
    try {
      await saveShared(on);
      toast("success", on ? "Shared with other apps" : "Not shared any more",
            on ? "From their next request." : "");
    } catch (e) { toast("error", "Not saved for other apps", e.message, 6000); }
  };
  const names = {reasoning_effort: "thinking", temperature: "temperature", top_p: "top-p", top_k: "top-k", min_p: "min-p", seed: "seed", max_tokens: "max tokens",
                 repetition_penalty: "repetition penalty", frequency_penalty: "frequency penalty", presence_penalty: "presence penalty",
                 block_cjk: "CJK characters blocked"};
  const sharedNow = S.shared.on && S.shared.now && Object.keys(S.shared.now).length
    ? "Apps get now: " + Object.entries(S.shared.now).map(([k, v]) => `${names[k] || k} ${v}`).join(", ")
    : "Apps get these unless they send their own.";
  const lbl = (k, label) => html`<span class="field__label">${differs(k) ? html`<${Dot}/>` : null}${label}</span>`;
  return html`<${ModelCtx}/>
    <${Group} cap="Sampling" extra=${html`<${Custom} keys=${SAMPLING} onReset=${() => reset(SAMPLING)}/>`}>
    <div class="set-block"><span class="set-row__label">Presets</span>
      <${Choices} cls=${`presets presets--${Object.keys(PRESETS).length}`} label="Presets" value=${preset}
        onChange=${(id) => {
          const patch = presetPatch(id);
          set(patch);
          if (patch.thinking && S.current && !S.current.messages.length) S.current.thinking = patch.thinking;   // (as Thinking's)
        }} options=${presetCards()}
        item=${(o) => html`<b>${o.label}</b><span class="num">${o.sub}</span><i class="presets__pick"></i>`}/></div>
    <${Thinking} set=${set} reset=${reset}/>
    ${sliders.map((r) => html`<${Slider} key=${r.k} r=${r} set=${set} reset=${reset}/>`)}<//>
    <${Group} cap="Length and repeats" extra=${html`<${Custom} keys=${LENGTH} onReset=${() => reset(LENGTH)}/>`}>
    <div class="set-pair">
      <label class="field">${lbl("max", "Max tokens")}
        <input class="input" inputmode="numeric" placeholder="Until done" value=${P.max}
          onInput=${(e) => set({max: e.target.value.replace(/\D/g, "")})}/></label>
      <label class="field">${lbl("seed", "Seed")}
        <input class="input" inputmode="numeric" placeholder="Random" value=${P.seed}
          onInput=${(e) => set({seed: e.target.value.replace(/\D/g, "")})}/></label>
    </div>
    <${ThinkBudget}/>
    <div class="set-block set-block--pens"><span class="set-row__sub">Penalties are off by default. Raise one to curb repetition.</span>
    <div class="set-pair set-pair--3">
      ${[["repetition_penalty", "Repetition", "Off (1.0)"], ["frequency_penalty", "Frequency", "Off (0)"],
         ["presence_penalty", "Presence", "Off (0)"]].map(([k, label, ph]) => html`<label class="field">${lbl(k, label)}
        <input class="input" inputmode="decimal" placeholder=${ph} value=${P[k]} aria-label=${`${label} penalty`}
          onInput=${(e) => set({[k]: decimalText(e.target.value)})}/></label>`)}
    </div></div><//>
    ${S.health && S.health.block_cjk ? html`<${Group} cap="Answers">
    <${Row} icon="chat" label="Block Chinese, Japanese and Korean characters" sub="Chats that use or mention these languages keep them.">
      <${Switch} label="Block Chinese, Japanese and Korean characters" on=${!!P.block_cjk} onChange=${(v) => set({block_cjk: v})}/><//><//>` : null}
    <${Group} cap="While you chat">
    <${Row} icon="panel-right" label="Open the Preview by itself" sub="When the model makes a page or a picture.">
      <${Switch} label="Open the Preview by itself" on=${previewAuto()} onChange=${setPreviewAuto}/><//>
    <${Row} icon="attach" label="Turn long pasted text into a file" sub=${isPhone() ? "Keeps the message box short." : `Keeps the message box short. ${MOD} Shift V pastes it as text.`}>
      <${Switch} label="Turn long pasted text into a file" on=${pasteAsFile()} onChange=${setPasteAsFile}/><//>
    ${canNotify() ? html`<${Row} icon="bell" label="Tell me when an answer is ready" sub="A notification, only while you're in another window.">
      <${Switch} label="Tell me when an answer is ready" on=${notifyOn()} onChange=${setNotify}/><//>` : null}<//>
    <${Group} cap="Long chats">
    <${Row} icon="compact" label="Compact by itself when the context is full" sub="Above 80%, the model continues from a summary of the chat.">
      <${Switch} label="Compact by itself when the context is full" on=${P.auto_compact !== false}
        onChange=${(v) => { savePrefs({auto_compact: v}); flash(); }}/><//>
    <${ChatSpace}/><//>
    <${Group} cap="Other apps">
    <${Row} icon="swap" label="Use these for other apps too" sub=${sharedNow}>
      <${Switch} label="Use these for other apps too" on=${S.shared.on} onChange=${share}/><//><//>`;
}

// ------------------------------------------------------------------ Instructions
function Instructions() {
  const c = S.current;
  return html`<section class="set-sec"><label for="set-instr" class="set-cap">For new chats</label>
    <textarea id="set-instr" class="input input--area" rows="8" placeholder="Answer briefly. Write code in TypeScript."
      value=${P.sys_default ? P.system : ""} onInput=${(e) => {
        savePrefs({system: e.target.value, sys_default: true});
        if (S.current && !S.current.messages.length) { S.current.system = e.target.value; updateCtxMeter(); }   // (the new chat on screen)
      }}></textarea></section>
    ${c && c.messages.length ? html`<${Group}><${Row} icon="chat" label="This chat"
        sub=${c.system && c.system.trim() ? `“${c.system.trim().slice(0, 90)}${c.system.trim().length > 90 ? "…" : ""}”` : "No instructions of its own."}>
      <button type="button" class="btn btn--secondary btn--sm" onClick=${() => chatInstructions(c)}>Edit</button><//><//>` : null}
    <${Group} cap="Built in">
    <${Row} icon="edit" label="Mantissa's instructions" sub="Added to every chat after yours.">
      <${Switch} label="Mantissa's instructions" on=${P.notes !== false} onChange=${(v) => notes({notes: v})}/><//>
    <${Row} icon="chat" label="Formulas" sub="How to write math so it renders.">
      <${Switch} label="Formulas" on=${P.notes !== false && P.notes_math !== false} disabled=${P.notes === false}
        onChange=${(v) => notes({notes_math: v})}/><//>
    <${Row} icon="chat" label="Cards" sub="Quizzes, plots, diagrams and the other cards in answers.">
      <${Switch} label="Cards" on=${P.notes !== false && P.notes_cards !== false} disabled=${P.notes === false}
        onChange=${(v) => notes({notes_cards: v})}/><//>
    <${Row} icon="help" label="Questions" sub="The model can ask you with options to click.">
      <${Switch} label="Questions" on=${P.notes !== false && P.notes_ask !== false} disabled=${P.notes === false}
        onChange=${(v) => notes({notes_ask: v})}/><//>
    <${Row} icon="folder" label="Files" sub="The model can read and change copies of your files.">
      <${Switch} label="Files" on=${P.files !== false} onChange=${(v) => notes({files: v})}/><//>
    <${Row} icon="clipboard-list" label="Work note" sub="In a long job the model notes what must outlast a compacted chat.">
      <${Switch} label="Work note" on=${P.files !== false && P.work_note !== false} disabled=${P.files === false}
        onChange=${(v) => notes({work_note: v})}/><//>
    <${Row} icon="edit" label="Chat names" sub="The model names each chat after its first answer.">
      <${Switch} label="Chat names" on=${P.chat_names !== false} onChange=${(v) => savePrefs({chat_names: v})}/><//><//>`;
}
// (the chat on screen counts them again at once: the context meter)
function notes(patch) {
  savePrefs(patch);
  updateCtxMeter();
}

// ------------------------------------------------------------------ Tools (MCP)
// The MCP servers: each with its state, a switch, and its tools to turn off one by one; Add a server at the bottom, as a
// program, an address or pasted JSON (serve/mcp.py keeps them in mcp.json next to the run config).  Only this PC adds
// or changes one: it starts a program with the user's rights
function Tools() {
  const servers = S.mcp.servers || [];
  const ready = servers.filter((s) => s.status === "ready" || s.status === "stopped");
  return html`${S.health.web_search ? html`<${Group} cap="Web search">
    <${Row} icon="globe" label="Let the model search the web" sub=${`Searches Bing and Wikipedia, and reads the pages from ${here("this machine", "your PC")}.`}>
      <${Switch} label="Let the model search the web" on=${!!P.web_search} onChange=${(v) => savePrefs({web_search: v})}/><//>
    ${P.web_search && S.websearch ? html`<${SearchService}/>` : null}<//>` : null}
    ${S.health.zim && S.zim ? html`<${OfflineLibrary}/>` : null}
    <${Group} cap=${S.health.web_search ? "MCP" : undefined}>
    <${Row} icon="tool" label="Let the model use MCP tools" sub=${`They run on ${here("this machine", "your PC")} with your rights, when the model calls them.`}>
      <${Switch} label="Let the model use MCP tools" on=${P.mcp !== false} onChange=${(v) => savePrefs({mcp: v})}/><//><//>
    <${McpServers} servers=${servers}/>
    <${Group} cap="Safety" note="When it finds some, the internet and MCP tools wait for your click, in Run too.">
    <${Row} icon="shield" label="Look for suspicious text" sub="Finds orders to the model in pages, files and pasted text.">
      <${Switch} label="Look for suspicious text" on=${guardOn()} onChange=${(v) => { savePrefs({guard: v}); updateCtxMeter(); }}/><//><//>`;
}

// arguments as one line: split at spaces, "quoted parts" kept whole (a Windows path with spaces)
const splitArgs = (t) => [...t.matchAll(/"([^"]*)"|(\S+)/g)].map((m) => (m[1] !== undefined ? m[1] : m[2]));
const joinArgs = (a) => (a || []).map((x) => (/\s/.test(x) || x === "" ? `"${x}"` : x)).join(" ");
const pairsText = (o, sep) => Object.entries(o || {}).map(([k, v]) => `${k}${sep}${v == null ? "" : v}`).join("\n");
const pairs = (t, sep) => Object.fromEntries(t.split("\n").map((l) => l.trim()).filter(Boolean).map((l) => {
  const i = l.indexOf(sep);
  return i < 0 ? [l, ""] : [l.slice(0, i).trim(), l.slice(i + 1).trim()];
}));

function McpServers({servers}) {
  const [open, setOpen] = useState(null), [form, setForm] = useState(null), [busy, setBusy] = useState(false);
  const canEdit = !remote && S.mcp.editable !== false;
  const post = async (body, done, failed = "Not saved") => {
    setBusy(true);
    try { S.mcp = await api("api/mcp", {method: "POST", body}); emit(); loadMcp(); if (done) done(); }
    catch (e) { toast("error", failed, e.message); }
    setBusy(false);
  };
  const remove = async (s) => {
    if (!(await confirmDialog(`Remove ${s.name}?`, s.in_config ? "<p>The run config's entry for it comes back.</p>"
      : "<p>The model can no longer use its tools.</p>", "Remove", true))) return;
    post({remove: s.name}, () => setOpen(null));
  };
  const editing = form && form.old;
  if (!servers.length && !form && !canEdit) return html`<p class="set-note">No MCP servers yet. Add them from Mantissa on your PC.</p>`;
  return html`<${Group} cap="Servers">
    ${servers.map((s) => editing === s.name
      ? html`<${McpForm} key=${s.name} old=${s} busy=${busy} onCancel=${() => setForm(null)} onSave=${(b, n) => post(b, () => { setForm(null); setOpen(n); })}/>`
      : html`<${McpServer} key=${s.name} s=${s} open=${open === s.name} busy=${busy} canEdit=${canEdit}
          onOpen=${() => setOpen(open === s.name ? null : s.name)} post=${post}
          onEdit=${() => setForm({old: s.name})} onRemove=${() => remove(s)}/>`)}
    ${form && !editing ? html`<${McpForm} busy=${busy} onCancel=${() => setForm(null)} onSave=${(b, n) => post(b, () => { setForm(null); setOpen(n); })}/>`
      : canEdit && !form ? html`<button type="button" class="mcp-add" onClick=${() => setForm({})}><${Icon} name="plus" sm/>Add a server</button>` : null}<//>`;
}

const MCP_DOT = {ready: "ok", stopped: "ok", starting: "info", failed: "danger", idle: "muted", off: "muted"};
function McpServer({s, open, busy, canEdit, onOpen, post, onEdit, onRemove}) {
  const on = s.tools.filter((t) => t.on !== false).length;
  const state = s.status === "failed" ? "Failed" : s.status === "starting" ? "Starting…" : s.status === "off" ? "Off"
    : s.tools.length ? `${on === s.tools.length ? fmt(on) : `${fmt(on)} of ${fmt(s.tools.length)}`} tool${s.tools.length === 1 ? "" : "s"}` : "";
  return html`<div class=${`mcp-srv${open ? " is-open" : ""}`}>
    <div class="mcp-srv__head">
      <button type="button" class="mcp-srv__open" aria-expanded=${String(open)} onClick=${onOpen}>
        <i class=${`mcp-dot mcp-dot--${MCP_DOT[s.status] || "muted"}`} aria-hidden="true"></i>
        <span class="mcp-srv__name">${s.name}</span>
        <span class=${`mcp-srv__state${s.status === "failed" ? " is-bad" : ""}`}>${state}</span>
        <${Icon} name="chevron-right" sm cls="mcp-srv__chev"/></button>
      <${Switch} label=${`Use ${s.name}`} on=${s.enabled !== false} disabled=${busy} onChange=${(v) => post({enable: s.name, on: v})}/></div>
    ${open ? html`<div class="mcp-srv__body">
      ${s.error ? html`<p class="mcp-srv__error" title=${(s.log || []).join("\n")}>${s.error}</p>` : null}
      ${s.tools.map((t) => html`<div class="mcp-tool" key=${t.tool} title=${t.description || ""}>
        <span>${t.tool}</span>
        <${Switch} label=${`Let the model use ${t.tool}`} on=${t.on !== false} disabled=${busy}
          onChange=${(v) => post({tool: s.name, name: t.tool, on: v})}/></div>`)}
      <div class="mcp-srv__btns">
        ${s.enabled !== false ? html`<button type="button" class="btn btn--ghost btn--sm" disabled=${busy || s.status === "starting"}
          onClick=${() => post({restart: s.name})}>Reconnect</button>` : null}
        ${canEdit ? html`<button type="button" class="btn btn--ghost btn--sm" disabled=${busy} onClick=${onEdit}>Edit</button>` : null}
        ${canEdit && s.source === "app" ? html`<button type="button" class="btn btn--ghost btn--sm mcp-srv__remove" disabled=${busy} onClick=${onRemove}>Remove</button>` : null}
      </div></div>` : null}
  </div>`;
}

// one field for a server: a command line, a web address or the JSON from its instructions
const mcpJson = (t) => { if (!t.trim().startsWith("{")) return null; try { return JSON.parse(t); } catch (e) { return false; } };
function McpForm({old, busy, onCancel, onSave}) {
  const c = (old && old.config) || {};
  const [name, setName] = useState(old ? old.name : "");
  const [what, setWhat] = useState(c.url || [c.command, joinArgs(c.args)].filter(Boolean).join(" "));
  const [vars, setVars] = useState(c.url ? pairsText(c.headers, ": ") : pairsText(c.env, "="));
  const [showVars, setShowVars] = useState(!!vars);
  const box = useRef(null);
  useEffect(() => { const i = box.current && box.current.querySelector("input"); if (i) i.focus(); }, []);
  const j = mcpJson(what), url = /^https?:\/\//i.test(what.trim());
  const block = j && !("command" in j || "url" in j);          // a whole mcpServers block names its own servers
  const ok = j === false ? false : block ? true : !!(name.trim() && what.trim());
  const save = () => {
    if (!ok || busy) return;
    if (j && !old) return onSave({import: what, name: name.trim()}, block ? null : name.trim());
    const [command, ...args] = splitArgs(what.trim());
    const v = vars.trim();
    const entry = j || (url ? {url: what.trim(), ...(v ? {headers: pairs(vars, ":")} : {})}
      : {command, args, ...(c.cwd ? {cwd: c.cwd} : {}), ...(v ? {env: pairs(vars, "=")} : {})});
    onSave({...(old ? {edit: old.name} : {add: true}), name: name.trim(), entry}, name.trim());
  };
  const enter = (e) => { if (e.key === "Enter") save(); if (e.key === "Escape") { e.stopPropagation(); onCancel(); } };
  // Choose a file: this PC's own Open dialog (the server opens it), then the name and the field fill themselves
  const [picking, setPicking] = useState(false);
  const pick = async () => {
    setPicking(true);
    try {
      const r = await api("api/mcp", {method: "POST", body: {pick: true}});
      if (r.picked) { setWhat(/\s/.test(r.picked.path) ? `"${r.picked.path}"` : r.picked.path); if (!name.trim()) setName(r.picked.name); }
    } catch (e) { toast("error", "No file picker", e.message); }
    setPicking(false);
  };
  return html`<div class="mcp-form" ref=${box}>
    <div class="mcp-form__row">
      ${block ? null : html`<input class="input mcp-form__name" type="text" autocomplete="off" spellcheck=${false} aria-label="Name"
        placeholder="Name" value=${name} onInput=${(e) => setName(e.target.value)} onKeyDown=${enter}/>`}
      <input class="input mcp-form__what" type="text" autocomplete="off" spellcheck=${false} aria-label="Command, address or JSON"
        placeholder="C:\\Users\\you\\my-server\\server.py" value=${what}
        onInput=${(e) => setWhat(e.target.value)} onKeyDown=${enter}/>
      ${remote ? null : html`<button type="button" class="btn btn--secondary btn--sm mcp-form__pick" disabled=${picking} onClick=${pick}>
        <${Icon} name="folder" sm/>${picking ? "Choosing…" : "Choose a file"}</button>`}</div>
    ${showVars ? html`<textarea class="input input--area mcp-form__vars" rows="2" spellcheck=${false} aria-label=${url ? "Headers" : "Environment variables"}
        placeholder=${url ? "Authorization: Bearer …" : "GITHUB_TOKEN=…"} value=${vars} onInput=${(e) => setVars(e.target.value)}></textarea>` : null}
    <div class="mcp-form__foot">
      <span class="mcp-form__hint">${j === false ? "This JSON isn't valid yet." : "Choose the file that starts the server, or paste a command."}</span>
      ${showVars || j ? null : html`<button type="button" class="btn btn--ghost btn--sm" onClick=${() => setShowVars(true)}>${url ? "Headers" : "Variables"}</button>`}
      <button type="button" class="btn btn--ghost btn--sm" onClick=${onCancel}>Cancel</button>
      <button type="button" class="btn btn--primary btn--sm" disabled=${!ok || busy} onClick=${save}>${old ? "Save" : "Add"}</button>
    </div></div>`;
}

// the search service with the user's own key that the web search always asks first, the free search staying the last
// resort; its key is kept by the server, in web-search.json
const SERVICES = [{id: "", label: "Free"}, {id: "tavily", label: "Tavily"}, {id: "brave", label: "Brave Search"}, {id: "exa", label: "Exa"}];
function SearchService() {
  const w = S.websearch, [key, setKey] = useState(""), [busy, setBusy] = useState(false);
  const name = (SERVICES.find((o) => o.id === w.service) || SERVICES[0]).label, saved = !!(w.service && w.saved[w.service]);
  const post = async (body, done) => {
    setBusy(true);
    try { S.websearch = await api("api/websearch", {method: "POST", body}); emit(); if (done) done(); }
    catch (e) { toast("error", "Not saved", e.message); }
    setBusy(false);
  };
  return html`<div class="set-block">
    <${Seg} options=${SERVICES} value=${w.service} label="Search service" cls="seg--fill" onChange=${(v) => { setKey(""); post({service: v}); }}/>
    <p class="set-row__sub">${!w.service ? "Less reliable: at times it doesn't work or gives wrong results."
      : saved ? `Searches go to ${name} first, the free search if it fails.` : `Add your ${name} key to use it.`}</p>
    ${w.service ? html`<div class="phone-secret">
      <input class="input input--key" type="password" autocomplete="off" spellcheck="false" aria-label=${`${name} API key`}
        placeholder=${saved ? "Key saved" : "Enter an API key"} value=${key} onInput=${(e) => setKey(e.target.value)}
        onKeyDown=${(e) => { if (e.key === "Enter" && key.trim()) post({key: key.trim()}, () => { setKey(""); toast("success", "Key saved"); }); }}/>
      <button type="button" class="btn btn--primary btn--sm" disabled=${!key.trim() || busy}
        onClick=${() => post({key: key.trim()}, () => { setKey(""); toast("success", "Key saved"); })}>Save</button>
      ${saved ? html`<button type="button" class="btn btn--danger btn--sm" disabled=${busy}
        onClick=${() => post({remove: true}, () => toast("success", "Key removed"))}>Remove</button>` : null}
    </div>` : null}
  </div>`;
}

// the offline library (serve/zim.py): .zim files already on this PC, read where they are; an extra, so the switch shows
// once a file is in it.  Files are added on the PC itself: the path is one on it
function OfflineLibrary() {
  const z = S.zim, [path, setPath] = useState(""), [busy, setBusy] = useState(false);
  const files = z.files || [], found = z.found || [];
  const post = async (body, done, failed = "Not added") => {
    setBusy(body.install ? "install" : true);
    try { S.zim = await api("api/zim", {method: "POST", body}); emit(); updateCtxMeter(); if (done) done(); }
    catch (e) { toast("error", failed, e.message); }
    setBusy(false);
  };
  // libzim is GPL-3.0, so Mantissa doesn't ship it: downloaded from PyPI on this click
  if (!z.available) return html`<${Group} cap="Offline library">
    <${Row} icon="book" label="Search ZIM files offline"
        sub=${remote ? "Install the ZIM reader from Mantissa on your PC." : "Offline Wikipedia and other Kiwix files. Needs the ZIM reader, a 16 MB download."}>
      ${remote ? null : html`<button type="button" class="btn btn--secondary btn--sm" disabled=${!!busy}
        onClick=${() => post({install: true}, () => toast("success", "ZIM reader installed"), "Not installed")}>${busy === "install" ? "Installing…" : "Install"}</button>`}<//><//>`;
  const add = (p) => post({add: p}, () => { setPath(""); toast("success", "File added"); });
  const name = (p) => p.split(/[\\/]/).pop();
  return html`<${Group} cap="Offline library">
    ${files.length ? html`<${Row} icon="book" label="Let the model search ZIM files"
        sub=${webOn() ? "Used when the web can't be reached." : `Offline Wikipedia and other Kiwix files, read from ${here("this machine", "your PC")}.`}>
      <${Switch} label="Let the model search ZIM files" on=${P.zim !== false} onChange=${(v) => { savePrefs({zim: v}); updateCtxMeter(); }}/><//>` : null}
    ${files.map((f) => html`<${Row} key=${f.id} label=${f.title || name(f.path)}
        sub=${f.error ? `Can't be read: ${f.error}.` : `${f.date ? `${f.date} · ` : ""}${fmt(f.articles)} articles · ${f.size >= 2 ** 30 ? `${gb(f.size)} GB` : `${fmt(Math.ceil(f.size / 2 ** 20))} MB`}`}>
      ${remote ? null : html`<button type="button" class="btn btn--secondary btn--sm" disabled=${busy}
        onClick=${() => post({remove: f.id}, () => toast("success", "File removed"))}>Remove</button>`}<//>`)}
    ${remote ? (files.length ? null : html`<p class="set-row__sub set-block">Add .zim files from Mantissa on your PC.</p>`) : html`
      ${found.map((p) => html`<${Row} key=${p} label=${name(p)} sub="Found on this PC.">
        <button type="button" class="btn btn--secondary btn--sm" disabled=${busy} onClick=${() => add(p)}>Add</button><//>`)}
      <div class="set-block">
        <p class="set-row__sub">${files.length ? "Add another .zim file by its path." : "Paste the path of a .zim file from Kiwix to search it offline."}</p>
        <div class="phone-secret phone-secret--path">
          <input class="input" type="text" autocomplete="off" spellcheck="false" aria-label="Path of a .zim file"
            placeholder=${S.app && S.app.system === "windows" ? "C:\\Kiwix\\wikipedia.zim" : "/home/you/wikipedia.zim"} value=${path}
            onInput=${(e) => setPath(e.target.value)} onKeyDown=${(e) => { if (e.key === "Enter" && path.trim()) add(path.trim()); }}/>
          <button type="button" class="btn btn--primary btn--sm" disabled=${!path.trim() || busy} onClick=${() => add(path.trim())}>Add</button>
        </div>
      </div>`}<//>`;
}

// ------------------------------------------------------------------ Use in other apps (as in v1.1.52: both APIs' base URLs,
// the model's name and the API key on one page, then the examples)
function Connect() {
  const base = location.origin, model = S.health.model, key = !!S.health.api_key;
  const [tab, setTab] = useState("claude");
  const [apikey, setKey] = useState(store.get("apikey", ""));
  const auth = key ? "<your API key>" : "mantissa";
  const examples = {
    claude: ["Claude Code", `ANTHROPIC_BASE_URL=${base} ANTHROPIC_AUTH_TOKEN=${auth} claude`],
    openai: ["OpenAI apps and SDKs", `OPENAI_BASE_URL=${base}/v1\nOPENAI_API_KEY=${key ? "<your API key>" : "any-text"}\nmodel: ${model}`],
    curl: ["A first request", `curl ${base}/v1/chat/completions -H "Content-Type: application/json" ${key ? '-H "Authorization: Bearer <your API key>" ' : ""}\\\n  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Hello!"}]}'`],
  };
  const addrs = [["OpenAI base URL", `${base}/v1`], ["Anthropic base URL", base], ["Model name", model]];
  return html`<${Group} cls="set-group--connect">
    ${addrs.map(([k, v]) => html`<div class="addr"><span>${k}</span><code>${v}</code>
      <button type="button" class="icon-btn icon-btn--sm" aria-label=${`Copy the ${k}`} title="Copy" onClick=${() => copyText(v)}><${Icon} name="copy" sm/></button></div>`)}
    <${Row} label="API key" htmlFor="set-key" sub=${key ? "This server needs one. Kept in this browser only." : "Only if the server asks for one. Kept in this browser only."}>
      <input id="set-key" class="input input--key" type="password" autocomplete="off" placeholder="Not needed" value=${apikey}
        onInput=${(e) => { setKey(e.target.value); store.set("apikey", e.target.value.trim()); }}
        onChange=${(e) => (e.target.value.trim() ? toast("success", "API key saved", "Kept in this browser only.") : toast("info", "API key removed"))}/><//><//>
    <${Background}/>
    <${Group}><div class="set-block">
      <div class="tabs" role="tablist" aria-label="Examples">${Object.entries(examples).map(([id, [label]]) => html`
        <button type="button" role="tab" aria-selected=${String(tab === id)} class="tabs__tab" onClick=${() => setTab(id)}>${label}</button>`)}</div>
      <div onClick=${onCodeClick} dangerouslySetInnerHTML=${{__html: codeBlock("bash", examples[tab][1])}}></div>
    </div><//>`;
}

// In the background (Mantissa for Windows' window, serve/server.py set_app_option): the window's close hides it and the
// server keeps serving phones and apps, quit from the icon by the clock; Start with Windows starts it hidden.  Other
// devices reach it only through Use on other devices (its switch and its protection): the address shows once that is on.
function Background() {
  const [a, setA] = useState(null), [busy, setBusy] = useState(false);
  useEffect(() => { api("api/app").then(setA, () => setA(null)); if (!S.access) loadAccess(); }, []);
  if (!a || !a.window) return null;
  const set = async (what, on) => {
    setBusy(true);
    try {
      setA(await api(`api/app/${what}`, {method: "POST", body: {on}}));
      toast("success", what === "background" ? (on ? "Keeps running in the background" : "Stops when the window closes")
                                             : (on ? "Starts with Windows" : "No longer starts with Windows"), "");
    } catch (e) { toast("error", "Not changed", e.message, 6000); }
    setBusy(false);
  };
  const acc = S.access, lan = acc && acc.listen.all ? acc.lan[0] : null;
  const open = !!(acc && acc.listen.all && acc.mode === "none"), local = !acc || acc.local;
  const toPhone = () => { S.settings = "phone"; emit(); };
  return html`<${Group} cap="In the background"
      note=${a.background ? "A loaded model keeps its VRAM and RAM. Unload it on the Models page to free them." : null}>
    <${Row} icon="moon" label="Keep running in the background"
      sub=${!a.background_ok ? "Comes with the next Mantissa update."
        : a.background ? "Closing the window hides it. Quit from the icon by the clock."
        : "Phones and apps keep using it after you close the window."}>
      <${Switch} on=${!!a.background} label="Keep running in the background" disabled=${busy || !a.background_ok || !local}
        onChange=${(on) => set("background", on)}/><//>
    ${a.background && a.autostart != null ? html`<${Row} icon="bolt" label="Start with Windows"
      sub="Starts hidden and loads the model when something asks.">
      <${Switch} on=${!!a.autostart} label="Start with Windows" disabled=${busy || !local} onChange=${(on) => set("autostart", on)}/><//>` : null}
    ${lan ? html`<div class="addr"><span>From other apps</span><code>${lan.url}v1</code>
      <button type="button" class="icon-btn icon-btn--sm" aria-label="Copy the address for other apps" title="Copy" onClick=${() => copyText(`${lan.url}v1`)}><${Icon} name="copy" sm/></button></div>`
      : html`<${Row} icon="wifi" label="Other devices" sub="Turn on Use on other devices to reach it from your Wi-Fi.">
      <button type="button" class="btn btn--secondary btn--sm" onClick=${toPhone}>Use on other devices</button><//>`}
    ${open ? html`<div class="set-block"><div class="callout callout--warn"><${Icon} name="warning" sm/>
      <span>Anyone on your network can use Mantissa. Choose a protection in Use on other devices.</span></div></div>` : null}<//>`;
}

// ------------------------------------------------------------------ Use on other devices (serve/access.py): whether other
// devices reach Mantissa (the server listens on every interface, or on this PC only), what they sign in with, a QR code
// for each address a phone can open (at home: this PC's LAN addresses; anywhere: Tailscale's, its https one first), and
// the steps for Tailscale and the Home screen.  The protection and the address change only on the PC itself (a phone
// signed in with a guessed PIN must not turn it off); a phone signed in sees the page and may sign the others out.
const MODES = [{id: "none", label: "None"}, {id: "pin", label: "PIN"}, {id: "password", label: "Password"}, {id: "apikey", label: "API key"}];
const MODE_SAY = {none: "No protection", pin: "PIN", password: "Password", apikey: "API key"};
const MODE_SUB = {
  none: "Anyone on your Wi-Fi or Tailscale can open it.",
  pin: "4 to 8 digits, once per phone. Not from the internet.",
  password: "At least 8 characters. Works from the internet too.",
  apikey: "Phones sign in once with the key. Works from the internet too.",
};
// the page's state on the list: Off, Home (the LAN), Tailscale (its https address alone), Anywhere (both; "Home +
// Tailscale" left the page's name no room)
export function phoneState(a = S.access) {
  if (!a) return "";
  const ts = a.tailscale && (a.tailscale.serve || (a.listen.all && a.tailscale.ip));
  return a.listen.all ? (ts ? "Anywhere" : "Home") : ts ? "Tailscale" : "Off";
}
// the addresses as cards, the best first: Tailscale's https (it installs as an app), then home, then Tailscale's http
function phoneAddresses(a) {
  const ts = a.tailscale || {}, port = a.listen.port, out = [];
  if (ts.serve) out.push({key: "ts-https", icon: "globe", title: "Anywhere, with Tailscale", tag: "HTTPS · installs as an app", url: ts.serve.url, best: true});
  if (a.listen.all) {
    for (const l of a.lan) out.push({key: l.ip, icon: "home", title: "At home", tag: l.name ? `Same network · ${l.name}` : "Same network", url: l.url});
    if (ts.ip && !ts.serve) out.push({key: "ts", icon: "globe", title: "Anywhere, with Tailscale", tag: ts.name ? ts.ip : "Tailscale address",
                                      url: `http://${ts.name || ts.ip}:${port}/`});
  }
  return out;
}
const QrCard = ({c}) => html`<div class=${`qr-card${c.best ? " is-best" : ""}`}>
  <span class="qr-card__code" dangerouslySetInnerHTML=${{__html: qrSvg(c.url, `QR code: ${c.url}`)}}></span>
  <span class="qr-card__text">
    <span class="qr-card__title"><${Icon} name=${c.icon} sm/>${c.title}</span>
    <span class=${`badge ${c.best ? "badge--ok" : "badge--muted"} qr-card__tag`}><i class="badge__dot"></i>${c.tag}</span>
    <span class="qr-card__url"><code>${c.url}</code>
      <button type="button" class="icon-btn icon-btn--sm" aria-label=${`Copy ${c.url}`} title="Copy" onClick=${() => copyText(c.url)}><${Icon} name="copy" sm/></button></span>
  </span></div>`;
// numbered steps (keycap-like figures)
const Steps = ({items}) => html`<ol class="num-steps">${items.map((s) => html`<li><span>${s}</span></li>`)}</ol>`;
// links the user follows (nothing is loaded from them: the page stays offline)
const TS_LINKS = {download: "https://tailscale.com/download", dns: "https://login.tailscale.com/admin/dns"};
const Ext = ({href, children}) => html`<a href=${href} target="_blank" rel="noopener noreferrer">${children}</a>`;

function Phone() {
  const a = S.access;
  const [pick, setPick] = useState(null), [secret, setSecret] = useState(""), [busy, setBusy] = useState(false), [show, setShow] = useState(false);
  useEffect(() => { if (!a) loadAccess(); }, []);
  if (!a) return html`<p class="set-note">${S.conn === "down" ? "Mantissa can't be reached." : "Reading the access settings…"}</p>`;
  const mode = pick || a.mode, local = a.local, port = a.listen.port, ts = a.tailscale || {};
  const run = async (f, ok) => {
    setBusy(true);
    try { const out = await f(); if (ok) ok(out); } catch (e) { toast("error", "Not changed", e.message, 6000); }
    setBusy(false); loadAccess();
  };
  const listen = (on, restart = false) => run(() => api("api/access/listen", {method: "POST", body: {on, restart}}), (out) => {
    if (out.applied === "restarting") { toast("info", "Starting again", "This page reloads when it's back.", 8000); reloadWhenBack(); }
    else if (out.applied === "now" && on) toast("success", "Your phone can reach Mantissa", a.os === "windows" ? "If Windows asks about Python, allow Private networks." : "Scan a code below.", 7000);
    else if (out.applied === "now") toast("success", "This PC only", "");
  });
  const setMode = async (m) => {
    if (m === "none" && !(await confirmDialog("Use no protection?", "<p>Anyone on your Wi-Fi or Tailscale can then use Mantissa. The internet stays refused.</p>", "Use no protection", true))) return;
    run(() => api("api/access", {method: "POST", body: m === "pin" || m === "password" ? {mode: m, secret} : {mode: m}}), (out) => {
      if (out.key) store.set("apikey", out.key);          // (the key guards this PC's page too: this browser keeps it)
      setPick(null); setSecret("");
      toast("success", m === "none" ? "No protection" : `${MODE_SAY[m]} saved`, m === "none" ? "" : "Other devices sign in again.");
    });
  };
  const newKey = async () => {
    if (!(await confirmDialog("Make a new API key?", "<p>Apps and phones with the old key stop working until they get the new one.</p>", "Make a new key", true))) return;
    run(() => api("api/access/key", {method: "POST", body: {}}), (out) => { store.set("apikey", out.key); setShow(true); toast("success", "New API key", "Copy it into your apps."); });
  };
  const signOut = () => run(() => api("api/access/signout", {method: "POST", body: {}}), (out) =>
    toast("success", out.signed_out ? `${out.signed_out} device${out.signed_out === 1 ? "" : "s"} signed out` : "No other device was signed in"));
  const shareChats = async (on) => {
    if (!on && !(await confirmDialog("Stop sharing the chats?", "<p>Each device keeps the chats it has now. The copy on this PC is deleted.</p>", "Stop sharing", true))) return;
    run(() => api("api/sync/setting", {method: "POST", body: {on}}), () => {
      pullChats();
      toast("success", on ? "Chats shared" : "Chats no longer shared", on ? "Your phone shows them once it's open." : "");
    });
  };
  const okSecret = mode === "pin" ? /^\d{4,8}$/.test(secret) : secret.length >= 8;
  const cards = phoneAddresses(a);
  const pending = a.listen.want != null && a.listen.want !== a.listen.all;
  const key = a.api_key || {}, keyText = key.key ? (show ? key.key : "•".repeat(Math.min(32, key.key.length))) : "";
  const cmd = `tailscale serve --bg ${port}`;
  const winTs = a.os === "windows";
  return html`
    ${local ? null : html`<div class="callout callout--info"><${Icon} name="info" sm/><span>You're on another device. Change these on the PC Mantissa runs on.</span></div>`}
    <${Group} cap="Connection" note=${a.os === "windows" && local ? "If Windows asks about Python, allow Private networks." : null}>
      <${Row} icon="wifi" label="Let your phone reach Mantissa"
        sub=${a.listen.fixed ? `Fixed by --host ${a.listen.host} at start.`
          : a.listen.all ? html`Your Wi-Fi and Tailscale reach it on port <span class="num">${port}</span>.`
          : "Lets your Wi-Fi and Tailscale open it too."}>
        <${Switch} on=${a.listen.all} label="Let your phone reach Mantissa" disabled=${!local || busy || !!a.listen.fixed}
          onChange=${(on) => listen(on)}/><//>
      ${pending ? html`<div class="set-block"><div class="callout callout--warn"><${Icon} name="warning" sm/>
        <span>${a.listen.want ? "Other devices can reach it" : `${here("This PC", "Your PC")} only`} after a restart. ${a.listen.restarts ? `Restarting takes ${loadTime()}.` : "Start Mantissa again to apply it."}</span>
        ${a.listen.restarts && local ? html`<button type="button" class="btn btn--primary btn--sm" disabled=${busy} onClick=${() => listen(a.listen.want, true)}>Start again now</button>` : null}</div></div>` : null}<//>

    <${Group} cap="Chats">
      <${Row} icon="chat" label="Same chats everywhere"
        sub=${a.sync ? "Your other devices show the chats of this PC, and the other way round." : "Shows this PC's chats on your other devices, and theirs here."}>
        <${Switch} on=${!!a.sync} label="Same chats everywhere" disabled=${!local || busy} onChange=${shareChats}/><//>
      ${a.sync && a.mode === "none" ? html`<div class="set-block"><div class="callout callout--warn"><${Icon} name="warning" sm/>
        <span>Phones can't see the chats without a protection. Choose one below.</span></div></div>` : null}<//>

    <${Group} cap="Protection" extra=${html`<span class="set-cap-note">${MODE_SAY[a.mode]}${a.mode === "pin" || a.mode === "password" ? (a.secret[a.mode] ? " · set" : " · not set") : ""}</span>`}
      note=${html`From the internet, only a password or the API key works.`}>
      <div class="set-block">
        <${Seg} options=${MODES.map((o) => ({...o, title: MODE_SUB[o.id]}))} value=${mode} label="Protection" cls="seg--fill"
          onChange=${(m) => { if (local) { setPick(m === a.mode ? null : m); setSecret(""); } }}/>
        <p class="set-row__sub">${MODE_SUB[mode]}</p>
        ${!local ? null : mode === "pin" || mode === "password" ? html`
          <div class="phone-secret">
            <input class=${`input${mode === "pin" ? " input--pin" : ""}`} type="password" autocomplete="new-password" aria-label=${mode === "pin" ? "New PIN" : "New password"}
              placeholder=${a.mode === mode && a.secret[mode] ? `A new ${mode === "pin" ? "PIN" : "password"}` : mode === "pin" ? "4 to 8 digits" : "At least 8 characters"}
              inputmode=${mode === "pin" ? "numeric" : undefined} maxLength=${mode === "pin" ? 8 : 200} value=${secret}
              onInput=${(e) => setSecret(mode === "pin" ? e.target.value.replace(/\D/g, "") : e.target.value)}
              onKeyDown=${(e) => { if (e.key === "Enter" && okSecret) setMode(mode); }}/>
            <button type="button" class="btn btn--primary" disabled=${!okSecret || busy} onClick=${() => setMode(mode)}>
              ${a.mode === mode && a.secret[mode] ? `Change ${mode === "pin" ? "PIN" : "password"}` : `Use this ${mode === "pin" ? "PIN" : "password"}`}</button>
          </div>` : mode !== a.mode ? html`<div class="phone-secret">
            <button type="button" class=${`btn ${mode === "none" ? "btn--danger" : "btn--primary"} btn--sm`} disabled=${busy} onClick=${() => setMode(mode)}>
              ${mode === "none" ? "Use no protection" : key.set ? "Use the API key" : "Make a key and use it"}</button></div>` : null}
        ${a.mode === "none" && !pick && a.listen.all ? html`<div class="callout callout--warn"><${Icon} name="warning" sm/><span>Anyone on your network can use Mantissa. Choose a PIN or a password.</span></div>` : null}
      </div>
      ${key.set && local ? html`<${Row} icon="key" label="API key" cls="set-row--key"
          sub=${key.from === "command line" ? "Set by --api-key or MANTISSA_API_KEY: change it there." : "For apps, this PC's too. Kept in this browser."}>
          <code class="phone-key num">${keyText}</code>
          <button type="button" class="icon-btn icon-btn--sm" aria-label=${show ? "Hide the key" : "Show the key"} title=${show ? "Hide" : "Show"} onClick=${() => setShow(!show)}><${Icon} name=${show ? "eye-off" : "eye"} sm/></button>
          <button type="button" class="icon-btn icon-btn--sm" aria-label="Copy the API key" title="Copy" onClick=${() => copyText(key.key)}><${Icon} name="copy" sm/></button>
          ${key.from === "command line" ? null : html`<button type="button" class="btn btn--secondary btn--sm" disabled=${busy} onClick=${newKey}>New key</button>`}<//>` : null}
      <${Row} icon="phone" label="Signed-in devices"
        sub=${a.sessions ? `${fmt(a.sessions)} device${a.sessions === 1 ? "" : "s"}, until the PIN, password or key changes.` : "None yet. Each device signs in once."}>
        <button type="button" class="btn btn--secondary btn--sm" disabled=${busy || !(a.sessions - (a.signed_in ? 1 : 0))} onClick=${signOut}>
          <${Icon} name="logout" sm/>Sign out ${a.signed_in ? "other devices" : "every device"}</button><//><//>

    <${Group} cap="Files on this PC">
      <${Row} icon="folder" label="Let other devices use this PC's files" cls=${a.mode === "none" ? "set-row--off" : ""}
        sub=${a.mode === "none" ? "Needs a PIN, a password or the API key." :
          a.files.on ? "Chats on other devices can copy them and write changes back." : "Only chats on this PC can copy them."}>
        <${Switch} on=${a.files.on && a.mode !== "none"} label="Let other devices use this PC's files"
          disabled=${!local || busy || a.mode === "none"}
          onChange=${(on) => run(() => api("api/access/files", {method: "POST", body: {on}}))}/><//><//>

    <${Group} cap="Open it on your phone" cls=${cards.length ? "set-group--qr" : ""}
      note=${cards.length ? "Scan a code with the phone's camera. It must be on the same Wi-Fi or Tailscale." : null}>
      ${cards.length ? cards.map((c) => html`<${QrCard} key=${c.key} c=${c}/>`) : html`<div class="phone-empty">
        <${Icon} name="phone"/><span><b>No address for your phone yet</b>
        <span>${a.listen.all ? "No home network found. Connect this PC to your Wi-Fi, or set up Tailscale below." : "Turn on the switch above, or set up Tailscale below."}</span></span></div>`}<//>

    <${Group} cap="Anywhere, with Tailscale" extra=${html`<span class=${`badge ${ts.running ? "badge--ok" : ts.installed ? "badge--warn" : "badge--muted"}`}><i class="badge__dot"></i>
        ${ts.running ? (ts.name ? ts.name.split(".")[0] : "On") : ts.installed ? "Not connected" : `Not found on ${here("this PC", "your PC")}`}</span>`}
      note="Tailscale connects your devices privately, from anywhere.">
      <div class="set-block">
        <${Steps} items=${[
          html`Install Tailscale on ${here("this PC", "your PC")} and sign in: <${Ext} href=${TS_LINKS.download}>tailscale.com/download</${Ext}>.`,
          html`Install it on your phone and sign in with the <b>same account</b>.`,
          ts.serve ? html`Scan the Tailscale code above.`
            : html`Turn on the switch above and scan the code. Better: an HTTPS address.`]}/>
        <div class="phone-https">
          <b>HTTPS with <code>tailscale serve</code></b>
          <span class="set-row__sub">Lets the phone install Mantissa as an app. The switch above can stay off.</span>
          <${Steps} items=${[
            html`In the <${Ext} href=${TS_LINKS.dns}>Tailscale admin console</${Ext}>, under DNS, turn on <b>MagicDNS</b> and <b>HTTPS Certificates</b>.`,
            html`Run this once on ${here("this PC", "your PC")}${winTs ? " (in PowerShell or Terminal)" : ""}:`]}/>
          <div onClick=${onCodeClick} dangerouslySetInnerHTML=${{__html: codeBlock(winTs ? "powershell" : "bash", cmd)}}></div>
          ${ts.serve ? html`<div class=${`callout ${ts.serve.funnel ? "callout--warn" : "callout--ok"}`}><${Icon} name=${ts.serve.funnel ? "warning" : "check"} sm/>
              <span>${ts.serve.funnel ? html`Funnel is on: <code>${ts.serve.url}</code> is open to the internet. Only a password or the API key work there.`
                : html`Served at <code>${ts.serve.url}</code>.`}</span></div>`
            : html`<span class="set-row__sub">${ts.running ? "Not served yet." : "The address appears here once Tailscale runs."}</span>`}
        </div>
      </div><//>

    <${Group} cap="Add it to your Home screen" note="It opens full screen, like an app.">
      <div class="phone-home">
        <div><b><${Icon} name="phone" sm/>iPhone and iPad</b>
          <${Steps} items=${[html`Open the address in <b>Safari</b>.`, html`Tap <b>Share</b>.`, html`Tap <b>Add to Home Screen</b>, then <b>Add</b>.`]}/></div>
        <div><b><${Icon} name="phone" sm/>Android</b>
          <${Steps} items=${[html`Open the address in <b>Chrome</b>.`, html`Tap the <b>⋮</b> menu.`, html`Tap <b>Add to Home screen</b>, then <b>Add</b>.`]}/></div>
      </div><//>`;
}

// ------------------------------------------------------------------ Data
function Data() {
  return html`<${Group}>
    <${Row} icon="trash" label="Clear chats and settings" sub="Deletes this browser's chats and settings, and their files. Models stay.">
      <button type="button" class="btn btn--danger btn--sm" onClick=${clearBrowser}>Clear</button><//><//>`;
}

// ------------------------------------------------------------------ Usage: what the models read and wrote
// (serve/usage.py counts every request's tokens and the engine's clock, per model and per day, across starts)
// a count of tokens as the page says it: 770M, 4.2M, 610K
const bigfmt = (n) => (n >= 1e9 ? `${fmt(n / 1e9, n < 1e10 ? 1 : 0)}B` : n >= 1e6 ? `${fmt(n / 1e6, n < 1e7 ? 1 : 0)}M`
  : n >= 1e3 ? `${fmt(n / 1e3, n < 1e4 ? 1 : 0)}K` : fmt(n));
const rate = (v) => (v == null ? "–" : fmt(v, v < 100 ? 1 : 0));
// a time as a tile says it: 3h 32m, 12m, 40s (the units small)
const busy = (s) => {
  const m = Math.round((s || 0) / 60), u = (x) => html`<small>${x}</small>`;
  return m < 1 ? html`${fmt(Math.round(s || 0))}${u("s")}` : m < 60 ? html`${m}${u("min")}`
    : html`${fmt(Math.floor(m / 60))}${u("h")} ${m % 60}${u("min")}`;
};
const shortDay = (iso, o = {month: "short", day: "numeric"}) => new Date(`${iso}T12:00:00`).toLocaleDateString([], o);
const plural = (n, one, many) => `${fmt(n)} ${n === 1 ? one : many}`;

const Tile = ({k, dot, n, unit, sub}) => html`<div class="use-tile">
  <span class="use-tile__k">${dot ? html`<i class=${dot}></i>` : null}${k}</span>
  <b class="use-tile__n">${n}${unit ? html`<small>${unit}</small>` : null}</b>
  ${sub ? html`<span class="use-tile__s">${sub}</span>` : null}</div>`;

// the last 30 days, a bar per day by the answers given; the day under the pointer (or the keyboard) is named above
function Days({days}) {
  const [on, setOn] = useState(null);
  const max = Math.max(1, ...days.map((d) => d.requests));
  const d = on == null ? null : days[on];
  const say = (x) => `${shortDay(x.date)}: ${plural(x.requests, "answer", "answers")}, read ${bigfmt(x.read)}, wrote ${bigfmt(x.wrote)}`;
  return html`<section class="set-sec"><div class="set-cap-row"><span class="set-cap">Last 30 days</span>
      <span class="set-cap-note use-day" aria-live="polite">${d
        ? html`${shortDay(d.date, {weekday: "short", month: "short", day: "numeric"})} · <b>${plural(d.requests, "answer", "answers")}</b> · read ${bigfmt(d.read)} · wrote ${bigfmt(d.wrote)}`
        : "Answers per day."}</span></div>
    <div class="set-group use-days">
      <div class="use-bars" onPointerLeave=${() => setOn(null)}>
        ${days.map((x, i) => html`<button type="button" key=${x.date} class=${`use-bar${x.requests ? "" : " is-zero"}${on === i ? " is-on" : ""}`}
          aria-label=${say(x)} onPointerEnter=${() => setOn(i)} onFocus=${() => setOn(i)} onBlur=${() => setOn(null)}>
          <i style=${`height:${Math.max(4, (100 * x.requests) / max)}%`}></i></button>`)}
      </div>
      <div class="use-axis" aria-hidden="true"><span>${shortDay(days[0].date)}</span><span>${shortDay(days[Math.floor(days.length / 2)].date)}</span><span>Today</span></div>
    </div></section>`;
}

function Usage() {
  const [r, setR] = useState(null), [err, setErr] = useState("");
  const answers = S.metrics && S.metrics.usage ? S.metrics.usage.requests : null;
  useEffect(() => { api("api/usage").then(setR).catch((e) => setErr(e.message)); }, [answers]);
  const reset = async () => {
    if (!await confirmDialog("Reset the count?", "<p>Every count goes back to zero. This can't be undone.</p>", "Reset", true)) return;
    try { setR(await api("api/usage/reset", {method: "POST", body: {}})); toast("success", "Count reset"); }
    catch (e) { toast("error", "Not reset", e.message, 6000); }
  };
  if (err) return html`<p class="set-note">${err}</p>`;
  if (!r) return html`<p class="set-note">Reading the count…</p>`;
  if (!r.total) return html`<p class="set-note">Nothing to count: no model is running.</p>`;
  const t = r.total, read = t.input + t.cached;
  const since = r.since ? new Date(r.since * 1000).toLocaleDateString([], {month: "short", day: "numeric", year: "numeric"}) : "";
  const chats = S.chats.length;
  const models = r.models.filter((m) => m.requests || m.running);
  return html`
    <section class="set-sec"><div class="set-cap-row"><span class="set-cap">Overview</span>
        ${since ? html`<span class="set-cap-note">Since ${since}.</span>` : null}</div>
      <div class="set-group use-tiles">
        <${Tile} k="Read" dot="is-read" n=${bigfmt(read)} unit="tokens"
          sub=${t.cached ? `${fmt((100 * t.cached) / read)}% from the cache` : "None from the cache yet"}/>
        <${Tile} k="Written" dot="is-wrote" n=${bigfmt(t.output)} unit="tokens"
          sub=${t.requests ? `About ${bigfmt(Math.round(t.output / t.requests))} per answer` : ""}/>
        <${Tile} k="Answers" n=${fmt(t.requests)} sub=${`${plural(chats, "chat", "chats")} in this browser`}/>
        <${Tile} k="Writing speed" n=${rate(t.decode_tok_s)} unit="tok/s" sub="On average"/>
        <${Tile} k="Reading speed" n=${rate(t.prefill_tok_s)} unit="tok/s" sub="New prompt tokens"/>
        <${Tile} k="Time working" n=${busy(t.busy_s)} sub=${r.active_days ? `On ${plural(r.active_days, "day", "days")}` : ""}/>
      </div></section>
    ${t.requests ? html`<${Days} days=${r.days}/>` : html`<p class="set-note">Nothing counted yet. Answers show up here as they finish.</p>`}
    ${models.length ? html`<${Group} cap="By model">${models.map((m) => html`<div class="set-row use-model" key=${m.key}>
        <${ModelLogo} model=${m.model} size=${32}/>
        <span class="set-row__text"><span class="set-row__label">${modelName(m.model)}${m.quant ? ` · ${m.quant}` : ""}</span>
          <span class="set-row__sub">${m.requests ? `${plural(m.requests, "answer", "answers")} · read ${bigfmt(m.input + m.cached)} · wrote ${bigfmt(m.output)}` : "Nothing yet."}</span></span>
        ${m.decode_tok_s != null ? html`<span class="set-row__ctl use-speed"><b>${rate(m.decode_tok_s)} tok/s</b>
          <span>${m.prefill_tok_s != null ? `reads at ${rate(m.prefill_tok_s)}` : "writing"}</span></span>` : null}
      </div>`)}<//>` : null}
    <${Group}><${Row} icon="refresh" label="Reset the count" sub="Every count goes back to zero.">
      <button type="button" class="btn btn--danger btn--sm" onClick=${reset}>Reset</button><//><//>`;
}

// ------------------------------------------------------------------ About and updates
function UpdateCard() {
  const u = S.update, w = S.updateWatch;
  if (!w && (!u || !u.enabled)) return null;
  const latest = (u && u.latest) || {}, state = u && u.state;
  const when = u && u.checked ? new Date(u.checked * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}) : "";
  const notes = latest.url ? html`<a class="btn btn--secondary btn--sm" href=${latest.url} target="_blank" rel="noopener">What's new</a>` : null;
  const again = (label) => html`<button type="button" class="btn btn--secondary btn--sm" onClick=${() => loadUpdate(true)}>${label}</button>`;
  let tone = "", icon = "info", title, text = "", how = "", acts = null;
  if (w || (state && state.state === "updating")) {
    const to = w ? w.to : state.to;
    tone = "accent"; icon = "download";
    title = `Updating to v${to}…`;
    text = w && w.down ? "Restarting, a few minutes. This page reloads when it's back."
                       : "Starts after the current answer.";
  } else if (state && state.state === "failed") {
    tone = "danger"; icon = "error";
    title = "The update did not happen";
    text = state.error || "";
    acts = html`${notes}${u.can_update ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${startUpdate}>Try again</button>` : null}`;
  } else if (u.newer) {
    tone = "accent"; icon = "download";
    title = `Mantissa v${latest.version} is out`;
    text = latest.summary || "";
    if (!u.can_update) how = `Update by hand: ${u.by_hand}. Not from here: ${u.blocker}.`;
    acts = html`${notes}${u.can_update ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${startUpdate}>Update to v${latest.version}</button>` : null}`;
  } else if (u.error) {
    icon = "warning";
    title = "Couldn't check for updates";
    text = `${u.error}. Mantissa v${u.current || "?"} is running.`;
    acts = again("Try again");
  } else if (u.none_published) {
    title = `Mantissa v${u.current || "?"} is running`;
    text = `No release of ${u.none_published} on GitHub yet.`;
    acts = again("Check again");
  } else if (u.latest) {
    tone = "ok"; icon = "check";
    title = "Up to date";
    text = `v${u.current} is the latest.${when ? ` Checked at ${when}.` : ""}`;
    acts = again("Check again");
  } else {
    title = "Checking for updates…";
  }
  return html`<div class=${`update${tone ? ` update--${tone}` : ""}`} aria-live="polite"><${Icon} name=${icon}/>
    <span class="update__text"><b>${title}</b>${text ? html`<span>${text}</span>` : null}${how ? html`<span class="update__how">${how}</span>` : null}</span>
    ${acts ? html`<span class="update__acts">${acts}</span>` : null}</div>`;
}
// "Tesla V100 + Tesla V100" (the server's list) -> "2 × Tesla V100"; mixed cards stay listed
function gpuNames(name, count) {
  const parts = String(name).split(" + ");
  if (parts.length > 1) {   // (each model once, with its count: "NVIDIA GeForce RTX 3090 + 8 × NVIDIA GeForce RTX 5060 Ti")
    const n = new Map();
    for (const p of parts) n.set(p, (n.get(p) || 0) + 1);
    return [...n].map(([p, k]) => (k > 1 ? `${k} × ${p}` : p)).join(" + ");
  }
  return count > 1 ? `${count} × ${name}` : name;
}
function facts() {
  const m = S.metrics || {}, eng = m.engine || {}, hw = m.hardware || {}, st = m.hardware_static || {}, storage = m.storage;
  const ver = eng.mantissa_version || S.health.version;
  const kvPerTok = eng.kv_gb && eng.kv_ctx ? (eng.kv_gb * 1073741824) / eng.kv_ctx : null;
  const k = {int8: "8-bit (INT8)", k8v4: "8-bit keys, 4-bit values", q4_0: "4-bit", nvfp4: "4-bit (NVFP4)", fp16: "16-bit", bf16: "16-bit",
             fp8: "8-bit (FP8)"}[eng.kv] || eng.kv;
  const win = +eng.kv_resident > 0 && +eng.kv_resident < (eng.max_context || Infinity) ? +eng.kv_resident : 0;
  const kv = k ? `${k}${win ? `, ${fmt(win)} positions in VRAM, the rest in pinned RAM` : ", all in VRAM"}` +
    (kvPerTok && !win ? ` (about ${fmt(kvPerTok / 1024)} KB a token, ${fmt(eng.kv_gb, 1)} GB at this size)` : "") : null;
  const gpus = hw.gpus || [];
  const link = (g) => `Gen${g.pcie_gen_max || g.pcie_gen || "?"}${g.pcie_width ? ` x${g.pcie_width}` : ""}`;
  const pcie = gpus.length > 1 ? (gpus.every((g) => link(g) === link(gpus[0])) ? `${link(gpus[0])} on all ${gpus.length} GPUs`
                                  : gpus.map((g) => `GPU ${g.index}: ${link(g)}`).join(" · "))
             : (hw.gpu_pcie_gen_max || hw.gpu_pcie_gen) ? `Gen${hw.gpu_pcie_gen_max || hw.gpu_pcie_gen}${hw.gpu_pcie_width ? ` x${hw.gpu_pcie_width}` : ""}` : null;
  return [
    ["Version", ver ? `Mantissa v${ver}${eng.version ? ` · engine ${eng.version}` : ""}` : null],
    ["Model", eng.model || S.health.model],
    ["Engine", eng.engine_kind ? (ENGINES[eng.engine_kind] || eng.engine_kind) : null],
    ["Context", eng.max_context ? `${fmt(eng.max_context)} tokens` : null],
    ["Trained for", eng.trained_context ? `up to ${fmt(eng.trained_context)} tokens` : null],
    ["KV cache", kv],
    ["Experts", eng.experts ? `${fmt(eng.experts)} routed; room for ${fmt(eng.expert_slots || 0)} in VRAM` +
                 `${eng.ram_slots ? ` and ${fmt(eng.ram_slots)} in RAM` : ""}` +
                 `${+eng.expert_slots + (+eng.ram_slots || 0) >= +eng.experts ? "" : ", the rest read from the SSD"}` : null],
    ["Speculation", speculationText(eng)],
    ["Images", eng.images != null ? (eng.images ? "On" : "Off") : (S.health.images ? "On" : "Off")],
    ["GPU", st.gpu_name ? `${gpuNames(st.gpu_name, gpus.length)}${hw.gpu_mem_total ? ` · ${gb(hw.gpu_mem_total, 0)} GB` : ""}` : "not readable (NVML)"],
    ["PCIe", pcie],
    ["CPU", st.cpu_name ? `${st.cpu_name}${st.threads ? `, ${st.threads} threads` : ""}` : null],
    ["RAM", hw.ram_total ? `${gb(hw.ram_total, 0)} GB` : null],
    ["Model folder", storage ? `${storage.path} · ${gb(storage.free, 0)} GB free of ${gb(storage.total, 0)} GB` : null],
  ].filter((r) => r[1] != null && r[1] !== "");
}
// Mantissa for Windows' window: the setup again and Mantissa's folder (the Start menu has only Mantissa)
function ThisPC() {
  const [a, setA] = useState(null);
  useEffect(() => { api("api/app").then(setA, () => setA(null)); }, []);
  if (!a || !a.window || !(a.setup || a.folder)) return null;
  const folder = async () => {
    try { await api("api/app/folder", {method: "POST", body: {}}); }
    catch (e) { toast("error", "The folder did not open", e.message, 6000); }
  };
  return html`<${Group} cap="This PC">
    ${a.setup ? html`<${Row} icon="refresh" label="Set up again" cls="set-row--wrap"
      sub="Run the first-start setup again.">
      <button type="button" class="btn btn--secondary btn--sm" onClick=${runSetup}>Set up again</button><//>` : null}
    ${a.folder ? html`<${Row} icon="folder" label="Mantissa's folder" cls="set-row--wrap" sub=${a.path}>
      <button type="button" class="btn btn--secondary btn--sm" onClick=${folder}>Open folder</button><//>` : null}<//>`;
}
const About = () => html`<${UpdateCard}/>
    <${Engines}/>
    <${ThisPC}/>
    <${Group} cap="This server"><dl class="facts">${facts().map(([k, v]) => html`<div class="facts__row"><dt>${k}</dt><dd>${v}</dd></div>`)}</dl><//>`;

// ------------------------------------------------------------------ the engines, on About and updates
const Running = () => html`<span class="pill pill--accent"><i class="status__dot"></i>In use</span>`;
function LlamaCard({l}) {
  const st = l.state, busy = st && st.state === "updating", have = l.installed, to = l.latest;
  const when = l.checked ? new Date(l.checked * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}) : "";
  const again = (label) => html`<button type="button" class="btn btn--secondary btn--sm" onClick=${() => loadEngines(true)}>${label}</button>`;
  const install = (label) => html`<button type="button" class="btn btn--primary btn--sm" onClick=${updateLlama}>${label}</button>`;
  const notes = to && to.url ? html`<a class="btn btn--secondary btn--sm" href=${to.url} target="_blank" rel="noopener">What's new</a>` : null;
  let tone = "", icon = "info", title, text = "", acts = null;
  if (busy) {
    tone = "accent"; icon = "download";
    title = st.first ? "Installing llama.cpp…" : `Updating to ${st.to}…`;
    text = st.phase === "installing" ? "The model loads again in a moment."
      : st.total ? `Downloading ${fmt(st.got / 1e6)} of ${fmt(st.total / 1e6)} MB, file ${st.file} of ${st.files}.` : "Downloading…";
  } else if (st && st.state === "failed" && l.newer) {
    tone = "danger"; icon = "error";
    title = "llama.cpp was not updated";
    text = st.error || "";
    acts = html`${notes}${install("Try again")}`;
  } else if (l.newer) {
    tone = "accent"; icon = "download";
    title = `llama.cpp ${to.shown} is out`;
    text = "Your models and chats stay.";
    acts = html`${notes}${install("Update")}`;
  } else if (!l.enabled) {
    title = "Update checks are off";
  } else if (l.error) {
    icon = "warning";
    title = "Couldn't check for updates";
    text = `${l.error}.`;
    acts = again("Try again");
  } else if (to) {
    tone = "ok"; icon = "check";
    title = "Up to date";
    text = when ? `Checked at ${when}.` : "";
    acts = again("Check again");
  } else {
    title = "Checking for updates…";
  }
  return have || busy ? html`<div class=${`update${tone ? ` update--${tone}` : ""}`} aria-live="polite"><${Icon} name=${icon}/>
    <span class="update__text"><b>${title}</b>${text ? html`<span>${text}</span>` : null}</span>
    ${acts ? html`<span class="update__acts">${acts}</span>` : null}</div>` : null;
}
function Engines() {
  const E = S.engines;
  useEffect(() => { loadEngines(); }, []);
  if (!E) return null;
  const l = E.llama;
  return html`<${Group} cap="Engines">
    <${Row} icon="mantissa" label="Mantissa Engine" cls="set-row--wrap" sub="Qwen, Inkling, Mistral and other MoE models">
      ${E.mantissa.running ? html`<${Running}/>` : null}<span class="set-item__state num">v${E.mantissa.version}</span><//>
    <${Row} icon="box" label="llama.cpp" cls="set-row--wrap" sub=${l.unsupported ? `${l.unsupported}.`
      : l.installed ? "Every other model, dense ones too" : "Not installed. It downloads with the first model that needs it."}>
      ${l.running ? html`<${Running}/>` : null}${l.installed ? html`<span class="set-item__state num" title=${`Build ${l.installed.tag}`}>${l.installed.shown}</span>` : null}<//>
    <//>
    <${LlamaCard} l=${l}/>`;
}

// ------------------------------------------------------------------ the dialog
const BODIES = {general: General, chat: ChatDefaults, instr: Instructions, connect: Connect, phone: Phone,
                tools: Tools, usage: Usage, data: Data, help: Help, about: About};
export function SettingsDialog() {
  const box = useRef(null), panel = useRef(null), body = useRef(null);
  const want = OLD_IDS[S.settings] || S.settings;
  const sec = BODIES[want] ? want : "general";
  // a phone: the list of pages first (as opened from the sidebar or Ctrl+,), a page when a link names one
  const [list, setList] = useState(() => isPhone() && (!S.settings || S.settings === "general"));
  const [q, setQ] = useState("");
  const [saved, flashSaved] = useSaved();
  useEffect(() => {
    loadShared(); loadMcp(); loadCtxInfo(); loadPortInfo(); loadThinkBudget(); loadUpdate(); loadAccess(); loadWebSearch(); loadZim(); loadApp();
    const ret = document.activeElement;
    // the keyboard starts on the dialog itself, not on the page picked: a ring there would only repeat its fill and
    // notch (Tab goes on to the search, then the pages)
    setTimeout(() => { if (box.current) box.current.focus({preventScroll: true}); }, 0);
    return () => { if (ret && ret.focus && document.contains(ret)) ret.focus(); };
  }, []);
  useEffect(() => { for (const r of [body, panel]) if (r.current) r.current.scrollTop = 0; }, [sec, list]);
  const close = () => { S.settings = null; emit(); };
  const pick = (id) => {
    const phone = list;
    S.settings = id; setList(false); emit();
    if (phone) setTimeout(() => box.current && box.current.focus({preventScroll: true}), 0);   // (a phone: the list goes; Tab starts over)
  };
  const keys = (e) => {
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape" && !e.defaultPrevented) { e.stopPropagation(); close(); }
  };
  const found = GROUPS.map((g) => ({...g, items: g.items.filter((s) => !q.trim() || matches(s.id, q))})).filter((g) => g.items.length);
  const search = (e) => {
    if (e.key === "Enter" && found.length) { e.preventDefault(); pick(found[0].items[0].id); }
    else if (e.key === "Escape" && q) { e.preventDefault(); e.stopPropagation(); setQ(""); }
  };
  const Body = BODIES[sec], page = PAGES[sec];
  const newer = S.update && S.update.newer && !S.updateWatch && S.update.latest;
  const llama = newerLlama();
  const acts = sec === "chat" ? html`<${Saved} on=${saved}/><${TurboButton}/>` : null;
  const closeBtn = (cls) => html`<button type="button" class=${`icon-btn set-close ${cls}`} aria-label="Close" onClick=${close}><${Icon} name="close"/></button>`;
  return html`<div ref=${covering} class="dialog-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) close(); }}>
    <div ref=${box} tabIndex="-1" class=${`dialog settings${list ? " is-list" : ""}`} role="dialog" aria-modal="true" aria-labelledby="settings-title" onKeyDown=${keys}>
      <nav class="set-nav" aria-label="Settings sections">
        <div class="set-nav__top"><h2 id="settings-title">Settings</h2>${closeBtn("set-close--list")}</div>
        <label class="set-search"><${Icon} name="search" sm/><input type="search" placeholder="Search settings" aria-label="Search settings"
          autocomplete="off" spellcheck="false" value=${q} onInput=${(e) => setQ(e.target.value)} onKeyDown=${search}/></label>
        ${found.map((g) => html`<span class="set-nav__group">${g.label}</span>
          <div class="set-nav__items">${g.items.map((s) => {
            const state = navState(s.id), cur = s.id === sec && !list;
            return html`<button type="button" class="set-item" aria-current=${cur ? "page" : undefined} onClick=${() => pick(s.id)}>
              <span class="set-item__tile" aria-hidden="true"><${Icon} name=${s.icon} sm/></span><span class="set-item__label">${s.label}</span>
              ${s.id === "about" && newer ? html`<span class="set-item__new" title="A new version is available"><i></i>v${S.update.latest.version}</span>`
                : s.id === "about" && llama ? html`<span class="set-item__new" title="A new version of llama.cpp is available"><i></i>llama.cpp</span>`
                : state ? html`<span class="set-item__state num">${state}</span>` : null}
              <${Icon} name="chevron-right" sm cls="set-item__chev"/></button>`;
          })}</div>`)}
        ${found.length ? null : html`<p class="set-nav__none">No setting matches “${q.trim()}”.</p>`}
      </nav>
      <section class="set-panel" ref=${panel}>
        <div class="set-ptop"><button type="button" class="set-back" onClick=${() => setList(true)}>
            <${Icon} name="chevron-right" sm/><span>Settings</span></button>
          <b class="set-ptop__title" aria-hidden="true">${page.label}</b>${closeBtn("set-close--page")}</div>
        <header class="set-phead"><div class="set-phead__text"><h3>${page.label}</h3><p class="set-intro">${INTRO[sec]()}</p></div>
          <div class="set-phead__acts">${acts}${closeBtn("set-close--desk")}</div></header>
        <div class="set-body" ref=${body}><div class="set-page"><${Body} flash=${flashSaved}/></div></div>
      </section>
    </div></div>`;
}
