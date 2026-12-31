// serve/web/commands.js - what Ctrl K finds besides the chats (sidebar.js SearchDialog): the settings, each by its name,
// and the things to do.  A setting opens its page, its row in sight and lit for a moment.
import {isPhone} from "./lib.js";
import {LEVELS, P, S, applyTheme, emit, savePrefs, setTheme, themeChoice} from "./state.js";
import {canCompact, chatInstructions, compactChat, exportChat, focusInput, newChat, newFolder, pinChat, renameChat, setIncognito, setThinking,
        thinkingOf, updateCtxMeter} from "./chats.js";
import {loadApp, loadThinkBudget, loadUpdate, zimReady} from "./server.js";
import {MS, loadModels, loadOrUnload, openModelSheet, tuneRunning} from "./models.js";
import {canNotify} from "./notify.js";
import {noteOpen, previewOpen, togglePreview} from "./preview.js";
import {canNote, toggleNote} from "./worknote.js";
import {openSettings, setSide, showView} from "./sidebar.js";
import {setTurbo} from "./turbo.js";

// [its name on the page, the page, its icon, other words that find it, when it is there, the heading it is under when the
// page doesn't name it]
const PAGES = {general: "Appearance", chat: "Chat defaults", instr: "Global instructions", tools: "Model tools", connect: "Use in other apps",
               phone: "Use on other devices", usage: "Usage", data: "Data and privacy", help: "Help", about: "About and updates"};
const SETTINGS = [
  ["Theme", "general", "sun", "dark light colours look night"],
  ["Text size", "general", "type", "font bigger smaller large"],
  ["Chat width", "general", "width", "wide narrow answers column", () => !isPhone()],
  ["Show thinking as it's written", "general", "thinking", "reasoning"],
  ["Keyboard shortcuts", "general", "keyboard", "keys", () => !isPhone()],
  ["Context size", "chat", "layers", "tokens length memory max"],
  ["Free the memory when idle", "chat", "memory", "unload vram ram"],
  ["Keep the PC awake while it answers", "chat", "moon", "sleep standby", () => !S.access || S.access.os === "windows"],
  ["Port", "chat", "link", "address"],
  ["Presets", "chat", "gauge", "sampling exact"],
  ["Thinking", "chat", "thinking", "level effort reasoning"],
  ["Temperature", "chat", "gauge", "sampling random"],
  ["Top-p", "chat", "gauge", "sampling"], ["Top-k", "chat", "gauge", "sampling"], ["Min-p", "chat", "gauge", "sampling"],
  ["Max tokens", "chat", "gauge", "length limit"], ["Seed", "chat", "gauge", "random repeat"],
  ["Thinking budget", "chat", "thinking", "limit tokens", () => !!(S.thinkBudget && S.thinkBudget.supported)],
  ["Repetition", "chat", "gauge", "penalty repeat frequency presence"],
  ["Block Chinese, Japanese and Korean characters", "chat", "chat", "language cjk", () => S.health.block_cjk],
  ["Compact by itself when the context is full", "chat", "compact", "summary long chats"],
  ["Disk space for chats", "chat", "memory", "ssd save long faster gb"],
  ["Open the Preview by itself", "chat", "panel-right", "page html"],
  ["Turn long pasted text into a file", "chat", "attach", "paste clipboard attachment"],
  ["Tell me when an answer is ready", "chat", "bell", "notifications notify alert", () => canNotify()],
  ["Use these for other apps too", "chat", "swap", "share api"],
  ["Mantissa's instructions", "instr", "edit", "system prompt built-in"],
  ["Chat names", "instr", "chat", "titles automatic"],
  ["Files", "instr", "folder", "copies folder"],
  ["Work note", "instr", "clipboard-list", "long jobs goal done failed compact memory"],
  ["Let the model search the web", "tools", "globe", "internet browse"],
  ["Search service", "tools", "search", "tavily brave exa web key", null, "Web search"],
  ["Offline library", "tools", "book", "zim kiwix wikipedia"],
  ["MCP servers", "tools", "tool", "tools connect", null, "Servers"],
  ["API key", "connect", "key", "openai anthropic apps"],
  ["Keep running in the background", "connect", "moon", "close window tray", () => !!(S.app && S.app.window)],
  ["Protection", "phone", "lock", "pin password sign in"],
  ["Let your phone reach Mantissa", "phone", "wifi", "wi-fi network tailscale qr"],
  ["Same chats everywhere", "phone", "chat", "sync"],
  ["Clear chats and settings", "data", "trash", "delete reset"],
  ["llama.cpp", "about", "box", "engine engines version update"],
  ["Copy a report", "help", "report", "bug issue troubleshooting log"],
];
// (the engine's own, on the Models page: which there are depends on the model)
const ENGINE = [["Low memory", "memory", "ram"], ["VRAM kept free", "gpu", "memory reserve"], ["Experts in RAM", "memory", "cache"],
                ["Expert cache", "experts", "vram memory"], ["Drafting", "bolt", "speed mtp dflash"], ["KV cache", "layers", "memory quantization"],
                ["Images", "image", "vision pictures"], ["Tune for this PC", "bolt", "speed faster measure"]];

// the row of a setting just opened: in sight, and lit for a moment (some rows come once the server has answered)
const ROWS = ".set-row__label, .set-row__text label, .field__label, .set-cap, .ctx-slider__label, .mdl-field__name > span";
function show(label) {
  const from = Date.now();
  let tab = 0;
  const look = () => {
    const dialog = [...document.querySelectorAll(".dialog")].pop();
    const at = dialog && [...dialog.querySelectorAll(ROWS)].find((e) => e.textContent.trim() === label);
    if (!at) {
      // (an engine setting may be on another of the engine's tabs)
      const tabs = dialog ? [...dialog.querySelectorAll('[aria-label="Engine settings"] [role=tab]')] : [];
      if (tab < tabs.length) tabs[tab++].click();
      else if (tabs.length) { tabs[0].click(); return; }
      if (Date.now() - from < 2500) setTimeout(look, 60);
      return;
    }
    const row = at.closest(".set-row, .set-slider, .ctx-slider, .field, .set-think, .mdl-field") || at.closest(".set-block") || at;
    row.scrollIntoView({block: "center"});
    row.classList.add("is-found");
    // (rows that come once the server has answered push it away: in sight again)
    for (const ms of [250, 700]) setTimeout(() => {
      const r = row.getBoundingClientRect(), b = dialog.getBoundingClientRect();
      if (r.top < b.top || r.bottom > b.bottom) row.scrollIntoView({block: "center"});
    }, ms);
    setTimeout(() => row.classList.remove("is-found"), 1800);
  };
  setTimeout(look, 30);
}

function actions() {
  const c = S.current, here = S.view === "chat" && c.messages.length > 0, live = (S.metrics && S.metrics.live) || {};
  const theme = themeChoice(), level = thinkingOf();
  return [
    ["New chat", "Start from an empty page.", "new-chat", "", newChat],
    c.incognito || c.messages.length ? ["New incognito chat", "Deleted when you leave it.", "incognito", "private", () => { newChat(); setIncognito(S.current, true); }]
      : ["Make this chat incognito", "Deleted when you leave it.", "incognito", "private new", () => { S.view = "chat"; setIncognito(c, true); focusInput(); }],
    ["New folder", "Keep chats together.", "folder-plus", "", () => newFolder()],
    here && ["Rename this chat", "Give it a name of your own.", "edit", "title", () => renameChat(c)],
    here && [c.pinned ? "Unpin this chat" : "Pin this chat", c.pinned ? "Back in the list by day." : "Always at the top of the list.", c.pinned ? "pin-off" : "pin", "", () => pinChat(c, !c.pinned)],
    here && ["Export this chat", "A Markdown file.", "download", "save download", () => exportChat(c)],
    here && canCompact(c) && ["Compact this chat", "The model continues from a summary.", "compact", "summary context", () => compactChat(c)],
    S.view === "chat" && ["Instructions for this chat", "The model reads them first.", "notebook-pen", "system prompt", () => chatInstructions(c)],
    here && !isPhone() && [previewOpen() ? "Hide the Preview" : "Show the Preview", "Pages and pictures beside the chat.", "panel-right", "", togglePreview],
    here && canNote(c) && [noteOpen() ? "Hide the work note" : "Show the work note", "What the model keeps of a long job.", "clipboard-list", "goal done failed memory", toggleNote],
    ...LEVELS.filter((l) => l.id !== level).map((l) => [`Set thinking to ${l.name}`, "For this chat.", "thinking", "level reasoning effort", () => setThinking(l.id)]),
    ["Switch model", "Open Models.", "swap", "change download", () => showView("models")],
    live.state === "unloaded" ? ["Load the model", "Ready for your next message.", "play", "memory", () => power("load")]
      : ["Unload the model", "Gives its memory back now.", "stop", "memory free vram ram", () => power("unload")],
    ["Tune for this PC", "Measures the fastest settings.", "bolt", "speed", () => tuneRunning()],
    ["Open Benchmark", "What this model does in one second.", "clock", "speed measure tokens test", () => showView("benchmark")],
    S.turbo && !S.turbo.unavailable && [`Turn Turbo ${S.turbo.on ? "off" : "on"}`, "The fastest answers, for code.", "bolt", "speed", () => setTurbo(!S.turbo.on)],
    ["Open Monitor", "Speed, GPU and memory.", "activity", "usage hardware", () => showView("monitor")],
    ["Open Settings", "Every setting, by page.", "settings", "preferences options", () => openSettings()],
    S.health.web_search && [`Turn web search ${P.web_search ? "off" : "on"}`, P.web_search ? "The model answers from what it knows." : "The model can look things up.", "globe", "internet",
      () => { savePrefs({web_search: !P.web_search}); updateCtxMeter(); }],
    zimReady() && [`Turn the offline library ${P.zim === false ? "on" : "off"}`, "Wikipedia and other ZIM files.", "book", "zim", () => { savePrefs({zim: P.zim === false}); updateCtxMeter(); }],
    ...[["dark", "moon"], ["light", "sun"]].filter(([t]) => t !== theme).map(([t, icon]) => [`Use the ${t} theme`, "Changes at once.", icon, "look colours night", () => { setTheme(t); applyTheme(); }]),
    !isPhone() && [S.sideOpen ? "Hide the sidebar" : "Show the sidebar", "More room for the chat.", "panel-left", "", () => setSide(!S.sideOpen)],
    ["Check for updates", "Open About and updates.", "refresh", "version new", () => { openSettings("about"); loadUpdate(true); }],
  ].filter(Boolean).map(([label, sub, icon, words, run]) => ({group: "Actions", key: `a-${label}`, icon, label, sub, words, run}));
}
async function power(op) {
  if (!MS.data) await loadModels();
  await loadOrUnload(op);
  emit();
}
const settings = () => [
  ...SETTINGS.filter((s) => !s[4] || s[4]()).map(([label, page, icon, words, , at]) => ({group: "Settings", key: `s-${label}`, icon, label, sub: PAGES[page], words,
    run: () => { openSettings(page); show(at || label); }})),
  ...ENGINE.map(([label, icon, words]) => ({group: "Settings", key: `e-${label}`, icon, label, sub: "Models, Engine settings", words: `engine ${words}`,
    run: () => { openModelSheet("engine"); show(label); }})),
  ...Object.entries(PAGES).map(([id, label]) => ({group: "Settings", key: `p-${id}`, icon: "settings", label, sub: "Settings", words: "", run: () => openSettings(id)})),
];

// what only some PCs and models have, asked for when the search opens
export const knowSettings = () => { loadApp(); if (!S.thinkBudget) loadThinkBudget(); };

// every word typed must begin one of theirs.  named: found by their name, the settings then the actions; others: by the
// words that go with them
const plain = (t) => t.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
export function findCommands(q) {
  const words = plain(q || "").split(/[^\p{L}\p{N}]+/u).filter(Boolean);
  if (!words.length) return {named: [], others: []};
  const has = (text) => { const ws = plain(text).split(/[^\p{L}\p{N}]+/u); return words.every((w) => ws.some((x) => x.startsWith(w))); };
  const all = [...settings(), ...actions()], named = all.filter((x) => has(x.label));
  return {named, others: all.filter((x) => !named.includes(x) && has(`${x.label} ${x.words} ${x.sub}`)).slice(0, 8)};
}
