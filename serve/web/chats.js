// serve/web/chats.js - the chats (kept in this browser), their folders and pins, and the chat itself: sending, an answer
// streamed (and taken back up from the server after a reload or a dropped connection), stopping, editing, regenerating,
// attachments, the context meter and the Markdown export.
import {CARDS_NOTE} from "./cards-note.js";
import {TRIES, askTitle, namingExchanges} from "./chat-names.js";
import {OLD_PREFIXES, SPRITE, api, coarse, ctxfmt, db, download, fmt, headers, store, uid} from "./lib.js";
import {P, PENALTIES, S, confirmDialog, defaultSystem, emit, levelFor, modelId, promptDialog, toast} from "./state.js";
import {cjkCounts, mcpOn} from "./server.js";

// ------------------------------------------------------------------ the chats' list
let dbBroken = false;                 // IndexedDB unavailable (some private windows): localStorage, without pictures
function saveFolders() { store.set("folders", S.folders); store.set("folders-open", S.folderOpen); }
export const titleOf = (msgs) => {
  const u = msgs.find((m) => m.role === "user" && (m.text || (m.files || []).length));
  const t = u ? (u.text || (u.files || []).map((f) => f.name).join(", ")) : "";
  const w = t.replace(/\s+/g, " ").trim();      // (cut at a word, with "…": not "…e restituis")
  return (w.length > 60 ? `${w.slice(0, 60).replace(/\s+\S*$/, "")}…` : w) || "New chat";
};
export const chatTitle = (c) => c.title || (c.messages.length ? titleOf(c.messages) : "New chat");
export function newChatObj() {
  return {id: uid(), title: "", created: Date.now(), updated: Date.now(), messages: [], system: defaultSystem(), thinking: P.thinking,
          thinkingFor: modelId()};
}
// the thinking level this chat asks for: its own (the box's speedometer), else the Settings default
// the chat's own level - set under another model (a switch since), this model's default instead: a level does not
// carry over; a chat from before levels were tied to a model takes the nearest this one has
export const thinkingOf = (c = S.current) => {
  if (!c || !c.thinking) return P.thinking;
  const f = c.thinkingFor;
  if (f && !f.startsWith("|") && S.health.model && f !== modelId()) return P.thinking;
  return levelFor(c.thinking) || P.thinking;
};
export function setThinking(level) {
  const c = S.current;
  c.thinking = level;
  c.thinkingFor = modelId();
  if (c.messages.length) persist(c);
  emit();
  updateCtxMeter();
}
// the chat's permissions (the box's word left of Thinking): chat reads and plans, ask asks before anything leaves the
// copies (the internet, an MCP tool that acts), run never asks - putting a copy back is always the user's click
export const MODES = ["chat", "ask", "run"];
export const modeOf = (c = S.current) => (c && MODES.includes(c.mode) ? c.mode : "ask");
export function setMode(mode, c = S.current) {
  c.mode = mode;
  if (c.messages.length) persist(c);
  emit();
  updateCtxMeter();
}
// the plan still open in this chat: the last answer's, while one of its steps isn't done (serve/agent.py)
export function openPlan(c) {
  for (let i = c.messages.length - 1; i >= 0; i--) {
    const m = c.messages[i];
    if (m.role !== "assistant" || !m.plan) continue;
    return m.plan.some((s) => s.status !== "completed") ? m.plan : null;
  }
  return null;
}
const slim = (c) => ({...c, messages: c.messages.map((m) => ({...m, images: (m.images || []).map((i) => ({name: i.name}))}))});
const FALLBACK = "mantissa.chats-fallback";
function saveFallback() {
  try { localStorage.setItem(FALLBACK, JSON.stringify(S.chats.slice(0, 30).map(slim))); }
  catch (e) { /* full: the newest chats only next time */ }
}
const hasFallback = () => { try { return localStorage.getItem(FALLBACK) !== null; } catch (e) { return false; } };
export async function persist(c = S.current) {
  if (!c || !c.messages.length) return;
  if (!S.chats.includes(c)) S.chats.unshift(c);
  const plain = JSON.parse(JSON.stringify(c));    // no transient fields (the streaming cache is not enumerable)
  if (!dbBroken) {
    try { await db.put(plain); return; }
    catch (e) {
      // One save that failed (the disk's quota for this site, an aborted transaction) is not IndexedDB gone: the next
      // save tries it again.  It used to switch this page to localStorage for good - and the next load, reading
      // IndexedDB, lost every chat saved after it (and brought back those deleted since).  Meanwhile the chats go to
      // localStorage as well, which loadChats takes back.
      console.warn("[mantissa] a chat was not saved in IndexedDB:", e);
    }
  }
  saveFallback();
}
// The chats loadChats found in IndexedDB, with those saved to localStorage when IndexedDB refused them: a chat that is
// there only, or newer there, is taken (its pictures from IndexedDB's copy, which the localStorage one has by name only).
// -> [chats, the chats taken from localStorage]
export function mergeFallback(chats, kept) {
  const out = [...chats], taken = [];
  for (const f of kept || []) {
    if (!f || !f.id || !Array.isArray(f.messages)) continue;
    const at = out.findIndex((c) => c.id === f.id), have = at >= 0 ? out[at] : null;
    if (have && (have.updated || 0) >= (f.updated || 0)) continue;
    if (have) {
      const pics = new Map(have.messages.map((m) => [m.id, m.images]));
      for (const m of f.messages) if (m.id && pics.get(m.id) && (pics.get(m.id) || []).length === (m.images || []).length) m.images = pics.get(m.id);
      out.splice(at, 1, f);
    } else out.push(f);
    taken.push(f);
  }
  return [out, taken];
}
export function saveChat(c = S.current) {
  if (!c) return;
  c.updated = Date.now();
  if (!c.title || c.title === "New chat") c.title = titleOf(c.messages);
  S.chats.sort((a, b) => b.updated - a.updated);
  persist(c);
  emit();
}
export async function loadChats() {
  let chats;
  try { chats = await db.all(); }
  catch (e) { dbBroken = true; chats = store.get("chats-fallback", []); }
  if (!dbBroken && hasFallback()) {               // saves IndexedDB refused (persist): back into it
    const [all, taken] = mergeFallback(chats, store.get("chats-fallback", []));
    chats = all;
    let moved = true;
    for (const c of taken) { try { await db.put(c); } catch (e) { moved = false; } }
    if (moved) { try { localStorage.removeItem(FALLBACK); } catch (e) { /* ignore */ } }
  }
  if (!chats.length) {                            // the single chat of earlier versions becomes the first one
    const old = store.get("chat", []);
    if (old.length) {
      const c = newChatObj();
      c.messages = old;
      c.title = titleOf(old);
      chats.push(c);
      S.chats = chats;
      await persist(c);
    }
  }
  try { for (const p of ["mantissa.", ...OLD_PREFIXES]) localStorage.removeItem(p + "chat"); } catch (e) { /* ignore */ }
  for (const c of chats) for (const m of c.messages) if (!m.id) m.id = uid();
  chats.sort((a, b) => b.updated - a.updated);
  S.chats = chats;
  // the app opens on the home, a new chat; the chat open before only when its answer was cut off by a reload and is
  // taken back up (resumePending)
  const was = chats.find((c) => c.id === store.get("current-chat", null));
  const last = was && was.messages[was.messages.length - 1];
  S.current = last && last.role === "assistant" && last.pending && last.job && !last.lost ? was : newChatObj();
  emit();
}
export const chatById = (id) => S.chats.find((c) => c.id === id);

// an answer being written goes on in its own chat while another one is open (and shows again when its chat is)
export function openChat(c) {
  if (S.current === c) { S.view = "chat"; S.drawer = false; emit(); focusInput(); return; }
  S.current = c;
  store.set("current-chat", c.id);
  if (c.folder && !S.folderOpen[c.folder]) { S.folderOpen = {...S.folderOpen, [c.folder]: true}; saveFolders(); }
  cancelEdit();
  S.view = "chat";
  S.drawer = false;
  S.ctx = {tokens: null, approx: false, why: ""};
  emit();
  scrollDown(true);
  updateCtxMeter();
  resumePending(true);
}
export function newChat() {
  const c = S.current;
  if (c && !c.messages.length && c.system === defaultSystem()) {
    S.view = "chat"; S.drawer = false; emit(); focusInput(); return;
  }
  openChat(newChatObj());
  focusInput();
}
export async function deleteChat(c) {
  if (S.busy && S.busy.chat === c) { toast("warn", "Still writing", "Stop the answer first."); return; }
  S.chats = S.chats.filter((x) => x !== c);
  try { if (!dbBroken) await db.del(c.id); } catch (e) { /* ignore */ }
  api("api/files/forget", {method: "POST", body: {chat: c.id}}).catch(() => {});   // its folder of copies goes too
  if (dbBroken || hasFallback()) saveFallback();   // (a copy kept there must not bring it back at the next load)
  if (S.current === c) openChat(newChatObj());     // (the home, a new chat: not another chat)
  focusInput();
  emit();
  toast("info", "Chat deleted", chatTitle(c), 6000, {label: "Undo", run: () => {
    S.chats.push(c);
    S.chats.sort((a, b) => b.updated - a.updated);
    persist(c);
    emit();
  }});
}
export async function renameChat(c) {
  const v = await promptDialog({title: "Rename this chat", label: "Name", value: chatTitle(c), okLabel: "Rename"});
  if (v == null || !v.trim()) return;
  c.title = v.trim().slice(0, 80);
  c.named = "user";                               // (the model no longer names it)
  persist(c);
  emit();
}
export async function chatInstructions(c) {
  const v = await promptDialog({title: "Instructions for this chat", label: "The model reads them before the chat",
    value: c.system || "", placeholder: "Answer briefly. Write code in TypeScript.", multiline: true,
    note: "New chats start with Settings › Global instructions."});
  if (v == null) return;
  c.system = v;
  persist(c);
  emit();
  updateCtxMeter();
  toast("success", "Instructions saved", v.trim() ? "The next answer reads them first." : "This chat has none now.");
}
export function pinChat(c, on) {
  c.pinned = on || undefined;
  persist(c);
  emit();
}

// ------------------------------------------------------------------ folders ({id, name}, in this browser)
export async function newFolder(c = null) {
  const name = await promptDialog({title: "New folder", label: "Name", placeholder: "e.g. Mantissa engine", okLabel: "Create"});
  if (name == null || !name.trim()) return null;
  const f = {id: uid(), name: name.trim().slice(0, 60)};
  S.folders = [...S.folders, f];
  S.folderOpen = {...S.folderOpen, [f.id]: true};
  saveFolders();
  if (c) moveToFolder(c, f.id);
  emit();
  return f;
}
export function moveToFolder(c, id) {
  c.folder = id || undefined;
  if (id) S.folderOpen = {...S.folderOpen, [id]: true};
  saveFolders();
  persist(c);
  emit();
}
export function toggleFolder(id) {
  S.folderOpen = {...S.folderOpen, [id]: !S.folderOpen[id]};
  saveFolders();
  emit();
}
export async function renameFolder(f) {
  const v = await promptDialog({title: "Rename the folder", label: "Name", value: f.name, okLabel: "Rename"});
  if (v == null || !v.trim()) return;
  f.name = v.trim().slice(0, 60);
  S.folders = [...S.folders];
  saveFolders();
  emit();
}
export async function deleteFolder(f) {
  const inIt = S.chats.filter((c) => c.folder === f.id);
  const ok = await confirmDialog(`Delete the folder “${f.name}”?`,
    inIt.length ? `<p>Its ${inIt.length} chat${inIt.length > 1 ? "s stay" : " stays"}: they move back to the list.</p>`
                : "<p>It is empty.</p>", "Delete folder", true);
  if (!ok) return;
  for (const c of inIt) { c.folder = undefined; persist(c); }
  S.folders = S.folders.filter((x) => x !== f);
  delete S.folderOpen[f.id];
  saveFolders();
  emit();
}

// ------------------------------------------------------------------ the chat as the API sends it
// a file's text in the message, fenced with more backticks than it contains itself
function fileBlock(f) {
  const longest = Math.max(2, ...(f.text.match(/`+/g) || []).map((s) => s.length));
  const fence = "`".repeat(longest + 1);
  return `File: ${f.name}\n${fence}\n${f.text}\n${fence}`;
}
export function userText(m) {
  const files = (m.files || []).filter((f) => f.text != null);
  return [m.text, ...files.map(fileBlock)].filter((s) => s).join("\n\n");
}
// How to write math, as Lumo asks every model that answers in its chat (src-tauri/src/chat.rs, math_note): the page draws
// standard TeX as MathML (text.js), and a model told nothing writes its formulas as plain text (lim(x→0) (e^x − 1)/x²).
// It ends every chat's system message, after the user's own instructions; the API's own clients never get it.
export const MATH_NOTE = "Write math as $…$ or $$…$$ with standard LaTeX commands only: never macros defined in the " +
  "user's own files, even when quoting them.";
// (and how to write the cards the page draws: cards-note.js)
// Mantissa's own notes after the chat's instructions, as Settings › Global instructions turns them on: how to write
// math, the tools' notes (they come with their tools), how to draw the cards
function builtInNotes(tools) {
  const on = P.notes !== false;
  return [on && P.notes_math !== false ? MATH_NOTE : null, ...tools, on && P.notes_cards !== false ? CARDS_NOTE : null]
    .filter(Boolean);
}
export function systemText(chat) {
  const own = (chat.system || "").trim(), notes = builtInNotes([]).join("\n\n");
  return [own, notes].filter(Boolean).join("\n\n");
}
// `light`: pictures as placeholders (the context meter's count needs only where they are)
export function apiMessages(chat, msgs = chat.messages, light = false) {
  const out = [{role: "system", content: systemText(chat)}];
  for (const m of msgs) {
    if (m.role === "user") {
      const imgs = (m.images || []).filter((i) => i.url);
      const text = userText(m);
      out.push({role: "user", content: imgs.length ? [{type: "text", text},
        ...imgs.map((i) => i.kind === "video" ? {type: "video_url", video_url: {url: light ? "data:," : i.url}}
                                              : {type: "image_url", image_url: {url: light ? "data:," : i.url}})] : text});
    } else if (!m.error) {
      out.push(...assistantMessages(m));
    }
  }
  return out;
}
// An answer that used MCP tools goes back as the model wrote it: per round the text before the calls, the calls and their
// results (as the model read them), then the rest - so the next question can build on what the tools found.
// A model whose template keeps past thinking (the server's `history_thinking`: Qwen3.x) gets each answer's reasoning back
// too, as `reasoning_content` - the conversation then reads exactly as the model wrote it, so the next message goes on
// from where the engine is instead of reading the whole answer again (and it is the template's own default rendering).
const LANGUAGE_AGAIN = "\n\n(Keep writing to the user in the language of their last message.)";   // server.py's
function assistantMessages(m) {
  const reasoning = S.health && S.health.history_thinking && m.reasoning ? m.reasoning : "";
  const think = (s) => s.trim() ? {reasoning_content: s} : {};
  const ran = (m.tools || []).filter((t) => t.round != null && t.result != null && t.state !== "skipped");
  // (an answer stopped before its text - while the model thought - goes back empty: without it the model reads two
  //  questions in a row and answers the one that was stopped)
  if (!ran.length) return m.text ? [{role: "assistant", content: m.text, ...think(reasoning)}] : m.stopped ? [{role: "assistant", content: ""}] : [];
  const out = [];
  let pos = 0, rpos = 0;
  for (const r of [...new Set(ran.map((t) => t.round))]) {
    const calls = ran.filter((t) => t.round === r);
    const at = Math.min(Math.max(pos, calls[0].at || 0), m.text.length);
    const rat = Math.min(Math.max(rpos, calls[0].rat || 0), reasoning.length);
    out.push({role: "assistant", content: m.text.slice(pos, at).trim(), ...think(reasoning.slice(rpos, rat)),
              tool_calls: calls.map((t) => ({id: t.id, type: "function", function: {name: t.name, arguments: JSON.stringify(t.arguments || {})}}))});
    // (the round's last result ends with the reminder the server gave the model there: the prompt stays as it was read)
    for (const t of calls) out.push({role: "tool", tool_call_id: t.id, content: t.result + (t === calls[calls.length - 1] ? LANGUAGE_AGAIN : "")});
    pos = at;
    rpos = rat;
  }
  const rest = m.text.slice(pos).trim();
  if (rest) out.push({role: "assistant", content: rest, ...think(reasoning.slice(rpos))});
  return out;
}

// ------------------------------------------------------------------ the context meter
// How much of the model's context this chat takes: while an answer is written, the request's own prompt tokens plus the
// tokens written so far (the server's live count); otherwise the chat with what is being typed, counted by the server with
// the model's own template and tokenizer (POST /api/tokens).  "≈" only when a count can't be exact.
let ctxKey = null, ctxTimer = null, ctxSeq = 0;
function draftChat() {
  const c = S.current, base = S.editIndex != null ? c.messages.slice(0, S.editIndex) : c.messages;
  const text = S.draft.trim();
  if (!text && !S.attachments.length) return base;
  return [...base, {role: "user", text, images: S.attachments.filter((a) => a.kind !== "file"),
                    files: S.attachments.filter((a) => a.kind === "file")}];
}
export function estimateTokens(msgs, c = S.current) {   // an older server without /api/tokens: about 3.5 characters a token
  let chars = systemText(c).length;
  for (const m of msgs) chars += m.role === "user" ? userText(m).length : (m.text || "").length;
  return Math.round(chars / 3.5) + 8 * msgs.length;
}
// while an answer is written in the open chat: the server's live count (every poll)
export function liveCtx() {
  const live = S.metrics && S.metrics.live;
  if (!S.busy || S.busy.chat !== S.current || !live || live.state === "idle" || live.prompt_tokens == null) return null;
  return {tokens: live.prompt_tokens + (live.generated || 0), approx: false, why: "This request"};
}
export function updateCtxMeter() {
  clearTimeout(ctxTimer);
  if (liveCtx()) return;
  const msgs = draftChat();
  if (!msgs.length) { ctxKey = null; S.ctx = {tokens: null, approx: false, why: ""}; emit(); return; }
  ctxTimer = setTimeout(async () => {
    const c = S.current;
    const body = {messages: apiMessages(c, msgs, true), reasoning_effort: thinkingOf(c)};
    if (mcpOn()) body.strata_mcp = true;
    if (P.files !== false) Object.assign(body, {strata_files: true, strata_chat: c.id});   // the chat's folder of copies counts too
    body.strata_permissions = modeOf(c);
    const key = JSON.stringify(body);
    if (key === ctxKey && S.ctx.tokens != null) return;
    const seq = ++ctxSeq;
    let tokens = null, approx = false;
    try {
      const j = await api("api/tokens", {method: "POST", body});
      tokens = j.tokens;
      approx = !!j.approximate;
    } catch (e) {
      tokens = estimateTokens(msgs);
      approx = true;
    }
    if (seq !== ctxSeq || liveCtx()) return;      // typed on, or an answer started meanwhile
    ctxKey = key;
    S.ctx = {tokens, approx, why: "This chat"};
    emit();
  }, 400);
}
// what the meter shows now: {tokens, approx, why, max, pct, level, title} or null
export function ctxMeter() {
  const max = S.health.max_context, c = liveCtx() || S.ctx;
  if (!max || c.tokens == null) return null;
  const pct = Math.min(100, (100 * c.tokens) / max);
  return {...c, max, pct, level: pct >= 95 ? "danger" : pct >= 80 ? "warn" : "",
          title: `${c.why}: ${fmt(c.tokens)} of the ${fmt(max)}-token context (${fmt(pct, pct < 10 ? 1 : 0)}%)` +
                 (c.approx ? " - approximate (images count once they are read)" : "") +
                 (pct >= 95 ? ". Nearly full: start a new chat, or raise the context size in Settings." : "")};
}

// ------------------------------------------------------------------ the view's hooks (the message list registers them)
export const painters = new Map();     // a message -> repaint its answer (while it streams)
export const chatView = {el: null, follow: true, held: false, lastTop: 0, onJump: null};
export function scrollDown(force) {
  const s = chatView.el;
  if (force) { chatView.follow = true; chatView.held = false; }
  if (!s) return;
  if (chatView.follow && !chatView.held) { s.scrollTop = s.scrollHeight; chatView.lastTop = s.scrollTop; }
  if (chatView.onJump) chatView.onJump();
}
export const focusInput = () => setTimeout(() => { const t = document.getElementById("composer-input"); if (t && !coarse()) t.focus(); }, 0);

// ------------------------------------------------------------------ an answer, streamed
const TOOL_ROUND_SEP = "\n\n";
// a tool event from the stream (the `strata_mcp` field of a chunk)
function onTool(m, x) {
  if (x.event === "limit") { m.limit = x.max_rounds; return; }
  if (x.event === "plan") { m.plan = x.plan; return; }    // a list in the answer, taken as its plan
  if (x.event === "guard") {                     // a turn put right by the server: a line where it happened
    if (x.kind === "plan") return;               // (its check of the plan: unseen)
    if (!x.keep) m.text = m.text.slice(0, m._afterTools || 0);   // (a call written as text: not shown)
    if (m.text.trim()) m.text = m.text.trimEnd() + TOOL_ROUND_SEP;   // (what it writes next: a paragraph of its own)
    m.notes = [...(m.notes || []), {kind: x.kind, at: m.text.length}];
    return;
  }
  m.tools = m.tools || [];
  let t = m.tools.find((y) => y.id === x.id);
  if (!t) { t = {id: x.id, name: x.name, at: m.text.length, rat: m.reasoning.length, state: "writing"}; m.tools.push(t); }
  if (x.event === "call") {
    Object.assign(t, {name: x.name, server: x.server, tool: x.tool, arguments: x.arguments, round: x.round, state: "running"});
    t._s = performance.now();                      // (the tool's time is not the model's: liveSecs leaves it out)
  } else if (x.event === "stuck") {              // the same call, the same result, three times
    t.stuck = true;
  } else if (x.event === "ask") {                // a command or an MCP tool waiting for the user's click (serve/workspace.py)
    t.ask = x.tool ? {tool: x.tool, server: x.server, arguments: x.arguments || {}}
      : {command: x.command, reason: x.reason, internet: !!x.internet, running: !!x.running};
  } else if (x.event === "result") {
    delete t.ask;
    if (t._s) t._e = performance.now();
    // (a command that ran and ended with a code other than 0: "exit 1", not an error - a failed test is a step)
    Object.assign(t, {result: x.text, ok: x.ok, chars: x.chars, truncated: x.truncated, ms: x.ms, exit: x.exit,
                      state: x.skipped ? "skipped" : x.ok ? "done" : x.exit != null ? "exited" : "error"});
    if (x.files) t.files = x.files;                // the copies it touched: [kind, copy, original]
    if (x.plan) {                                  // update_plan: the plan's card, not a tool row
      if (!m.plan) m.planLate = x.plan.every((s) => s.status === "completed");   // (first sent with all done)
      m.plan = x.plan;
      t.plan = true;
    }
    m._afterTools = m.text.length;
  }
}
function answerMeta(m, n, secs) {
  const parts = [];
  if (n) {
    const t = m.timings || {};
    const r = t.predicted_per_second || (secs > 0.25 ? n / secs : null);
    parts.push(`${fmt(n)} tokens${r ? ` · ${fmt(r, 1)} tok/s` : ""}`);
    if (t.prompt_n != null && t.prompt_ms) {
      parts.push(`read ${fmt(t.prompt_n)} new prompt tokens in ${fmt(t.prompt_ms / 1000, 1)} s` +
                 (t.cache_n ? ` (${fmt(t.cache_n)} reused)` : ""));
    }
  }
  if (m.stopped) parts.push("stopped");
  const ran = (m.tools || []).filter((t) => t.state === "done" || t.state === "error" || t.state === "exited").length;
  if (ran) parts.push(`${ran} tool call${ran > 1 ? "s" : ""}`);
  if (m.limit) parts.push(`stopped at the limit of ${m.limit} tool rounds (mcp.max_rounds)`);
  const s = parts.join(" · ");   // ("Stopped", not "stopped", when nothing comes before it: a stop has no usage)
  return s && s[0].toUpperCase() + s.slice(1);
}
// the answer's numbers for its bar, as Lumo keeps them: the tokens (and of them the reasoning), how fast, the question
// read (its new tokens and how long) and the whole turn's time, its tools included - only what is known
function speedOf(m, n, secs, usage, whole) {
  const t = m.timings || {}, why = (usage && usage.completion_tokens_details) || {};
  return {tokens: n, secs: Math.round(secs * 100) / 100, rate: t.predicted_per_second || null,
          reasoning: why.reasoning_tokens != null ? why.reasoning_tokens : null,
          promptTokens: t.prompt_n != null ? t.prompt_n : null, promptSecs: t.prompt_ms ? t.prompt_ms / 1000 : null,
          totalSecs: whole && m.time ? Math.round((Date.now() - m.time) / 100) / 10 : null};
}
// when the page was last shown: a phone's page wakes with its Wi-Fi still coming back, so the reconnecting's 10
// minutes count from the moment the page is seen again, not from before the screen slept
let shownAt = Date.now();
document.addEventListener("visibilitychange", () => { if (!document.hidden) shownAt = Date.now(); });
const sleepOrVisible = (ms) => new Promise((ok) => {
  const go = () => { document.removeEventListener("visibilitychange", go); clearTimeout(tm); ok(); };
  const tm = setTimeout(go, ms);
  document.addEventListener("visibilitychange", go);
});
const setHint = (t) => { S.hint = t || ""; emit(); };

const STALL_MS = 45000;
// One answer, streamed: a new one (POST), or - after a page reload - the one still running on the server (resumeJob)
export async function answer(resumeJob = null) {
  const chat = S.current, messages = chat.messages;
  let m;
  let blank = null;                                // (resumed: what was written so far, replaced once the server sends it)
  if (resumeJob) {
    m = messages[messages.length - 1];
    blank = () => Object.assign(m, {text: "", reasoning: "", tools: []});
    Object.assign(m, {error: undefined, errorAfter: undefined, meta: undefined, speed: undefined,
                      stopped: undefined, _n: undefined, _nr: undefined, _t0: undefined, _th0: undefined});
  } else {
    // (level: the thinking level it was asked with, for its reasoning's card)
    m = {id: uid(), role: "assistant", text: "", reasoning: "", time: Date.now(), level: thinkingOf(chat)};
    messages.push(m);
  }
  const controller = new AbortController();
  S.busy = {controller, msg: m, chat, job: resumeJob || undefined};
  emit();
  scrollDown(true);

  let body = null;
  if (!resumeJob) {
    body = {model: S.health.model, messages: apiMessages(chat, messages.slice(0, -1)), stream: true, reasoning_effort: thinkingOf(chat)};
    if (P.temperature > 0) {
      // (top-k and min-p go even when off - 0: no top-k cut, no min-p - else the run config's or the shared ones applied
      //  while the page said "off")
      Object.assign(body, {temperature: +P.temperature, top_p: +P.top_p, top_k: Math.max(0, +P.top_k || 0),
                           min_p: Math.max(0, +P.min_p || 0)});
    } else {
      body.temperature = 0;
    }
    // the penalties the user set (blank: none sent - no model has any as a standard)
    for (const k of PENALTIES) if (P[k] !== "" && P[k] != null && Number.isFinite(+P[k])) body[k] = +P[k];
    if (cjkCounts(S.health)) body.block_cjk = !!P.block_cjk;   // (Chat settings: out of the answer only)
    if (P.seed) body.seed = +P.seed;
    if (P.max) body.max_tokens = +P.max;
    if (mcpOn()) body.strata_mcp = true;           // this server may run MCP tools for it
    // the chat's own folder, where the model works on copies of this PC's files (serve/workspace.py)
    // (Settings > Global instructions > Files off: no file tools, no commands, no note about them)
    // (strata_turn: what this answer changes there is undone if it's written again)
    if (P.files !== false) Object.assign(body, {strata_files: true, strata_chat: chat.id, strata_turn: m.id});
    body.strata_permissions = modeOf(chat);        // what its tools may do without asking (serve/agent.py)
    const plan = openPlan({messages: messages.slice(0, -1)});
    if (plan) body.strata_plan = plan;             // the plan it is working through, carried to this turn
    // the server keeps the answer running if this connection drops (a phone's screen sleeping mid-answer, or a reload):
    // the page reconnects to it by id and carries on from the last chunk it read (strata_resume)
    body.strata_resume = true;
  }
  let firstAt = null, thinkStart = null, usage = null, pending = false, lastPaint = 0, jobId = resumeJob, nRecv = 0, finished = false;
  let ended = false;                               // a repaint queued while streaming must not land after the end
  let keep = false;                                // given up on the connection, not the answer: its id stays for later
  const paint = () => {
    pending = false;
    if (ended || chat !== S.current) return;
    const f = painters.get(m);
    if (!f) return;
    lastPaint = performance.now();
    f();
    scrollDown();
  };
  // a repaint at most every PAINT_MS (more apart as the answer grows): each one renders the Markdown still open (a code
  // block being written: all of it) and patches the page, and at one a token the page took a CPU core's third on its own
  // - CPU the engine's experts run on (76 tok/s with the page closed, 59 open)
  const schedule = () => {
    if (pending) return;
    pending = true;
    const n = m.text.length + m.reasoning.length;
    const gap = n > 40000 ? 400 : n > 12000 ? 250 : n > 3000 ? 150 : 100;
    setTimeout(() => requestAnimationFrame(paint), Math.max(0, gap - (performance.now() - lastPaint)));
  };
  const consume = async (r) => {
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "", idle = null;
    // a connection that went dead without an error (a phone changing networks, a laptop waking): the server writes at
    // least every 10 s (keep-alives), so 45 s of nothing ends this read and the page reconnects to the answer
    const arm = () => { clearTimeout(idle); idle = setTimeout(() => reader.cancel().catch(() => {}), STALL_MS); };
    for (;;) {
      arm();
      const {value, done} = await reader.read().finally(() => clearTimeout(idle));
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;              // ": keep-alive" comments while a long prompt is read
        const data = line.slice(5).trim();
        if (data === "[DONE]") { finished = true; continue; }
        let j;
        try { j = JSON.parse(data); } catch (e) { continue; }
        nRecv++;
        if (j.id && !jobId) {
          jobId = j.id;
          S.busy.job = jobId;
          m.job = jobId;
          m.pending = true;
          saveChat(chat);                                     // a reload can take this answer back up
        }
        if (j.error) { finished = true; throw Object.assign(new Error(j.error.message || "the engine reported an error"), {engine: true}); }
        if (j.usage) usage = j.usage;
        if (j.strata_stopped) m.stopped = true;               // (stopped on the server: a switch or an unload)
        if (j.timings) m.timings = j.timings;
        if (j.strata_mcp) { onTool(m, j.strata_mcp); emit(); }
        const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
        const lastTool = m.tools && m.tools.length ? m.tools[m.tools.length - 1] : null;   // a new round after a tool
        if (d.reasoning_content || d.content) {               // (the line under the answer being written: its tokens so far)
          m._n = (m._n || 0) + 1;
          if (!m._t0) m._t0 = performance.now();
        }
        if (d.reasoning_content) {
          if (!firstAt) firstAt = performance.now();
          if (!thinkStart) m._th0 = thinkStart = performance.now();      // (the reasoning's card: its clock)
          m._nr = (m._nr || 0) + 1;                                      // (and its tokens so far)
          if (lastTool && m.reasoning && lastTool.rat === m.reasoning.length) m.reasoning += TOOL_ROUND_SEP;
          m.reasoning += d.reasoning_content;
        }
        if (d.content) {
          if (!firstAt) firstAt = performance.now();
          if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
          if (lastTool && m.text && lastTool.at === m.text.length) m.text += TOOL_ROUND_SEP;
          m.text += d.content;
        }
        schedule();
      }
    }
  };
  // reconnect to the running answer by id (every 2 s, at once when the page is shown again); only the server's "no such
  // answer" ends it for good - after 10 minutes without reaching the server the page stops trying but keeps the id, so
  // coming back to it (or a reload) takes the answer up again
  const follow = async (gone) => {
    let t0 = Date.now();
    setHint(resumeJob ? "Taking the answer back up…" : "Connection lost. Reconnecting…");
    for (;;) {
      if (controller.signal.aborted) throw new DOMException("stopped", "AbortError");
      try {
        const r2 = await fetch(`v1/strata/stream?id=${encodeURIComponent(jobId)}&from=${nRecv}`,
                               {headers: headers(false), signal: controller.signal});
        if (r2.status === 404) throw gone;
        if (r2.ok) {
          setHint("");
          if (blank && nRecv === 0) { blank(); blank = null; }   // (the answer again from its start: the old text goes now)
          t0 = Date.now();                         // (it reached the answer: the 10 minutes count from here again)
          await consume(r2);
          if (finished) return;
        }
      } catch (e2) {
        // (the answer's own error, as "Mantissa restarted before this answer ended": to the answer, not retried - else
        // the next try found nothing more and the cut answer ended as if whole)
        if (e2.name === "AbortError" || e2 === gone || e2.engine) throw e2;
        /* still offline: try again */
      }
      // (checked after a try, not before one: a page woken from a long sleep tries once before it gives up)
      if (Date.now() - Math.max(t0, shownAt) > 600000) { keep = true; throw gone; }
      await sleepOrVisible(2000);
    }
  };
  const failed = async (r) => {
    let msg = `HTTP ${r.status}`;
    try { msg = (await r.json()).error.message || msg; } catch (e) { /* not json */ }
    if (r.status === 401) msg = "This server needs an API key. Add it in Settings › Connect your tools.";
    return new Error(msg);
  };
  try {
    if (resumeJob) {
      await follow(new Error("The rest of this answer is gone."));
    } else {
      const r = await fetch("v1/chat/completions", {method: "POST", headers: headers(true), body: JSON.stringify(body),
                                                     signal: controller.signal});
      if (!r.ok) throw await failed(r);
      try {
        await consume(r);
        if (!finished) throw new Error("the connection closed early");
      } catch (e) {
        if (e.name === "AbortError" || finished || !jobId) throw e;
        await follow(e);
      }
    }
  } catch (e) {
    if (e.name === "AbortError") m.stopped = true;
    else if (keep) {
      m.error = `Connection lost: ${e.message || e}. Reload the page to get the answer back. The server keeps it for a day.`;
      if (chat !== S.current) toast("error", "Connection lost", m.error, 6000);
    } else {
      // (fetch's own words - "Failed to fetch", "Load failed", "NetworkError…" - say nothing to a person)
      m.error = e instanceof TypeError ? "Can't reach Mantissa. Is it running?" : e.message || String(e);
      if (chat !== S.current) toast("error", "The request failed", m.error, 6000);
    }
    // (a toast only for a chat not on screen: the open one shows the error under its answer, with Try again)
    if (m.error && m.time) m.errorAfter = Math.round((Date.now() - m.time) / 100) / 10;   // (the error's "after 2.9 s")
  }
  if (S.hint && !S.reload) S.hint = "";
  if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
  const n = usage ? usage.completion_tokens : null;
  if (usage) m.usage = {prompt: usage.prompt_tokens, completion: usage.completion_tokens,
                        cached: (usage.prompt_tokens_details || {}).cached_tokens || 0};
  for (const t of m.tools || []) if (t.state === "writing" || t.state === "running") { t.state = "skipped"; t.ms = null; }
  const secs = firstAt ? (performance.now() - firstAt) / 1000 : 0;
  m.meta = answerMeta(m, n, secs);
  delete m._n; delete m._nr; delete m._t0; delete m._th0;
  m.speed = n ? speedOf(m, n, secs, usage, !resumeJob) : undefined;
  if (keep) m.lost = true;                         // (pending and its id stay: resumePending(true) takes it up later)
  else { delete m.pending; delete m.job; delete m.lost; }
  if (m._md) m._md = null;
  ended = true;
  S.busy = null;
  saveChat(chat);
  emit();
  // (after the page has drawn the answer's bar - copy, regenerate, its numbers - so the chat follows it down to them)
  if (chat === S.current) { requestAnimationFrame(() => scrollDown()); updateCtxMeter(); }
  resumePending();                                 // the open chat's answer cut off by a reload, now that none runs
  if (!m.error && !m.stopped && !keep) nameByModel(chat);
}

// ------------------------------------------------------------------ the chat's name
// Once its first answer is in, the model names the chat in a few words (serve/web/chat-names.js; Settings > Global
// instructions > Chat names, on by default): unless it has a name already, from the model or from the user, or is incognito.
const naming = new Set(), namingTries = new Map();
function nameByModel(c) {
  if (P.chat_names === false || c.named || c.incognito || naming.has(c.id) || S.reload) return;
  if (c.title && c.title !== titleOf(c.messages)) return;    // (renamed before the model named chats: the user's)
  const tries = namingTries.get(c.id) || 0;
  if (tries >= TRIES) return;
  const exchanges = namingExchanges(c.messages);
  if (!exchanges) return;
  naming.add(c.id);
  namingTries.set(c.id, tries + 1);
  askTitle(S.health.model, exchanges).then((title) => {
    // renamed by the user meanwhile, deleted, or made incognito: that stands
    if (!title || c.named || c.incognito || !chatById(c.id)) return;
    c.title = title;
    c.named = "model";
    persist(c);
    emit();
  }, () => { /* no name: the chat keeps the start of its first question */ }).finally(() => naming.delete(c.id));
}
// after a reload: an answer the page was streaming when it went away is taken back up from the server; one whose
// connection was given up on (lost) only when the reader comes back - a reload, its chat opened, the page shown again
export function resumePending(again = false) {
  const ms = S.current.messages, m = ms[ms.length - 1];
  if (!S.busy && m && m.role === "assistant" && m.pending && m.job && (again || !m.lost)) answer(m.job);
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) resumePending(true); });
if (typeof globalThis.addEventListener === "function")              // the network back (a phone off Wi-Fi a while)
  globalThis.addEventListener("online", () => resumePending(true));

export async function send() {
  const text = S.draft.trim();
  if (S.reload) { toast("info", "The model is reloading", "Send it once it's back."); return; }
  if ((!text && !S.attachments.length) || S.busy) return;
  const c = S.current;
  let gone = [];
  if (S.editIndex != null) gone = c.messages.splice(S.editIndex);   // the edited message and every answer after it
  c.messages.push({id: uid(), role: "user", text, images: S.attachments.filter((a) => a.kind !== "file"),
                   files: S.attachments.filter((a) => a.kind === "file"), time: Date.now()});
  S.editIndex = null;
  S.attachments = [];
  S.draft = "";
  S.view = "chat";
  saveChat(c);
  store.set("current-chat", c.id);
  focusInput();
  if (gone.length) await rewindFiles(c, gone);     // (the folder as it was before those answers)
  await answer();
}
// a message of the app's own, sent as the user's (Start the plan, Continue): what they were typing stays in the box
export function sendNow(text) {
  if (S.busy || S.reload || S.editIndex != null) return;
  const draft = S.draft, files = S.attachments;
  S.draft = text;
  S.attachments = [];
  send();                                          // (it takes the box's text before its first await)
  S.draft = draft;
  S.attachments = files;
  emit();
}
// answers taken out of a chat: the files they made in its folder go, the ones they changed come back
// (orphans: answers deleted on their own, whose changes stay until an answer before them is undone)
export async function rewindFiles(c, gone) {
  const turns = gone.filter((x) => x.role === "assistant").map((x) => x.id);
  if (!turns.length) return;
  try { await api("api/files/rewind", {method: "POST", body: {chat: c.id, turns, orphans: c.orphans || []}}); } catch (e) { /* no folder */ }
}
// one message out of the chat, the user's or an answer, with Undo; the last answer's files go with it once Undo is gone,
// an earlier one's stay, as the answers after it built on them
export function deleteMessage(m) {
  const c = S.current, ms = c.messages, i = ms.indexOf(m);
  if (i < 0) return;
  if (S.busy && S.busy.chat === c) { toast("warn", "Still writing", "Stop the answer first."); return; }
  ms.splice(i, 1);
  if (S.editIndex != null) cancelEdit();
  // its last message gone, the chat goes too: off the sidebar and out of the database (a save skips an empty chat,
  // so the copy there would bring it back at the next load), and a new chat takes its place
  const emptied = !ms.length;
  if (emptied) {
    S.chats = S.chats.filter((x) => x !== c);
    if (!dbBroken) db.del(c.id).catch(() => {});
    if (dbBroken || hasFallback()) saveFallback();
    openChat(newChatObj());
    focusInput();
  } else {
    saveChat(c);
  }
  emit();
  updateCtxMeter();
  let back = false;
  toast("info", emptied ? "Chat deleted" : "Message deleted", "", 6000, {label: "Undo", run: () => {
    back = true;
    if (!c.messages.includes(m)) c.messages.splice(Math.min(i, c.messages.length), 0, m);
    if (emptied) openChat(c);
    saveChat(c);
    emit();
    updateCtxMeter();
  }});
  if (emptied) {
    // once Undo is gone, its folder of copies goes as with Delete chat
    setTimeout(() => {
      if (back || c.messages.length || S.chats.includes(c)) return;
      api("api/files/forget", {method: "POST", body: {chat: c.id}}).catch(() => {});
    }, 6100);
    return;
  }
  if (m.role !== "assistant") return;
  setTimeout(async () => {
    if (back || c.messages.includes(m)) return;
    if (c.messages.slice(i).some((x) => x.role === "assistant")) {
      c.orphans = [...(c.orphans || []), m.id].slice(-60);
      saveChat(c);
    } else {
      await rewindFiles(c, [m]);
    }
  }, 6100);
}
export async function regenerate() {
  const c = S.current, ms = c.messages;
  if (S.busy || S.reload) return;
  const gone = [];
  while (ms.length && ms[ms.length - 1].role === "assistant") gone.push(ms.pop());
  if (!ms.length) { ms.push(...gone.reverse()); return; }
  await rewindFiles(c, gone);
  if (S.current !== c || S.busy) return;
  answer();
}
// an answer before the last written again: what came after it goes, once the user says so
export async function regenerateAt(m) {
  const c = S.current, ms = c.messages, i = ms.indexOf(m);
  if (S.busy || S.reload || i < 0) return;
  if (ms.slice(i + 1).some((x) => x.role === "user")) {
    const n = ms.slice(i + 1).length;
    if (!await confirmDialog("Write this answer again?", `<p>The ${n} message${n > 1 ? "s" : ""} after it will be removed. ` +
                             "Fork the chat first to keep them.</p>", "Write again", true)) return;
    if (S.current !== c || S.busy) return;
  }
  await rewindFiles(c, ms.splice(i + 1));
  regenerate();
}
// a new chat with this one up to the answer: its own copy of the messages, the same instructions and thinking
export async function forkChat(m) {
  const c = S.current, i = c.messages.indexOf(m);
  if (i < 0) return;
  const keep = {};
  const messages = c.messages.slice(0, i + 1).map((x) => {
    const y = {...x, id: uid()};
    keep[x.id] = y.id;
    for (const k of Object.keys(y)) if (k.startsWith("_") || k === "pending" || k === "job" || k === "lost") delete y[k];
    return y;
  });
  const f = {...newChatObj(), title: `${chatTitle(c)} · fork`, named: "fork", messages, system: c.system, thinking: c.thinking,
             thinkingFor: c.thinkingFor, ...(c.folder ? {folder: c.folder} : {})};
  // its folder: the chat's files as they were after this answer
  try { await api("api/files/fork", {method: "POST", body: {chat: c.id, to: f.id, keep}}); } catch (e) { /* no folder */ }
  S.chats.unshift(f);
  persist(f);
  openChat(f);
  toast("info", "Chat forked", chatTitle(f));
}
export function editMessage(i) {
  if (S.busy) { toast("warn", "Still writing", "Stop the answer first."); return; }
  const m = S.current.messages[i];
  S.editIndex = i;
  S.draft = m.text || "";
  S.attachments = [...(m.images || []).filter((a) => a.url).map((a) => ({...a, kind: a.kind === "video" ? "video" : "image"})),
                   ...(m.files || []).filter((f) => f.text != null).map((f) => ({...f, kind: "file"}))];
  emit();
  focusInput();
  updateCtxMeter();
}
export function cancelEdit(clear = true) {
  if (S.editIndex == null) return;
  S.editIndex = null;
  if (clear) { S.draft = ""; S.attachments = []; }
  emit();
  updateCtxMeter();
}
export function stopAnswer() {
  const b = S.busy;
  if (!b) return;
  // the server runs a dropped answer on, so Stop says so explicitly (then the stream ends with it)
  if (b.job) fetch("v1/strata/cancel", {method: "POST", headers: headers(true), body: JSON.stringify({id: b.job})}).catch(() => {});
  b.controller.abort();
}

// ------------------------------------------------------------------ attachments: the + menu, a drop, a pasted picture, any file
const TEXT_EXT = /\.(txt|md|markdown|rst|tex|py|pyi|ipynb|js|mjs|cjs|ts|tsx|jsx|vue|svelte|json|jsonl|csv|tsv|log|ya?ml|toml|ini|cfg|conf|env|xml|html?|css|scss|less|c|cc|cpp|cxx|h|hh|hpp|cu|cuh|rs|go|java|kt|kts|swift|rb|php|pl|lua|r|jl|scala|sql|sh|bash|zsh|fish|ps1|psm1|bat|cmd|diff|patch|gradle|cmake|mk|dockerfile|gitignore|proto|graphql)$/i;
// the server says how big a text file the context holds (health.max_text_file: about 4 bytes a token); 512 KB before it did
const textLimit = () => S.health.max_text_file || 512 * 1024;
const sizeLabel = (n) => n >= 1048576 ? `${(n / 1048576).toFixed(n >= 10485760 ? 0 : 1)} MB` : `${Math.round(n / 1024)} KB`;
function isTextFile(f) {
  return f.type.startsWith("text/") || /json|xml|javascript|yaml|toml|x-sh|x-python/.test(f.type) ||
         TEXT_EXT.test(f.name) || /(^|[\\/])(makefile|dockerfile|readme|license)$/i.test(f.name);
}
// Everything else goes to the server (POST /attach, serve/attach.py), which reads what the browser cannot: a PDF's text
// (or a scanned one's pages as pictures, for a model that reads them), Word / Excel / PowerPoint / OpenDocument / EPUB /
// RTF text, a text file of any name and encoding - and says plainly what it does not read (#837).
const ATTACH_MAX = 64 * 1048576;   // the server's cap (attach.MAX_BYTES in serve/attach.py), checked here before the read
const VIDEO_MAX = 100 * 1048576;   // a video goes in the request as a data URL: the server's request cap is 256 MB
const attached = (a) => { S.attachments = [...S.attachments, a]; emit(); updateCtxMeter(); };
function asDataUrl(f, kind) {
  const r = new FileReader();
  r.onload = () => attached({kind, name: f.name || `pasted ${kind}`, url: r.result});
  r.onerror = () => toast("error", "The file could not be read", `${f.name}: ${r.error ? r.error.message : "the browser could not open it"}.`);
  r.readAsDataURL(f);
}
export function addFiles(files) {
  for (const f of files) {
    if (f.type.startsWith("image/")) {
      if (!S.health.images) { toast("warn", "Images are off", "Turn them on in Models › Engine settings."); continue; }
      if (f.size > 20e6) { toast("warn", "Picture too large", `${f.name} is over 20 MB.`); continue; }
      asDataUrl(f, "image");
      continue;
    }
    if (f.type.startsWith("video/")) {
      if (!S.health.videos) {
        toast("warn", "Videos are not read here", S.health.images ? `${f.name}: this model reads pictures, not videos.`
          : S.health.text_only ? `${f.name}: this model reads text only - it has no vision tower.`
          : `${f.name}: this model runs without images or videos (Models › Engine settings turns images on when it can).`);
        continue;
      }
      if (f.size > VIDEO_MAX) { toast("warn", "Video too large", `${f.name} is over ${sizeLabel(VIDEO_MAX)}.`); continue; }
      asDataUrl(f, "video");
      continue;
    }
    if (!isTextFile(f)) { addViaServer(f); continue; }
    if (f.size > ATTACH_MAX) { toast("warn", "File too large", `${f.name} is over ${sizeLabel(ATTACH_MAX)}.`); continue; }
    const r = new FileReader();
    r.onload = () => {
      const text = String(r.result);
      // a text name on a file that is not UTF-8 text (UTF-16, Latin-1, a binary): the server knows more encodings and
      // says what it is
      if (text.includes("\u0000") || text.includes("\ufffd")) { addViaServer(f); return; }
      // past the size the context surely holds (about 4 bytes a token), its tokens are counted before it is attached
      if (f.size > textLimit()) { attachIfFits(f, text); return; }
      attached({kind: "file", name: f.name, text});
    };
    r.readAsText(f);
  }
}
// a big text file: its real tokens (the server's tokenizer), attached when they fit in the context with the chat so far
// and room for the answer (ANSWER_ROOM) - a byte count says little (LaTeX, code and Italian are not 4 bytes a token).
// The server can't count (stopped, an older one): attached, with the estimate and a warning
const answerRoom = (max) => Math.min(8192, Math.round(max / 8));
async function attachIfFits(f, text) {
  const max = S.health.max_context;
  let tokens = null;
  try { tokens = (await api("api/tokens", {method: "POST", body: {text}})).tokens; } catch { /* below */ }
  if (typeof tokens !== "number" || !max) {
    attached({kind: "file", name: f.name, text});
    toast("warn", "Attached, not counted", `${f.name} (${sizeLabel(f.size)}): its tokens could not be counted - about ` +
      `${fmt(Math.round(text.length / 4))} by its size${max ? `, for a ${ctxfmt(max)}-token context` : ""}. If it does not fit, the answer says so.`, 9000);
    return;
  }
  const used = S.ctx && S.ctx.tokens != null ? S.ctx.tokens : 0, room = max - used - answerRoom(max);
  if (tokens > room) {
    toast("warn", "File too large", `${f.name} is ${fmt(tokens)} tokens, only ${fmt(Math.max(0, room))} are free. ` +
      "Use a larger context or part of the file.", 10000);
    return;
  }
  attached({kind: "file", name: f.name, text});
  toast("info", "Attached", `${f.name}: ${fmt(tokens)} tokens of the ${ctxfmt(max)}-token context.`, 6000);
}
// one file read by the server: its text arrives as an ordinary text part, a scanned PDF's pages as pictures for the
// vision path like any attached image; the toast says what came of it, and anything unreadable says why
export async function addViaServer(f) {
  if (f.size > ATTACH_MAX) { toast("warn", "File too large", `${f.name} is over ${sizeLabel(ATTACH_MAX)}.`); return; }
  let j;
  try {
    const r = await fetch("attach", {method: "POST", headers: {...headers(), "Content-Type": "application/octet-stream",
                                                               "X-File-Name": encodeURIComponent(f.name || "file")},
                                     body: await f.arrayBuffer()});
    j = await r.json();
  } catch (e) { toast("error", "The file could not be read", `${f.name}: ${e.message || e}.`); return; }
  if (!j || j.error) { toast("error", `Not attached: ${f.name}`, (j && j.error && j.error.message) || "the server did not say why", 9000); return; }
  const what = j.format || "File";
  if (j.kind === "images") {
    for (const [k, im] of (j.images || []).entries()) attached({kind: "image", name: `${f.name} · page ${k + 1}`, url: im.data});
    toast("info", `${what} attached as pictures`, `${f.name}: ${j.pages} page${j.pages > 1 ? "s" : ""}` +
      (j.note ? ` (${j.note})` : "") + ". It has no text layer; dense pages read better as text than as pictures.", 9000);
    return;
  }
  attached({kind: "file", name: f.name, text: j.text});
  if (j.format !== "text file" || j.truncated)
    toast(j.truncated ? "warn" : "success", `${what} attached`, `${f.name}: ${fmt(j.text.length)} characters${j.pages ? ` from ${j.pages} pages` : ""}` +
      (j.truncated ? " - the rest is over the limit for this model's context." : "."), 8000);
}
export function removeAttachment(i) {
  S.attachments = S.attachments.filter((_, k) => k !== i);
  emit();
  updateCtxMeter();
}

// ------------------------------------------------------------------ export (Markdown)
export function exportChat(c = S.current) {
  if (!c.messages.length) { toast("info", "Nothing to save yet"); return; }
  const tools = (m) => (m.tools || []).filter((t) => t.result != null).map((t) =>
    `<details><summary>Tool ${t.server ? `${t.server} / ` : ""}${t.tool || t.name}${t.ok ? "" : " (error)"}</summary>\n\n` +
    `\`\`\`json\n${JSON.stringify(t.arguments || {}, null, 2)}\n\`\`\`\n\n\`\`\`\n${t.result}\n\`\`\`\n\n</details>\n\n`).join("");
  const head = `# ${chatTitle(c)}\n\n` + (c.system ? `> Instructions: ${c.system.replace(/\n/g, " ")}\n\n` : "");
  const md = head + c.messages.map((m) => m.role === "user" ? `## You\n\n${m.text}\n` :
    `## ${S.health.model}\n\n${m.reasoning ? `<details><summary>Thinking</summary>\n\n${m.reasoning}\n\n</details>\n\n` : ""}${tools(m)}${m.text || m.error || ""}\n`).join("\n");
  download(`mantissa-chat-${new Date(c.updated || Date.now()).toISOString().slice(0, 16).replace(/[:T]/g, "-")}.md`, md, "text/markdown");
}

// ------------------------------------------------------------------ clear this browser
export async function clearBrowser() {
  const ok = await confirmDialog("Clear this browser's chats and settings?",
    "<p>Deletes every chat, folder, setting and the API key in this browser. Models stay.</p>", "Clear everything", true);
  if (!ok) return;
  try { await db.clear(); } catch (e) { /* nothing stored there */ }
  try {
    for (const k of Object.keys(localStorage)) if (["mantissa.", ...OLD_PREFIXES].some((p) => k.startsWith(p)) && !/\.(theme|scheme)$/.test(k)) localStorage.removeItem(k);
  } catch (e) { /* ignore */ }
  location.reload();
}

export const ctxLabel = () => (S.health.max_context ? ctxfmt(S.health.max_context) : "");
export {SPRITE};
