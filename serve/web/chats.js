// serve/web/chats.js - the chats (kept in this browser), their folders and pins, and the chat itself: sending, an answer
// streamed (and taken back up from the server after a reload or a dropped connection), stopping, editing, regenerating,
// attachments, the context meter and the Markdown export.
import {CARDS_NOTE} from "./cards-note.js";
import {ASK_NOTE, choiceState, isQuiet, marksOf, picksText, questionsOf, shownText, typedAnswer} from "./choices-core.js";
import {TRIES, askTitle, namingExchanges} from "./chat-names.js";
import {OLD_PREFIXES, SPRITE, api, coarse, ctxfmt, db, download, esc, fmt, headers, here, store, uid} from "./lib.js";
import {P, PENALTIES, S, THINKING, confirmDialog, defaultSystem, emit, levelFor, modelId, promptDialog, toast} from "./state.js";
import {cjkCounts, mcpOn, tuningNow, webOn, zimOn} from "./server.js";
import {attachTo, dropDraft, keepDraft, pruneDrafts, takeDraft} from "./drafts.js";
import {guardField, guardOn, noteFor, pastedIn, resultText, typedOf} from "./guard.js";
import {notify} from "./notify.js";
import {onPulled, pull, syncChat, syncDelete, syncFolders, syncOn} from "./sync.js";
import {applyNote, behind, copyOf, isJob, noteOf, noteText, questionNote, soFar, summaryNote, unseen} from "./worknote-core.js";

// ------------------------------------------------------------------ the chats' list
let dbBroken = false;                 // IndexedDB unavailable (some private windows): localStorage, without pictures
function saveFolders(changed = true) {
  store.set("folders", S.folders); store.set("folders-open", S.folderOpen);
  if (changed) syncFolders();                   // (Same chats everywhere: the list to the PC; open or closed stays here)
}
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
// copies (the internet, an MCP tool that acts), run never asks but after suspicious text (guard.js) - putting a copy back
// is always the user's click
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
export async function persist(c = S.current, force = false) {
  if (!c || !c.messages.length || c.incognito) return;     // (incognito: in this page only, never saved)
  if (!S.chats.includes(c)) S.chats.unshift(c);
  c.edited = Date.now();                          // (any change saved: Same chats everywhere keeps the newer copy)
  syncChat(c, force);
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
  if (!dbBroken) pruneDrafts(chats);
  takeDraft();
  emit();
}
export const chatById = (id) => S.chats.find((c) => c.id === id);

// an answer being written goes on in its own chat while another one is open (and shows again when its chat is)
export function openChat(c) {
  if (S.current === c) { S.view = "chat"; S.drawer = false; emit(); focusInput(); return; }
  cancelEdit();
  leaveIncognito(S.current);
  keepDraft();
  S.current = c;
  takeDraft();
  store.set("current-chat", c.id);
  if (c.folder && !S.folderOpen[c.folder]) { S.folderOpen = {...S.folderOpen, [c.folder]: true}; saveFolders(false); }
  S.view = "chat";
  S.drawer = false;
  S.ctx = {tokens: null, approx: false, why: ""};
  emit();
  scrollDown(true);
  if (!(S.busy && S.busy.chat === c)) queueToBox(c);
  updateCtxMeter();
  resumePending(true);
}
export function newChat() {
  const c = S.current;
  if (c && !c.messages.length && c.system === defaultSystem() && !c.incognito) {
    S.view = "chat"; S.drawer = false; emit(); focusInput(); return;
  }
  openChat(newChatObj());
  focusInput();
}
// a chat out of the list and out of this browser's storage
async function unsave(c, files = true) {
  S.chats = S.chats.filter((x) => x !== c);
  syncDelete(c);
  try { if (!dbBroken) await db.del(c.id); } catch (e) { /* ignore */ }
  if (files) forgetFiles(c);                       // its folder of copies goes too
  if (dbBroken || hasFallback()) saveFallback();   // (a copy kept there must not bring it back at the next load)
}
const forgetFiles = (c) => api("api/files/forget", {method: "POST", body: {chat: c.id}}).catch(() => {});
const leaving = new Set();           // deleted, their Undo still up: Clear takes them too
export async function deleteChat(c) {
  if (S.busy && S.busy.chat === c) { toast("warn", "Still writing", "Stop the answer first."); return; }
  if (!await confirmDialog("Delete this chat?", `<p>“${esc(chatTitle(c))}” and its files on ${here("this machine", "your PC")} are deleted.</p>`, "Delete", true)) return;
  if (S.busy && S.busy.chat === c) { toast("warn", "Still writing", "Stop the answer first."); return; }   // (its turn came meanwhile)
  unwait(c);
  stopNoting(c);
  await unsave(c, false);
  const open = S.current === c;
  if (open) openChat(newChatObj());                // (the home, a new chat: not another chat)
  // its folder of copies once Undo is gone: Undo brought the messages back, the folder was already deleted
  leaving.add(c.id);
  setTimeout(() => {
    leaving.delete(c.id);
    if (!S.chats.some((x) => x.id === c.id)) { forgetFiles(c); dropDraft(c); }   // (back by Undo, or by a sync)
  }, 6100);
  focusInput();
  emit();
  toast("info", "Chat deleted", chatTitle(c), 6000, {label: "Undo", run: () => {
    S.chats.push(c);
    S.chats.sort((a, b) => b.updated - a.updated);
    persist(c, true);                             // (force: the PC has it deleted, at an earlier time)
    if (open && !S.current.messages.length) openChat(c);
    emit();
  }});
}
// Incognito: a chat kept in this page only - out of the list, never saved, its answers not written to the server's
// disk (strata_private).  Leaving it deletes it: another chat, a new one, a reload.  Turned off, it is saved like any
// other.  Only a new chat can become one: a chat already started stays saved.
export async function setIncognito(c = S.current, on = !c.incognito) {
  if (on) {                                       // (said over the box: chat-view.js)
    if (c.messages.length) return;
    dropDraft(c);                                 // (what is typed stays in the box, no longer on the disk)
    c.incognito = true;
  } else {
    delete c.incognito;
    if (c.messages.length) { saveChat(c); store.set("current-chat", c.id); toast("success", "Chat saved"); }
  }
  emit();
}
// the open chat, left: an incognito one goes, with the answer it may be writing
function leaveIncognito(c) {
  if (!c || !c.incognito) return;
  if (S.busy && S.busy.chat === c) stopAnswer();
  unwait(c);
  stopNoting(c);
  c.messages = [];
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
  const name = await promptDialog({title: "New folder", label: "Name", placeholder: "Work", okLabel: "Create"});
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
  saveFolders(false);
  persist(c);
  emit();
}
export function toggleFolder(id) {
  S.folderOpen = {...S.folderOpen, [id]: !S.folderOpen[id]};
  saveFolders(false);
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
// How to write math: the page draws
// standard TeX as MathML (text.js), and a model told nothing writes its formulas as plain text (lim(x→0) (e^x − 1)/x²).
// It ends every chat's system message, after the user's own instructions; the API's own clients never get it.
export const MATH_NOTE = "Write math as $…$ or $$…$$ with standard LaTeX commands only: never macros defined in the " +
  "user's own files, even when quoting them.";
// (and how to write the cards the page draws: cards-note.js)
// Mantissa's own notes after the chat's instructions, as Settings › Global instructions turns them on: how to write
// math, the tools' notes (they come with their tools), how to draw the cards, how to ask with options
function builtInNotes(tools) {
  const on = P.notes !== false;
  return [on && P.notes_math !== false ? MATH_NOTE : null, ...tools, on && P.notes_cards !== false ? CARDS_NOTE : null,
          on && P.notes_ask !== false ? ASK_NOTE : null]
    .filter(Boolean);
}
// With the web search on (Settings › Model tools), how to use it (the same
// words as serve/websearch.py NOTE): after the math note, so the chat's own instructions still come first.
export const WEB_NOTE = "Web search: web_search searches the web and gives you the best passages of the top pages with " +
  "their links; web_fetch reads a page. Search whenever the answer depends on current or specific facts, instead of " +
  "guessing, and search again with other words when the first results don't answer. Base the answer on what you found " +
  "and cite the pages you used as Markdown links. If the user shows a link or a web address and the answer depends on " +
  "it, open it with web_fetch before concluding.";
// With the offline library on and the web search off, how to use it (serve/zim.py NOTE has the same words); with the web
// search on, the library answers web_search when the web can't be reached, and says so itself
export const ZIM_NOTE = "Offline library: offline_search searches the ZIM files on the user's computer, such as an " +
  "offline Wikipedia, and gives you the best passages of the best articles with their links; offline_read reads an " +
  "article. Search whenever the answer depends on specific facts, instead of guessing, and search again with other " +
  "words when the first results don't answer. Base the answer on what you found and cite the articles you used as " +
  "Markdown links named as the results name their source, such as [Wikipedia (ZIM)](link).";
export function systemText(chat) {
  const own = (chat.system || "").trim();
  const notes = builtInNotes(webOn() ? [WEB_NOTE] : zimOn() ? [ZIM_NOTE] : []).join("\n\n");
  return [own, notes].filter(Boolean).join("\n\n");
}
// what asks the server for the web search: the page's language, which the pages are asked in
const webField = () => ({lang: navigator.language || "en"});
// `light`: pictures as placeholders (the context meter's count needs only where they are)
export function apiMessages(chat, msgs = chat.messages, light = false) {
  const out = [{role: "system", content: systemText(chat)}];
  const from = summedUp(chat, msgs);
  if (from) out.push(...summaryTurns(chat.compact.summary, chat.compact.note));
  const rest = msgs.slice(from);
  for (let k = 0; k < rest.length; k++) {
    const m = rest[k], prev = out[out.length - 1];
    if (m.role === "user" && m.mail && prev && prev.role === "tool") {
      // typed while the answer ran, read by the model after a tool's result (server.py run_with_mcp): as it read them
      const texts = [m.text];
      while (k + 1 < rest.length && rest[k + 1].role === "user" && rest[k + 1].mail === m.mail) texts.push(rest[++k].text);
      const read = prev.content.endsWith(LANGUAGE_AGAIN) ? prev.content.slice(0, -LANGUAGE_AGAIN.length) : prev.content;
      prev.content = [read, mailBlock(texts), noteFor(chat, rest[k].suspect)].filter(Boolean).join("\n\n") + LANGUAGE_AGAIN;
      continue;
    }
    if (m.role === "user") {
      const imgs = (m.images || []).filter((i) => i.url);
      // (about: the question it may answer, choices-core.js; the note: orders found in what was pasted, guard.js)
      // light (POST /api/tokens): send the 32-char sha256 key instead of megabytes of base64 so Vision's cache returns
      // the exact image/video token count without re-uploading or re-encoding
      const urlOf = (i) => (light ? (i.hash ? `data:mantissa-sha256,${i.hash}` : "data:,") : i.url);
      // (noted: the work note, where the model hadn't read it as it was; worknote-core.js unseen)
      // (asked: what the server added under a question already answered; it adds the last one's itself)
      const text = [userText(m), m.about, m.noted && questionNote(m.noted), noteFor(chat, m.suspect), k < rest.length - 1 && m.asked].filter(Boolean).join("\n\n");
      out.push({role: "user", content: imgs.length ? [{type: "text", text},
        ...imgs.map((i) => i.kind === "video" ? {type: "video_url", video_url: {url: urlOf(i)}}
                                              : {type: "image_url", image_url: {url: urlOf(i)}})] : text});
    } else if (!m.error) {
      out.push(...assistantMessages(chat, m));
    }
  }
  return out;
}
// An answer that used MCP tools goes back as the model wrote it: per round the text before the calls, the calls and their
// results (as the model read them), then the rest - so the next question can build on what the tools found.
// The notes the server gave the model on the way (serve/agent.py) go back where it read them: without one the prompt
// parts from the conversation the engine holds, and everything after it is read again.  Only the plan's last check is
// left out: it comes at the answer's end, where next to nothing is read again.
// A model whose template keeps past thinking (the server's `history_thinking`: Qwen3.x) gets each answer's reasoning back
// too, as `reasoning_content` - the conversation then reads exactly as the model wrote it, so the next message goes on
// from where the engine is instead of reading the whole answer again (and it is the template's own default rendering).
const LANGUAGE_AGAIN = "\n\n(Keep writing to the user in the language of their last message.)";   // server.py's
function assistantMessages(chat, m) {
  const reasoning = S.health && S.health.history_thinking && m.reasoning ? m.reasoning : "";
  const think = (s) => s.trim() ? {reasoning_content: s} : {};
  const ran = (m.tools || []).filter((t) => t.round != null && t.result != null && t.state !== "skipped");
  const sentBack = (m.notes || []).filter((n) => n.note);   // (an answer put right: what it said, then the note)
  // (an answer stopped before its text - while the model thought - goes back empty: without it the model reads two
  //  questions in a row and answers the one that was stopped)
  if (!ran.length && !sentBack.length) return m.text ? [{role: "assistant", content: m.text, ...think(reasoning)}] : m.stopped ? [{role: "assistant", content: ""}] : [];
  const out = [];
  let pos = 0, rpos = 0;
  const upTo = (at, r) => {                        // the text and the reasoning from the last place to this one
    const to = Math.min(Math.max(pos, at || 0), m.text.length), rto = Math.min(Math.max(rpos, r || 0), reasoning.length);
    const part = {role: "assistant", content: m.text.slice(pos, to).trim(), ...think(reasoning.slice(rpos, rto))};
    pos = to;
    rpos = rto;
    return part;
  };
  const putRight = (before) => {                   // the notes given before this round's calls
    while (sentBack.length && sentBack[0].round < before) {
      const n = sentBack.shift(), part = upTo(n.at, n.r);
      out.push(n.said != null ? {...part, content: n.said} : part, {role: "user", content: n.note});
    }
  };
  for (const r of [...new Set(ran.map((t) => t.round))]) {
    putRight(r);
    const calls = ran.filter((t) => t.round === r);
    out.push({...upTo(calls[0].at, calls[0].rat),
              tool_calls: calls.map((t) => ({id: t.id, type: "function", function: {name: t.name, arguments: JSON.stringify(t.arguments || {})}}))});
    // (the round's last result ends with the reminder the server gave the model there: the prompt stays as it was read)
    for (const t of calls) {
      const read = [resultText(chat, t), ...(t.notes || [])].join("\n\n");
      out.push({role: "tool", tool_call_id: t.id, content: read + (t === calls[calls.length - 1] ? LANGUAGE_AGAIN : "")});
    }
  }
  putRight(Infinity);
  const rest = m.text.slice(pos).trim();
  if (rest) out.push({role: "assistant", content: rest, ...think(reasoning.slice(rpos))});
  return out;
}

// ------------------------------------------------------------------ messages typed while an answer runs
// Typed while the chat answers, a message waits over the box, "At the next step" (always: no separate queue).  With
// tools on (MCP, the web search) it goes to the server at once (/v1/strata/mail) and enters at the answer's next step:
// after the tool round that is running, the model reads it with the last result (MAIL, the server's words exactly).
// When no step comes (no tools, or the answer ends first), it goes as soon as the answer ends.  Edit puts it back in the box, × drops it, Stop puts every one back in the box.
const MAIL = "<user-messages>\nWhile you were working, the user sent a new message. Read it now and take it into account " +
  "before continuing:\n\n{body}\n</user-messages>";
export const mailBlock = (texts) => MAIL.replace("{body}", texts.join("\n\n"));
const mailKey = () => (globalThis.crypto && crypto.randomUUID ? crypto.randomUUID() : uid() + uid());
export const queueOf = (c = S.current) => (c && S.queue[c.id]) || [];
const setQueue = (c, list) => { if (list.length) S.queue[c.id] = list; else delete S.queue[c.id]; emit(); };
// the text in the box, queued for the answer being written in the open chat
// (own: a reply's text, reply.js; the box stays as it is)
export async function enqueue(own = null) {
  const c = S.current, b = S.busy, text = own || S.draft.trim();
  if (!b || b.chat !== c || !text || (!own && S.attachments.length)) return;
  const pasted = own ? [] : pastedIn(text, S.pasted), item = {id: uid(), text, midTurn: !!b.mail, ...(own ? {reply: true} : {}), ...(pasted.length ? {pasted} : {})};
  setQueue(c, [...queueOf(c), item]);
  if (!own) { S.draft = ""; S.pasted = []; }
  emit();
  updateCtxMeter();
  focusInput();
  if (!item.midTurn) return;
  try { await api("v1/strata/mail", {method: "POST", body: {mail: b.mail, id: item.id, text,
    ...(pasted.length ? {typed: typedOf(text, pasted)} : {})}}); }
  catch (e) { item.midTurn = false; emit(); }        // (no step left, or an older server: when the answer ends)
}
// one queued message taken back: into the box (Edit), or dropped (×).  One already read by the model stays.
export async function unqueue(c, item, toBox) {
  const b = S.busy;
  if (item.midTurn && b && b.chat === c && b.mail) {
    try {
      const r = await api("v1/strata/mail", {method: "POST", body: {mail: b.mail, id: item.id, take: true}});
      if (!r.taken) return;
    } catch (e) { /* the answer ended meanwhile: the message is still the page's */ }
  }
  if (!queueOf(c).includes(item)) return;
  setQueue(c, queueOf(c).filter((x) => x !== item));
  if (toBox && c === S.current) {
    S.draft = S.draft.trim() ? `${item.text}\n${S.draft}` : item.text;
    S.pasted = [...(S.pasted || []), ...(item.pasted || [])];
    emit();
    updateCtxMeter();
    focusInput();
  }
}
// every queued message of chat `c` back in its box (Stop, an error): nothing is sent
function queueToBox(c) {
  const list = queueOf(c);
  if (!list.length || c !== S.current) return;
  setQueue(c, []);
  S.draft = [...list.map((x) => x.text), S.draft.trim()].filter(Boolean).join("\n");
  S.pasted = [...(S.pasted || []), ...list.flatMap((x) => x.pasted || [])];
  emit();
}
// an answer that left the context nearly full: the chat is compacted at once, while the reader reads, so the next
// question goes without waiting (what is typed meanwhile is sent once it is done)
function afterAnswer(c) {
  if (P.auto_compact === false || S.busy || S.compacting) return;
  const pct = lastAnswerPct(c);
  if (pct != null && pct >= AUTO_COMPACT_PCT) compactChat(c, pct, true);
}
// the answer ended: what still waits is the next question (or, typed in the box meanwhile, goes back into it)
function sendQueued(c) {
  const list = queueOf(c);
  if (!list.length) return;
  setQueue(c, []);
  const text = list.map((x) => x.text).join("\n\n");
  if (c !== S.current) {                           // (another chat opened meanwhile: it goes there all the same)
    const pasted = list.flatMap((x) => x.pasted || []);
    c.messages.push({id: uid(), role: "user", text, images: [], files: [], time: Date.now(), ...(pasted.length ? {pasted} : {})});
    saveChat(c);
    S.waits = [c, ...S.waits];
    return;
  }
  // (a reply never was in the box: it goes, and what is in the box stays there)
  if (list.every((x) => x.reply)) {
    setTimeout(() => { if (!sendReply(text)) { S.draft = [text, S.draft.trim()].filter(Boolean).join("\n"); emit(); } }, 0);
    return;
  }
  S.pasted = [...(S.pasted || []), ...list.flatMap((x) => x.pasted || [])];
  if (S.draft.trim() || S.attachments.length || S.editIndex != null) { S.draft = `${text}\n${S.draft}`; emit(); return; }
  S.draft = text;
  setTimeout(send, 0);
}

// ------------------------------------------------------------------ compaction
// The chat's model sums up the conversation, and from the next question on it is sent the summary in place of the
// messages it sums up (chat.compact = {upto, summary}: the first `upto` messages).  What was said stays on screen.  The
// system message stays first and the same, so its cached prefix holds.  Auto: before a question, once the last answer
// left the context AUTO_COMPACT_PCT full (Chat defaults › Compact by itself, on by default).
export const AUTO_COMPACT_PCT = 80;
const COMPACT_SYSTEM = "You sum up a conversation between a user and an AI assistant so that the assistant can " +
  "continue it from the summary alone. Keep what matters to go on: the user's goal and requests, decisions made, facts, " +
  "names, numbers, file names and paths, code that is still being worked on, and what was left to do. Leave out " +
  "greetings and anything already settled that won't come up again. Write in the conversation's language, as short " +
  "plain paragraphs or a list, with no preface.";
const SUMMARY_LEAD = "Summary of our conversation so far, written when it was compacted:\n\n";
const SUMMARY_ACK = "Understood. I'll continue from this summary.";
const COMPACT_MAX = 200000;                    // the longest transcript summed up, in characters (its end is kept)
// (note: the work note as it was then, whole under the summary; one changed since comes under a question: worknote-core.js)
const summaryTurns = (summary, note = null) => [{role: "user", content: [SUMMARY_LEAD + summary, note && summaryNote(note)].filter(Boolean).join("\n\n")},
                                                {role: "assistant", content: SUMMARY_ACK}];
// how many of `msgs` (the chat's messages, or the first of them) the chat's summary stands for: 0 without one, or when
// `msgs` stops before its end (an edit before it)
function summedUp(chat, msgs) {
  const cp = chat.compact;
  if (!cp || !cp.summary || !(cp.upto > 0) || cp.upto > msgs.length) return 0;
  return msgs[cp.upto - 1] === chat.messages[cp.upto - 1] ? cp.upto : 0;
}
// an edit or a regenerate that took back messages the summary stands for: the summary goes with them
function dropStaleCompact(c) {
  if (c.compact && c.compact.upto > c.messages.length) delete c.compact;
}
// the messages a compaction would sum up now: up to the last answer that ended (never one being written), when that
// is past the last summary - else 0
function compactUpto(c) {
  const ms = c.messages;
  let upto = ms.length;
  while (upto && (ms[upto - 1].role !== "assistant" || ms[upto - 1].pending)) upto--;
  return upto > ((c.compact && c.compact.upto) || 0) ? upto : 0;
}
// the conversation as text to sum up: the summary so far, then the messages after it
function transcript(c, upto) {
  const from = summedUp(c, c.messages.slice(0, upto)), out = [];
  if (from) out.push(`User: ${SUMMARY_LEAD}${c.compact.summary}`, `Assistant: ${SUMMARY_ACK}`);
  for (const m of c.messages.slice(from, upto)) {
    if (m.role === "user") {
      const n = (m.images || []).length;
      out.push(`User: ${userText(m)}${n ? `\n[${n} picture${n > 1 ? "s" : ""} attached]` : ""}`);
    } else if (!m.error && m.text) out.push(`Assistant: ${m.text}`);
  }
  return out.join("\n\n");
}
const historyChars = (c, compact = c.compact) => JSON.stringify(apiMessages({...c, compact}, c.messages, true)).length;
// how full the context was after the chat's last answer (%), when that answer came after the last summary - else null
function lastAnswerPct(c, n = c.messages.length) {
  const max = S.health.max_context, ms = c.messages, i = n - 1, m = ms[i];
  if (!max || !m || m.role !== "assistant" || !m.usage || m.usage.prompt == null) return null;
  if (c.compact && c.compact.upto > i) return null;          // (its numbers are from before the summary)
  return Math.round((100 * (m.usage.prompt + (m.usage.completion || 0))) / max);
}
// a side request's stream, chunk by chunk; its error thrown
async function eachChunk(r, fn) {
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try { msg = (await r.json()).error.message || msg; } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  const reader = r.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const {value, done} = await reader.read();
    if (done) break;
    buf += dec.decode(value, {stream: true});
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (data === "[DONE]") continue;
      let j;
      try { j = JSON.parse(data); } catch (e) { continue; }
      if (j.error) throw new Error(j.error.message || "the engine reported an error");
      fn(j);
    }
  }
}
// ------------------------------------------------------------------ the work note
// A long job's note (serve/worknote.py, worknote-core.js): the model adds to it with a tool, and after a summary it reads
// it whole.  Only where the chat's files are on: a chat without tools has none.
export const noteOn = () => P.work_note !== false && P.files !== false;
// what a call added, put into the note: kept with the answer that made it, so one taken back takes its lines with it
function noteAdd(c, m, add) {
  const now = noteOf(c);
  if (add.proved && !(now && now.check.length)) return;
  m.note = {...applyNote(now, add), time: Date.now()};
}
// What the note of a long job doesn't have yet, asked of the model while it still has the whole conversation: before a
// summary, and after an answer (noteAfter).  The request is the chat's own with one message more, so the engine goes on
// from what it has read.  A short answer (ASK_MAX: the server keeps half of it for the call); without one the note stays
// as it is.  The chat never sends it again: what it adds is kept with the answer (noteAdds), for noteRead.
const ASK_MAX = 1024;
async function askNote(c, upto, signal) {
  const last = c.messages[upto - 1], used = last.usage && !last.error ? last.usage.prompt + (last.usage.completion || 0) : 0;
  if (S.health.max_context && used + ASK_MAX + 400 > S.health.max_context) return;
  const msgs = c.messages.slice(0, upto), body = {...requestOf(c, msgs), max_tokens: ASK_MAX, strata_note_ask: true,
                ...(c.incognito ? {strata_private: true} : {})};
  if (body.strata_note) body.strata_note = {...body.strata_note, text: noteText(noteOf(c, msgs))};   // (so it isn't said twice)
  try {
    const r = await fetch("v1/chat/completions", {method: "POST", headers: headers(true), body: JSON.stringify(body), signal});
    const adds = [];
    await eachChunk(r, (j) => { const x = j.strata_mcp; if (x && x.event === "result" && x.worknote) adds.push(x.worknote); });
    if (signal.aborted) return;
    for (const add of adds) noteAdd(c, last, add);
    last.noteAdds = [...(last.noteAdds || []), ...adds];
  } catch (e) {
    if (e.name === "AbortError") throw e;          // (Stop; anything else: summed up all the same)
  }
}
// After each answer of a job, the note is brought up to date while the user reads: with what the tools did, and with what
// the user said, which may be a rule or the next step.  It never makes anyone wait: a question, a summary or another chat's
// turn ends it (stopNoting), and the next answer asks again.  c: only that chat's.
function stopNoting(c = null) {
  if (!S.noting || (c && S.noting.chat !== c)) return;
  S.noting.controller.abort();
  S.noting = null;
}
async function noteAfter(c) {
  if (!noteOn() || S.busy || S.compacting || S.noting || S.reload || S.restart || S.waits.length) return;
  const since = c.messages.slice(summedUp(c, c.messages));
  if (!behind(since) || !isJob(c, since)) return;
  const now = S.noting = {chat: c, controller: new AbortController()};
  emit();
  try { await askNote(c, c.messages.length, now.controller.signal); } catch (e) { /* ended before it was done */ }
  if (S.noting !== now) return;
  S.noting = null;
  if (chatById(c.id) === c) persist(c);
  emit();
}
// the summary, streamed (thinking off: a summary needs none, and a small context has no room for it)
async function summarize(text, signal, hidden) {
  const max = S.health.max_context || 32768;
  const room = Math.max(512, Math.min(4096, Math.floor(max / 4)));
  const fit = Math.max(4000, Math.min(COMPACT_MAX, Math.floor((max - room - 600) * 2.5)));   // (about 2.5 characters a token)
  if (text.length > fit) text = text.slice(text.length - fit);
  const body = {model: S.health.model, stream: true, reasoning_effort: "none", max_tokens: room, ...(hidden ? {strata_private: true} : {}),
                messages: [{role: "system", content: COMPACT_SYSTEM},
                           {role: "user", content: `Here is the conversation:\n\n${text}\n\nWrite the summary now.`}]};
  const r = await fetch("v1/chat/completions", {method: "POST", headers: headers(true), body: JSON.stringify(body), signal});
  let out = "";
  await eachChunk(r, (j) => { const d = (j.choices && j.choices[0] && j.choices[0].delta) || {}; if (d.content) out += d.content; });
  // (a template that writes its thinking as text even when told not to think: only what comes after it)
  const end = out.lastIndexOf("</think>");
  return (end >= 0 ? out.slice(end + 8) : out).trim();
}
// Compact chat `c` (the open one by default).  `auto`: by itself before a question, with the context this full (%).
// -> whether it was compacted
export async function compactChat(c = S.current, auto = null, ended = false) {
  if (S.compacting || (S.busy && S.busy.chat === c)) return false;
  const upto = compactUpto(c);
  if (!upto) {
    if (auto == null) toast("info", "Nothing new to compact");
    return false;
  }
  const controller = new AbortController(), last = c.messages[upto - 1];
  stopNoting();                                    // (it asks for the note itself)
  S.compacting = {chat: c, auto, ended, controller};
  emit();
  // (after the repaint that adds the row, or it stays under the box)
  if (c === S.current) requestAnimationFrame(() => scrollDown(true));
  let done = false;
  try {
    // (not when it was asked after that last answer: nothing happened since)
    if (noteOn() && !last.noteAdds && isJob(c, c.messages.slice(summedUp(c, c.messages), upto))) await askNote(c, upto, controller.signal);
    const summary = await summarize(transcript(c, upto), controller.signal, c.incognito);
    if (!summary) throw new Error("The model gave no summary. Try again.");
    if (c.messages[upto - 1] !== last) throw new Error("The chat changed while it was being summed up. Compact it again.");
    const note = noteOn() ? noteOf(c) : null;
    const next = {upto, summary, time: Date.now(), ...(note ? {note: copyOf(note)} : {})};
    // measured on what goes to the model: a summary longer than the messages it replaces is not kept
    if (historyChars(c, next) >= historyChars(c)) throw new Error("Its summary would be longer than the messages it replaces.");
    c.compact = next;
    saveChat(c);
    done = true;
    toast("success", auto == null ? "Chat compacted" : "Chat compacted by itself", "The model continues from its summary.");
  } catch (e) {
    if (e.name !== "AbortError") {
      toast("error", "The chat was not compacted", e instanceof TypeError ? "Can't reach Mantissa. Is it running?" : e.message || String(e), 6000);
    }
  }
  const then = S.compacting.then;
  S.compacting = null;
  emit();
  if (c === S.current) updateCtxMeter();
  // (a question sent while it compacted after an answer: now it goes; after Stop it stays in the box)
  if (then && done && c === S.current && auto != null) setTimeout(send, 0);
  setTimeout(nextWaiting, 0);
  return done;
}
export const canCompact = (c = S.current) => !!c && !S.busy && !S.compacting && compactUpto(c) > 0;

// ------------------------------------------------------------------ the context meter
// How much of the model's context this chat takes: while an answer is written, the request's own prompt tokens plus the
// tokens written so far (the server's live count); otherwise the chat with what is being typed, counted by the server with
// the model's own template and tokenizer (POST /api/tokens).  "≈" only when a count can't be exact.
let ctxKey = null, ctxTimer = null, ctxSeq = 0;
function draftChat() {
  const c = S.current, base = S.editIndex != null ? c.messages.slice(0, S.editIndex) : c.messages;
  const text = S.draft.trim();
  if (!text && !S.attachments.length) return base;
  return [...base, {role: "user", text, ...typedAnswer(base), pasted: pastedIn(text, S.pasted), images: S.attachments.filter((a) => a.kind !== "file"),
                    files: S.attachments.filter((a) => a.kind === "file")}];
}
export function estimateTokens(msgs, c = S.current) {   // an older server without /api/tokens: about 3.5 characters a token
  let chars = systemText(c).length;
  for (const m of msgs) chars += m.role === "user" ? userText(m).length : (m.text || "").length;
  return Math.round(chars / 3.5) + 8 * msgs.length;
}
// while an answer is written in the open chat: the server's live count (every poll), what it read and what it wrote -
// and between two rounds, a tool running, the last count it gave, not the chat's count from before the question
export function liveCtx() {
  const live = S.metrics && S.metrics.live, b = S.busy;
  if (!b || b.chat !== S.current) return null;
  if (live && live.state !== "idle" && live.prompt_tokens != null) {
    b.ctx = {tokens: live.prompt_tokens + (live.generated || 0), wrote: live.generated || 0, approx: false, why: "This request"};
  }
  return b.ctx || null;
}
// 32-char sha256 hex matching serve/server.py Vision.key_of (for lightweight exact media token counting)
async function sha256Key(bytes) {
  if (!(globalThis.crypto && crypto.subtle)) return null;
  try {
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(digest).slice(0, 16), (b) => b.toString(16).padStart(2, "0")).join("");
  } catch (e) { return null; }
}
async function ensureMediaHashes(msgs) {
  if (!(globalThis.crypto && crypto.subtle)) return;
  for (const m of msgs) {
    for (const i of m.images || []) {
      if (i.hash || !i.url || !i.url.startsWith("data:") || i.url === "data:,") continue;
      const comma = i.url.indexOf(",");
      if (comma < 0) continue;
      try {
        const bin = atob(i.url.slice(comma + 1)), bytes = new Uint8Array(bin.length);
        for (let k = 0; k < bin.length; k++) bytes[k] = bin.charCodeAt(k);
        const h = await sha256Key(bytes);
        if (h) i.hash = h;
      } catch (e) { /* leave unhashed */ }
    }
  }
}
export function updateCtxMeter(force = false) {
  clearTimeout(ctxTimer);
  if (liveCtx()) return;
  const msgs = draftChat();
  if (!msgs.length) { ctxKey = null; S.ctx = {tokens: null, approx: false, why: ""}; emit(); return; }
  ctxTimer = setTimeout(async () => {
    const c = S.current;
    await ensureMediaHashes(msgs);
    if (c !== S.current || liveCtx()) return;
    const body = {messages: apiMessages(c, msgs, true)};
    if (THINKING.length) body.reasoning_effort = thinkingOf(c);
    if (mcpOn()) body.strata_mcp = true;
    if (webOn()) body.strata_web = webField();
    if (P.files !== false) Object.assign(body, {strata_files: true, strata_chat: c.id});   // the chat's folder of copies counts too
    if (noteOn()) body.strata_note = true;
    if (zimOn()) body.strata_zim = true;
    body.strata_permissions = modeOf(c);
    if (guardOn()) body.strata_guard = {};           // (its line in the system message counts too)
    const key = JSON.stringify(body);
    if (!force && key === ctxKey && S.ctx.tokens != null && !S.ctx.approx) return;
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
    if (seq !== ctxSeq || c !== S.current || liveCtx()) return;      // typed on, or an answer started meanwhile
    ctxKey = key;
    S.ctx = {tokens, approx, why: "This chat"};
    emit();
  }, force ? 0 : 250);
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
export const chatView = {el: null, follow: true, held: false, lastTop: 0, height: 0, keyAt: -1e9, onJump: null};
// where the chat is scrolled to, and how tall it is: the next scroll is told from these (chat-view.js, onScroll)
export function markPlace(s) { chatView.lastTop = s.scrollTop; chatView.height = s.scrollHeight; }
export function scrollDown(force) {
  const s = chatView.el;
  if (force) { chatView.follow = true; chatView.held = false; }
  if (!s) return;
  if (chatView.follow && !chatView.held) { s.scrollTop = s.scrollHeight; markPlace(s); }
  if (chatView.onJump) chatView.onJump();
}
export const focusInput = () => setTimeout(() => { const t = document.getElementById("composer-input"); if (t && !coarse()) t.focus(); }, 0);

// ------------------------------------------------------------------ an answer, streamed
const TOOL_ROUND_SEP = "\n\n";
// the live speed's window: the last 5 s, as the engine's own live rate (RATE_WINDOW_S in serve/server.py)
export const RATE_WINDOW_MS = 5000;
// thinking again, or a tool call, after text the answer wrote: a new stretch of thinking, its own block under that text
// (trace.js' phasesOf).  Where it begins - the text's length, the reasoning's, the tools' count -, and how long it
// thought (its clock: from here to its next text)
// `thinking`: its first token is here (an answer that wrote first and thinks after: that thinking is not the first
// block's, above the text, but a stretch of its own under it)
function newPhase(m, thinking = false) {
  const ps = m.phases || [], last = ps[ps.length - 1];
  if ((!m.reasoning && !thinking) || !m.text.slice(last ? last.at : 0).trim()) return;
  if (last && last.secs == null && last._t0) last.secs = (performance.now() - last._t0) / 1000;
  m.phases = [...ps, {at: m.text.length, r: m.reasoning.length, t: (m.tools || []).length, _t0: performance.now(), _n0: m._nr || 0}];
}
function phaseWrites(m) {        // (its text begins: the stretch's clock stops)
  const last = m.phases && m.phases[m.phases.length - 1];
  if (last && last.secs == null && last._t0) last.secs = (performance.now() - last._t0) / 1000;
}
// a tool event from the stream (the `strata_mcp` field of a chunk); chat: the one to tell of a question, none for
// another device's answer followed here
export function onTool(m, x, chat) {
  if (x.event === "limit") { m.limit = x.max_rounds; if (x.why) m.limitWhy = x.why; return; }   // (why: "repeat", the same call again and again)
  if (x.event === "plan") { m.plan = x.plan; return; }    // a list in the answer, taken as its plan
  if (x.event === "guard") {                     // a turn put right by the server: a line where it happened
    if (x.kind === "plan") return;               // (its check of the plan: unseen)
    if (!x.keep) m.text = m.text.slice(0, m._afterTools || 0);   // (a call written as text: not shown)
    if (m.text.trim()) m.text = m.text.trimEnd() + TOOL_ROUND_SEP;   // (what it writes next: a paragraph of its own)
    // (note, round, said: what goes back to the model with the chat, assistantMessages)
    m.notes = [...(m.notes || []), {kind: x.kind, at: m.text.length, r: m.reasoning.length, round: x.round, note: x.note, said: x.said}];
    return;
  }
  m.tools = m.tools || [];
  let t = m.tools.find((y) => y.id === x.id);
  if (!t) { newPhase(m); t = {id: x.id, name: x.name, at: m.text.length, rat: m.reasoning.length, state: "writing"}; m.tools.push(t); }
  if (x.event === "call") {
    Object.assign(t, {name: x.name, server: x.server, tool: x.tool, arguments: x.arguments, round: x.round, state: "running"});
    t._s = performance.now();                      // (the tool's time is not the model's: liveSecs leaves it out)
  } else if (x.event === "stuck") {              // the same call, the same result, three times
    t.stuck = true;
    if (x.note) t.notes = [...(t.notes || []), x.note];
  } else if (x.event === "note") {               // what the model reads under this result, for it alone
    t.notes = [...(t.notes || []), x.note];
  } else if (x.event === "ask") {                // a command or an MCP tool waiting for the user's click (serve/workspace.py)
    t.ask = x.tool ? {tool: x.tool, server: x.server, arguments: x.arguments || {}, alert: !!x.alert}
      : {command: x.command, reason: x.reason, internet: !!x.internet, running: !!x.running, alert: !!x.alert};
    // (still asked a moment later: an answer taken back up reads its old, answered questions again)
    if (chat && !x.running) setTimeout(() => {
      if (t.ask && !t.ask.running && !t.ask.sent) notify("Mantissa needs your OK", x.reason || x.tool || x.command, chat.id, () => openChat(chat));
    }, 800);
    if (x.running && !t._r) t._r = performance.now();   // (a command's time counts from its start, not from the card)
  } else if (x.event === "result") {
    delete t.ask;
    if (t._s) t._e = performance.now();
    // (a command that ran and ended with a code other than 0: "exit 1", not an error - a failed test is a step)
    Object.assign(t, {result: x.text, ok: x.ok, chars: x.chars, truncated: x.truncated, ms: x.ms, exit: x.exit,
                      state: x.skipped ? "skipped" : x.ok ? "done" : x.exit != null ? "exited" : "error"});
    if (x.files) t.files = x.files;                // the copies it touched: [kind, copy, original]
    if (x.suspect) t.suspect = x.suspect;          // orders to the model found in it (guard.js)
    if (x.worknote) t.worknote = x.worknote;       // what it added to the work note (worknote-core.js noteRead)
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
// the answer's numbers for its bar: the tokens (and of them the reasoning), how fast, the question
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
// a wait Stop ends
const pause = (ms, signal) => new Promise((ok, no) => {
  const stop = () => { clearTimeout(tm); no(new DOMException("stopped", "AbortError")); };
  const tm = setTimeout(() => { signal.removeEventListener("abort", stop); ok(); }, ms);
  if (signal.aborted) stop(); else signal.addEventListener("abort", stop, {once: true});
});
// whether a 503 is Tune for this PC's (serve/server.py)
const tuningSaid = async (r) => { try { return (await r.clone().json()).error.code === "tuning"; } catch (e) { return false; } };

const STALL_MS = 45000;
// This page's own id (kept through a reload of this tab, not shared with another tab or device): an answer remembers
// the page that asked for it (m.by), so another page that shows the same chat (Same chats everywhere) follows it.
const PAGE = (() => {
  try {
    let id = sessionStorage.getItem("mantissa.page");
    if (!id) { id = uid(); sessionStorage.setItem("mantissa.page", id); }
    return id;
  } catch (e) { return uid(); }
})();
// a page that follows an answer another page asked for saves it only when that page didn't, this long after its end
const ADOPT_MS = 8000;

// A request about chat `chat` with its first messages `msgs`: what goes to the model, how it is sampled, and the tools it
// may use - the start of the prompt depends on these, so two requests built here share what the engine has read
function requestOf(chat, msgs) {
  const body = {model: S.health.model, messages: apiMessages(chat, msgs), stream: true};
  if (THINKING.length) body.reasoning_effort = thinkingOf(chat);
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
  if (webOn()) body.strata_web = webField();     // and search the web (serve/websearch.py)
  if (zimOn()) body.strata_zim = true;           // and the offline library (serve/zim.py)
  // the chat's own folder, where the model works on copies of this PC's files (serve/workspace.py)
  // (Settings > Global instructions > Files off: no file tools, no commands, no note about them)
  if (P.files !== false) Object.assign(body, {strata_files: true, strata_chat: chat.id});
  if (noteOn()) body.strata_note = soFar(msgs, noteOf(chat, msgs));   // and the note of a long job, with what ran so far (serve/worknote.py)
  body.strata_permissions = modeOf(chat);        // what its tools may do without asking (serve/agent.py)
  if (guardOn()) {                               // orders to the model, looked for (guard.js)
    body.strata_guard = guardField(chat, msgs);
    const last = msgs[msgs.length - 1];          // (the work note under a question is Mantissa's, not pasted)
    if (body.strata_guard.typed != null && last.noted) body.strata_guard.typed += `\n\n${questionNote(last.noted)}`;
  }
  return body;
}

// One answer, streamed: a new one (POST), or - after a page reload - the one still running on the server (resumeJob).
// watch: the answer of another page or device, shown here as it is written (Same chats everywhere): this page reads
// the same stream, Stop stops it, but its own page saves it, names the chat and goes on from it.
// versions: the answers it takes the place of (again, below).  chat: the open one, or one whose turn has come (nextWaiting).
export async function answer(resumeJob = null, watch = false, versions = null, chat = S.current) {
  const messages = chat.messages;
  let m;
  let blank = null;                                // (resumed: what was written so far, replaced once the server sends it)
  if (resumeJob) {
    m = messages[messages.length - 1];
    // (an answer that took messages at a step is in parts: the server sends it again from its start, so it is taken up
    //  from its first part - the rest comes back with it)
    const head = messages.find((x) => x.role === "assistant" && x.job === resumeJob) || m;
    blank = () => {
      const at = messages.indexOf(head);
      if (at >= 0 && at < messages.length - 1) messages.splice(at + 1);
      m = head;
      if (S.busy) S.busy.msg = head;
      Object.assign(head, {text: "", reasoning: "", tools: [], notes: undefined, note: undefined, noteAdds: undefined, phases: undefined, pending: true});
    };
    Object.assign(m, {error: undefined, errorAfter: undefined, meta: undefined, speed: undefined,
                      stopped: undefined, _n: undefined, _nr: undefined, _t0: undefined, _w: undefined, _th0: undefined});
  } else {
    // (level: the thinking level it was asked with, for its reasoning's card)
    m = {id: uid(), role: "assistant", text: "", reasoning: "", time: Date.now(), level: THINKING.length ? thinkingOf(chat) : null, by: PAGE, ...versions};
    messages.push(m);
  }
  const controller = new AbortController();
  stopNoting();
  S.busy = {controller, msg: m, chat, job: resumeJob || undefined, watch};
  emit();
  if (chat === S.current) scrollDown(true);
  const save = watch ? () => {} : saveChat;        // (followed: the page that asked saves it)

  let body = null;
  if (!resumeJob) {
    const question = messages[messages.length - 2], before = messages.slice(0, -1);
    if (question) {
      delete question.asked;                       // (what the server adds under it for the open plan: it says so again)
      delete question.noted;
      const from = summedUp(chat, before), noted = noteOn() && question.role === "user" && !question.mail &&
        unseen(chat, before.slice(from, -1), from ? chat.compact.note : null);
      if (noted) question.noted = noted;           // (the work note as it is, where the model hasn't read it so)
    }
    body = requestOf(chat, before);
    // (strata_turn: what this answer changes in the chat's folder is undone if it's written again)
    if (body.strata_files) body.strata_turn = m.id;
    // (messages at the next step: any tools, the file tools too)
    if (body.strata_mcp || body.strata_web || body.strata_zim || body.strata_files) S.busy.mail = body.strata_mail = mailKey();
    const plan = openPlan({messages: before});
    if (plan) body.strata_plan = plan;             // the plan it is working through, carried to this turn
    // the server keeps the answer running if this connection drops (a phone's screen sleeping mid-answer, or a reload):
    // the page reconnects to it by id and carries on from the last chunk it read (strata_resume)
    body.strata_resume = true;
    body.strata_of_chat = chat.id;                 // (what it keeps goes when the chat is deleted)
    if (chat.incognito) body.strata_private = true;   // nothing of it on the server's disk: no answer file, no transcript
    else body.strata_keep = chat.id;               // (a long one may keep what the model read of it there: serve/chat_files.py)
  }
  let firstAt = null, thinkStart = null, usage = null, pending = false, lastPaint = 0, jobId = resumeJob, nRecv = 0, finished = false;
  let ended = false;                               // a repaint queued while streaming must not land after the end
  let marked = false;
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
  // messages the model read at this step (the server's "mail" event): this part of the answer ends here, they follow it
  // in the chat, and the answer goes on in a new part under them
  const split = (x) => {
    const batch = uid(), ids = new Set((x.items || []).map((it) => it.id));
    if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
    thinkStart = null;
    const next = {id: uid(), role: "assistant", text: "", reasoning: "", time: m.time, level: m.level, cont: true,
                  job: m.job, pending: m.pending};
    phaseWrites(m);                                 // (this part ends here: its last stretch's clock too)
    for (const p of m.phases || []) { delete p._t0; delete p._n0; }
    delete m.pending; delete m._n; delete m._nr; delete m._t0; delete m._th0;
    if (m._md) m._md = null;
    for (const it of x.items || []) messages.push({id: uid(), role: "user", text: it.text, time: Date.now(), mail: batch});
    if (x.suspect) messages[messages.length - 1].suspect = x.suspect;
    messages.push(next);
    m = next;
    S.busy.msg = next;
    setQueue(chat, queueOf(chat).filter((q) => !ids.has(q.id)));
    save(chat);
    emit();
    if (chat === S.current) scrollDown();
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
        if (j.strata_mcp && j.strata_mcp.event === "mail") { split(j.strata_mcp); continue; }
        if (j.strata_mcp && j.strata_mcp.event === "suspect") {   // orders found in the question's own pasted text
          const q = messages[messages.indexOf(m) - 1];
          if (q && q.role === "user") { q.suspect = {items: j.strata_mcp.items, note: j.strata_mcp.note}; emit(); }
          continue;
        }
        if (j.strata_mcp && j.strata_mcp.event === "asked") {     // what the model read under the question (assistantMessages)
          const q = messages[messages.indexOf(m) - 1];
          if (q && q.role === "user") q.asked = j.strata_mcp.note;
          continue;
        }
        if (j.strata_mcp) {
          onTool(m, j.strata_mcp, watch ? null : chat);
          if (j.strata_mcp.event === "result" && j.strata_mcp.worknote) noteAdd(chat, m, j.strata_mcp.worknote);
          emit();
        }
        const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
        const lastTool = m.tools && m.tools.length ? m.tools[m.tools.length - 1] : null;   // a new round after a tool
        if (d.reasoning_content || d.content) {               // (the line under the answer being written: its tokens so far)
          m._n = (m._n || 0) + 1;
          const now = performance.now();
          m._tokAt = now;                                     // (the last token: past the prompt, whatever /metrics said)
          if (!m._t0) m._t0 = now;
          // (and the last few seconds of it, for the live speed: the oldest sample past the window stays as its start)
          const w = m._w || (m._w = []);
          w.push([now, m._n]);
          while (w.length > 2 && w[1][0] <= now - RATE_WINDOW_MS) w.shift();
        }
        if (d.reasoning_content) {
          if (!firstAt) firstAt = performance.now();
          if (!thinkStart) m._th0 = thinkStart = performance.now();      // (the reasoning's card: its clock)
          m._nr = (m._nr || 0) + 1;                                      // (and its tokens so far)
          if (lastTool && m.reasoning && lastTool.rat === m.reasoning.length) m.reasoning += TOOL_ROUND_SEP;
          newPhase(m, true);                                             // (thinking again after it has written)
          m.reasoning += d.reasoning_content;
        }
        if (d.content) {
          if (!firstAt) firstAt = performance.now();
          if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
          if (lastTool && m.text && lastTool.at === m.text.length) m.text += TOOL_ROUND_SEP;
          phaseWrites(m);
          m.text += d.content;
          if (!marked && marksOf(m).length) { marked = true; emit(); }   // (the option it read in the words: its card lights at once)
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
    setHint(watch ? "" : resumeJob ? "Taking the answer back up…" : "Connection lost. Reconnecting…");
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
    if (r.status === 401) msg = "This server needs an API key. Add it in Settings › Use in other apps.";
    return new Error(msg);
  };
  try {
    if (resumeJob) {
      await follow(new Error("The rest of this answer is gone."));
    } else {
      let r;
      for (;;) {                                   // (Tune for this PC has the model: the question waits for its end)
        while (tuningNow()) await pause(500, controller.signal);
        r = await fetch("v1/chat/completions", {method: "POST", headers: headers(true), body: JSON.stringify(body),
                                                signal: controller.signal});
        if (r.status !== 503 || !(await tuningSaid(r))) break;
        await pause(1500, controller.signal);      // (it began, or was still on, since the last metrics)
      }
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
  phaseWrites(m);
  for (const p of m.phases || []) { delete p._t0; delete p._n0; }
  for (const t of m.tools || []) { delete t._s; delete t._e; delete t._r; }   // (a running tool's clock: this page's only)
  delete m._n; delete m._nr; delete m._t0; delete m._w; delete m._th0; delete m._tokAt;
  m.speed = n ? speedOf(m, n, secs, usage, !resumeJob) : undefined;
  if (keep) m.lost = true;                         // (pending and its id stay: resumePending(true) takes it up later)
  else {
    delete m.pending; delete m.job; delete m.lost;
    for (const x of messages) if (x.job && x.job === jobId && x !== m) delete x.job;   // (an answer in parts)
  }
  if (m._md) m._md = null;
  ended = true;
  // keep the exact token count from the finished answer on screen immediately (no flicker before /api/tokens replies)
  if (chat === S.current && usage && usage.prompt_tokens != null) {
    S.ctx = {tokens: usage.prompt_tokens + (usage.completion_tokens || 0), approx: false, why: "This chat"};
  }
  S.busy = null;
  if (watch) {
    // its own page saves it, and that copy comes here; if none comes (that page was closed), this one is kept
    const shown = messages;
    setTimeout(() => { if (chat.messages === shown && chatById(chat.id) === chat) saveChat(chat); }, ADOPT_MS);
    pull();
  } else saveChat(chat);
  emit();
  if (!watch && !m.stopped && !keep && !(queueOf(chat).length && !m.error))   // (a question queued goes next: not over yet)
    notify(m.error ? "The answer stopped" : questionsOf(m).length ? "Mantissa has a question" : "Your answer is ready", chatTitle(chat), chat.id, () => openChat(chat));
  // (after the page has drawn the answer's bar - copy, regenerate, its numbers - so the chat follows it down to them)
  if (chat === S.current) { requestAnimationFrame(() => scrollDown()); updateCtxMeter(true); }
  // what was typed meanwhile and did not go at a step: the next question - or back in the box after a stop or an error
  if (m.stopped || m.error || keep) queueToBox(chat);
  else if (queueOf(chat).length) sendQueued(chat);
  else if (!watch) afterAnswer(chat);
  resumePending();                                 // the open chat's answer cut off by a reload, now that none runs
  // (the note first: it goes on from what the engine has just read)
  if (!m.error && !m.stopped && !keep && !watch) noteAfter(chat).then(() => { if (!S.busy) nameByModel(chat); });
  setTimeout(nextWaiting, 0);                      // (after its own queue: sendQueued)
}

// ------------------------------------------------------------------ a question sent while another chat answers
// It is in its chat at once and waits there (S.waits); when the answer being written ends, the one that waited longest
// goes, its chat open or not.  A reload drops the wait: the question stays, with Answer under it (chat-view.js).
export const waiting = (c = S.current) => S.waits.includes(c);
const elsewhere = (c) => !!((S.busy && S.busy.chat !== c) || (S.compacting && S.compacting.chat !== c));
const unwait = (c) => { S.waits = S.waits.filter((x) => x !== c); };
async function nextWaiting() {
  if (S.busy || S.compacting || S.reload || S.restart || !S.waits.length) return;
  const [c] = S.waits, last = c.messages[c.messages.length - 1];
  unwait(c);
  if (!last || last.role !== "user") { nextWaiting(); return; }
  const pct = P.auto_compact !== false ? lastAnswerPct(c, c.messages.length - 1) : null;   // (nearly full: compacted first, as in send)
  if (pct != null && pct >= AUTO_COMPACT_PCT) { await compactChat(c, pct); if (S.busy) { S.waits.unshift(c); emit(); return; } }
  answer(null, false, null, c);
}
// the question that waits taken back into the box (Stop, Esc, its Edit)
export function takeBack(c = S.current) {
  if (!waiting(c)) return;
  unwait(c);
  const q = c.messages.pop();
  if (c.messages.length) saveChat(c); else { c.title = ""; unsave(c, false); }   // (its only message: a new chat again)
  S.draft = [q.text, S.draft.trim()].filter(Boolean).join("\n");
  S.pasted = [...(q.pasted || []), ...(S.pasted || [])];
  S.attachments = [...(q.images || []), ...(q.files || []).map((f) => ({...f, kind: "file"})), ...S.attachments];
  emit();
  updateCtxMeter();
  focusInput();
}
// the last question has no answer (deleted, or its page reloaded while it waited): asked again
export function answerLast(c = S.current) {
  if (elsewhere(c)) { if (!waiting(c)) S.waits = [...S.waits, c]; emit(); return; }
  regenerate();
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
// An answer another page asked for (m.by: Same chats everywhere brought it here) is followed, not taken over.
export function resumePending(again = false) {
  const ms = S.current.messages, m = ms[ms.length - 1];
  if (!S.busy && m && m.role === "assistant" && m.pending && m.job && (again || !m.lost)) answer(m.job, !!m.by && m.by !== PAGE);
}
// another page's change just came (sync.js): the open chat's new answer shows as it is written
onPulled((ids) => { if (S.current && ids.has(S.current.id)) resumePending(true); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) resumePending(true); });
if (typeof globalThis.addEventListener === "function")              // the network back (a phone off Wi-Fi a while)
  globalThis.addEventListener("online", () => resumePending(true));

// own: a message of the page's (sendNow, pickChoice), {text} and what else it keeps: the box stays as it is
export async function send(own = null) {
  if (moving) await moving;
  if (!own && S.busy && S.busy.chat === S.current && S.editIndex == null) { if (!S.busy.stopping) enqueue(); return; }
  if (S.reload) { toast("info", "The model is reloading", "Send it once it's back."); return; }
  if (!own && readingHere().length) { toast("info", "Still reading a file", "Send it once its card is ready."); return; }
  if (S.compacting && S.compacting.chat === S.current && S.editIndex == null) {
    if (!own && (S.draft.trim() || S.attachments.length)) { S.compacting.then = true; emit(); }   // (sent once it is compacted)
    return;
  }
  const blank = () => !own && !S.draft.trim() && !S.attachments.length;
  const c = S.current, turn = elsewhere(c);        // (another chat answers: this question goes after it)
  if (blank() || ((S.busy || S.compacting) && !turn)) return;
  if (waiting(c) && S.editIndex == null) {           // (more, while the first waits: one question)
    const q = c.messages[c.messages.length - 1];
    q.text = [q.text, own ? own.text : S.draft.trim()].filter(Boolean).join("\n\n");
    if (own) { saveChat(c); return; }
    const pasted = pastedIn(S.draft, S.pasted), files = S.attachments;
    q.images = [...(q.images || []), ...files.filter((a) => a.kind !== "file")];
    q.files = [...(q.files || []), ...files.filter((a) => a.kind === "file")];
    if (pasted.length) q.pasted = [...(q.pasted || []), ...pasted];
    S.draft = ""; S.attachments = []; S.pasted = [];
    saveChat(c);
    updateCtxMeter();
    return;
  }
  // nearly full: the chat is compacted first, the question waiting in the box
  const pct = P.auto_compact !== false && S.editIndex == null && !turn ? lastAnswerPct(c) : null;
  if (pct != null && pct >= AUTO_COMPACT_PCT) {
    await compactChat(c, pct);
    if (S.current !== c || S.busy || S.compacting || blank()) return;
  }
  let gone = [];
  if (S.editIndex != null) gone = c.messages.splice(S.editIndex);   // the edited message and every answer after it
  dropStaleCompact(c);
  // (typed with a question of the model's open: the question goes with it, and the options clicked before typing)
  const files = own ? [] : S.attachments, pasted = own ? [] : pastedIn(S.draft, S.pasted);
  c.messages.push({id: uid(), role: "user", ...(own || {text: S.draft.trim(), ...typedAnswer(c.messages)}), ...(pasted.length ? {pasted} : {}),
                   images: files.filter((a) => a.kind !== "file"), files: files.filter((a) => a.kind === "file"), time: Date.now()});
  for (const m of c.messages) if (m.picks && m.role === "assistant") delete m.picks;
  if (!own) { S.draft = ""; S.attachments = []; S.pasted = []; }
  endEdit();                                       // (an edit sent: what was being typed before it is back)
  S.view = "chat";
  saveChat(c);
  if (!c.incognito) store.set("current-chat", c.id);
  focusInput();
  if (gone.length) {                               // (the folder as it was before those answers)
    S.sending = c;
    await rewindFiles(c, gone);
    S.sending = null;
  }
  if (elsewhere(c)) {
    unwait(c);
    S.waits = [...S.waits, c];
    emit();
    scrollDown(true);
    updateCtxMeter();
    return;
  }
  await answer(null, false, null, c);
}
// a message of the app's own, sent as the user's (Start the plan, Continue): what they were typing stays in the box
export function sendNow(text) {
  if (S.busy || S.reload || S.compacting || S.editIndex != null || moving) return;
  send({text});
}
// a reply to text selected in an answer (reply.js), that text quoted above it: as if typed, without touching the box.
// false: it can't go now, and stays where it was written
export function sendReply(text) {
  const c = S.current, b = S.busy;
  if (S.editIndex != null || (b && b.chat === c && b.stopping)) return false;
  if (S.reload) { toast("info", "The model is reloading", "Send it once it's back."); return false; }
  if (S.compacting && S.compacting.chat === c) { toast("info", "This chat is being compacted", "Send it once it's done."); return false; }
  if (b && b.chat === c) { enqueue(text); return true; }
  // (nearly full: it waits in the box while the chat is compacted, as a question typed there)
  const pct = P.auto_compact !== false && !elsewhere(c) ? lastAnswerPct(c) : null;
  if (pct != null && pct >= AUTO_COMPACT_PCT && !S.draft.trim() && !S.attachments.length) { S.draft = text; send(); return true; }
  send({text, ...typedAnswer(c.messages)});
  return true;
}
// option `k` of question `q` of the answer `m`, clicked (choices.js): kept on its card while its other questions wait,
// sent once the last is answered - until then another option can be clicked instead
export function pickChoice(m, q, k) {
  const c = S.current, st = choiceState(c.messages, m);
  if (!st || !st.open || st.sent[q] !== false || !st.qs[q].options[k] || S.busy || S.reload || S.compacting || moving) return;
  cancelEdit();
  m.picks = st.picks.map((p, i) => (i === q ? k : st.sent[i] ? null : p));
  const picks = st.picks.map((p, i) => (i === q ? k : p));
  if (picks.includes(null)) { persist(c); emit(); return; }
  send({text: picksText(st.qs, picks), picks});
}
// answers taken out of a chat: the files they made in its folder go, the ones they changed come back
// (orphans: answers deleted on their own, whose changes stay until an answer before them is undone)
// (back: they are set aside, their files too, and these messages - set aside earlier, or none - take their place)
const answerIds = (ms, deep) => ms.filter((x) => x.role === "assistant")
  .flatMap((x) => [x.id, ...(deep ? (x.others || []).flatMap((v) => answerIds(v.msgs, true)) : [])]);
export async function rewindFiles(c, gone, back = null) {
  const turns = answerIds(gone, !back);
  if (!turns.length) return;
  const body = {chat: c.id, turns, orphans: c.orphans || [], ...(back ? {keep: true, back} : {})};
  try { await api("api/files/rewind", {method: "POST", body}); } catch (e) { /* no folder */ }
}
// one message out of the chat, the user's or an answer, with Undo; the last answer's files go with it once Undo is gone,
// an earlier one's stay, as the answers after it built on them
export function deleteMessage(m) {
  const c = S.current, ms = c.messages, i = ms.indexOf(m);
  if (i < 0) return;
  if (S.busy && S.busy.chat === c) { toast("warn", "Still writing", "Stop the answer first."); return; }
  // (the answer to an option clicked: the click goes with it, and its card can be answered again)
  const from = m.role === "assistant" && isQuiet(ms, i - 1) ? i - 1 : i, gone = ms.splice(from, i - from + 1);
  if (i === from + gone.length - 1 && i === ms.length) unwait(c);   // (the question that waited)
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
    if (!c.messages.includes(m)) c.messages.splice(Math.min(from, c.messages.length), 0, ...gone);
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
    if (c.messages.slice(from).some((x) => x.role === "assistant")) {
      c.orphans = [...(c.orphans || []), m.id].slice(-60);
      saveChat(c);
    } else {
      await rewindFiles(c, [m]);
    }
  }, 6100);
}
// ------------------------------------------------------------------ an answer written again
// The answers before it are kept ("‹ 2/3 ›" on its bar): each version is the chat from that answer on - the messages after
// it too, the summary and the orphans that went with them.  The answer shown holds the others: m.others, in the order they
// were written, and m.nth, its own place among them.  Their files are set aside with them (serve/workspace.py Journal).
let moving = null;                                // a version's files being swapped: the next question waits for them
export const versionsOf = (m) => (m.others && m.others.length ? {n: m.others.length + 1, i: m.nth || 0} : null);
// the chat's messages from `i` on, taken out: all the versions there, in order, and whether what was shown is one of
// them (an answer that failed before it wrote anything is not kept)
function setAside(c, i) {
  const msgs = c.messages.splice(i), head = msgs[0], versions = [...(head.others || [])];
  const kept = msgs.length > 1 || !!head.text || !!(head.tools || []).length;
  if (kept) versions.splice(head.nth || 0, 0, {msgs, compact: c.compact, orphans: c.orphans});
  delete head.others;
  delete head.nth;
  return {msgs, versions, kept};
}
function bringBack(c, v, others, nth) {
  if (others.length) Object.assign(v.msgs[0], {others, nth});
  c.messages.push(...v.msgs);
  c.compact = v.compact;
  c.orphans = v.orphans;
}
export async function showVersion(m, k) {
  const c = S.current, i = c.messages.indexOf(m), at = versionsOf(m);
  if (S.busy || S.reload || S.compacting || moving || i < 0 || !at || k < 0 || k >= at.n || k === at.i) return;
  cancelEdit();
  const orphans = c.orphans, {msgs, versions, kept} = setAside(c, i);
  if (!kept && k > at.i) k--;
  const [v] = versions.splice(k, 1);
  bringBack(c, v, versions, k);
  persist(c);
  emit();
  updateCtxMeter();
  if (![...msgs, ...v.msgs].some((x) => (x.tools || []).length)) return;
  moving = rewindFiles({id: c.id, orphans}, msgs, [...answerIds(v.msgs), ...(v.orphans || [])]);
  await moving;
  moving = null;
  emit();                                         // (the Preview reads its file again)
}
export const regenerate = () => regenerateAt(S.current.messages[S.current.messages.length - 1]);
// (an answer before the last: what came after it stays with the version set aside)
export async function regenerateAt(m) {
  const c = S.current, ms = c.messages;
  let i = ms.indexOf(m);
  if (S.busy || S.reload || S.compacting || moving || i < 0) return;
  if (m.role === "assistant") while (i > 0 && ms[i - 1].role === "assistant") i--;
  else i++;
  if (!i) return;
  cancelEdit();
  if (i < ms.length) {
    if (ms.slice(i + 1).some((x) => x.role === "user" && !x.mail)) toast("info", "The messages after it stay with the earlier answer", "", 5000);
    const {msgs, versions, kept} = setAside(c, i);
    dropStaleCompact(c);
    moving = rewindFiles(c, msgs, kept ? [] : null);
    await moving;
    moving = null;
    if (S.current !== c || S.busy) {               // (another chat opened meanwhile: as it was)
      const v = kept ? versions.pop() : {msgs, compact: c.compact, orphans: c.orphans};
      bringBack(c, v, versions, versions.length);
      if (kept) rewindFiles(c, [{role: "assistant", id: ""}], answerIds(msgs));
      return;
    }
    answer(null, false, versions.length ? {others: versions, nth: versions.length} : null);
  } else answer();
}
// a new chat with this one up to the answer: its own copy of the messages, the same instructions and thinking
export async function forkChat(m) {
  const c = S.current, i = c.messages.indexOf(m);
  if (i < 0) return;
  const keep = {};
  const messages = c.messages.slice(0, i + 1).map((x) => {
    const y = {...x, id: uid()};
    keep[x.id] = y.id;
    for (const k of Object.keys(y)) if (k.startsWith("_") || k === "others" || k === "nth" || k === "pending" || k === "job" || k === "lost") delete y[k];
    return y;
  });
  const f = {...newChatObj(), title: `${chatTitle(c)} · fork`, named: "fork", messages, system: c.system, thinking: c.thinking,
             thinkingFor: c.thinkingFor, ...(c.folder ? {folder: c.folder} : {}), ...(c.safe ? {safe: c.safe} : {}),
             ...(c.note && i === c.messages.length - 1 ? {note: c.note} : {})};   // (the work note as the user saved it)
  // its folder: the chat's files as they were after this answer
  try { await api("api/files/fork", {method: "POST", body: {chat: c.id, to: f.id, keep}}); } catch (e) { /* no folder */ }
  S.chats.unshift(f);
  persist(f);
  openChat(f);
  toast("info", "Chat forked", chatTitle(f));
}
export function editMessage(i) {
  if (waiting() && i === S.current.messages.length - 1) { takeBack(); return; }
  if (S.busy || S.compacting) { toast("warn", "Still writing", "Stop the answer first."); return; }
  const m = S.current.messages[i];
  if (S.editIndex == null) S.aside = {draft: S.draft, attachments: S.attachments, pasted: S.pasted};
  S.editIndex = i;
  S.draft = m.text || "";
  S.pasted = m.pasted || [];
  S.attachments = [...(m.images || []).filter((a) => a.url).map((a) => ({...a, kind: a.kind === "video" ? "video" : "image"})),
                   ...(m.files || []).filter((f) => f.text != null).map((f) => ({...f, kind: "file"}))];
  emit();
  focusInput();
  updateCtxMeter();
}
// the edit is over: the words the box had before it are back
function endEdit() {
  if (S.editIndex == null) return;
  S.editIndex = null;
  Object.assign(S, S.aside || {draft: "", attachments: [], pasted: []});
  S.aside = null;
}
export function cancelEdit() {
  if (S.editIndex == null) return;
  endEdit();
  emit();
  updateCtxMeter();
}
export function stopAnswer() {
  if (S.compacting) S.compacting.controller.abort();
  const b = S.busy;
  if (!b) return;
  b.stopping = true;                               // (the box's Send does not queue for it any more)
  queueToBox(b.chat);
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
// (c: the chat it was added in - another one may be open once it has been read)
function attached(a, c = S.current) {
  if (c !== S.current) { attachTo(c, [].concat(a)); return; }
  S.attachments = [...S.attachments, ...[].concat(a)];
  emit();
  updateCtxMeter();
}
// the same file twice (dropped again, picked again while it was being read) is attached once: src is its name, size and
// date, kept on what it became (a PDF's pages each carry it)
const srcOf = (f) => (f && f.name && f.size != null ? `${f.name}|${f.size}|${f.lastModified || 0}` : null);
function already(f) {
  const src = srcOf(f);
  if (!src || !(S.attachments.some((a) => a.src === src) || (S.reading || []).some((r) => r.src === src))) return false;
  toast("info", "Already attached", f.name);
  return true;
}
function asDataUrl(f, kind) {
  const r = new FileReader(), src = srcOf(f), c = S.current;
  const hashP = typeof f.arrayBuffer === "function" ? f.arrayBuffer().then(sha256Key, () => null) : Promise.resolve(null);
  r.onload = async () => {
    const hash = await hashP;
    attached({kind, name: f.name || `pasted ${kind}`, url: r.result, ...(hash ? {hash} : {}), ...(src ? {src} : {})}, c);
  };
  r.onerror = () => toast("error", "The file could not be read", `${f.name}: ${r.error ? r.error.message : "the browser could not open it"}.`);
  r.readAsDataURL(f);
}
// the files still being read by the server for the open chat (their cards in the box)
export const readingHere = () => (S.reading || []).filter((r) => r.chat === S.current);
export function addFiles(files) {
  for (const f of files) {
    if (already(f)) continue;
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
    const r = new FileReader(), c = S.current;
    r.onload = () => {
      const text = String(r.result);
      // a text name on a file that is not UTF-8 text (UTF-16, Latin-1, a binary): the server knows more encodings and
      // says what it is
      if (text.includes("\u0000") || text.includes("\ufffd")) { addViaServer(f, c); return; }
      // past the size the context surely holds (about 4 bytes a token), its tokens are counted before it is attached
      if (f.size > textLimit()) { attachIfFits(f, text, c); return; }
      attached({kind: "file", name: f.name, text, ...(srcOf(f) ? {src: srcOf(f)} : {})}, c);
    };
    r.readAsText(f);
  }
}
// a long text pasted in the box: a file card instead, so the box stays short (Settings › Chat defaults, on by default)
const PASTE_MIN = 4000;                          // characters: about a page and a half
export const pasteAsFile = () => store.get("paste-file", true);
export function setPasteAsFile(on) { store.set("paste-file", !!on); emit(); }
export function pasteLong(text) {
  if (!pasteAsFile() || text.length < PASTE_MIN) return false;
  const names = new Set(S.attachments.map((a) => a.name));
  let name = "Pasted text.txt";
  for (let n = 2; names.has(name); n++) name = `Pasted text ${n}.txt`;
  const size = new TextEncoder().encode(text).length;
  if (size > textLimit()) attachIfFits({name, size}, text);
  else attached({kind: "file", name, text, pasted: true});
  return true;
}
// a pasted text's card put back in the box as text
export function unpaste(i) {
  const a = S.attachments[i];
  S.draft = S.draft.trim() ? `${S.draft.replace(/\s+$/, "")}\n\n${a.text}` : a.text;
  S.pasted = [...(S.pasted || []), a.text];
  removeAttachment(i);
  focusInput();
}
// a big text file: its real tokens (the server's tokenizer), attached when they fit in the context with the chat so far
// and room for the answer (ANSWER_ROOM) - a byte count says little (LaTeX, code and Italian are not 4 bytes a token).
// The server can't count (stopped, an older one): attached, with the estimate and a warning
const answerRoom = (max) => Math.min(8192, Math.round(max / 8));
async function attachIfFits(f, text, c = S.current) {
  const max = S.health.max_context;
  let tokens = null;
  try { tokens = (await api("api/tokens", {method: "POST", body: {text}})).tokens; } catch { /* below */ }
  if (typeof tokens !== "number" || !max) {
    attached({kind: "file", name: f.name, text, ...(srcOf(f) ? {src: srcOf(f)} : {})}, c);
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
  attached({kind: "file", name: f.name, text, ...(srcOf(f) ? {src: srcOf(f)} : {})}, c);
  toast("info", "Attached", `${f.name}: ${fmt(tokens)} tokens of the ${ctxfmt(max)}-token context.`, 6000);
}
// one file read by the server: its text arrives as an ordinary text part, a scanned PDF's pages as pictures for the
// vision path like any attached image; the toast says what came of it, and anything unreadable says why
export async function addViaServer(f, c = S.current) {
  if (f.size > ATTACH_MAX) { toast("warn", "File too large", `${f.name} is over ${sizeLabel(ATTACH_MAX)}.`); return; }
  if (already(f)) return;
  // its card shows at once and waits there (chat-view.js), and Send waits for it
  const src = srcOf(f), reading = {src, name: f.name || "file", chat: c}, mark = src ? {src} : {};
  S.reading = [...(S.reading || []), reading];
  emit();
  try { await readViaServer(f, mark, c); } finally { S.reading = (S.reading || []).filter((r) => r !== reading); emit(); }
}
async function readViaServer(f, mark, c) {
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
    attached((j.images || []).map((im, k) => ({kind: "image", name: `${f.name} · page ${k + 1}`, url: im.data, ...mark})), c);
    toast("info", `${what} attached as pictures`, `${f.name}: ${j.pages} page${j.pages > 1 ? "s" : ""}` +
      (j.note ? ` (${j.note})` : "") + ". It has no text layer; dense pages read better as text than as pictures.", 9000);
    return;
  }
  attached({kind: "file", name: f.name, text: j.text, ...mark}, c);
  if (j.format !== "text file" || j.truncated)
    toast(j.truncated ? "warn" : "success", `${what} attached`, `${f.name}: ${fmt(j.text.length)} characters${j.pages ? ` from ${j.pages} pages` : ""}` +
      (j.truncated ? " - the rest is over the limit for this model's context." : "."), 8000);
}
// i: one attachment's index, or a PDF's pages' indexes (its card's ×)
export function removeAttachment(i) {
  const gone = new Set([].concat(i));
  S.attachments = S.attachments.filter((_, k) => !gone.has(k));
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
    `## ${S.health.model}\n\n${m.reasoning ? `<details><summary>Thinking</summary>\n\n${m.reasoning}\n\n</details>\n\n` : ""}${tools(m)}${shownText(m.text) || m.error || ""}\n`).join("\n");
  download(`mantissa-chat-${new Date(c.updated || Date.now()).toISOString().slice(0, 16).replace(/[:T]/g, "-")}.md`, md, "text/markdown");
}

// ------------------------------------------------------------------ clear this browser
// its chats and settings, and what the server keeps for those chats: the copies of their files, the last day's answers
// (with Same chats everywhere the server keeps the chats too, for every device: those stay, and the page says so)
export async function clearBrowser() {
  const shared = syncOn(), pc = here("this machine", "your PC");
  const ok = await confirmDialog("Clear this browser's chats and settings?",
    (shared ? `<p>Same chats everywhere is on, so your chats come back from ${pc}. Turn it off first to delete them.</p>` : "") +
    `<p>Deletes every chat, folder, setting and the API key in this browser${shared ? "" : `, and the files and answers ${pc} keeps for them`}. Models stay.</p>`,
    "Clear everything", true);
  if (!ok) return;
  if (S.busy) stopAnswer();
  stopNoting();
  if (!shared) {
    try { await api("api/files/forget", {method: "POST", body: {chats: [...S.chats.map((c) => c.id), ...leaving]}}); }
    catch (e) { toast("error", "Nothing was cleared", e.message, 8000); return; }
  }
  try { await db.clear(); } catch (e) { /* nothing stored there */ }
  try {
    for (const k of Object.keys(localStorage)) if (["mantissa.", ...OLD_PREFIXES].some((p) => k.startsWith(p)) && !/\.(theme|scheme)$/.test(k)) localStorage.removeItem(k);
  } catch (e) { /* ignore */ }
  location.reload();
}

export const ctxLabel = () => (S.health.max_context ? ctxfmt(S.health.max_context) : "");
export {SPRITE};
