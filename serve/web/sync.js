// serve/web/sync.js - Settings › Use on other devices's Same chats everywhere (serve/chat_sync.py): with it on, this page
// sends the PC each chat it saves (chats.js persist, a third of a second later) and each it deletes, and takes the chats
// another browser changed, the deleted ones gone, and the folders: as soon as the metrics poll (server.js, every second,
// every 5 s hidden) brings a new chats_rev, when the page shows again, and every 15 s besides.  An answer another page
// is writing shows here as it is written: chats.js follows its stream once its chat comes (onPulled).  Every request gives up after
// 15 s, so a stalled one never stops the next pulls.  A chat's
// time is `edited` (any change persist saved: a pin, a folder, a message) or else `updated`; the newer copy wins.
// Incognito chats are never sent.  Off (the server says so), nothing is sent and nothing is asked again until it shows.
import {api, db, store} from "./lib.js";
import {S, emit} from "./state.js";

let on = false, started = false, pulling = null, seenRev = null;
const LIMIT_MS = 15000;
const timed = () => (typeof AbortSignal !== "undefined" && AbortSignal.timeout ? AbortSignal.timeout(LIMIT_MS) : undefined);
const call = (path, opts = {}) => api(path, {...opts, signal: timed()});
const waiting = new Map();          // chat id -> its send's timer
const SEND_MS = 300;                // (a burst of saves - a message sent, its answer started - goes as one)
let pulled = () => {};
// chats.js: told the ids of the chats another page changed, after each pull that brought some
export const onPulled = (f) => { pulled = f; };
const stamp = (c) => c.edited || c.updated || 0;
const plain = (c) => JSON.parse(JSON.stringify(c));
const quiet = () => {};

export const syncOn = () => on;
const shareable = (c) => c && !c.incognito && Array.isArray(c.messages) && c.messages.length > 0;

async function send(c, force = false) {
  try { await call("api/sync/chat", {method: "POST", body: {chat: plain(c), force}}); }
  catch (e) { if (e.status === 409) on = false; }
}

// a chat persist just saved (its edited time set there)
export function syncChat(c, force = false) {
  if (!on || !shareable(c)) return;
  clearTimeout(waiting.get(c.id));
  waiting.set(c.id, setTimeout(() => { waiting.delete(c.id); send(c, force); }, SEND_MS));
}

export function syncDelete(c) {
  if (!on || !c) return;
  clearTimeout(waiting.get(c.id));
  call("api/sync/delete", {method: "POST", body: {id: c.id, at: Date.now()}}).catch(quiet);
}

// the folders changed here (chats.js saveFolders): the whole list, with when
export function syncFolders() {
  const at = Date.now();
  store.set("folders-at", at);
  if (on) call("api/sync/folders", {method: "POST", body: {folders: S.folders, at}}).catch(quiet);
}

function remove(c) {
  S.chats = S.chats.filter((x) => x !== c);
  db.del(c.id).catch(quiet);
}

async function pullNow() {
  let ix;
  seenRev = S.metrics && S.metrics.chats_rev;
  try { ix = await call("api/sync"); } catch (e) { return false; }
  on = !!ix.on;
  if (!on) return false;
  let changed = false;
  const came = new Set();
  const here = new Map(S.chats.map((c) => [c.id, c]));
  const writing = (c) => S.busy && S.busy.chat === c;
  for (const [id, e] of Object.entries(ix.chats || {})) {
    const have = here.get(id);
    if (e.deleted) {
      // (the open chat stays until it is left: it never vanishes under the reader)
      if (have && stamp(have) <= e.deleted && !writing(have) && S.current !== have) { remove(have); changed = true; }
      continue;
    }
    if ((have && stamp(have) >= (e.updated || 0)) || (have && writing(have))) continue;
    let c;
    try { c = (await call(`api/sync/chat?id=${encodeURIComponent(id)}`)).chat; } catch (err) { continue; }
    if (!c || !Array.isArray(c.messages)) continue;
    try { await db.put(c); } catch (err) { /* kept in the page until the next load */ }
    const now = S.chats.find((x) => x.id === id);
    if (now) {                                   // (the same object: the open chat shows the new messages)
      if (writing(now)) continue;
      for (const k of Object.keys(now)) if (!(k in c)) delete now[k];
      Object.assign(now, c);
    } else S.chats.push(c);
    came.add(id);
    changed = true;
  }
  // what this browser has that the PC doesn't, or older there
  for (const c of S.chats) {
    const e = (ix.chats || {})[c.id];
    if (shareable(c) && !writing(c) && (!e || (!e.deleted && (e.updated || 0) < stamp(c)) || (e.deleted && e.deleted < stamp(c)))) send(c);
  }
  // the folders: the latest list wins; the first time, this browser's own are added to the PC's
  const mine = store.get("folders-at", 0), theirs = ix.folders_at || 0, list = ix.folders || [];
  if (!mine && S.folders.length) {
    const ids = new Set(list.map((f) => f.id));
    S.folders = [...list, ...S.folders.filter((f) => !ids.has(f.id))];
    store.set("folders", S.folders);
    syncFolders();
    changed = true;
  } else if (theirs > mine) {
    S.folders = list;
    store.set("folders", S.folders);
    store.set("folders-at", theirs);
    changed = true;
  } else if (mine > theirs) {
    call("api/sync/folders", {method: "POST", body: {folders: S.folders, at: mine}}).catch(quiet);
  }
  if (changed) {
    S.chats.sort((a, b) => b.updated - a.updated);
    emit();
  }
  if (came.size) pulled(came);
  return true;
}

// one pull at a time
export function pull() {
  if (!pulling) pulling = pullNow().finally(() => { pulling = null; });
  return pulling;
}

// after the chats are loaded (app.js): now, every 15 s while the page shows, and when it shows again
export function startSync() {
  if (started) return;
  started = true;
  pull();
  setInterval(() => { if (document.visibilityState === "visible") pull(); }, 15000);
  // (another browser saved: the metrics poll's chats_rev moved - checked every second, nothing asked of the server)
  setInterval(() => {
    const rev = S.metrics && S.metrics.chats_rev;
    if (rev != null && rev !== seenRev) pull();
  }, 1000);
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") pull(); });
}
