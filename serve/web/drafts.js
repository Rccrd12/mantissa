// serve/web/drafts.js - what is typed in the message box and not sent yet: a draft for each chat, back when its chat is
// opened again and after a restart.  The box itself is S.draft and S.attachments (state.js), for the chat that is open.
// Kept in this browser ("mantissa.drafts", by chat; one for a new chat), its text files with it and which of its words
// were pasted (guard.js); pictures stay in this page only (too big for localStorage).  An incognito chat's is never kept.
import {store} from "./lib.js";
import {pastedIn} from "./guard.js";
import {S, onChange} from "./state.js";

const KEY = "drafts", NEW = "new";
const FILES_MAX = 300000;                         // characters of attached text kept for a chat
const inPage = new Map();                         // key -> its attachments, pictures too
const keyOf = (c) => (c.messages.length ? c.id : NEW);
// the box's own words: while a message is edited they wait aside (chats.js editMessage)
const typed = () => (S.editIndex != null && S.aside ? S.aside : S);

function put(key, text, attachments, pieces) {
  if (attachments.length) inPage.set(key, attachments); else inPage.delete(key);
  const all = store.get(KEY, {}) || {}, was = JSON.stringify(all[key]);
  const files = attachments.filter((a) => a.kind === "file" && a.text != null);
  const fit = files.reduce((n, a) => n + a.text.length, 0) <= FILES_MAX;
  const pasted = pastedIn(text, pieces);
  if (text.trim() || (files.length && fit)) all[key] = {text, ...(files.length && fit ? {files} : {}), ...(pasted.length ? {pasted} : {})};
  else delete all[key];
  if (JSON.stringify(all[key]) !== was) store.set(KEY, all);
}
let last = {};                                    // the chat, its key and the words kept last
export function keepDraft(c = S.current) {
  clearTimeout(timer);
  timer = null;
  if (!c || c.incognito) return;
  const {draft, attachments, pasted} = typed(), key = keyOf(c);
  if (last.c === c && last.key !== key) put(last.key, "", []);   // (a new chat's first message sent: no longer the new chat's)
  if (last.c !== c || last.key !== key || last.draft !== draft || last.attachments !== attachments) put(key, draft, attachments, pasted);
  last = {c, key, draft, attachments};
}
// chat `c` opened: its own draft in the box
export function takeDraft(c = S.current) {
  const d = (!c.incognito && (store.get(KEY, {}) || {})[keyOf(c)]) || {};
  S.draft = d.text || "";
  S.pasted = d.pasted || [];
  S.attachments = (!c.incognito && inPage.get(keyOf(c))) || d.files || [];
  last = {c, key: keyOf(c), draft: S.draft, attachments: S.attachments};
}
// something attached to a chat no longer open (a PDF still being read when another chat was opened)
export function attachTo(c, items) {
  if (c.incognito) return;
  const key = keyOf(c), d = (store.get(KEY, {}) || {})[key] || {};
  put(key, d.text || "", [...(inPage.get(key) || d.files || []), ...items], d.pasted);
}
export const dropDraft = (c) => put(keyOf(c), "", []);
// at the start: the drafts of chats that are gone go too
export function pruneDrafts(chats) {
  const all = store.get(KEY, {}) || {}, ids = new Set(chats.map((c) => c.id)), gone = Object.keys(all).filter((k) => k !== NEW && !ids.has(k));
  if (!gone.length) return;
  for (const k of gone) delete all[k];
  store.set(KEY, all);
}

// kept a moment after the typing pauses, and at once when the page goes
let timer = null;
onChange(() => {
  const {draft, attachments} = typed();
  if (timer || !S.current || (last.c === S.current && last.key === keyOf(S.current) && last.draft === draft && last.attachments === attachments)) return;
  timer = setTimeout(keepDraft, 400);
});
addEventListener("pagehide", () => keepDraft());
