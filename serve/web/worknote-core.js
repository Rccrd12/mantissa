// serve/web/worknote-core.js - the work note of a long job with tools, as data: what a call of the model adds to it, how
// it reads, and what of it the model hasn't read yet.  No page in here (tests run it in Node); its panel: worknote.js.
//
// A note: {goal, avoid: [text], done: [{text, by}], check: [text], failed: [text], next, time}.  `by`: the command that
// ended well before the model said it was done (serve/worknote.py); `check`: said done, nothing ran to prove it.
// An answer keeps the note as it left it (m.note); the chat keeps the one the user saved (c.note): the newest is the note.
// What was asked of the model after an answer ended (chats.js askNote) is the answer's too (m.noteAdds), outside its text.
export const LINES = ["avoid", "done", "check", "failed"];
const MOST = {avoid: 12, done: 24, check: 12, failed: 16};     // lines a part keeps: past them the oldest goes (avoid: the newest)
export const TITLES = {goal: "Goal", avoid: "Don't", done: "Done", check: "Not checked yet", failed: "Tried, didn't work", next: "Next step"};

const lineOf = (x) => (typeof x === "string" ? {text: x} : x || {});
// two lines that say the same: the letters and digits, whatever the case, the spaces and the punctuation
const keyOf = (s) => String(s || "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
// a line's words, the articles and the like aside (English and Italian: in another language they count as words)
const SMALL = new Set(("a an the of to in is it and or for with by il lo la le i gli l un una di da del della dei e ed è o per con su che").split(" "));
const wordsOf = (s) => (String(s || "").toLowerCase().match(/[\p{L}\p{N}_.:/\\=%-]+/gu) || []).map((w) => w.replace(/^[.:]+|[.:]+$/g, ""))
  .filter((w) => /[\p{L}\p{N}]/u.test(w) && !SMALL.has(w));
const plain = (w) => /^\p{L}+$/u.test(w);
function sameWord(a, b) {                         // ("chars" and "characters", "importo" and "importi"; a name or a number only as it is)
  if (a === b) return true;
  if (!plain(a) || !plain(b)) return false;
  let k = 0;
  while (k < a.length && a[k] === b[k]) k++;
  return k >= 4 && k >= 0.7 * Math.min(a.length, b.length);
}
const denies = (s) => /\b(no|not|non|never|mai|without|senza)\b|n['’]t\b/i.test(s);
// whether line `b` says all that line `a` says: the same words, in whatever order, and both or neither with a "not"
function within(a, b) {
  const x = wordsOf(a), y = wordsOf(b);
  return x.length > 1 && denies(a) === denies(b) && x.every((w) => y.some((v) => sameWord(w, v)));
}
export const isEmpty = (n) => !n || !(n.goal || n.next || LINES.some((k) => (n[k] || []).length));
export const copyOf = (n) => ({goal: (n && n.goal) || "", avoid: [...((n && n.avoid) || [])], done: ((n && n.done) || []).map((d) => ({...lineOf(d)})),
                               check: [...((n && n.check) || [])], failed: [...((n && n.failed) || [])], next: (n && n.next) || ""});

// `add` (a work_note call's, or {proved: a command that ended well}) put into `note`: a new note, nothing lost from the
// old one but a next step replaced or done
export function applyNote(note, add) {
  const n = copyOf(note);
  if (!add) return n;
  const put = (part, line) => {
    const list = n[part], text = lineOf(line).text, key = keyOf(text);
    if (!key) return;
    let at = list.findIndex((x) => keyOf(lineOf(x).text) === key || within(text, lineOf(x).text));
    if (at >= 0) { if (part === "done" && line.by) list[at].by = line.by; return; }
    at = list.findIndex((x) => within(lineOf(x).text, text));      // (it says that and more: in its place)
    if (at >= 0) { list[at] = part === "done" && !line.by && list[at].by ? {...line, by: list[at].by} : line; return; }
    if (part === "avoid" && list.length >= MOST.avoid) return;
    list.push(line);
    if (list.length > MOST[part]) list.shift();
  };
  const drop = (part, text) => { n[part] = n[part].filter((x) => keyOf(lineOf(x).text) !== keyOf(text)); };
  if (add.proved) {                                // what waited for a check is done, by this command
    for (const text of n.check) put("done", {text, by: add.proved});
    n.check = [];
  }
  if (add.goal) n.goal = add.goal;
  for (const text of add.avoid || []) put("avoid", text);
  for (const text of add.failed || []) put("failed", text);
  for (const text of add.done || []) { drop("check", text); put("done", add.by ? {text, by: add.by} : {text}); }
  for (const text of add.check || []) if (!n.done.some((d) => keyOf(d.text) === keyOf(text))) put("check", text);
  if (add.next != null) n.next = add.next;         // ("": nothing is left to do)
  else if (n.next && [...(add.done || []), ...(add.check || [])].some((t) => keyOf(t) === keyOf(n.next))) n.next = "";
  return n;
}

// the note as the model reads it ("" when it has nothing)
export function noteText(n) {
  if (isEmpty(n)) return "";
  const out = [], list = (title, lines) => { if (lines.length) out.push(`${title}:\n${lines.map((x) => `- ${x}`).join("\n")}`); };
  if (n.goal) out.push(`Goal: ${n.goal}`);
  list("Don't", n.avoid || []);
  list("Done", (n.done || []).map(lineOf).map((d) => (d.by ? `${d.text} (checked by running: ${d.by})` : d.text)));
  list("Changed but not checked yet", n.check || []);
  list("Tried and didn't work, don't try again", n.failed || []);
  if (n.next) out.push(`Next step: ${n.next}`);
  return out.join("\n");
}
const AFTER_SUMMARY = "Your work note of this job, word for word as you and the user left it. Where it and the summary differ, the note is right:\n\n";
const UNDER_QUESTION = "(Mantissa's note, not shown to the user: the work note of this job as it is now, word for word.)\n\n";
const EMPTIED = "(Mantissa's note, not shown to the user: the user emptied the work note of this job.)";
export const summaryNote = (n) => { const t = noteText(n); return t && AFTER_SUMMARY + t; };
export const questionNote = (n) => { const t = noteText(n); return t ? UNDER_QUESTION + t : EMPTIED; };

// the chat's note after `msgs`: the last answer's that wrote one, or the user's when it is newer; null without one
export function noteOf(chat, msgs = chat.messages) {
  let last = null;
  for (let i = msgs.length - 1; i >= 0 && !last; i--) last = msgs[i].note || null;
  const own = chat.note;
  const n = own && (!last || (own.time || 0) >= (last.time || 0)) ? own : last;
  return isEmpty(n) ? null : n;
}

// the note as the model knows it from what it is sent, `msgs` being the messages after the summary: the note under the
// summary (`start`) or under a question, then what its own calls added.  What it added after an answer comes from that
// same conversation, so it knows it too.  An answer that ended in an error isn't sent.
export function noteRead(start, msgs) {
  let n = copyOf(start);
  for (const m of msgs) {
    if (m.role === "user") { if (m.noted) n = copyOf(m.noted); }
    else if (!m.error) {
      for (const t of m.tools || []) if (t.worknote && t.result != null) n = applyNote(n, t.worknote);
      for (const add of m.noteAdds || []) n = applyNote(n, add);
    }
  }
  return n;
}
// the chat's note when what the model is sent doesn't tell it whole (the user corrected it, the answer that wrote it ended
// in an error): it goes under the next question.  Else null: nothing is added to the prompt.
export function unseen(chat, msgs, start) {
  const now = noteOf(chat);
  return noteText(now) !== noteText(noteRead(start, msgs)) ? copyOf(now) : null;
}

// Where the work of `msgs` stands, for the server to say what is done and when to ask for the note (serve/worknote.py
// Track): whether a tool did something, the last command that proved something (`by`), whether anything changed after it,
// how many calls there were, and what the note has.
const CHANGES = ["workspace_write", "workspace_edit", "workspace_delete"];
const ran = (t) => t.result != null && t.state !== "skipped" && !t.plan && t.name !== "work_note";
export function soFar(msgs, note = null) {
  const out = {worked: false, changed: false, by: null, calls: 0, noted: !isEmpty(note), goal: !!(note && note.goal)};
  for (const m of msgs) for (const t of m.tools || []) {
    if (!ran(t)) continue;
    out.calls++;
    if (t.ok) out.worked = true;
    if (t.ok && t.worknote && t.worknote.proved) Object.assign(out, {by: t.worknote.proved, changed: false});
    else if (t.ok ? CHANGES.includes(t.name) : t.name === "run_command") Object.assign(out, {by: null, changed: true});
  }
  return out;
}

// a job: its note begun, or as many calls of its tools as this since the last summary (serve/worknote.py JOB_CALLS); half
// of them once a file was changed or a command ran
export const JOB_CALLS = 6;
export function isJob(chat, msgs) {
  if (noteOf(chat)) return true;
  const s = soFar(msgs);
  return s.calls >= (s.by || s.changed ? JOB_CALLS / 2 : JOB_CALLS);
}
// whether something happened after the last word in the note, the model's own or what it was asked for after an answer:
// tools that ran, or a message of the user, who may have given a rule or the next step.  Once two answers in a row without
// tools had nothing to add the chat has gone on to other things, and only tools count until they run again.
export function behind(msgs) {
  let on = false, empty = 0;
  for (const m of msgs) {
    if (m.role === "user") { on = on || empty < 2; continue; }
    const tools = (m.tools || []).some(ran);
    if (tools) empty = 0;
    for (const t of m.tools || []) if (t.worknote && t.name === "work_note") on = false; else if (ran(t)) on = true;
    if (m.noteAdds) { on = false; empty = tools || m.noteAdds.length ? 0 : empty + 1; }
  }
  return on;
}
