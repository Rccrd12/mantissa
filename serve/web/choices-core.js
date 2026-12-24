// serve/web/choices-core.js - the questions with options an answer can end on (```mantissa-ask): what the model is told
// about them, the block read, the options chosen, and what goes back to the model.  No page here: choices.js draws them,
// chats.js sends the choice, serve/test_choices.py reads this file in Node.
//
// The card letters the options A, B, C… in the order they were written, so the model knows them.  A click is the page's:
// it goes to the model as the question with the option's letter and name.  An answer in words is the model's to read: it
// begins its own answer with a line [choice: B], never shown, and the card lights that option.
export const LETTERS = "ABCDEF";
const KEYS = Object.fromEntries([...LETTERS].map((c, k) => [c, k]));
const QUESTIONS = 3;                              // the most in one block: past it, dropped
const REMIND = 2;                                 // how many typed messages after a question still carry its reminder

// what the model is told, after the note on the cards (chats.js builtInNotes)
export const ASK_NOTE = "Questions with choices: when a request leaves open something only the user can decide and it changes what you would do, ask before you start instead of guessing. Write one short line, then a fenced block whose language is mantissa-ask, and end your answer there: the choice comes as the next message. Per question a line ? question, then 2 to 4 options, each a line - option: what it means in a few words; the one you would recommend, at most one, starts with + instead of - (none when the answer is a fact only the user knows). At most 3 questions in one block. Copy this shape exactly:\n\n" +
  "```mantissa-ask\n? What should the site do first?\n+ Show the menu: one page, quick to read\n- Take bookings: a form and a calendar\n- Tell the story: photos of the kitchen and the people\n```\n\n" +
  "The chat letters the options A, B, C in the order you write them, so never write the letters yourself; the user may call one by its letter. Most requests need no question: never ask what you can work out, what hardly matters, or what the user already said, and never ask again what was answered. When the user answers in words, the first line of your answer, alone and before you call any tool, says which option that is: [choice: B] with its letter, also when the user only describes it or leaves the choice to you, or [choice: -] when it is none of them; for several questions one letter each, in their order, as [choice: B, -, A]. The chat lights that option and never shows the line. Write the question and the options in the language the user writes in.";

// ------------------------------------------------------------------ the block
const BLOCK = /(?:^|\n)[ \t]*(`{3,}|~{3,})[ \t]*(?:mantissa|lumo)-(?:ask|questions?)\b[ \t]*([^\n]*)\n([\s\S]*?)(?:\n[ \t]*\1[`~]*[ \t]*(?=\n|$)|$)/gi;
export const ASK_LANG = /^(?:mantissa|lumo)-(?:ask|questions?)(?=\s|$)/i;
const BEST = /\s*[([]\s*(?:recommended|consigliat[oa]|raccomandat[oa]|recommandée?|recomendad[oa]|empfohlen)\s*[)\]]/i;
const plain = (s) => s.replace(/\*\*|__/g, "").trim();
// "Classic: warm colours" -> its name and what it means; a letter of the model's own goes, the card has its own
function option(sign, text) {
  let t = plain(text).replace(/^\(?[A-Fa-f][).:]\s+/, "");
  const best = sign === "+" || BEST.test(t);
  t = t.replace(BEST, "");
  const cut = /^(.{1,70}?)(?::\s+|\s+[–—-]\s+)(\S.*)$/.exec(t);
  return {label: (cut ? cut[1] : t).trim(), note: cut ? cut[2].trim() : "", best};
}
// a block's text as its questions: [{q, options: [{label, note, best}]}].  `open`: still being written, so what is there
// so far; whole, a question needs two options.
export function parseAsk(body, title = "", open = false) {
  const out = [];
  let at = null, gap = false;
  for (const line of body.replace(/\r\n?/g, "\n").split("\n")) {
    const t = line.trim();
    if (!t) gap = true;
    if (!t || /^[-+*•?>#]+$/.test(t)) continue;
    // (after a blank line, a - that asks is the next question, not one more option)
    const next = gap && at && at.options.length > 1 ? /^[-*•]\s+(\S.*\?)$/.exec(t) : null;
    gap = false;
    const ask = next || /^(?:\?+|#+)\s*(\S.*)$/.exec(t), opt = /^(?:([-+*•])|\d+[.)]|\(?[A-Fa-f][).:])\s+(\S.*)$/.exec(t);
    if (ask) out.push(at = {q: plain(ask[1]), options: []});
    else if (opt) {
      if (!at) out.push(at = {q: plain(title), options: []});
      at.options.push(option(opt[1], opt[2]));
    } else if (at && at.options.length && /^\s/.test(line)) {      // (an option's words on a line of their own)
      const o = at.options[at.options.length - 1];
      o.note = o.note ? `${o.note} ${plain(t)}` : plain(t);
    } else if (at && !at.options.length) at.q = `${at.q} ${plain(t)}`;
    else out.push(at = {q: plain(t), options: []});
  }
  const kept = open ? out : out.filter((x) => x.q && x.options.length > 1);
  for (const x of kept) {
    x.options = x.options.slice(0, LETTERS.length);
    if (x.options.filter((o) => o.best).length > 1) for (const o of x.options) o.best = false;   // (all of them: none)
  }
  return kept.slice(0, QUESTIONS);
}
// every question of an answer, in order (read once for a text)
const read = new WeakMap();
export function questionsOf(m) {
  const text = (m && m.role === "assistant" && m.text) || "";
  if (!/-(?:ask|question)/i.test(text)) return [];
  const had = read.get(m);
  if (had && had.text === text) return had.qs;
  const qs = [...text.matchAll(BLOCK)].flatMap((b) => parseAsk(b[3], b[2]));
  read.set(m, {text, qs});
  return qs;
}

// ------------------------------------------------------------------ the line that says which option the user's words chose
// (alone on its line, or the answer goes on right after it: then only with letters in it)
const MARK = /^[ \t]*[*_`]{0,3}\[[ \t]*(?:choices?|scelt[ae])\b[ \t]*(?:[:=]?[ \t]*([^\]\n]{0,60})\][*_`.]{0,3}[ \t]*$|[:=][ \t]*([A-F\d ,;.–—-]{1,40})\][*_`.]{0,3}[ \t]+(?=\S))/gim;
const MARK_BEGUN = /(^|\n)[ \t]*[*_`]{0,3}\[[ \t]*(?:c(?:h(?:o(?:i(?:c(?:e[^\]\n]{0,60})?)?)?)?)?)?$/i;
// the letters in an answer's lines: [{n: the question's number or null, k: the option's index or null}]
export function marksOf(m) {
  const text = (m && m.role === "assistant" && m.text) || "";
  if (!text.includes("[")) return [];
  return [...text.matchAll(MARK)].map((x) => {
    const said = x[1] ?? x[2], words = /^[a-f](?:\s*,\s*[a-f-])*$/.test(said.trim()) ? said.toUpperCase() : said;
    const out = [];
    let n = null;                                 // ("1. B" and "1B": the first question's)
    for (const w of words.split(/[\s,;/]+/)) {
      const y = /^(\d)?[.):=]*([A-F]|[-–—])?[.):]*$/.exec(w);
      if (!y || !w) continue;
      if (y[1]) n = +y[1] - 1;
      if (y[2]) { out.push({n, k: y[2] in KEYS ? KEYS[y[2]] : null}); n = null; }
    }
    return out;
  }).filter((x) => x.length);
}
// an answer's text as it is shown: without those lines (`streaming`: nor one just begun)
export function shownText(text, streaming = false) {
  if (!text || !text.includes("[")) return text;
  const t = text.replace(MARK, "");
  return streaming ? t.replace(MARK_BEGUN, "$1") : t;
}

// ------------------------------------------------------------------ what was chosen
// The questions of the answer `m` among the chat's messages: the options chosen (`picks`), whether the model has them
// (`sent`), and whether one can still be chosen (`open`: until an answer after it asks something else).  Null without any.
//   m.picks: chosen here, not sent yet (the block has other questions); a message's own picks: what went with it
export function choiceState(ms, m) {
  const qs = questionsOf(m), i = qs.length ? ms.indexOf(m) : -1;
  if (i < 0) return null;
  const picks = qs.map(() => null), sent = qs.map(() => false);
  const take = (q, k, known) => { if (qs[q] && k != null && qs[q].options[k]) { picks[q] = k; sent[q] = known; } };
  (m.picks || []).forEach((k, q) => take(q, k, false));
  let latest = true, clicked = false;
  for (const x of ms.slice(i + 1)) {
    if (x.role === "user") { (x.picks || []).forEach((k, q) => take(q, k, true)); clicked = !!x.picks && !x.about; continue; }
    // (after a click the model's line changes nothing: the user's own choice stands)
    for (const mark of clicked ? [] : marksOf(x)) {
      // (one letter for several questions: the one still open)
      if (mark.length === 1 && mark[0].n == null && qs.length > 1) take(sent.indexOf(false), mark[0].k, true);
      else mark.forEach((y, n) => take(y.n != null ? y.n : n, y.k, true));
    }
    if (questionsOf(x).length) { latest = false; break; }
  }
  return {qs, picks, sent, open: latest && sent.includes(false)};
}
// a click's message, right under its question: the card shows the choice, so the chat has no bubble for it
export const isQuiet = (ms, i) => !!ms[i] && ms[i].role === "user" && !!ms[i].picks && !ms[i].about && i > 0 && questionsOf(ms[i - 1]).length > 0;

// what the model reads of a click: each question with its option's letter and name (no words of the page's own, which
// are in English: the model answers in the user's language)
export const picksText = (qs, picks) => qs.map((x, q) => (picks[q] == null ? "" : `${x.q}\n${LETTERS[picks[q]]}. ${x.options[picks[q]].label}`))
  .filter(Boolean).join("\n\n");

// a message typed with a question still open: what the model reads after it, so its answer says which option that chose
// -> {about, picks: those clicked before typing}, or null
export function typedAnswer(ms) {
  let i = ms.length - 1, typed = 0;
  while (i >= 0 && !questionsOf(ms[i]).length) { if (ms[i].role === "user") typed++; i--; }
  const st = i >= 0 && typed < REMIND ? choiceState(ms, ms[i]) : null;
  if (!st || !st.open) return null;
  const many = st.qs.length > 1;
  const list = st.qs.map((x, q) => `${many ? `${q + 1}. ` : ""}${x.q} ` + (st.picks[q] != null
    ? `(chosen: ${LETTERS[st.picks[q]]} = ${x.options[st.picks[q]].label})`
    : x.options.map((o, k) => `${LETTERS[k]} = ${o.label}`).join(", "))).join("\n");
  const about = `(About your question${many ? "s" : ""} above, still open:\n${list}\n` +
    `Begin your answer with a line that says which option${many ? "s" : ""} this message picks, alone on its line, before anything else and before you call any tool: ` +
    (many ? "[choice: B, -, A], one for each question in order, the option's letter or - when it picks none. " : "[choice: B] with the option's letter, or [choice: -] when it picks none. ") +
    "Describing an option in other words picks it, and so does leaving the choice to you: then say the one you take. Ruling one out, wanting something else or asking something picks none. Then go on, in the language of the user's own words, not of this note.)";
  return {about, ...(st.picks.some((k, q) => k != null && !st.sent[q]) ? {picks: st.picks} : {})};
}
