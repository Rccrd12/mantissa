// serve/web/steps.js - what a step of the reasoning is, and the bars that stand for the steps (drawn by trace.js; checked
// in Node by serve/test_steps.py).  A model marks no steps, so they are read from how it writes:
//   - a blank line ends one, unless it is only a few words (they open the next one) or what follows belongs to it: a list,
//     a formula, a table, a block of code, or anything after a colon;
//   - a sentence that turns back ("Wait", "Actually", "Let me check", "Aspetta") starts one, in the middle of a paragraph
//     too: models that leave few blank lines change their mind there;
//   - past LONG characters one ends at its next line or sentence, and a tool call always ends one.
// A block of code is cut only past four times that (one never closed would go on to the end).
export const SHORT = 80, LONG = 1200;
const TURN_FROM = 160;                 // (a turn this soon after the last one is still the same thought)
const TURN = new RegExp("^(?:but )?(?:wait|hm+|hold on|alternatively|actually|on second thought|however|" +
  "let(?: me|'s|’s) (?:re-?check|double-?check|check|verify|re-?think|reconsider|re-?read)|" +
  "aspetta|un attimo|in alternativa|in realtà|però|ricontroll\\p{L}+|verifichiamo|verifico)(?!\\p{L})", "iu");
const HEAD = /^(?:#{1,6}\s|\d+[.)]\s+\*\*|\*\*[^*\n]+\*\*:?[ \t]*(?:\n|$))/;
const JOINS = /^(?:[-*+•]\s|\d+[.)]\s|\$\$|\\\[|\||>|```)/;
const UNDECIDED = /^[\s>*+\-•\d.)#`$|\\]*$/;   // the first signs of a line still being written: a list, or not?

// Where the step that starts at `a` ends and the next one starts, [end, next], or null while it is still open; `stop`: a
// tool call made there, which ends it
function endOf(r, a, stop) {
  const gap = /^[ \t]*```|((?:[.?!…]["')\]*]*)?)\s+/gmu;      // (a fence, or the space after a word or a sentence)
  let code = false, x;
  gap.lastIndex = a;
  while ((x = gap.exec(r)) && x.index < stop) {
    if (x[1] == null) { code = !code; continue; }
    const e = x.index + x[1].length, n = Math.min(stop, x.index + x[0].length), len = e - a;
    const space = r.slice(e, n), line = space.includes("\n"), blank = /\n[ \t]*\n/.test(space);
    if (line && r.startsWith("```", n)) {
      if (!code && blank && len >= LONG) return [e, n];
      code = !code;
      gap.lastIndex = n + 3;
    } else if (code) {
      if (line && len >= 4 * LONG) return [e, n];
    } else if (line || x[1]) {
      const next = r.slice(n, n + 80);
      if (blank) {
        if (n + next.length >= r.length && UNDECIDED.test(next)) break;
        const joined = r[e - 1] === ":" || JOINS.test(next) && !HEAD.test(next);
        if (len >= SHORT && (!joined || len >= LONG)) return [e, n];
      } else if (len >= LONG || len >= TURN_FROM && TURN.test(next)) return [e, n];
    }
  }
  return stop <= r.length ? [stop, stop] : null;
}
// The steps of r from `from` on, [[start, end], ...], and where the one still open starts.  stops: where tool calls were
// made, in order.  Called again as r grows with the `from` it gave: what it closed never changes.
export function cutSteps(r, from = 0, stops = []) {
  const steps = [];
  for (;;) {
    while (from < r.length && /\s/.test(r[from])) from++;
    if (from >= r.length) return {steps, from};
    const stop = stops.find((s) => s > from) ?? Infinity, x = endOf(r, from, stop);
    if (!x) return {steps, from};
    let e = x[0];
    while (e > from && /\s/.test(r[e - 1])) e--;
    if (e > from) steps.push([from, e]);
    from = Math.max(x[1], from + 1);
  }
}
// what a step is called: its first sentence, without its Markdown signs
export function titleOf(text) {
  const line = text.slice(0, 400).replace(/^\s*(?:#{1,6}\s+|[-*+•]\s+|\d+[.)]\s+|>\s*)+/, "").split("\n")[0].replace(/[*`$]/g, "").trim();
  const x = /^.{12,}?[.?!…](?=\s|$)/u.exec(line);
  return (x ? x[0] : line).slice(0, 160);
}

// ------------------------------------------------------------------ the bars
// One a step while they fit in `most`; then two steps a bar, then four, doubling: the bars already there change only when
// it doubles, not at every new step.  items: [{len, tool}], in order.  Returns [{at, n, len, tool}]: the first item, how
// many, the mean length of its steps (null: a tool call alone), whether a tool was called in it.
export function barsOf(items, most) {
  let g = 1;
  while (Math.ceil(items.length / g) > most) g *= 2;
  const out = [];
  for (let at = 0; at < items.length; at += g) {
    const part = items.slice(at, at + g), text = part.filter((x) => !x.tool);
    out.push({at, n: part.length, tool: text.length < part.length,
              len: text.length ? text.reduce((s, x) => s + x.len, 0) / text.length : null});
  }
  return out;
}
// how much of a bar's height a step takes: it rises fast at first, then less and less, full at LONG characters
export const riseOf = (len) => Math.sqrt(Math.min(1, len / LONG));
