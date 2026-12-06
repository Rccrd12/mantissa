// serve/web/ink.js - the answer being written, in "light ink": instead of each repaint's words popping in at once (a
// repaint every 100-400 ms, chats.js), the text comes at a steady pace and each new word fades in on its own, spread over
// the time to the next repaint, so it reads as a flow and not as jumps.  Lumo's ink (views/ink.ts) uncovers the answer
// letter by letter from a script running every frame, and draws all its Markdown again at every word: in the same test it
// took about 4-5 times this page's CPU, CPU that Mantissa's experts run on.  Here no script runs between repaints: the
// fades are CSS animations, and once the last word is in, nothing runs at all.
//
// The pace: what is shown chases what arrived, never ahead of it, at least MIN_PACE characters a second and fast enough
// to be at most about LAG seconds behind; it is cut after a whole word only.  The fades: after a repaint, the letters past
// those shown before are the new ones; each of their words gets a span that fades in, the first at once, the last just
// before the next repaint is due.  A repaint replaces the block still being written (patchHtml), so the words still fading
// are found again by their place in the text (letters counted without spaces) and given the time they had left.
// Code blocks, formulas and the tool blocks are not faded: a code block grows as before (patchCode), a formula shows
// whole.  With Smooth writing off (Settings > Appearance), or "reduce motion" asked by the system, there is no ink: the
// answer is shown as it arrives.

import {P} from "./state.js";

/** Characters a second, at the least. */
const MIN_PACE = 70;
/** How far behind what arrived the pace stays, in seconds. */
const LAG = 0.35;
/** A word's fade, in ms (app.css .ink-w). */
export const FADE = 220;
/** The longest time new words are spread over, in ms (a repaint is due sooner than that). */
const SPREAD_MAX = 400;
/** Not counted and not faded: a code block, a tool block, a formula, a button, a note or an error under the answer. */
const SKIP = ".code, .tool-solo, math, .md-math, button, svg, .answer__note, .msg-error";

// Settings > Appearance > Smooth writing, and the system's "reduce motion" not asked
const motionOk = () => P.ink !== false && (typeof matchMedia !== "function" || !matchMedia("(prefers-reduced-motion: reduce)").matches);

// an answer's ink, kept on the message and never saved (like its rendered Markdown, md.js streamingMarkdown)
function inkOf(m) {
  if (!("_ink" in m)) Object.defineProperty(m, "_ink", {value: null, enumerable: false, writable: true});
  return m._ink;
}

/**
 * How much of `m`'s text to show now (its length when there is no ink).  `streaming`: the answer is still being written;
 * once it is not, everything shows, and its last words fade in (inkPaint).
 */
export function inkUpTo(m, streaming) {
  const t = m.text || "";
  let ink = inkOf(m);
  if (!streaming || !motionOk()) {
    if (ink) ink.cut = t.length;
    return t.length;
  }
  const now = performance.now();
  if (!ink) {
    if (!t) return 0;
    // an answer found already under way (the page reloaded, or the chat opened while it writes) shows as far as it got
    const under = t.length > 400;
    ink = m._ink = {paced: under ? t.length : 0, cut: under ? t.length : 0, t: now, seen: under ? Infinity : 0, last: now, fades: []};
  }
  const dt = Math.min(0.5, Math.max(0, (now - ink.t) / 1000));
  ink.t = now;
  ink.paced = Math.min(t.length, ink.paced + Math.max(MIN_PACE, (t.length - ink.paced) / LAG) * dt);
  let cut = Math.floor(ink.paced);
  if (cut < t.length) {
    // after a whole word: the last space at or before the pace (a word longer than the pace waits for it)
    while (cut > ink.cut && !/\s/.test(t[cut])) cut--;
  }
  ink.cut = Math.max(ink.cut, cut);
  return ink.cut;
}

/** Something that arrived is not shown yet: the page repaints again even if nothing more comes. */
export function inkBehind(m) {
  const ink = m._ink;
  return !!ink && ink.cut < (m.text || "").length;
}

// how many letters (spaces left out) each block of an answer holds, kept by block: a repaint keeps the blocks that did not
// change (patchHtml), so only the one being written is counted again
const letters = new WeakMap();
const skipped = (n, body) => { const e = n.parentElement && n.parentElement.closest(SKIP); return !!e && body.contains(e); };

// the words of `block` that count (in a code block, a formula or a button none do): [text node, offset, word, first
// letter counted from the answer's start]
function wordsOf(block, body, at, out) {
  if (block.nodeType === 3) {
    if (!skipped(block, body)) at = wordsIn(block, at, out);
    return at;
  }
  if (block.nodeType !== 1 || block.matches(SKIP)) return at;
  const walk = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
  for (let n = walk.nextNode(); n; n = walk.nextNode()) if (!skipped(n, body)) at = wordsIn(n, at, out);
  return at;
}
function wordsIn(n, at, out) {
  const re = /\S+/g;
  let x;
  while ((x = re.exec(n.data))) {
    out.push({n, i: x.index, s: x[0], at});
    at += [...x[0]].length;
  }
  return at;
}

/**
 * After `body` was patched with the answer so far: its new words fade in, and those still fading go on where they were.
 * `m` without ink (an answer drawn whole, from the history): nothing to do.
 */
export function inkPaint(body, m) {
  const ink = m._ink;
  if (!ink || !motionOk()) return;
  const now = performance.now();
  ink.fades = ink.fades.filter((f) => f.t0 + FADE > now);
  // the words from the first block with a word still fading, or new
  const from = Math.min(ink.seen, ...ink.fades.map((f) => f.at));
  const words = [];
  let count = 0;
  for (const b of body.childNodes) {
    let n = b.nodeType === 1 ? letters.get(b) : undefined;
    if (n != null && count + n <= from) { count += n; continue; }
    const end = wordsOf(b, body, count, words);
    if (b.nodeType === 1) letters.set(b, end - count);
    count = end;
  }
  if (ink.seen === Infinity || (!ink.fades.length && count <= ink.seen)) { ink.seen = count; return; }
  // the new words, spread over the time until the next repaint (about as long as since the last one)
  const fresh = words.filter((w) => w.at >= ink.seen);
  const spread = Math.min(SPREAD_MAX, Math.max(0, now - ink.last));
  fresh.forEach((w, k) => ink.fades.push({at: w.at, t0: now + (fresh.length > 1 ? (k * spread) / fresh.length : 0)}));
  ink.seen = Math.max(ink.seen, count);
  ink.last = now;
  if (!ink.fades.length) return;
  const start = new Map(ink.fades.map((f) => [f.at, f.t0]));
  // wrapped from the last word back, so the offsets of those before stay right
  for (let k = words.length - 1; k >= 0; k--) {
    const w = words[k], t0 = start.get(w.at);
    if (t0 == null) continue;
    const span = document.createElement("span");
    span.className = "ink-w";
    span.style.animationDelay = `${Math.round(t0 - now)}ms`;
    const r = document.createRange();
    r.setStart(w.n, w.i);
    r.setEnd(w.n, w.i + w.s.length);
    r.surroundContents(span);
  }
}
