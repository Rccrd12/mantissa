// serve/web/choices.js - the card of a question with options (choices-core.js): a row an option, its letter in a box as
// Lumo's cards have them; the one chosen stays lit and the others fade.  Drawn by md.js in place of the block, painted
// here after each repaint of its answer, so a card keeps its rows - and the keyboard its place - as it changes.
import {LETTERS, choiceState, parseAsk} from "./choices-core.js";
import {esc} from "./lib.js";
import {S} from "./state.js";
import {markdownHtml} from "./text.js";

const RETURN = '<svg class="choice__go" viewBox="0 0 24 24" aria-hidden="true"><path d="M19 6v5a3 3 0 0 1-3 3H6M10 10l-4 4 4 4"/></svg>';
const words = (t) => (/[`$*\\]/.test(t) ? markdownHtml(t) : esc(t));      // (code or a formula in it)
// the block's HTML, or null when it is no question (md.js shows its text then); `key` keeps a whole card across repaints
export function choicesHtml(title, code, complete, key) {
  const qs = parseAsk(code, title, !complete);
  if (complete && !qs.length) return null;
  return `<div class="choices"${complete ? ` data-keep="ask${key}"` : ""}>${qs.map((x, q) =>
    `<div class="choices__card" role="group" aria-label="${esc(x.q)}"><div class="choices__q"><span>${words(x.q)}</span>` +
    `${qs.length > 1 ? `<small class="num">${q + 1} of ${qs.length}</small>` : ""}</div>${x.options.map((o, k) =>
      `<button type="button" class="choice" data-a="pick" data-k="${k}" disabled><span class="choice__key">${LETTERS[k]}</span>` +
      `<span class="choice__text"><span class="choice__label"><span>${words(o.label)}</span>${o.best ? '<i class="choice__best">Recommended</i>' : ""}</span>` +
      `${o.note ? `<span class="choice__note">${words(o.note)}</span>` : ""}</span>${RETURN}</button>`).join("")}` +
    `<div class="choices__foot" hidden>Or write your answer below</div></div>`).join("")}</div>`;
}

const waits = () => !!(S.busy || S.reload || (S.compacting && S.compacting.chat === S.current));
// what a card shows, as a string: its answer repaints when it changes
export function choicesSig(m) {
  const st = choiceState(S.current.messages, m);
  return st ? JSON.stringify([st.picks, st.sent, st.open, waits()]) : "";
}
export function paintChoices(el, m) {
  const cards = [...el.querySelectorAll(".choices__card")], ms = S.current.messages;
  const st = cards.length ? choiceState(ms, m) : null;
  if (!st) return;
  const open = st.open && !waits(), last = ms[ms.length - 1] === m;
  const next = st.picks.lastIndexOf(null);
  cards.forEach((card, q) => {
    const pick = st.picks[q], can = open && st.sent[q] === false;
    card.classList.toggle("is-done", pick != null);
    card.querySelectorAll(".choice").forEach((b, k) => {
      b.disabled = !can;
      b.classList.toggle("is-picked", pick === k);
      b.setAttribute("aria-pressed", String(pick === k));
    });
    card.querySelector(".choices__foot").hidden = !(can && last && q === next);
  });
}
// a click's place: which question of the answer, which option
export const choiceAt = (el, b) => [[...el.querySelectorAll(".choices__card")].indexOf(b.closest(".choices__card")), +b.dataset.k];
