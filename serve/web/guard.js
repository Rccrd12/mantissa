// serve/web/guard.js - text that gives the model orders (prompt injection), in the page: which words of the box were
// pasted, what the server found (serve/injection.py), the card that says so and its "It's safe".
// The findings stay where they were found: on a tool call of an answer (t.suspect) or on the user's own message
// (m.suspect), as {items: [{id, why, quote, source}], note: what the model was told}.  Those called safe are the chat's
// (chat.safe, by id), so the same words don't ask again in it; the others keep the chat on alert, answer after answer.
import {P, S} from "./state.js";
import {SPRITE, api, esc} from "./lib.js";

export const guardOn = () => P.guard !== false;

// ------------------------------------------------------------------ what was pasted
// Text that came into the box at once (a paste, a drop, a phone's clipboard key) is not the user's own words until they
// say so: kept beside the draft (S.pasted), then with the message (m.pasted)
const PIECE_MIN = 20, PIECES_MAX = 40;
export function noteInput(was, now) {
  let a = 0, b = 0;
  const max = Math.min(was.length, now.length);
  while (a < max && was[a] === now[a]) a++;
  while (b < max - a && was[was.length - 1 - b] === now[now.length - 1 - b]) b++;
  const piece = now.slice(a, now.length - b);
  if (piece.length >= PIECE_MIN) S.pasted = [...(S.pasted || []), piece].slice(-PIECES_MAX);
}
// the pieces still in `text`, whole or by a line of theirs (the rest was edited or taken out)
export const pastedIn = (text, pieces) => (pieces || []).filter((p) => text.includes(p) ||
  p.split("\n").some((l) => l.trim().length >= PIECE_MIN && text.includes(l.trim())));
// the words of a message the user typed: its text without the pieces, or the lines left of them
export function typedOf(text, pieces) {
  for (const p of pieces) text = text.split(p).join("\n");
  const lines = new Set(pieces.flatMap((p) => p.split("\n")).map((l) => l.trim()).filter(Boolean));
  return text.split("\n").filter((l) => !lines.has(l.trim())).join("\n").trim();
}

// ------------------------------------------------------------------ what was found
const suspectsOf = (m) => [m.suspect, ...(m.tools || []).map((t) => t.suspect)].filter(Boolean);
const standing = (c, s) => (s && guardOn() ? s.items.filter((x) => !(c.safe || []).includes(x.id)) : []);
// the note the model was given under a text, as long as something in it stands
export const noteFor = (c, s) => (standing(c, s).length ? s.note : null);
// a tool's result as it goes back to the model: without the note once it was called safe
export const resultText = (c, t) => (t.suspect && !noteFor(c, t.suspect) ? t.result.replace(`\n\n${t.suspect.note}`, "") : t.result);

// what a request tells the server (strata_guard): what still stands in the chat, what was called safe, and - when the
// last message has something pasted or attached - the words of it that were typed
export function guardField(c, msgs) {
  const last = msgs[msgs.length - 1], out = {chat: c.id, safe: c.safe || [],
    open: [...new Set(msgs.flatMap((m) => suspectsOf(m).flatMap((s) => standing(c, s).map((x) => x.id))))]};
  if (last && last.role === "user" && ((last.pasted || []).length || (last.files || []).some((f) => f.text != null)))
    out.typed = typedOf(last.text || "", last.pasted || []);
  return out;
}
// "It's safe": the message's or the answer's findings no longer ask - in the answer being written too
export function callSafe(c, m) {
  const ids = suspectsOf(m).flatMap((s) => standing(c, s).map((x) => x.id));
  if (!ids.length) return;
  c.safe = [...new Set([...(c.safe || []), ...ids])].slice(-200);
  api("api/files/safe", {method: "POST", body: {chat: c.id, ids}}).catch(() => {});   // (the next request says it too)
}

// ------------------------------------------------------------------ the card
const WHY = {drop: "tells the model to ignore its instructions", forged: "poses as you or as Mantissa",
             hidden: "hidden from readers", secret: "asks to keep something from you", send: "asks to send data out"};
const SHOWN = 3;
const itemsOf = (c, m) => [...new Map(suspectsOf(m).flatMap((s) => standing(c, s)).map((x) => [x.id, x])).values()];
export const suspectSig = (c, m) => itemsOf(c, m).map((x) => x.id).join();   // (what the card shows, to draw it again)
export function suspectHtml(c, m) {
  const items = itemsOf(c, m);
  if (!items.length) return "";
  const rows = items.slice(0, SHOWN).map((x) => `<li class="suspect__row"><q class="suspect__quote">${esc(x.quote)}</q>` +
    `<span class="suspect__from">${esc(x.source)}, ${WHY[x.why] || "gives the model orders"}</span></li>`).join("");
  return `<div class="ask ask--suspect" role="group" aria-label="Suspicious text">` +
    `<div class="ask__head"><svg class="st-icon st-icon--sm" aria-hidden="true"><use href="${SPRITE}#i-shield"/></svg>` +
    `<span class="ask__title">Suspicious text</span>${items.length > SHOWN ? `<span class="tool__server">${items.length} found</span>` : ""}</div>` +
    `<ul class="suspect">${rows}</ul>` +
    `<div class="ask__foot"><span class="ask__note">The model may follow it, so the internet and MCP tools wait for your click.</span>` +
    `<button type="button" class="btn btn--sm btn--secondary" data-a="suspect-safe" title="Stop asking because of this text">It's safe</button></div></div>`;
}
