// serve/web/reply.js - text selected in an answer, replied to where it is: a small box beside the selection ("Write a
// reply"), sent as a question with that text quoted above it, as Markdown quotes.  What is in the message box stays there.
//
// The box doesn't take the keyboard when it shows, so Ctrl+C, the right click and Shift + arrows still act on the
// selection: a letter typed, or a click in it, does.  The browser then drops the selection, and a highlight stands for it.
import {html, useEffect, useLayoutEffect, useRef, useState} from "./preact.js";
import {coarse} from "./lib.js";
import {S} from "./state.js";
import {sendReply} from "./chats.js";
import {Icon} from "./ui.js";

const GAP = 8, EDGE = 8, WIDTH = 380;
const MARK = "mt-reply";

// the text as a Markdown quote; code as code, a few lines of it in a block of their own (a quote would lose their shape)
export function quoted(text, code = false) {
  const t = text.replace(/\r\n?/g, "\n").replace(/^\n+|\s+$/g, "");
  const ticks = (n) => "`".repeat(Math.max(n, ...(t.match(/`+/g) || []).map((x) => x.length + 1)));
  if (code && t.includes("\n")) return `${ticks(3)}\n${t}\n${ticks(3)}`;
  if (code) return t.includes("`") ? `> ${ticks(1)} ${t.trim()} ${ticks(1)}` : `> \`${t.trim()}\``;
  return t.replace(/\n{3,}/g, "\n\n").split("\n").map((l) => (l ? `> ${l}` : ">")).join("\n");
}
// what a message says under the text it quotes, for a line that names it (a message that only quotes: all of it)
export const said = (text) => String(text || "").replace(/^(?:(?:>[^\n]*(?:\n|$))+|(`{3,})[^\n]*\n[\s\S]*?\n\1(?=\n|$))\s*/, "") || text;

const el = (n) => (n && n.nodeType === 1 ? n : n && n.parentElement);
// the selection's quote, when it is text of one answer of the chat on screen: {md, range, id}
function picked() {
  const s = getSelection();
  if (!s || !s.rangeCount || s.isCollapsed) return null;
  const range = s.getRangeAt(0), text = String(s);
  if (!text.trim()) return null;
  const a = el(range.startContainer), b = el(range.endContainer);
  const answer = a && a.closest(".chat .answer[data-id]");
  // (three clicks on a paragraph end the selection at the start of the next block, which may be past the answer)
  if (!answer || !b || (b.closest(".answer[data-id]") !== answer && range.endOffset > 0)) return null;
  const pre = a.closest("pre");
  return {md: quoted(text, !!pre && pre.contains(b)), range: range.cloneRange(), id: answer.dataset.id};
}

const highlight = (range) => {
  if (!globalThis.CSS || !CSS.highlights || typeof Highlight !== "function") return;
  if (range) CSS.highlights.set(MARK, new Highlight(range)); else CSS.highlights.delete(MARK);
};

export function ReplyHost() {
  const [q, setQ] = useState(null), [text, setText] = useState("");
  const box = useRef(null), field = useRef(null);
  const live = useRef({});                          // (what the listeners read: they are set once)
  live.current = {q, text};
  const close = () => { setQ(null); setText(""); highlight(null); };

  useEffect(() => {
    let timer = 0, down = false;
    const look = () => {
      if (down || (box.current && box.current.contains(document.activeElement))) return;
      const got = S.editIndex == null ? picked() : null;
      if (got) { highlight(null); setQ({...got, chat: S.current}); }
      else if (live.current.q && !live.current.text.trim()) close();
    };
    const soon = (ms) => { clearTimeout(timer); timer = setTimeout(look, ms); };
    const press = (e) => {
      if (box.current && box.current.contains(e.target)) return;
      down = e.button === 0 || e.pointerType !== "mouse";
      // (a press elsewhere: a reply being written stays, its text selected or not)
      if (e.button === 0 && live.current.q && !live.current.text.trim() && box.current.contains(document.activeElement)) close();
    };
    const up = (e) => { if (down) { down = false; soon(e.pointerType === "mouse" ? 30 : 250); } };
    const changed = () => { if (!down) soon(250); };       // (the keyboard, a phone's handles)
    const key = (e) => {
      const {q} = live.current;
      if (!q || !box.current || box.current.classList.contains("is-away") || S.settings || S.search || S.dialog) return;
      const inside = box.current.contains(e.target);
      if (e.key === "Escape") {
        e.preventDefault(); e.stopPropagation();
        close();
        if (inside) getSelection().removeAllRanges();
        return;
      }
      // a letter typed with the box open and the keyboard nowhere else goes in it (the space bar still scrolls)
      const typed = (e.key.length === 1 && e.key !== " " && (!(e.ctrlKey || e.metaKey || e.altKey) || e.getModifierState("AltGraph"))) || e.key === "Dead";
      if (!inside && typed && (!document.activeElement || document.activeElement === document.body)) field.current.focus();
    };
    document.addEventListener("pointerdown", press, true);
    document.addEventListener("pointerup", up, true);
    document.addEventListener("pointercancel", up, true);
    document.addEventListener("selectionchange", changed);
    document.addEventListener("keydown", key, true);
    return () => {
      clearTimeout(timer);
      document.removeEventListener("pointerdown", press, true);
      document.removeEventListener("pointerup", up, true);
      document.removeEventListener("pointercancel", up, true);
      document.removeEventListener("selectionchange", changed);
      document.removeEventListener("keydown", key, true);
      highlight(null);
    };
  }, []);

  // above the selection's first line, from its left edge; under its last one where there is no room, and on a touch
  // screen, whose own menu is above.  It follows the chat as it scrolls: out of sight with the selection, unless a reply
  // is being written
  useLayoutEffect(() => {
    if (!q) return;
    const place = () => {
      const b = box.current, s = document.querySelector(".chat__scroll");
      if (!b || !s) return;
      const rects = q.range.startContainer.isConnected ? [...q.range.getClientRects()].filter((r) => r.width > 1 && r.height) : [];
      if (!rects.length) return;                    // (the answer drawn again: where it was)
      const view = s.getBoundingClientRect(), h = b.offsetHeight, w = b.offsetWidth;
      const top = Math.min(...rects.map((r) => r.top)), bottom = Math.max(...rects.map((r) => r.bottom)), left = Math.min(...rects.map((r) => r.left));
      const above = top - GAP - h, below = bottom + GAP, lo = view.top + EDGE, hi = view.bottom - EDGE - h;
      const y = coarse() ? (below <= hi ? below : above) : above >= lo ? above : below;
      b.style.left = `${Math.round(Math.max(view.left + EDGE, Math.min(left, view.right - EDGE - w)))}px`;
      b.style.top = `${Math.round(Math.max(lo, Math.min(y, hi)))}px`;
      b.classList.toggle("is-away", (bottom < view.top || top > view.bottom) && !live.current.text.trim());
    };
    place();
    document.addEventListener("scroll", place, {capture: true, passive: true});
    addEventListener("resize", place);
    return () => { document.removeEventListener("scroll", place, true); removeEventListener("resize", place); };
  }, [q, text]);
  useLayoutEffect(() => {
    const t = field.current;
    if (t) { t.style.height = "auto"; t.style.height = `${Math.min(t.scrollHeight, 132)}px`; }
  }, [text, !q]);

  const gone = !!q && (q.chat !== S.current || S.editIndex != null);   // (another chat, or a message being edited)
  useEffect(() => { if (gone) close(); }, [gone]);
  if (!q || gone) return null;

  const send = () => {
    if (!text.trim() || !sendReply(`${q.md}\n\n${text.trim()}`)) return;
    getSelection().removeAllRanges();
    close();
  };
  const keydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229 && !coarse()) { e.preventDefault(); send(); }
  };
  return html`<form ref=${box} class="reply" style=${`--reply-w:${WIDTH}px`} aria-label="Reply to the selected text" onSubmit=${(e) => { e.preventDefault(); send(); }}>
    <textarea ref=${field} class="reply__input" rows="1" placeholder="Write a reply" aria-label="Write a reply" value=${text}
      onFocus=${() => highlight(q.range)} onInput=${(e) => setText(e.target.value)} onKeyDown=${keydown}></textarea>
    ${text.trim() ? html`<button type="submit" class="send reply__send" aria-label="Send" title="Send (Enter)"><${Icon} name="arrow-up"/></button>` : null}
  </form>`;
}
