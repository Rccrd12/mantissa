// serve/web/worknote.js - the work note beside the chat: what the model keeps of a long job (worknote-core.js), read and
// corrected by the user.  In the Preview's place and frame (preview.css); a line is saved as soon as it is left, and the
// model reads the note as it is then with the next question.
import {html, useEffect, useRef, useState} from "./preact.js";
import {isPhone} from "./lib.js";
import {S, confirmDialog, emit} from "./state.js";
import {noteOn, persist, updateCtxMeter} from "./chats.js";
import {noteOpen} from "./preview.js";
import {Icon} from "./ui.js";
import {TITLES, copyOf, noteOf} from "./worknote-core.js";

export const hasNote = (c = S.current) => !!c && !!c.messages.length && noteOn() && !!noteOf(c);
// (a chat with tools that has no note yet: the user may begin it)
export const canNote = (c = S.current) => !!c && !!c.messages.length && noteOn();
export const closeNote = () => { S.worknote = null; emit(); };
export function toggleNote() {
  if (noteOpen()) { closeNote(); return; }
  S.worknote = {chat: S.current.id, at: Date.now()};
  emit();
}

// the note with one change, saved as the user's: it stands until an answer adds to it
function save(c, change) {
  const n = copyOf(noteOf(c));
  change(n);
  c.note = {...n, time: Date.now()};
  persist(c);
  emit();
  updateCtxMeter();
}
const textOf = (x) => (typeof x === "string" ? x : x.text);
const PLACEHOLDER = {goal: "What this job must get to", avoid: "Add something not to do", done: "Add something finished",
                     failed: "Add something that didn't work", next: "What comes next"};

// one line, a box as tall as its text: saved when it is left or on Enter, as it was on Escape
function Line({text, label, placeholder, onSave}) {
  const [value, setValue] = useState(text), box = useRef(null), on = useRef(false), undo = useRef(false);
  useEffect(() => { if (!on.current) setValue(text); }, [text]);
  useEffect(() => {
    const e = box.current;
    if (!e) return;
    e.style.height = "auto";
    e.style.height = `${e.scrollHeight}px`;
  }, [value]);
  const leave = () => {
    on.current = false;
    if (undo.current) { undo.current = false; setValue(text); return; }
    const v = value.replace(/\s+/g, " ").trim();
    if (v !== text) onSave(v);
    setValue(text === "" ? "" : v || text);
  };
  return html`<textarea ref=${box} class="wn__text" rows="1" value=${value} aria-label=${label} placeholder=${placeholder || ""}
    onFocus=${() => { on.current = true; }} onInput=${(e) => setValue(e.currentTarget.value)} onBlur=${leave}
    onKeyDown=${(e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); e.currentTarget.blur(); }
      else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); undo.current = true; e.currentTarget.blur(); }
    }}></textarea>`;
}

const MARK = {avoid: "minus", done: "check", check: "clock", failed: "close"};
function List({c, n, part}) {
  const lines = n[part] || [], title = TITLES[part];
  const at = (x, text) => x[part].findIndex((y) => textOf(y) === text);
  const put = (old, v) => save(c, (x) => {
    const i = at(x, old);
    if (i < 0) return;
    if (!v) x[part].splice(i, 1);
    else x[part][i] = part === "done" ? {...x[part][i], text: v} : v;
  });
  const add = (v) => { if (v) save(c, (x) => { if (at(x, v) < 0) x[part].push(part === "done" ? {text: v} : v); }); };
  if (part === "check" && !lines.length) return null;
  return html`<section class="wn__part" aria-label=${title}><h3>${title}</h3>
    <ul class="wn__list">${lines.map((x) => html`<li key=${textOf(x)} class=${`wn__line wn__line--${part}`}>
      <${Icon} name=${MARK[part]} sm/>
      <span class="wn__body"><${Line} text=${textOf(x)} label=${title} onSave=${(v) => put(textOf(x), v)}/>
        ${x.by ? html`<span class="wn__by">Checked with <code>${x.by}</code></span>` : null}</span>
      <button type="button" class="wn__x" aria-label="Remove this line" title="Remove" onClick=${() => put(textOf(x), "")}><${Icon} name="trash" sm/></button></li>`)}
      ${part === "check" ? null : html`<li key="add" class="wn__line wn__line--add"><${Icon} name="plus" sm/>
        <span class="wn__body"><${Line} text="" label=${PLACEHOLDER[part]} placeholder=${PLACEHOLDER[part]} onSave=${add}/></span></li>`}</ul></section>`;
}
function One({c, n, part}) {
  return html`<section class="wn__part" aria-label=${TITLES[part]}><h3>${TITLES[part]}</h3>
    <div class="wn__one"><${Line} text=${n[part]} label=${TITLES[part]} placeholder=${PLACEHOLDER[part]} onSave=${(v) => save(c, (x) => { x[part] = v; })}/></div></section>`;
}

export function WorkNotePane() {
  const c = S.current, now = noteOf(c), n = copyOf(now), phone = isPhone(), noting = S.noting && S.noting.chat === c;
  const clear = async () => {
    if (await confirmDialog("Clear the work note?", "<p>The model forgets what only the note says.</p>", "Clear", true)) {
      save(c, (x) => Object.assign(x, copyOf(null)));
      closeNote();
    }
  };
  return html`<aside key=${c.id} class=${`pv wn${phone ? " pv--sheet" : ""}`} aria-label="Work note">
    <header class="pv__head"><span class="pv__tile"><${Icon} name="clipboard-list" sm/></span>
      <span class="pv__label"><span class="pv__name">Work note</span><span class="pv__sub" role="status">${noting ? "Updating…" : "Kept whole when the chat is compacted"}</span></span>
      <span class="pv__acts">${now ? html`<button type="button" class="pv__ib" aria-label="Clear the note" title="Clear the note" onClick=${clear}><${Icon} name="trash" sm/></button>` : null}
        <button type="button" class="pv__ib" aria-label="Close the work note" title="Close the work note" onClick=${closeNote}><${Icon} name="close" sm/></button></span></header>
    <div class="pv__scroll wn__scroll">
      <${One} c=${c} n=${n} part="goal"/>
      <${List} c=${c} n=${n} part="avoid"/>
      <${List} c=${c} n=${n} part="done"/>
      <${List} c=${c} n=${n} part="check"/>
      <${List} c=${c} n=${n} part="failed"/>
      <${One} c=${c} n=${n} part="next"/>
      <p class="wn__foot">The model reads your changes with your next message.</p>
    </div></aside>`;
}
