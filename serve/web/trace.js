// serve/web/trace.js - an answer's reasoning as a trace: a bar a step (steps.js: what a step is), as tall as the step is
// long, a small hollow square where it called a tool.  While the model thinks, a live card of one fixed height: its clock,
// the bars with the one being written in coral, and the text scrolling under them, following its last line.  The reader
// can scroll back up to the first word, or click a bar to read that step: the text then stays where they are, and if the
// thinking ends meanwhile the card stays open under their eyes until they close it.
// Afterwards a capsule: the same bars, small, and "Thought for 4 min"; opened, the same card.
// The page's work is kept small while the engine works on the same CPU: painted in place (chat-view.js' Answer), its rows
// and bars kept and patched, so a frame of a live answer touches a text node or two; the whole reasoning, which runs to
// hundreds of steps on a long think, is drawn only while the reader is back in it.
import {SPRITE, esc, fmt} from "./lib.js";
import {barsOf, cutSteps, riseOf, titleOf} from "./steps.js";

const ico = (name, cls = "") => `<svg class="st-icon st-icon--sm${cls ? ` ${cls}` : ""}" aria-hidden="true"><use href="${SPRITE}#i-${name}"/></svg>`;
// a count as the trace says it: 940, 12.4K, 312K
export const ktok = (n) => n < 1000 ? fmt(n) : `${fmt(n / 1000, n < 100000 ? 1 : 0)}K`;
// "1.2 s", "48 s", "4 min 12 s": tenths under ten seconds
export function secondsText(secs) {
  if (secs < 60) return `${fmt(secs, secs < 10 ? 1 : 0)} s`;
  const m = Math.floor(Math.round(secs) / 60), s = Math.round(secs) % 60;
  return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : s ? `${m} min ${s} s` : `${m} min`;
}
// how long a tool or a command has been running, "Running · 12 s", from its start in this page (none before a second)
export function runningText(t) {
  const since = t._r || (t.ask ? null : t._s);    // (a call that waited for a click: from the click)
  if (!since) return "Running";
  const secs = Math.floor((performance.now() - since) / 1000);
  return secs < 1 ? "Running" : `Running · ${secs < 60 ? `${secs} s` : secondsText(secs)}`;
}
const sentence = (s) => { s = String(s || "").trim(); return s && s[0].toUpperCase() + s.slice(1) + (/[.!?…)]$/.test(s) ? "" : "."); };

// ------------------------------------------------------------------ a tool call (in the trace, or in the answer's text)
// One MCP tool call: its name, server, a one-line preview (its arguments' values) and its state; it opens to the
// arguments and the result as the model read it.  Its body is built only while open: a result can be 20,000 characters.
const STATE = {writing: ["run", "Writing"], running: ["run", "Running"], done: ["ok", ""], error: ["err", "Error"], skipped: ["warn", "Not run"]};
function preview(t) {
  const a = t.arguments;
  if (a && typeof a === "object") {
    // (a flag's true or false says nothing without its name)
    const v = Object.values(a).filter((x) => x != null && typeof x !== "object").map(String).filter((x) => !/^(true|false)$/i.test(x));
    if (v.length) return v.join(" · ");
  }
  return t.result != null ? t.result : a == null ? "" : JSON.stringify(a);
}
export function toolHtml(t, k) {
  // (a call waiting for the user's click on its card says so, not Running)
  const waits = t.state === "running" && t.ask && !t.ask.running && !t.ask.sent;
  const [tone, label] = t.state === "exited" ? ["warn", `exit ${t.exit}`] : waits ? ["warn", "Waiting for you"]
    : STATE[t.state] || ["", t.state];
  const args = t.arguments == null ? "" : JSON.stringify(t.arguments, null, 2);
  let body = "";
  if (t.open) {
    body = `<div class="tool__col"><div class="tool__label">Arguments</div><pre class="tool__pre">${esc(args || "(being written)")}</pre></div>`;
    if (t.result != null) {
      body += `<div class="tool__col"><div class="tool__label">${t.ok || t.state === "exited" ? "Result" : "Error"}${t.chars ? ` · ${fmt(t.chars)} characters` : ""}` +
              `${t.truncated ? ", cut for the model" : ""}</div><pre class="tool__pre">${esc(t.result)}</pre></div>`;
    }
  }
  const ms = t.ms != null && t.state !== "skipped" ? `${fmt(t.ms / 1000, t.ms < 10000 ? 2 : 1)} s` : "";
  const st = tone === "run" ? `<span class="spin" aria-hidden="true"></span><span class="tool__run">${t.state === "running" ? runningText(t) : label}</span>` :
    tone === "ok" ? `${ico("check")}<span class="num">${ms || "Done"}</span>` :
    tone === "err" ? `${ico("error")}${label}${ms ? ` <span class="num">${ms}</span>` : ""}` :
    t.state === "exited" ? `<span class="num">${label}${ms ? ` · ${ms}` : ""}</span>` : label;
  return `<details class="tool" data-tool="${k}" data-state="${esc(t.state)}"${t.open ? " open" : ""}>` +
    `<summary><span class="tool__name" title="${esc(t.name || "")}">${esc(t.tool || t.name || "tool")}</span>` +
    (t.server ? `<span class="tool__server">${esc(t.server)}</span>` : "") +
    `<span class="tool__preview">${esc(preview(t).replace(/\s+/g, " ").slice(0, 200))}</span>` +
    `<span class="tool__st tool__st--${tone}">${st}</span>${ico("chevron", "chev")}</summary>` +
    `<div class="tool__body">${body}</div></details>`;
}
// A copy the call changed in the chat's folder (serve/workspace.py): its name, its differences from the original on
// a click, and "Write it over the original" - nothing on this PC changes until that click.
export function copiesHtml(t, k) {
  const files = (t.files || []).filter((f) => f[0] === "edited" && f[2]);
  if (!files.length) return "";
  return files.map(([, copy, original]) => {
    const d = (t.diffs || {})[copy], done = (t.put || {})[copy];
    const lines = d && d.lines ? d.lines.map((l) => {
      const c = l[0] === "+" ? "add" : l[0] === "-" ? "del" : "";
      return `<span class="copy__line${c ? ` copy__line--${c}` : ""}">${esc(l === "…" ? "…" : l.slice(1)) || " "}</span>`;
    }).join("") : "";
    return `<div class="copy" data-tool="${k}" data-copy="${esc(copy)}">` +
      `<div class="copy__head">${ico("edit")}<span class="copy__name" title="${esc(original)}">${esc(copy)}</span>` +
      `<span class="copy__note">${done ? "Written over the original" : "A copy, changed"}</span>` +
      `<button type="button" class="btn btn--sm btn--ghost" data-a="copy-diff">${d && d.open ? "Hide changes" : "Show changes"}</button>` +
      (done ? "" : `<button type="button" class="btn btn--sm" data-a="copy-put" title="${esc(original)}">Write it over the original</button>`) +
      `</div>` + (d && d.open ? (d.error ? `<div class="copy__err">${esc(d.error)}</div>` :
        `<pre class="tool__pre copy__diff">${lines || "No changes."}</pre>`) : "") + `</div>`;
  }).join("");
}
// The files the model made in the chat's folder (new, not copies of this PC's): one card each, its name and its type,
// once however often it was written, and gone again if it was deleted
const FILE_ICON = `<svg class="made__svg" viewBox="0 0 24 24" aria-hidden="true"><path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7z"/><path d="M14 2v5h6"/></svg>`;
// (side by side; past MADE_SHOWN, the first few and a "+N" that shows them all)
const MADE_SHOWN = 3;
// a page (it runs in the Preview): a small play mark on its icon
const PLAY_MARK = `<span class="made__play" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M8 5.5v13l10.5-6.5z"/></svg></span>`;
const FOLDER_ICON = `<svg class="made__svg" viewBox="0 0 24 24" aria-hidden="true"><path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/></svg>`;
// shown: the file the Preview shows (its card marked); near: on this PC, where a card also offers Show in folder
export function madeHtml(m, all = false, shown = null, near = false) {
  const made = new Map();
  for (const t of m.tools || []) for (const [kind, name, original] of t.files || []) {
    if (kind === "created" || (kind === "edited" && !original && made.has(name))) made.set(name, true);
    else if (kind === "deleted") made.delete(name);
  }
  const names = [...made.keys()], cut = !all && names.length > MADE_SHOWN + 1 ? MADE_SHOWN : names.length;
  if (!names.length) return "";
  // two files of the same name in different folders: each card says its folder, so they don't look the same
  const baseOf = (n) => n.split(/[\\/]/).pop(), seen = new Map();
  for (const n of names) seen.set(baseOf(n), (seen.get(baseOf(n)) || 0) + 1);
  const cards = names.slice(0, cut).map((name) => {
    const base = baseOf(name), dot = base.lastIndexOf(".");
    const ext = dot > 0 ? base.slice(dot + 1).toUpperCase() : "File";
    const dir = name.split(/[\\/]/).slice(0, -1).join("/");
    const type = seen.get(base) > 1 ? `${dir || "main folder"} · ${ext}` : ext;
    const page = /^html?$/i.test(ext), on = shown === name;
    return `<span class="made-card"><button type="button" class="made${on ? " is-shown" : ""}" data-a="made-open" data-made="${esc(name)}"` +
      ` title="${page ? "Run" : "Open"} ${esc(name)} in the Preview"${on ? ` aria-current="true"` : ""}>` +
      `<span class="made__ico">${FILE_ICON}${page ? PLAY_MARK : ""}</span>` +
      `<span class="made__text"><span class="made__name">${esc(base)}</span><span class="made__type">${esc(type)}</span></span></button>` +
      (near ? `<button type="button" class="made__act" data-a="made-reveal" data-made="${esc(name)}" title="Show in folder" aria-label="Show ${esc(base)} in its folder">${FOLDER_ICON}</button>` : "") +
      `</span>`;
  }).join("");
  const more = names.length > MADE_SHOWN + 1 ? `<button type="button" class="made made--more" data-a="made-more" aria-expanded="${cut < names.length ? "false" : "true"}">` +
    `<span class="made__text"><span class="made__name">${cut < names.length ? `+${names.length - cut}` : "Fewer"}</span>` +
    `<span class="made__type">${cut < names.length ? "more files" : `${names.length} files`}</span></span></button>` : "";
  // (opened, a long list scrolls in three rows' height instead of pushing the chat down)
  return `<div class="made-row${cut === names.length && names.length > 9 ? " is-long" : ""}">${cards}${more}</div>`;
}
// A command the model wants to run in the chat's folder, in the sandbox: what it is for, the command, and the user's
// answer (once, for this chat, no) - nothing runs before a click
export function askHtml(t, k) {
  const a = t.ask;
  if (!a || t.state !== "running") return "";
  if (a.tool) return toolAskHtml(t, k);
  const sent = a.sent ? `<span class="ask__sent">${a.sent === "deny" ? "Not allowed" : a.sent === "stop" ? "Stopping" : "Allowed"}</span>` : "";
  const buttons = a.running ? `<span class="ask__sent">${runningText(t)}</span><button type="button" class="btn btn--sm btn--secondary" data-a="ask-stop">Stop</button>`
    : `<button type="button" class="btn btn--sm btn--ghost" data-a="ask-deny">Deny</button>` +
      (a.internet ? "" : `<button type="button" class="btn btn--sm btn--secondary" data-a="ask-chat">Allow for this chat</button>`) +
      `<button type="button" class="btn btn--sm btn--primary" data-a="ask-once">Allow</button>`;
  return `<div class="ask" data-tool="${k}" role="group" aria-label="${a.running ? "A running command" : "A command to allow"}">` +
    `<div class="ask__head">${ico("tool")}<span class="ask__title">${esc(a.reason || "Run a command")}</span>` +
    (a.internet ? `<span class="ask__net">${ico("globe")}Internet</span>` : "") + `</div>` +
    `<pre class="tool__pre ask__cmd">${esc(a.command)}</pre>` +
    `<div class="ask__foot"><span class="ask__note">${a.alert && !a.running ? ALERT : a.internet ? "Runs in the sandbox, in this chat's folder, with the internet."
      : "Runs in the sandbox: it sees only this chat's folder."}</span>` +
    (sent || buttons) + `</div></div>`;
}
// (asked because of suspicious text in the chat, in Run too: guard.js)
const ALERT = "This chat has suspicious text, so check what leaves it.";
// An MCP tool that acts outside the chat's folder, with this PC's rights (Ask), or on alert the web too: its name, server
// and arguments, and the user's answer - it runs only after a click
function toolAskHtml(t, k) {
  const a = t.ask, args = Object.entries(a.arguments || {});
  const sent = a.sent ? `<span class="ask__sent">${a.sent === "deny" ? "Not allowed" : "Allowed"}</span>` : "";
  const buttons = `<button type="button" class="btn btn--sm btn--ghost" data-a="ask-deny">Deny</button>` +
    (a.alert ? "" : `<button type="button" class="btn btn--sm btn--secondary" data-a="ask-chat">Allow for this chat</button>`) +
    `<button type="button" class="btn btn--sm btn--primary" data-a="ask-once">Allow</button>`;
  return `<div class="ask" data-tool="${k}" role="group" aria-label="A tool to allow">` +
    `<div class="ask__head">${ico("tool")}<span class="ask__title">${esc(a.tool)}</span>` +
    (a.server ? `<span class="tool__server">${esc(a.server)}</span>` : "") + `</div>` +
    (args.length ? `<pre class="tool__pre ask__cmd">${esc(args.map(([n, v]) => `${n}: ${typeof v === "string" ? v : JSON.stringify(v)}`).join("\n"))}</pre>` : "") +
    `<div class="ask__foot"><span class="ask__note">${a.alert ? ALERT : "It acts outside this chat's copies, as you."}</span>` +
    (sent || buttons) + `</div></div>`;
}

// The plan the model keeps (update_plan, serve/agent.py), at the top of its answer: its steps, done, under way, to do.
// In Chat, once it is written and nothing is done yet, the buttons that start it.
export function planHtml(m, start) {
  const plan = m.plan;
  if (!plan || !plan.length) return "";
  const done = plan.filter((s) => s.status === "completed").length;
  // (a plan that came only once everything was done: what it did, not steps to follow)
  if (m.planLate && done === plan.length) {
    return `<div class="plan plan--done" role="group" aria-label="What it did"><div class="plan__head"><b>What it did</b>` +
      `<span class="num">${plan.length} steps</span></div><ol class="plan__steps">${plan.map((s) =>
        `<li class="plan__step"><span class="plan__mark" aria-hidden="true"></span><span>${esc(s.step)}</span></li>`).join("")}</ol></div>`;
  }
  const steps = plan.map((s) => `<li class="plan__step plan__step--${s.status === "completed" ? "done" : s.status === "in_progress" ? "now" : "todo"}">` +
    `<span class="plan__mark" aria-hidden="true"></span><span>${esc(s.step)}</span></li>`).join("");
  return `<div class="plan" role="group" aria-label="Plan">` +
    `<div class="plan__head"><b>Plan</b><span class="num">${done} of ${plan.length} done</span>` +
    `<span class="plan__bar" aria-hidden="true"><i style="width:${Math.round((100 * done) / plan.length)}%"></i></span></div>` +
    `<ol class="plan__steps">${steps}</ol>` +
    (start ? `<div class="plan__foot"><button type="button" class="btn btn--sm btn--primary" data-a="plan-ask">Start with Ask</button>` +
      `<button type="button" class="btn btn--sm btn--secondary" data-a="plan-run">Start with Run</button></div>` : "") + `</div>`;
}
// A turn the server put right (serve/agent.py: a tool call written as text, "done" with nothing done, a stop half way,
// nothing said after the tools): one quiet line where it happened
const NOTES = {
  written: "It wrote a tool call as text, so Mantissa asked it to make the call.",
  said_done: "It said it was done without doing it, so Mantissa sent it back.",
  stopped: "It stopped before doing what it said, so Mantissa asked it to go on.",
  silent: "It wrote nothing after its tools, so Mantissa asked it to answer.",
};
export const noteHtml = (n) => NOTES[n.kind] ? `<p class="guard-note">${ico("refresh")}<span>${esc(NOTES[n.kind])}</span></p>` : "";
// the same call with the same result three times: the model was told; the user can let it go on or stop it
export function stuckHtml(m, streaming) {
  const t = (m.tools || []).find((x) => x.stuck);
  if (!t || !streaming || m.stuckSeen) return "";
  return `<div class="ask ask--stuck" role="group" aria-label="It is repeating itself">` +
    `<div class="ask__head">${ico("refresh")}<span class="ask__title">It's repeating the same step</span>` +
    `<span class="tool__server">${esc(t.tool || t.name || "")}</span></div>` +
    `<div class="ask__foot"><span class="ask__note">Stop it and tell it what to try, or let it go on.</span>` +
    `<button type="button" class="btn btn--sm btn--ghost" data-a="stuck-go">Let it go on</button>` +
    `<button type="button" class="btn btn--sm btn--primary" data-a="stuck-hint">Stop and give a hint</button></div></div>`;
}

// a model that thinks: its tool calls sit in the trace of the stretch of thinking they were made in; one that does not:
// in the text, where they were made
export const inTrace = (m, t) => !!m.reasoning;

// ------------------------------------------------------------------ the stretches of thinking
// An answer thinks, writes, then thinks and calls its tools again: each stretch is a block of its own, the same capsule
// and card, above the text that follows it.  chats.js keeps where each one after the first began (m.phases: the text's
// length, the reasoning's, the tools' count); an older answer's are found from its tool calls, the first made after
// new text.  Returns [{k, at, r0, r1, t0, t1, secs, last}]: the text it stands before, its reasoning and its tools.
export function phasesOf(m) {
  const text = m.text || "", len = (m.reasoning || "").length, tools = m.tools || [];
  const starts = [{at: 0, r: 0, t: 0, secs: m.thinkSecs}];
  if (m.reasoning && m.phases) starts.push(...m.phases);
  else if (m.reasoning) {
    let cur = starts[0];
    tools.forEach((t, i) => {
      const at = t.at || 0;
      if (at > cur.at && text.slice(cur.at, at).trim()) starts.push(cur = {at, r: t.rat || 0, t: i});
    });
  }
  return starts.map((p, k) => {
    const next = starts[k + 1];
    return {k, p, at: Math.min(p.at, text.length), r0: Math.min(p.r, len), r1: next ? Math.min(next.r, len) : len,
            t0: p.t, t1: next ? next.t : tools.length, secs: p.secs, last: !next};
  });
}
const phaseTools = (m, ph) => (m.tools || []).map((t, k) => [t, k]).filter(([t, k]) => k >= ph.t0 && k < ph.t1 && inTrace(m, t));
// nothing written after it yet: the stretch being thought now, when the answer is still running
const openPhase = (m, ph) => ph.last && !(m.text || "").slice(ph.at).trim();

// ------------------------------------------------------------------ the steps
// The reasoning cut into steps (steps.js), kept per message and carried on as it grows: only the step being written is
// read again.  A tool call ends a step, and so does the start of another stretch.
const CACHE = new WeakMap();
function stepsOf(m) {
  const r = m.reasoning || "", stops = (m.tools || []).map((t) => t.rat || 0).concat((m.phases || []).map((p) => p.r));
  let c = CACHE.get(m);
  if (!c || r.length < c.len) CACHE.set(m, c = {len: 0, stops: 0, from: 0, steps: []});
  if (r.length === c.len && stops.length === c.stops) return c;
  const x = cutSteps(r, c.from, stops.sort((a, b) => a - b));
  c.steps.push(...x.steps);
  Object.assign(c, {len: r.length, stops: stops.length, from: x.from});
  return c;
}
// a stretch's items in order: {s, e, len, no, open} a step (its characters, its number; the last one open while it is
// written), {tool, k, no} a tool call after step `no`
function itemsOf(m, ph) {
  const c = stepsOf(m), r = m.reasoning || "", out = [];
  const tools = phaseTools(m, ph).filter(([t]) => !t.plan);   // (the plan: its card)
  let ti = 0, no = 0;
  const step = (s, e, open) => {
    if (s < ph.r0 || s >= ph.r1) return;
    while (ti < tools.length && (tools[ti][0].rat || 0) <= s) out.push({tool: true, k: tools[ti++][1], no});
    out.push({s, e, len: e - s, no: ++no, open});
  };
  for (const [s, e] of c.steps) step(s, e, false);
  if (c.from < r.length) step(c.from, r.trimEnd().length, true);
  while (ti < tools.length) out.push({tool: true, k: tools[ti++][1], no});
  return out;
}

// ------------------------------------------------------------------ rows, kept by key
// rows: [{key, sig, html, text, run}] - a row whose key and sig are the same stays as it is (its text node patched if it
// changed), any other is built from its html; then they are put in order
function sync(box, rows) {
  const old = new Map();
  for (const e of box.children) old.set(e.dataset.key, e);
  let prev = null;
  for (const r of rows) {
    let el = old.get(r.key);
    if (!el || el.dataset.sig !== r.sig) {
      const tpl = document.createElement("template");
      tpl.innerHTML = r.html;
      const n = tpl.content.firstElementChild;
      n.dataset.key = r.key;
      n.dataset.sig = r.sig;
      if (el) el.replaceWith(n);
      el = n;
    }
    old.delete(r.key);
    if (r.text != null) {
      if (el._text !== r.text) { el._text = r.text; paragraphs(el, r.text); }
    }
    if (r.run != null) {                           // (a tool running: its time ticks on, the row kept)
      const p = el.querySelector(".tool__run");
      if (p && p.textContent !== r.run) p.textContent = r.run;
    }
    const want = prev ? prev.nextSibling : box.firstChild;
    if (want !== el) box.insertBefore(el, want);
    prev = el;
  }
  for (const e of old.values()) e.remove();
}
// a step's text, a <p> a paragraph (short ones are part of the step after them): only the one that grew is written again
function paragraphs(el, text) {
  const parts = text.split(/\n[ \t]*\n\s*/);
  while (el.children.length > parts.length) el.lastChild.remove();
  parts.forEach((t, i) => {
    const p = el.children[i] || el.appendChild(document.createElement("p"));
    if (p.textContent !== t) p.textContent = t;
  });
}
const stepRow = (x, r) => ({key: `s${x.s}`, sig: "s", text: r.slice(x.s, x.e), html: `<div class="trace-step"></div>`});
const toolRow = (m, k) => {
  const t = m.tools[k];
  return {key: `t${k}`, sig: `${t.state}${t.open ? 1 : 0}${t.result != null ? 1 : 0}${t.ms}${JSON.stringify(t.arguments || "").length}`,
          html: `<div class="trace-tool">${toolHtml(t, k)}</div>`,
          run: t.state === "running" && !(t.ask && !t.ask.running) ? runningText(t) : null};
};

// ------------------------------------------------------------------ the bars
// The capsule's: small, 16 at most
const MINI = 16;
const miniHtml = (items) => `<span class="trace-mini" aria-hidden="true">${barsOf(items, MINI).map((b) =>
  b.len == null ? `<i class="is-tool"></i>` : `<i style="height:${Math.round(4 + 10 * riseOf(b.len))}px"></i>`).join("")}</span>`;
// The card's: a button each, 17 px of the strip, 40 at most (on a phone, as many as fit).  Past that each stands for two
// steps, then four...  Kept and patched in place, so a press and its release always meet the same button.
const SLOT = 17, MOST = 40;
function paintBars(el, items, live) {
  const box = el._bars, w = box._w || (box._w = box.clientWidth);
  const bars = barsOf(items, w ? Math.max(8, Math.min(MOST, Math.floor((w - 29) / SLOT))) : MOST);
  el._each = bars.length ? bars[0].n : 1;
  while (box.children.length > bars.length) box.lastChild.remove();
  bars.forEach((b, i) => {
    let btn = box.children[i];
    if (!btn) {
      btn = box.appendChild(document.createElement("button"));
      btn.type = "button";
      btn.className = "trace-bar";
      btn.tabIndex = i === (box._tab || 0) ? 0 : -1;
      btn.appendChild(document.createElement("i"));
    }
    const now = live && i === bars.length - 1, one = b.len == null;
    const h = one ? 10 : Math.round(8 + 28 * riseOf(b.len)), sig = `${b.at} ${b.n} ${b.tool} ${now}`;
    if (btn._h !== h) { btn._h = h; btn.firstChild.style.height = `${h}px`; }
    if (btn._sig === sig) return;
    btn._sig = sig;
    btn._bar = b;
    btn.classList.toggle("is-tool", one);
    btn.classList.toggle("has-tool", b.tool && !one);
    btn.classList.toggle("is-now", now);
    btn.setAttribute("aria-label", now && !one ? "The step being written" : barName(el, b));
  });
  if ((box._tab || 0) >= bars.length) tabTo(box, 0);
}
const tabTo = (box, i) => {
  if (box.children[box._tab || 0]) box.children[box._tab || 0].tabIndex = -1;
  box._tab = i;
  if (box.children[i]) box.children[i].tabIndex = 0;
};
// what a bar, or the step being read, is called: "Step 12: Nested intervals are the usual bug.", "Steps 21 to 24: ..."
function barName(el, {at, n}) {
  const m = el._m, part = el._items.slice(at, at + n), steps = part.filter((x) => !x.tool);
  if (!steps.length) { const t = m.tools[part[0].k]; return `Tool call: ${t.tool || t.name || "tool"}`; }
  const a = steps[0], b = steps[steps.length - 1];
  return `${a === b ? `Step ${fmt(a.no)}` : `Steps ${fmt(a.no)} to ${fmt(b.no)}`}: ${titleOf(m.reasoning.slice(a.s, a.e))}`;
}
// Which step is being read: its text and its bar in ink, and its name under the bars, where the counts were (a bar under
// the pointer, or the keyboard's, comes first there).  While the text follows the last line, the step being written.
function paintPlace(el) {
  const box = el._bars, rail = el._rail, items = el._items, last = items.length - 1;
  const at = rail._follow ? null : rail._at, live = el.dataset.state === "live";
  const row = at != null ? rail.children[at] : rail._follow && live ? rail.lastChild : null;
  if (rail._on !== row) {
    if (rail._on) rail._on.classList.remove("is-at");
    if (row) row.classList.add("is-at");
    rail._on = row;
  }
  // (the caret, on the step being written)
  const pen = live && last >= 0 && items[last].open && !el._reading ? rail.lastChild : null;
  if (rail._pen !== pen) {
    if (rail._pen) rail._pen.classList.remove("is-now");
    if (pen) pen.classList.add("is-now");
    rail._pen = pen;
  }
  const on = at != null ? box.children[Math.floor(at / el._each)] : null;
  if (box._on !== on) {
    if (box._on) box._on.classList.remove("is-at");
    if (on) on.classList.add("is-at");
    box._on = on;
  }
  const tip = box._tip && box._tip.isConnected ? box._tip : null;
  const text = tip ? barName(el, tip._bar) : at != null && items[at] ? barName(el, {at, n: 1}) : el._counts;
  if (el._line.textContent !== text) el._line.textContent = text;
  el.lastChild.classList.toggle("is-back", live && !rail._follow);
}

// the thinking level the answer was asked with: Gauge's needle (ui.js), as markup
const NEEDLE = {none: -70, auto: -47, low: -25, medium: 0, high: 25, xhigh: 47, max: 70};
const levelHtml = (lv) => lv ? `<span class="think-lv"><svg class="gauge" viewBox="0 0 24 24" fill="none" stroke="currentColor" ` +
  `stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.34 19a10 10 0 1 1 17.32 0"/>` +
  `<path d="M12 14V8.5" transform="rotate(${NEEDLE[lv.id] ?? 25} 12 14)"/></svg>${esc(lv.name)}</span>` : "";

// ------------------------------------------------------------------ the whole of it
// The reader's choices for each stretch of an answer's reasoning (open, the live card's text hidden), for this visit
const VIEW = new WeakMap();
export const viewOf = (m, k = 0) => {
  let vs = VIEW.get(m);
  if (!vs) VIEW.set(m, vs = []);
  return vs[k] || (vs[k] = {open: false, hide: null});
};
const LIVE_STEPS = 12, LIVE_CHARS = 6000;   // while it follows the last line, about how much of the reasoning is drawn

// The box, once: the capsule, and the card with its head, its bars, the line under them and the text
function build(el, m, ph) {
  el.innerHTML = `<button type="button" class="think-cap" aria-expanded="false"></button>` +
    `<div class="think-card"><div class="think-head"></div>` +
    `<div class="trace-bars" role="group" aria-label="Steps of the reasoning"></div>` +
    `<div class="trace-line"><span class="trace-line__text num"></span></div>` +
    `<div class="trace" role="region" aria-label="Reasoning" tabindex="0"></div>` +
    `<button type="button" class="think-back" data-think="live">Back to live</button></div>`;
  const rail = el._rail = el.querySelector(".trace"), box = el._bars = el.querySelector(".trace-bars");
  el._line = el.querySelector(".trace-line__text");
  el._items = [];
  rail._follow = true;
  // (scrolled by the reader: up, the text stays where they are and every earlier step is drawn, before this frame shows;
  //  back down at the end, it follows again)
  rail.addEventListener("scroll", () => {
    edges(rail);
    if (Math.abs(rail.scrollTop - rail._top) < 2) return;         // (the scroll it made itself)
    rail._top = -9;
    const follow = el.dataset.state === "live" && rail.scrollTop + rail.clientHeight >= rail.scrollHeight - 24;
    if (follow !== rail._follow) { rail._follow = follow; el._draw(); }
    rail._at = rail.scrollTop < 2 && el.dataset.state === "open" ? null : placeOf(rail);
    paintPlace(el);
  }, {passive: true});
  // a bar: its step's name under the pointer, a click goes there (the one being written: back to following it)
  const barAt = (e) => e.target.closest(".trace-bar"), tip = (b) => { if (box._tip !== b) { box._tip = b; paintPlace(el); } };
  box.addEventListener("pointerover", (e) => { if (e.pointerType === "mouse") tip(barAt(e)); });
  box.addEventListener("pointerleave", () => tip(null));
  box.addEventListener("focusin", (e) => { const b = barAt(e); if (b.matches(":focus-visible")) tip(b); tabTo(box, [...box.children].indexOf(b)); });
  box.addEventListener("focusout", () => tip(null));
  box.addEventListener("keydown", (e) => {
    const n = box.children.length, i = box._tab || 0;
    const to = {ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: n - 1}[e.key];
    if (to == null || e.ctrlKey || e.metaKey || e.altKey) return;
    e.preventDefault();
    box.children[Math.max(0, Math.min(n - 1, to))].focus({preventScroll: true});
  });
  box.addEventListener("click", (e) => {
    const b = barAt(e);
    if (!b) return;
    viewOf(el._m, +(el.dataset.ph || 0)).hide = false;
    rail._follow = b.classList.contains("is-now");
    const at = b._bar.at;
    el._draw();
    if (!rail._follow) {
      rail.scrollTop = at ? rail.children[at].offsetTop - 14 : 0;
      rail._top = rail.scrollTop;
      rail._at = at;
      edges(rail);
    }
    paintPlace(el);
  });
  // (the strip narrower or wider: as many bars as fit)
  new ResizeObserver(() => {
    const w = box.clientWidth;
    if (w && w !== box._w) { box._w = w; paintBars(el, el._items, el.dataset.state === "live"); paintPlace(el); }
  }).observe(box);
}
const edges = (rail) => {
  rail.classList.toggle("is-top", rail.scrollTop < 2);
  rail.classList.toggle("is-end", rail.scrollTop + rail.clientHeight >= rail.scrollHeight - 2);
};
// the row being read: the one under a line near the top, which slides to the bottom over the last screenful, so the last
// rows get their turn too
function placeOf(rail) {
  const h = rail.clientHeight, max = rail.scrollHeight - h, span = Math.min(max, h) || 1;
  const y = rail.scrollTop + 40 + (h - 40) * Math.max(0, (rail.scrollTop - max + span) / span);
  let a = 0, b = rail.children.length - 1;
  while (a < b) { const c = (a + b + 1) >> 1; if (rail.children[c].offsetTop <= y) a = c; else b = c - 1; }
  return a;
}

// el: a .think box, ph: the stretch it shows (phasesOf).  o: {streaming, level ({id, name} or null), live ({tokens, rate, secs} while it thinks),
// reading ({tokens, pct} while the prompt is read), loading ({pct} while the model loads for it), show (P.show: the live card's text shown by default),
// stay (called once, when the thinking ends under a reader back in its card)}.
// Returns the state it drew: "", "wait", "live", "cap" or "open".
export function paintTrace(el, m, o, ph) {
  const v = viewOf(m, ph.k), mine = phaseTools(m, ph), hasTools = mine.length > 0;
  const now = openPhase(m, ph), thinking = o.streaming && now && !m.error;
  if (!el._rail) build(el, m, ph);
  const cap = el.firstChild, card = el.lastChild, head = card.firstChild, rail = el._rail, was = el.dataset.state;
  if (!thinking && was === "live" && !rail._follow && !card.classList.contains("is-hidden")) {
    v.open = true;
    if (o.stay) o.stay();
  }
  const state = ph.r1 <= ph.r0 && !hasTools ? (thinking && ph.k === 0 && !(m.tools || []).length ? "wait" : "")
    : thinking ? "live" : v.open ? "open" : "cap";
  el.hidden = !state;
  el.dataset.state = state;
  if (!state) return state;

  if (state === "wait") {
    const r = o.reading, l = o.loading, title = l ? "Loading the model" : "Reading the prompt";
    const nums = l ? (l.pct != null ? `${fmt(l.pct)}%` : "")
      : r && r.tokens ? `${fmt(r.tokens)} tokens${r.pct != null ? ` · ${fmt(r.pct)}%` : ""}` : "";
    // (one shell while it waits, its words and numbers patched in place: drawn again at every percent, the light over them
    //  started again each time)
    if (cap._h !== state) { cap._h = state; cap.innerHTML = `<span class="think-cap__title"></span><span class="think-cap__nums num"></span>`; }
    const [t, n] = cap.children;
    if (t.textContent !== title) t.textContent = title;
    if (n.textContent !== nums) n.textContent = nums;
    cap.classList.add("is-wait");
    cap.disabled = true;
    cap.setAttribute("aria-label", title);
    return state;
  }

  const items = el._items = itemsOf(m, ph), r = m.reasoning || "", hide = state === "live" && (v.hide != null ? v.hide : !o.show);
  el._m = m;
  // (the reasoning's tokens: the engine's count once the answer is done, the stream's while it is written; a stretch
  //  gets its share of them by its characters)
  const all = m.speed && m.speed.reasoning != null ? m.speed.reasoning : o.streaming && m._nr ? m._nr : null;
  const rtok = all && r.length && (ph.r0 > 0 || ph.r1 < r.length) ? Math.round((all * (ph.r1 - ph.r0)) / r.length) : all;
  const secs = ph.secs != null ? secondsText(ph.secs) : null, after = secs ? ` after ${secs}` : "";
  // (stopped or cut off in this stretch, before it wrote anything after it)
  const done = now && m.error ? `Cut off${after}` : now && m.stopped ? `Stopped${after}` : secs ? `Thought for ${secs}` : "Thoughts";
  const steps = items.length ? items[items.length - 1].no : 0, many = (n, what) => `${fmt(n)} ${what}${n === 1 ? "" : "s"}`;
  const speed = (x) => x ? `${fmt(x, x < 10 ? 1 : 0)} tok/s` : null;
  const counts = (t, rate) => [many(steps, "step"), items.length > steps ? many(items.length - steps, "tool call") : null,
                               t ? `${ktok(t)} tokens` : null, speed(rate)].filter(Boolean).join(" · ");

  if (state === "cap") {
    const h = `${miniHtml(items)}<span class="think-cap__title">${esc(done)}</span>${ico("chevron", "chev")}`;
    if (cap._h !== h) {
      cap._h = h;
      cap.innerHTML = h;
      cap.classList.remove("is-wait");
      cap.disabled = false;
      cap.setAttribute("aria-label", `${done}. Show the reasoning`);
    }
    const title = counts(rtok);
    if (cap.title !== title) cap.title = title;
    return state;
  }

  // the card: live, or open after the fact
  const live = state === "live", L = o.live || {}, rd = live ? o.reading : null;
  // (between two rounds it reads the tools' results: say so here too, not only in the sidebar)
  const clock = !live ? "" : rd ? (rd.pct != null ? `${fmt(rd.pct)}%` : "") : L.secs != null ? secondsText(L.secs) : "";
  const h = live ? `<span class="think-head__title">${rd ? "Reading the results" : "Thinking"}</span><span class="think-head__clock num"></span>` +
      `<button type="button" class="think-head__act" data-think="hide" aria-expanded="${!hide}">${hide ? "Show" : "Hide"}</button>`
    : `<button type="button" class="think-head__btn" data-think="close" aria-expanded="true"><span class="think-head__title">${esc(done)}</span>` +
      `<span class="think-head__clock num"></span><span class="think-head__act">Close</span></button>`;
  // the head is drawn again only when what it says changes, its clock patched in place: drawn again every tick, its
  // Hide / Show button was a new one between the press and the release, and the click went nowhere
  if (head._h !== h) {
    const had = document.activeElement && head.contains(document.activeElement) ? document.activeElement.dataset.think : null;
    head._h = h;
    head.innerHTML = h;
    if (had) { const b = head.querySelector(`[data-think="${had}"]`); if (b) b.focus({preventScroll: true}); }
  }
  const c = head.querySelector(".think-head__clock");
  if (c.textContent !== clock) c.textContent = clock;
  card.classList.toggle("is-live", live);
  card.classList.toggle("is-hidden", hide);
  el._reading = !!rd;
  el._draw = () => paintTrace(el, m, o, phasesOf(m)[ph.k] || ph);
  paintBars(el, items, live);
  el._counts = !live ? counts(rtok, m.speed && m.speed.rate)
    : [`Step ${fmt(Math.max(1, steps))}`, L.tokens ? `${ktok(L.tokens)} tokens` : null, speed(L.rate),
       el._each > 1 ? `${el._each} steps a bar` : null].filter(Boolean).join(" · ");
  const lv = levelHtml(o.level), line = el._line.parentNode;
  if (line._lv !== lv) { line._lv = lv; while (line.children[1]) line.lastChild.remove(); line.insertAdjacentHTML("beforeend", lv); }
  if (hide) { rail._follow = true; sync(rail, []); paintPlace(el); return state; }

  // its steps.  Live, the text follows the last line inside a box of one height - a new step, a long one, a tool call never
  // move the page - and only the last ones are drawn.  With the reader back in it, or opened, every step from the first
  const opened = !live && was !== "open" && (was !== "live" || rail._follow);      // (at its first line)
  if (opened) rail._at = null;
  if (!live) rail._follow = false;
  let from = 0, hold = null;
  if (rail._follow) {
    let chars = 0;
    for (from = items.length; from > 0 && items.length - from < LIVE_STEPS && chars < LIVE_CHARS;) chars += items[--from].len || 0;
  } else if (rail._cut && rail.firstChild) {
    // (the earlier steps come in above: what the reader is on stays where it is)
    hold = {row: rail.firstChild, top: rail.firstChild.getBoundingClientRect().top};
  }
  rail._cut = from > 0;
  sync(rail, items.slice(from).map((x) => x.tool ? toolRow(m, x.k) : stepRow(x, r)));
  if (rail._follow) { rail.scrollTop = rail.scrollHeight; rail._top = rail.scrollTop; }
  else if (hold) {
    const by = hold.row.getBoundingClientRect().top - hold.top;
    if (Math.abs(by) >= 1) rail.scrollTop += by;
  } else if (opened) rail.scrollTop = rail._top = 0;
  edges(rail);
  paintPlace(el);
  return state;
}
// a click inside the reasoning's box: open or close it, hide the live text, follow it again.  Returns where the keyboard
// goes next (a selector in the box), or null when the click was not one of these.
export function traceClick(e, m, el) {
  const v = viewOf(m, +(el.dataset.ph || 0)), b = e.target.closest("[data-think], .think-cap");
  if (!b || !el.contains(b)) return null;
  if (b.classList.contains("think-cap")) { v.open = true; return "[data-think=close]"; }
  if (b.dataset.think === "close") { v.open = false; return ".think-cap"; }
  if (b.dataset.think === "live") { el._rail._follow = true; return ".trace"; }
  v.hide = !b.closest(".think-card").classList.contains("is-hidden");
  return "[data-think=hide]";
}
// an error under the answer (the text already written stays above it): what happened, when, Try again and Copy error
export function errorHtml(m, retry) {
  const lost = m.lost || /connection/i.test(m.error);
  return `<div class="msg-error" role="alert"><div class="msg-error__head">${ico("error")}<b>${lost ? "Connection lost" : "The answer failed"}</b>` +
    (m.errorAfter ? `<span class="msg-error__when num">after ${secondsText(m.errorAfter)}</span>` : "") + `</div>` +
    `<p class="msg-error__text">${esc(sentence(m.error))}</p><div class="msg-error__btns">` +
    (retry ? `<button type="button" class="btn btn--sm msg-error__retry" data-a="retry">${ico("refresh")}<span>Try again</span></button>` : "") +
    `<button type="button" class="btn btn--sm btn--ghost msg-error__copy" data-a="copy-error">${ico("copy")}<span>Copy error</span></button></div></div>`;
}
