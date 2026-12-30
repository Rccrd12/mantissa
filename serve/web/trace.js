// serve/web/trace.js - an answer's reasoning as a trace: its steps (a paragraph each) on a vertical rail, the MCP tool
// calls it made as square nodes where it made them.  While the model thinks, a live card of one fixed height: its clock,
// and its last steps scrolling inside it, the one being written at the bottom.  The whole list, which runs to hundreds
// of steps on a long think, is drawn only while the reader scrolls back up in it - and if the thinking ends then, the card
// stays as it is under their eyes until they close it.
// Afterwards a capsule: "Thought for 4 min", at most 8 marks standing for the whole reasoning (a square at a tool call),
// and the true numbers; opened, the trace - its first and last steps, each tool call with the steps around it, and the
// runs in between folded into one row that opens the whole run at once.  Painted in place (chat-view.js' Answer), its rows
// kept and patched by key: a frame of a live answer touches a text node or two, not the list.
import {SPRITE, esc, fmt} from "./lib.js";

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
// The reasoning cut into steps: a paragraph each (a blank line ends one), and a paragraph past 1,200 characters cut at its
// next line break, so a model that never leaves a blank line still reads as steps.  Kept per message and carried on as
// the reasoning grows: only the paragraph being written is scanned again.
const CUT = 1200, CACHE = new WeakMap();
function stepsOf(m) {
  const r = m.reasoning || "";
  let c = CACHE.get(m);
  if (!c || r.length < c.len) CACHE.set(m, c = {len: 0, from: 0, steps: []});
  if (r.length === c.len) return c;
  const close = (a, b) => {
    for (;;) {
      while (a < b && /\s/.test(r[a])) a++;
      let e = b;
      while (e > a && /\s/.test(r[e - 1])) e--;
      if (e <= a) return;
      const nl = e - a > CUT ? r.indexOf("\n", a + CUT) : -1;
      if (nl < 0 || nl >= e) { c.steps.push([a, e]); return; }
      c.steps.push([a, nl]);
      a = nl + 1;
    }
  };
  const re = /\n[ \t]*\n\s*/g;
  re.lastIndex = c.from;
  let x;
  while ((x = re.exec(r))) { close(c.from, x.index); c.from = x.index + x[0].length; }
  // the paragraph still open: its finished part (cut at its line breaks past 1,200 characters) becomes steps too
  for (;;) {
    let a = c.from;
    while (a < r.length && /\s/.test(r[a])) a++;
    const nl = r.length - a > CUT ? r.indexOf("\n", a + CUT) : -1;
    if (nl < 0) break;
    close(a, nl);
    c.from = nl + 1;
  }
  c.len = r.length;
  return c;
}
// the trace's items in order: [kind, ...] - ["s", start, end] a step (the last one open while it streams), ["t", k] a tool
function itemsOf(m, ph) {
  const c = stepsOf(m), r = m.reasoning || "", all = c.steps.slice();
  let a = c.from;
  while (a < r.length && /\s/.test(r[a])) a++;
  if (a < r.length) all.push([a, r.length, true]);
  // (this stretch's steps: a paragraph across its start or end cut there)
  const steps = [];
  for (const [s, e, open] of all) {
    let x = Math.max(s, ph.r0), y = Math.min(e, ph.r1);
    while (x < y && /\s/.test(r[x])) x++;
    while (y > x && /\s/.test(r[y - 1])) y--;
    if (y > x) steps.push([x, y, open && y === e]);
  }
  const tools = phaseTools(m, ph).filter(([t]) => !t.plan);   // (the plan: its card)
  const out = [];
  let ti = 0;
  for (const s of steps) {
    while (ti < tools.length && (tools[ti][0].rat || 0) <= s[0]) out.push(["t", tools[ti++][1]]);
    out.push(["s", s[0], s[1], !!s[2]]);
  }
  while (ti < tools.length) out.push(["t", tools[ti++][1]]);
  return out;
}

// ------------------------------------------------------------------ rows, kept by key
// rows: [{key, sig, html, text}] - a row whose key and sig are the same stays as it is (its text node patched if it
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
      const p = el.querySelector(".trace-text");
      if (p.textContent !== r.text) p.textContent = r.text;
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
const stepRow = (key, cls, text) => ({key, sig: cls, text,
  html: `<div class="trace-row trace-step ${cls}" role="listitem"><span class="trace-node"><i></i></span><div class="trace-text"></div></div>`});
const toolRow = (m, k) => {
  const t = m.tools[k];
  return {key: `t${k}`, sig: `${t.state}${t.open ? 1 : 0}${t.result != null ? 1 : 0}${t.ms}${JSON.stringify(t.arguments || "").length}`,
          html: `<div class="trace-row trace-tool" role="listitem"><span class="trace-node"><span class="trace-sq">${ico("tool")}</span></span>${toolHtml(t, k)}</div>`,
          run: t.state === "running" && !(t.ask && !t.ask.running) ? runningText(t) : null};
};

// ------------------------------------------------------------------ the marks: the whole reasoning in at most 8 signs
// a dot a step and a coral square a tool call, in order, while they fit; past 8 the reasoning is cut into 8 equal
// stretches by its characters, a dot each, a square where a tool call was made in it - 300 tokens or 30,000, 8 signs
const MARKS = 8;
function barHtml(m, ph) {
  const items = itemsOf(m, ph);
  let marks;
  if (items.length <= MARKS) marks = items.map((x) => x[0] === "t");
  else {
    const len = ph.r1 - ph.r0 || 1;
    marks = new Array(MARKS).fill(false);
    for (const [t] of phaseTools(m, ph))
      marks[Math.min(MARKS - 1, Math.max(0, Math.floor((MARKS * ((t.rat || 0) - ph.r0)) / len)))] = true;
  }
  return `<span class="trace-marks" aria-hidden="true">${marks.map((t) => t ? "<b></b>" : "<i></i>").join("")}</span>`;
}

// the thinking level the answer was asked with: Gauge's needle (ui.js), as markup
const NEEDLE = {none: -70, auto: -47, low: -25, medium: 0, high: 25, xhigh: 47, max: 70};
const levelHtml = (lv) => lv ? `<span class="think-lv"><svg class="gauge" viewBox="0 0 24 24" fill="none" stroke="currentColor" ` +
  `stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.34 19a10 10 0 1 1 17.32 0"/>` +
  `<path d="M12 14V8.5" transform="rotate(${NEEDLE[lv.id] ?? 25} 12 14)"/></svg>${esc(lv.name)}</span>` : "";

// ------------------------------------------------------------------ the whole of it
// The reader's choices for each stretch of an answer's reasoning (open, the live card's steps hidden, the runs opened),
// for this visit; stay: the thinking ended while they were reading back in its card
const VIEW = new WeakMap();
export const viewOf = (m, k = 0) => {
  let vs = VIEW.get(m);
  if (!vs) VIEW.set(m, vs = []);
  return vs[k] || (vs[k] = {open: false, stay: false, hide: null, runs: new Set()});
};
const LIVE_CHARS = 6000;              // while it follows the last line, the live card draws about this much of the reasoning

// el: a .think box, ph: the stretch it shows (phasesOf).  o: {streaming, level ({id, name} or null), live ({tokens, rate, secs} while it thinks),
// reading ({tokens, pct} while the prompt is read), loading ({pct} while the model loads for it), show (P.show: the live card's steps shown by default),
// stay (called once, when the thinking ends under a reader scrolled up in its card)}.
// Returns the state it drew: "", "wait", "live", "cap" or "open".
export function paintTrace(el, m, o, ph) {
  const v = viewOf(m, ph.k), mine = phaseTools(m, ph), hasTools = mine.length > 0;
  const thinking = o.streaming && openPhase(m, ph) && !m.error;
  // (stopped in this stretch, before it wrote anything after it)
  const stopped = !!m.stopped && openPhase(m, ph);
  if (thinking) v.stay = false;
  else if (el.dataset.state === "live" && el._rail._follow === false && !el.lastChild.classList.contains("is-hidden")) {
    v.stay = true;
    if (o.stay) o.stay();
  }
  const state = ph.r1 <= ph.r0 && !hasTools ? (thinking && ph.k === 0 && !(m.tools || []).length ? "wait" : "")
    : thinking ? "live" : v.open || v.stay ? "open" : "cap";
  if (!el._built) {
    el._built = true;
    el.innerHTML = `<button type="button" class="think-cap" aria-expanded="false"></button>` +
      `<div class="think-card"><div class="think-head"></div><div class="trace" role="list"></div></div>`;
    const rail = el._rail = el.querySelector(".trace");
    rail.addEventListener("scroll", () => {
      rail.classList.toggle("is-top", rail.scrollTop < 2);
      if (Math.abs(rail.scrollTop - (rail._top || 0)) < 2) return;   // (the scroll it made itself)
      rail._follow = rail.scrollTop + rail.clientHeight >= rail.scrollHeight - 24;
      if (!rail._follow && rail._cut) rail._draw();                 // (scrolled up: the earlier steps, before this frame shows)
    }, {passive: true});
  }
  el.hidden = !state;
  el.dataset.state = state;
  if (!state) return state;
  const cap = el.firstChild, card = el.lastChild, head = card.firstChild, rail = card.lastChild;
  const ran = mine.filter(([t]) => t.state === "done" || t.state === "error" || t.state === "exited").length;
  // (the reasoning's tokens: the engine's count once the answer is done, the stream's while it is written; a stretch
  //  gets its share of them by its characters)
  const all = m.speed && m.speed.reasoning != null ? m.speed.reasoning : o.streaming && m._nr ? m._nr : null;
  const len = (m.reasoning || "").length;
  const rtok = all && len && (ph.r0 > 0 || ph.r1 < len) ? Math.round((all * (ph.r1 - ph.r0)) / len) : all;

  if (state === "wait" || state === "cap") {
    let h, title, nums;
    if (state === "wait") {
      const r = o.reading, l = o.loading;
      title = l ? "Loading the model" : "Reading the prompt";
      nums = l ? (l.pct != null ? `${fmt(l.pct)}%` : "")
        : r && r.tokens ? `${fmt(r.tokens)} tok${r.pct != null ? ` · ${fmt(r.pct)}%` : ""}` : "";
      // (one shell while it waits, its words and numbers patched in place: drawn again at every percent, the spinner
      //  started its turn over each time)
      h = `<span class="spin" aria-hidden="true"></span><span class="think-cap__title"></span><span class="think-cap__nums num"></span>`;
    } else {
      const secs = ph.secs != null ? secondsText(ph.secs) : null;
      title = stopped ? `Stopped${secs ? ` after ${secs}` : ""}` : secs ? `Thought for ${secs}` : "Thoughts";
      nums = [rtok ? `${ktok(rtok)} tokens` : null, ran ? `${ran} tool${ran > 1 ? "s" : ""}` : null].filter(Boolean).join(" · ");
      h = ico(stopped ? "stop" : "thinking", "think-cap__ico") + `<span class="think-cap__title"></span>` +
          barHtml(m, ph) + `<span class="think-cap__nums num"></span>` + ico("chevron", "chev");
    }
    if (cap._h !== h) { cap._h = h; cap.innerHTML = h; }
    const t = cap.querySelector(".think-cap__title"), n = cap.querySelector(".think-cap__nums");
    if (t.textContent !== title) t.textContent = title;
    if (n.textContent !== nums) n.textContent = nums;
    n.hidden = !nums;
    cap.classList.toggle("is-wait", state === "wait");
    cap.classList.toggle("is-stopped", state === "cap" && stopped);
    cap.disabled = state === "wait";
    cap.setAttribute("aria-expanded", "false");
    cap.setAttribute("aria-label", state === "wait" ? (o.loading ? "Loading the model" : "Reading the prompt")
      : `${cap.textContent.trim()}. Show the reasoning`);
    return state;
  }

  // the card: live, or open after the fact
  const items = itemsOf(m, ph), r = m.reasoning;
  let h, stats;
  if (state === "live") {
    const L = o.live || {}, hide = v.hide != null ? v.hide : !o.show;
    stats = [L.secs != null ? `<span>${fmt(L.secs, L.secs < 10 ? 1 : 0)} <small>s</small></span>` : "",
                   hide && L.tokens ? `<span>${ktok(L.tokens)} <small>tok</small></span>` : "",
                   hide && L.rate ? `<span title="Speed over the last few seconds">${fmt(L.rate, L.rate < 10 ? 1 : 0)} <small>tok/s</small></span>` : ""].join("");
    // (between two rounds it reads the tools' results again: say so here too, not only in the sidebar)
    const rd = o.reading;
    if (rd) stats = rd.pct != null ? `<span>${fmt(rd.pct)} <small>%</small></span>` : "";
    h = `<span class="think-pulse" aria-hidden="true"></span><span class="think-head__title">${rd ? "Reading" : "Thinking"}</span>${levelHtml(o.level)}` +
        `<span class="think-head__stats num"></span>` +
        `<button type="button" class="think-hide" data-think="hide" aria-expanded="${!hide}">${hide ? "Show" : "Hide"}</button>`;
    card.classList.toggle("is-hidden", hide);
  } else {
    const secs = ph.secs != null ? secondsText(ph.secs) : null;
    const rate = m.speed && m.speed.rate;
    stats = [rtok ? `<span>${fmt(rtok)} <small>tok</small></span>` : "",
                   rate ? `<span title="The answer's average speed">${fmt(rate, rate < 10 ? 1 : 0)} <small>tok/s</small></span>` : ""].join("");
    h = `<button type="button" class="think-head__btn" data-think="close" aria-expanded="true">` +
        ico(stopped ? "stop" : "thinking", "think-cap__ico") +
        `<span class="think-head__title">${esc(stopped ? `Stopped${secs ? ` after ${secs}` : ""}` : secs ? `Thought for ${secs}` : "Thoughts")}</span>` +
        barHtml(m, ph) + `<span class="think-head__stats num"></span>${levelHtml(o.level)}${ico("chevron", "chev")}</button>`;
    card.classList.remove("is-hidden");
  }
  // the head is drawn again only when what it says changes, its clock and counts patched in place: drawn again every
  // tick, its Hide / Show button was a new one between the press and the release, and the click went nowhere
  if (head._h !== h) {
    const had = document.activeElement && head.contains(document.activeElement) ? document.activeElement.dataset.think : null;
    head._h = h;
    head._stats = null;
    head.innerHTML = h;
    if (had) { const b = head.querySelector(`[data-think="${had}"]`); if (b) b.focus({preventScroll: true}); }
  }
  if (head._stats !== stats) { head._stats = stats; head.querySelector(".think-head__stats").innerHTML = stats; }
  card.classList.toggle("is-live", state === "live" || v.stay);
  if (card.classList.contains("is-hidden")) { sync(rail, []); return state; }

  const rows = [];
  let hold = null;
  if (state === "live" || v.stay) {
    // where it is, then its last steps in full, the one being written at the bottom: the card keeps one height (app.css)
    // and the text scrolls inside it, following the last line - a new step, a long one, a tool call never move the page.
    // Scrolled up by the reader, every step from the first, until they are back at the bottom
    const L = o.live || {}, nSteps = items.filter((x) => x[0] === "s").length;
    let from = items.length, chars = 0;
    if (rail._follow === false || v.stay) from = 0;
    while (from > 0 && items.length - from < 12 && chars < LIVE_CHARS) { const x = items[--from]; if (x[0] === "s") chars += x[2] - x[1]; }
    // (the earlier steps come in above: what the reader is on stays where it is)
    if (rail._cut && !from && rail.children[1]) hold = {key: rail.children[1].dataset.key, top: rail.children[1].getBoundingClientRect().top};
    rail._cut = from > 0;
    rail._draw = () => paintTrace(el, m, o, phasesOf(m)[ph.k] || ph);
    rows.push({key: "sum", sig: from ? "sum" : "sum0", text: v.stay ? `${fmt(nSteps)} step${nSteps === 1 ? "" : "s"}` : [`Step ${fmt(Math.max(1, nSteps))}`, L.tokens ? `${ktok(L.tokens)} tokens` : null,
                                              L.rate ? `${fmt(L.rate, L.rate < 10 ? 1 : 0)} tok/s` : null].filter(Boolean).join(" · "),
               html: `<div class="trace-row trace-sum" role="listitem"><span class="trace-node"><i></i></span><div class="trace-text num"></div></div>`});
    items.slice(from).forEach((x, i, shown) => {
      if (x[0] === "t") rows.push(toolRow(m, x[1]));
      else rows.push(stepRow(`s${x[1]}`, i === shown.length - 1 && !o.reading && !v.stay ? "is-now" : "is-full", r.slice(x[1], x[2])));
    });
    if (o.reading) {
      const rd = o.reading;
      rows.push({key: "read", sig: "read", text: ["Reading the results", rd.tokens ? `${fmt(rd.tokens)} tok` : null,
                                                  rd.pct != null ? `${fmt(rd.pct)}%` : null].filter(Boolean).join(" · "),
                 html: `<div class="trace-row trace-read" role="listitem"><span class="trace-node"><span class="spin" aria-hidden="true"></span></span><div class="trace-text num"></div></div>`});
    }
  } else {
    // the trace, folded: the first step, each tool call with the step before and after it, the last three steps; the runs
    // in between one row each ("… 142 steps · ≈18.4K tokens"), each opened whole by a click
    const n = items.length, keep = new Uint8Array(n);
    const firstStep = items.findIndex((x) => x[0] === "s");
    if (firstStep >= 0) keep[firstStep] = 1;
    for (let i = Math.max(0, n - 3); i < n; i++) keep[i] = 1;
    items.forEach((x, i) => { if (x[0] === "t") { keep[i] = 1; if (i > 0) keep[i - 1] = 1; if (i < n - 1) keep[i + 1] = 1; } });
    const perChar = rtok && ph.r1 > ph.r0 ? rtok / (ph.r1 - ph.r0) : null;
    const step = (x) => rows.push(stepRow(`s${x[1]}`, "is-full", r.slice(x[1], x[2])));
    for (let i = 0; i < n;) {
      if (keep[i]) { const x = items[i++]; if (x[0] === "t") rows.push(toolRow(m, x[1])); else step(x); continue; }
      let j = i;
      while (j < n && !keep[j]) j++;
      const run = items.slice(i, j);
      if (run.length === 1 || v.runs.has(i)) run.forEach(step);
      else {
        const chars = run.reduce((s, x) => s + (x[2] - x[1]), 0);
        const label = `${fmt(run.length)} steps${perChar ? ` · ≈${ktok(Math.round(chars * perChar))} tokens` : ""}`;
        rows.push({key: `r${i}`, sig: "r", text: label,
                   html: `<div class="trace-row trace-run" role="listitem"><span class="trace-node"><i></i><i></i><i></i></span>` +
                         `<button type="button" class="trace-run__btn" data-run="${i}" aria-label="Show these ${fmt(run.length)} steps">` +
                         `<span class="trace-text num"></span>${ico("chevron", "chev")}</button></div>`});
      }
      i = j;
    }
  }
  if (state === "open") {
    // (the errors, the stop and the answer being written belong to the last stretch)
    const secs = ph.secs != null ? secondsText(ph.secs) : null;
    const end = ph.last && m.error ? ["error", `Cut off${secs ? ` after ${secs}` : ""}`] : ph.last && m.stopped ? ["stop", `Stopped${secs ? ` after ${secs}` : ""}`]
      : ph.last && o.streaming ? ["edit", "Writing the answer"] : ["check", `Answered${secs ? ` after ${secs}` : ""}`];
    rows.push({key: "end", sig: end[0], text: end[1],
               html: `<div class="trace-row trace-end is-${end[0]}" role="listitem"><span class="trace-node"><span class="trace-end__dot">${ico(end[0])}</span></span><div class="trace-text"></div></div>`});
  }
  sync(rail, rows);
  // (live, the box follows the last line - unless the reader scrolled up in it, until they scroll back down)
  if (state === "live") {
    if (rail._follow !== false) { rail.scrollTop = rail.scrollHeight; rail._top = rail.scrollTop; rail.classList.toggle("is-top", rail._top < 2); }
    else if (hold) {
      const row = rail.querySelector(`[data-key="${hold.key}"]`), by = row ? row.getBoundingClientRect().top - hold.top : 0;
      if (Math.abs(by) >= 1) rail.scrollTop += by;
    }
  } else {
    rail._follow = true;
    rail._cut = false;
    if (v.stay) rail.classList.toggle("is-top", rail.scrollTop < 2);
  }
  return state;
}
// a click inside the reasoning's box: open or close it, hide the live steps, open a folded run.  Returns where the
// keyboard goes next (a selector in the box), or null when the click was not one of these.
export function traceClick(e, m, el) {
  const v = viewOf(m, +(el.dataset.ph || 0)), b = e.target.closest("[data-think], [data-run], .think-cap");
  if (!b || !el.contains(b)) return null;
  if (b.classList.contains("think-cap")) { v.open = true; return "[data-think=close]"; }
  if (b.dataset.think === "close") { v.open = v.stay = false; return ".think-cap"; }
  if (b.dataset.think === "hide") { v.hide = !b.closest(".think-card").classList.contains("is-hidden"); return "[data-think=hide]"; }
  const i = +b.dataset.run;
  v.runs.add(i);
  return null;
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
