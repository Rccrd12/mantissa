// The setup in Mantissa's window: reads the board tools/setup_web.py keeps (GET /api/state, a long poll) and answers
// its questions (POST /api/answer).  No framework, nothing from the network: the page and the API are on this PC.
"use strict";

const qs = new URLSearchParams(location.search);
const TOKEN = qs.get("t") || sessionStorage.getItem("mantissa-setup-token") || "";
sessionStorage.setItem("mantissa-setup-token", TOKEN);
if (qs.has("t")) history.replaceState(null, "", location.pathname);   // (the token stays out of the address)

const $ = (id) => document.getElementById(id);
const ICON = {
  done: '<svg viewBox="0 0 12 12"><path d="M2.5 6.3l2.2 2.2 4.8-5" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  warn: '<svg viewBox="0 0 12 12"><path d="M6 2.5v4.2M6 9.2v.1" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/></svg>',
  fail: '<svg viewBox="0 0 12 12"><path d="M3.2 3.2l5.6 5.6M8.8 3.2L3.2 8.8" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
};
ICON.ok = ICON.done;

let S = null;            // the board, as last read
let rev = -1;
let skew = 0;            // the setup's clock minus this page's (seconds)
let viewed = null;       // the step shown (null: the one running)
let shownQ = null;       // the question on the page: its id
let pick = 0;            // the option chosen in a list
let logStep = null, logNext = 0, logOpen = false, logBusy = false;

function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "html") e.innerHTML = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null && k !== false) e.append(k.nodeType ? k : String(k));
  return e;
}

function clock(s) {
  s = Math.max(0, Math.floor(s));
  const m = Math.floor(s / 60), r = String(s % 60).padStart(2, "0");
  return m >= 60 ? `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}:${r}` : `${m}:${r}`;
}
const now = () => Date.now() / 1000 + skew;

async function api(path, body) {
  const r = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "X-Setup-Token": TOKEN, ...(body === undefined ? {} : { "Content-Type": "application/json" }) },
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: "no-store",
  });
  if (!r.ok && r.status !== 409) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

// ------------------------------------------------------------------------------------------------ the loop
async function loop() {
  let quiet = 0;
  for (;;) {
    try {
      const s = await api(`/api/state?rev=${rev}`);
      skew = s.now - Date.now() / 1000;
      rev = s.rev;
      S = s;
      quiet = 0;
      render();
      await sleep(120);                 // (a compile's many lines: a few looks a second are enough)
    } catch (e) {
      quiet += 1;
      if (S && quiet > 2) gone();
      await sleep(Math.min(3000, 400 * quiet));
    }
  }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** The setup's server stopped answering (the setup ended): the window shows what comes next by itself. */
function gone() {
  if (S && S.phase === "starting") return;
  $("now").hidden = true;
}

// ------------------------------------------------------------------------------------------------ drawing
function render() {
  const s = S;
  const running = s.steps.find((x) => x.n === s.cur);
  const view = viewed != null ? s.steps.find((x) => x.n === viewed) : running;
  $("sub").textContent = [s.model || "Setup", s.version ? `v${s.version}` : ""].filter(Boolean).join(" · ");
  drawSteps(s, view);
  drawHead(s, view, running);
  drawAsk(s);
  drawNow(s, view, running);
  const shown = s.phase === "starting" && viewed == null ? null : view;   // (done: the card alone)
  drawChecks(shown);
  drawLog(shown);
}

function drawSteps(s, view) {
  const list = $("steps");
  list.replaceChildren(...s.steps.map((st) => {
    const t = st.t0 ? clock((st.t1 || now()) - st.t0) : "";
    const icon = st.state === "run" ? "" : ICON[st.state] || "";
    return h("li", {},
      h("button", {
        class: `step step--${st.state}${view && view.n === st.n ? " is-viewed" : ""}`,
        disabled: st.state === "wait",
        "aria-current": st.n === s.cur ? "step" : null,
        onclick: () => { viewed = st.n === s.cur ? null : st.n; render(); },
      }, h("span", { class: "dot", html: icon }), h("span", { class: "step__title", title: st.title }, st.short || st.title),
         h("span", { class: "step__time" }, st.state === "run" ? t : st.t1 ? t : "")));
  }));
  const done = s.steps.filter((x) => ["done", "warn"].includes(x.state)).length;
  const total = s.steps.length || 1;
  $("meter").style.width = `${s.phase === "starting" ? 100 : Math.round(100 * done / total)}%`;
}

function drawHead(s, view, running) {
  const idx = view ? s.steps.indexOf(view) + 1 : 0;
  const titles = {
    starting: ["All set", "Starting Mantissa"],
    failed: ["Setting Mantissa up", "The setup stopped"],
    stopped: ["Setting Mantissa up", "The setup stopped"],
    nothing: ["Setting Mantissa up", "Nothing was downloaded"],
  };
  let [kicker, title] = titles[s.phase] || ["Setting Mantissa up", view ? view.title : "Starting…"];
  if (viewed != null && view) [kicker, title] = [`Step ${idx} of ${s.steps.length}`, view.title];
  else if (s.phase === "setup" && view) kicker = `Step ${idx} of ${s.steps.length}`;
  $("kicker").textContent = kicker;
  $("title").textContent = title;
  $("back").hidden = viewed == null;
  document.title = s.phase === "setup" && running ? `Mantissa - Setup: ${running.title}` : "Mantissa - Setup";
}

function drawNow(s, view, running) {
  const box = $("now");
  const live = viewed == null && !s.question;
  if (live && s.phase === "starting") {
    box.hidden = false;
    box.classList.add("hero");
    $("doing").textContent = "Loading the model: the chat opens here by itself.";
    $("doing-time").textContent = clock(now() - s.doing_since);
    $("bar").hidden = true;
    $("bar-info").textContent = "";
    $("last").textContent = "Mantissa is set up. The first start reads the model's files once, so it takes a little longer.";
    return;
  }
  box.classList.remove("hero");
  if (!live || s.phase !== "setup" || !running) { box.hidden = true; return; }
  box.hidden = false;
  $("doing").textContent = s.doing || `${running.title}…`;
  $("doing-time").textContent = clock(now() - (s.doing ? s.doing_since : running.t0 || now()));
  $("bar").hidden = !s.bar;
  $("bar-fill").style.width = s.bar ? `${(100 * s.bar.frac).toFixed(1)}%` : "0";
  $("bar-info").textContent = s.bar ? `${Math.round(100 * s.bar.frac)}% · ${s.bar.info}` : "";
  $("last").textContent = s.last && s.last !== s.doing ? s.last : "";
}

function drawChecks(view) {
  const box = $("checks");
  if (!view) { box.replaceChildren(); return; }
  box.replaceChildren(...view.notes.map((n) =>
    h("div", { class: `check check--${n.kind}` }, h("span", { class: "ico", html: ICON[n.kind] || "" }),
      h("span", { class: "check__text" }, n.text))));
}

// ------------------------------------------------------------------------------------------------ the output
function drawLog(view) {
  const box = $("details-box");
  if (!view || !view.lines) { box.hidden = true; return; }
  box.hidden = false;
  $("details-count").textContent = `${view.lines} line${view.lines === 1 ? "" : "s"}`;
  if (logStep !== view.n) {
    logStep = view.n;
    logNext = 0;
    $("log").replaceChildren();
  }
  if (logOpen) fetchLog();
}

async function fetchLog() {
  if (logBusy || logStep == null) return;
  logBusy = true;
  try {
    const step = logStep;
    const r = await api(`/api/out?step=${step}&from=${logNext}`);
    if (step !== logStep) return;
    const pre = $("log");
    const atEnd = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
    const frag = document.createDocumentFragment();
    for (const l of r.lines) frag.append(h("span", { class: `l-${l.kind}` }, (l.kind === "ok" ? "✓ " : l.kind === "warn" ? "! " : "") + l.text + "\n"));
    pre.append(frag);
    while (pre.childNodes.length > 3000) pre.firstChild.remove();
    logNext = r.next;
    if (atEnd) pre.scrollTop = pre.scrollHeight;
  } catch (e) { /* the next state brings it */ } finally { logBusy = false; }
}

$("details-toggle").addEventListener("click", () => {
  logOpen = !logOpen;
  $("details-toggle").setAttribute("aria-expanded", String(logOpen));
  $("log").hidden = !logOpen;
  if (logOpen) { fetchLog().then(() => { const p = $("log"); p.scrollTop = p.scrollHeight; }); }
});
$("back").addEventListener("click", () => { viewed = null; render(); });

// ------------------------------------------------------------------------------------------------ a question
function drawAsk(s) {
  const box = $("ask");
  const q = s.question;
  if (!q || viewed != null) {
    box.hidden = true;
    if (!q) shownQ = null;
    return;
  }
  box.hidden = false;
  if (shownQ === q.id) return;          // (drawn already: keep what is chosen)
  shownQ = q.id;
  pick = q.default || 0;
  box.className = `card ask ask--${q.kind}`;
  const kicker = { fail: "What went wrong", nothing: "Nothing to start yet", choose: "Your choice", folder: "Your choice" }[q.kind] || "Question";
  const kids = [h("div", { class: "ask__kicker" }, kicker), h("h2", { class: "ask__title" }, cap(q.question))];
  for (const t of q.intro || []) if (t) kids.push(h("p", { class: "ask__text" }, cap(t)));
  kids.push(...context(q.context || []));
  let actions;
  if (q.kind === "folder") {
    kids.push(folderField(q));
    actions = [h("span", { class: "grow" }),
               h("button", { class: "btn btn--pri", id: "go", onclick: () => answer(q, $("folder").value) }, "Continue")];
  } else if (q.kind === "choose") {
    kids.push(h("ul", { class: "opts", role: "radiogroup", "aria-label": q.question }, q.options.map((o, i) => option(o, i))));
    for (const t of q.outro || []) if (t) kids.push(h("p", { class: "ask__outro" }, t));
    actions = [h("span", { class: "keys grow" }, h("kbd", {}, "↑"), " ", h("kbd", {}, "↓"), " choose  ", h("kbd", {}, "Enter"), " continue"),
               h("button", { class: "btn btn--pri", id: "go", onclick: () => answer(q, pick) }, "Continue")];
  } else {
    actions = q.options.map((o, i) => h("button", {
      class: `btn${i === 0 ? " btn--pri" : ""}`, onclick: () => answer(q, i),
    }, o.label));
    if (q.kind === "fail" && S.log) {
      actions.unshift(h("button", { class: "btn btn--quiet", onclick: () => api("/api/open-log", {}) }, "Open the log"),
                      h("span", { class: "grow" }));
    } else if (q.kind === "yn") {
      actions.unshift(h("span", { class: "keys grow" }, h("kbd", {}, "Y"), " yes  ", h("kbd", {}, "N"), " no"));
    }
  }
  kids.push(h("div", { class: "ask__actions" }, actions));
  box.replaceChildren(...kids);
  if (q.kind === "folder") showFolder(q.info);
  const first = box.querySelector(q.kind === "choose" ? ".opt.is-on" : q.kind === "folder" ? "#go" : ".btn--pri");
  if (first) first.focus({ preventScroll: true });
  $("body").scrollTop = 0;
}

// ------------------------------------------------------------------------------------------------ a folder
/** The models folder: its path (typed, or picked with Windows' own dialog), then the room there, checked as it is typed. */
function folderField(q) {
  const input = h("input", { class: "field", id: "folder", type: "text", spellcheck: "false", autocomplete: "off",
                             value: q.path, "aria-label": "The models folder" });
  let timer = null;
  input.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => checkFolder(input.value), 250); });
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); answer(q, input.value); } });
  const row = h("div", { class: "folder" }, input);
  if (q.can_pick) {
    row.append(h("button", { class: "btn", onclick: async (e) => {
      e.currentTarget.disabled = true;
      try {
        const r = await api("/api/pick-folder", { start: input.value });
        if (r.path) { input.value = r.path; checkFolder(r.path); }
      } finally { e.currentTarget.disabled = false; }
    } }, "Browse…"));
  }
  return h("div", {}, row, h("p", { class: "folder__info", id: "folder-info" }),
           h("p", { class: "ask__outro" }, `The model goes into its own folder inside it: ${q.sub}`));
}

async function checkFolder(path) {
  try { showFolder(await api(`/api/folder?path=${encodeURIComponent(path)}`)); } catch (e) { /* typed on */ }
}

function showFolder(info) {
  const el = $("folder-info");
  if (!el || !info) return;
  el.classList.toggle("is-bad", !!info.error);
  el.textContent = info.error || `${Math.round(info.free_gb)} GB free there · the model needs about ${Math.round(info.need_gb)} GB`;
  const go = $("go");
  if (go) go.disabled = !!info.error;
}

function cap(t) { t = String(t || "").trim(); return t.charAt(0).toUpperCase() + t.slice(1); }

/** The lines said before a question: paragraphs, a path or a value set in; the exact commands - with the paragraph
 *  that introduces them and what follows them (run them yourself, --import-model) - folded away. */
function context(paras) {
  const out = [], more = [];
  const isCmd = (p) => p.code != null && /^(curl|mkdir|wget|git|hf|python)\b/.test(p.code);
  const first = paras.findIndex(isCmd);
  paras.forEach((p, i) => {
    const el = p.code != null ? h("div", { class: "ask__code" }, p.code) : h("p", { class: "ask__text" }, cap(p.text));
    const intro = first > 0 && i === first - 1 && p.text != null && /:\s*$/.test(p.text);
    (first >= 0 && (i >= first || intro) ? more : out).push(el);
  });
  if (more.length) out.push(h("details", { class: "ask__more" }, h("summary", {}, "The exact commands"), ...more));
  return out;
}

function option(o, i) {
  const [name, ...rest] = o.label.split(/\s{2,}/);
  return h("li", {}, h("button", {
    class: `opt${i === pick ? " is-on" : ""}`, role: "radio", "aria-checked": String(i === pick), "data-i": i,
    tabindex: i === pick ? "0" : "-1",
    onclick: () => choose(i), ondblclick: () => answer(S.question, i),
  }, h("span", { class: "radio", "aria-hidden": "true" }),
     h("span", { class: "opt__label" }, h("span", { class: "opt__name" }, name),
       rest.length ? h("span", { class: "opt__size" }, rest.join("  ")) : null),
     o.note ? h("span", { class: "opt__note" }, cap(o.note)) : h("span"),
     o.about ? h("span", { class: "opt__about" }, o.about) : null));
}

function choose(i) {
  pick = i;
  for (const b of document.querySelectorAll(".opt")) {
    const on = Number(b.dataset.i) === i;
    b.classList.toggle("is-on", on);
    b.setAttribute("aria-checked", String(on));
    b.tabIndex = on ? 0 : -1;
    if (on) b.focus({ preventScroll: false });
  }
}

async function answer(q, i) {
  if (!q || shownQ !== q.id) return;
  for (const b of $("ask").querySelectorAll("button")) b.disabled = true;
  try {
    const value = q.kind === "choose" ? i : q.kind === "folder" ? i : valueOf(q, i);
    const r = await api("/api/answer", { id: q.id, value });
    if (!r.ok && q.kind === "folder") {
      for (const b of $("ask").querySelectorAll("button")) b.disabled = false;
      checkFolder(value);
    } else if (!r.ok) shownQ = null;
  } catch (e) {
    for (const b of $("ask").querySelectorAll("button")) b.disabled = false;
  }
}

// the setup's values for ask's answers: the board sends the labels, setup_web.py keeps the values in the same order
function valueOf(q, i) { return q.values ? q.values[i] : i; }

document.addEventListener("keydown", (e) => {
  const q = S && S.question;
  if (!q || viewed != null || e.ctrlKey || e.altKey || e.metaKey) return;
  if (q.kind === "choose") {
    const n = q.options.length;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      choose((pick + (e.key === "ArrowDown" ? 1 : n - 1)) % n);
    } else if (e.key === "Enter") {
      e.preventDefault();
      answer(q, pick);
    } else if (/^[1-9]$/.test(e.key) && Number(e.key) <= n) {
      choose(Number(e.key) - 1);
    }
  } else if (q.kind === "yn" && (e.key === "y" || e.key === "n")) {
    answer(q, e.key === "y" ? 0 : 1);
  }
});

// the timers (a step's time, what runs now) move between two reads of the board
setInterval(() => { if (S && (S.phase === "setup" || S.phase === "starting")) render(); }, 1000);
loop();
