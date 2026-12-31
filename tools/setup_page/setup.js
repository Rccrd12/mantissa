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
ICON.folder = '<svg viewBox="0 0 16 16"><path d="M1.75 4.25c0-.83.67-1.5 1.5-1.5h3l1.5 1.75h5c.83 0 1.5.67 1.5 1.5v6.25c0 .83-.67 1.5-1.5 1.5h-9.5c-.83 0-1.5-.67-1.5-1.5z" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/></svg>';

let S = null;            // the board, as last read
let rev = -1;
let skew = 0;            // the setup's clock minus this page's (seconds)
let viewed = null;       // the step shown (null: the one running)
let shownQ = null;       // the question on the page: its id
let pick = 0;            // the option chosen in a list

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
  const steps = grouped(s.steps, s.cur);
  const running = steps.find((x) => x.ns.includes(s.cur));
  const view = viewed != null ? steps.find((x) => x.n === viewed) : running;
  $("sub").textContent = [s.model || "Setup", s.version ? `v${s.version}` : ""].filter(Boolean).join(" · ");
  drawSteps(s, steps, view, running);
  drawHead(s, steps, view, running);
  drawAsk(s);
  drawSearch(s);
  drawNow(s, view, running);
  drawChecks(view);                     // (done too: the last step's results under the card - the drafter's)
}

/** The setup's steps as the rail lists them: the ones the plan gives the same short name (3-5: "Download") are one,
    running while any of them is, its checks all of theirs. */
function grouped(steps, cur) {
  const out = [];
  for (const st of steps) {
    const g = out[out.length - 1];
    if (g && st.short && g.short === st.short) g.parts.push(st);
    else out.push({ n: st.n, short: st.short, parts: [st] });
  }
  return out.map(({ n, short, parts }) => {
    const states = parts.map((p) => p.state);
    const ns = parts.map((p) => p.n);
    const started = parts.filter((p) => p.t0);
    const state = states.includes("fail") ? "fail"
      : states.includes("run") ? "run"
      : states.every((x) => x === "wait") ? "wait"
      : states.includes("wait") ? "run"                  // (one done, the next not started yet)
      : states.includes("warn") ? "warn" : "done";
    const now_ = parts.find((p) => p.n === cur && p.t0) || started[started.length - 1];
    return { n, ns, short, state, title: parts.length > 1 && short ? short : now_ ? now_.title : parts[0].title,
             t0: started.length ? started[0].t0 : null,
             t1: state === "done" || state === "warn" || state === "fail" ? Math.max(...started.map((p) => p.t1 || 0)) || null : null,
             notes: parts.flatMap((p) => p.notes) };
  });
}

function drawSteps(s, steps, view, running) {
  const list = $("steps");
  list.replaceChildren(...steps.map((st) => {
    const t = st.t0 ? clock((st.t1 || now()) - st.t0) : "";
    const icon = st.state === "run" ? "" : ICON[st.state] || "";
    return h("li", {},
      h("button", {
        class: `step step--${st.state}${view && view.n === st.n ? " is-viewed" : ""}`,
        disabled: st.state === "wait",
        "aria-current": st === running ? "step" : null,
        onclick: () => { viewed = st === running ? null : st.n; render(); },
      }, h("span", { class: "dot", html: icon }), h("span", { class: "step__title", title: st.title }, st.short || st.title),
         h("span", { class: "step__time" }, st.state === "run" ? t : st.t1 ? t : "")));
  }));
  const done = steps.filter((x) => ["done", "warn"].includes(x.state)).length;
  const total = steps.length || 1;
  $("meter").style.width = `${s.phase === "starting" ? 100 : Math.round(100 * done / total)}%`;
}

function drawHead(s, steps, view, running) {
  const idx = view ? steps.indexOf(view) + 1 : 0;
  const titles = {
    starting: ["All set", "Starting Mantissa"],
    failed: ["Setting Mantissa up", "The setup stopped"],
    stopped: ["Setting Mantissa up", "The setup stopped"],
    nothing: ["Setting Mantissa up", "Nothing was downloaded"],
  };
  let [kicker, title] = titles[s.phase] || ["Setting Mantissa up", view ? view.title : "Starting…"];
  if (viewed != null && view) [kicker, title] = [`Step ${idx} of ${steps.length}`, view.title];
  else if (s.phase === "setup" && view) kicker = `Step ${idx} of ${steps.length}`;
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
  if (!live || s.search || s.phase !== "setup" || !running) { box.hidden = true; return; }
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
      h("span", { class: "check__text" }, cap(n.text)))));
}

$("back").addEventListener("click", () => { viewed = null; render(); });

// ------------------------------------------------------------------------------------------------ the search
/** The search for the model as it goes: every place it looks in, the one now with its folders, and Stop.  Drawn once
    for a search and then changed in place, so a click on Stop is never lost to a new drawing. */
const PLACE = {
  wait: () => "", run: (p) => `${p.folders.toLocaleString("en-US")} folders`, none: () => "Not here",
  found: () => "Found", missing: () => "Not on this PC", skip: () => "Not searched", stopped: () => "Stopped",
};

function drawSearch(s) {
  const box = $("look");
  const q = s.search;
  if (!q || viewed != null || s.question || s.phase !== "setup") { box.hidden = true; return; }
  box.hidden = false;
  if (box.dataset.t0 !== String(q.t0) || box.dataset.whole !== String(q.whole)) {
    box.dataset.t0 = String(q.t0);
    box.dataset.whole = String(q.whole);
    box.replaceChildren(
      h("div", { class: "look__head" },
        h("span", { class: "spin", "aria-hidden": "true" }),
        h("div", { class: "look__titles" },
          h("div", { class: "look__title", id: "look-title" }),
          h("p", { class: "look__about" }, q.whole ? "Mantissa looks on every drive by the file's name."
            : "If the model isn't here, you can search the whole PC or choose its folder.")),
        h("span", { class: "now__time", id: "look-time" })),
      h("ul", { class: "places", id: "places" }, q.places.map((p) => h("li", { class: "place" },
        h("span", { class: "place__dot", "aria-hidden": "true" }),
        h("span", { class: "place__name" }, p.label),
        h("span", { class: "place__path", title: p.path }, p.path),
        h("span", { class: "place__state" })))),
      h("div", { class: "bar", id: "look-bar", hidden: true }, h("div", { class: "bar__fill", id: "look-fill" })),
      h("div", { class: "now__info", id: "look-info" }),
      h("div", { class: "look__foot" },
        h("span", { class: "look__where", id: "look-where" }),
        h("button", { class: "btn", id: "look-stop", onclick: stopSearch }, "Stop the search")));
  }
  $("look-title").textContent = q.stopping ? "Stopping the search…" : q.whole ? "Searching the whole PC"
    : "Looking in the usual places";
  $("look-time").textContent = clock(now() - q.t0);
  [...$("places").children].forEach((li, i) => {
    const p = q.places[i];
    li.className = `place place--${p.state}`;
    li.querySelector(".place__dot").innerHTML = p.state === "none" || p.state === "found" ? ICON.done
      : p.state === "stopped" ? ICON.warn : "";
    li.querySelector(".place__state").textContent = (PLACE[p.state] || PLACE.wait)(p);
  });
  const bar = s.bar || (q.frac != null ? { frac: q.frac, info: `${q.places.reduce((n, p) => n + p.folders, 0)
    .toLocaleString("en-US")} folders` } : null);
  $("look-bar").hidden = !bar;
  $("look-fill").style.width = bar ? `${(100 * bar.frac).toFixed(1)}%` : "0";
  $("look-info").textContent = bar ? `${Math.round(100 * bar.frac)}% · ${bar.info}` : "";
  $("look-where").textContent = q.stopping ? "" : q.where;
  const stop = $("look-stop");
  stop.disabled = !!q.stopping;
  stop.textContent = q.stopping ? "Stopping…" : "Stop the search";
}

async function stopSearch() {
  $("look-stop").disabled = true;
  try { await api("/api/stop-search", {}); } catch (e) { $("look-stop").disabled = false; }
}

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
  const kicker = { fail: "What went wrong", nothing: "Nothing to start yet", choose: "Your choice", folder: "Your choice",
                   choices: "Your choices", locate: "Not found" }[q.kind] || "Question";
  const kids = [h("div", { class: "ask__kicker" }, kicker), h("h2", { class: "ask__title" }, cap(q.question))];
  for (const t of q.intro || []) if (t) kids.push(h("p", { class: "ask__text" }, linked(cap(t))));
  kids.push(...(q.context || []).map((p) => h("p", { class: "ask__text" }, cap(p.text))));
  if (q.facts) kids.push(h("dl", { class: "facts" }, q.facts.flatMap((f) => [h("dt", {}, f.name), h("dd", {}, cap(f.value))])));
  let actions;
  if (q.kind === "choices") {
    kids.push(...choicesForm(q));
    actions = [h("span", { class: "grow total", id: "total" }),
               h("button", { class: "btn btn--pri", id: "go", onclick: () => install(q) }, "Install")];
  } else if (q.kind === "locate") {
    if (q.whole) {
      kids.push(h("div", { class: "way" },
        h("div", { class: "way__text" }, h("div", { class: "way__name" }, q.whole),
          h("p", { class: "way__about" }, "Mantissa looks on every drive, which can take a few minutes.")),
        h("button", { class: "btn btn--pri", id: "whole", onclick: () => answer(q, { whole: true }) }, "Search")));
    }
    kids.push(h("div", { class: "way way--col" },
      h("div", { class: "way__text" }, h("div", { class: "way__name" }, "Choose the folder"),
        h("p", { class: "way__about" }, "Pick the folder with the model's files, or the file itself.")),
      haveField(q, h("button", { class: "btn", id: "go", disabled: true, onclick: () => answer(q, form.have) },
        "Use it from there"))));
    if (q.there) kids.push(modelsThere(q));
    actions = [h("span", { class: "grow total" }, "Or get it from Hugging Face."),
               h("button", { class: `btn${q.whole ? "" : " btn--pri"}`, id: "download", onclick: () => answer(q, "") },
                 q.options[0].label)];
  } else if (q.kind === "folder") {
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
  if (q.kind === "choices") drawChoices(q);
  if (q.kind === "locate") { form = { have: "" }; bad.have = true; bad.folder = false; }
  const first = box.querySelector(q.kind === "choose" ? ".opt.is-on" : q.kind === "folder" || q.kind === "choices" ? "#go"
    : q.kind === "locate" ? "#have" : ".btn--pri");
  if (first) first.focus({ preventScroll: true });
  $("body").scrollTop = 0;
}

// ------------------------------------------------------------------------------------------------ a folder
/** The models folder: its path (typed, or picked with Windows' own dialog), then the room there, checked as it is typed. */
function folderField(q) {
  const input = h("input", { class: "field", id: "folder", type: "text", spellcheck: "false", autocomplete: "off",
                             value: q.path, "aria-label": "The models folder" });
  let timer = null;
  input.addEventListener("input", () => {
    if (q.kind === "choices") form.folder = input.value;
    clearTimeout(timer); timer = setTimeout(() => checkFolder(input.value), 250);
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); if (q.kind === "choices") install(q); else answer(q, input.value); }
  });
  const row = h("div", { class: "folder" }, input);
  if (q.can_pick) {
    row.append(h("button", { class: "btn", onclick: async (e) => {
      const b = e.currentTarget;
    b.disabled = true;
      try {
        const r = await api("/api/pick-folder", { start: input.value });
        if (r.path) { input.value = r.path; if (q.kind === "choices") form.folder = r.path; checkFolder(r.path); }
      } finally { b.disabled = false; }
    } }, "Browse…"));
  }
  return h("div", {}, row, h("p", { class: "folder__info", id: "folder-info" }),
           q.kind === "choices" ? null : h("p", { class: "ask__outro" }, `The model goes into its own folder inside it: ${q.sub}`));
}

// ------------------------------------------------------------------------------------------------ the choices
/** Every choice on one card (the model, its quant, the context, the folder, the drafter measured or not, the tuning
    for this PC or not), set to what fits this PC; Install sends them all.  Nothing is asked after it. */
let form = {};

const chosenModel = (q) => q.models[form.model];
const chosenQuant = (q) => chosenModel(q).quants[form.quant];

function choicesForm(q) {
  const m = q.models[q.model];
  form = { model: q.model, quant: m.quant, context: m.context, folder: q.path, measure: true, tune: false };
  bad.folder = bad.have = false;
  const row = (label, id, ...kids) => h("div", { class: "row", id }, h("div", { class: "row__label" }, label),
                                        h("div", { class: "row__ctl" }, ...kids));
  add = { text: "", at: "", said: "" };
  return [q.warnings && q.warnings.length ? h("ul", { class: "warns" }, q.warnings.map((w) => h("li", { title: w.tip }, w.text))) : null,
    h("div", { class: "rows" },
    row("Model", "row-model", h("div", { class: "seg seg--wide", id: "models", role: "radiogroup", "aria-label": "Model" }),
        h("p", { class: "row__about", id: "model-about" }), h("ul", { class: "warns", id: "model-warn" })),
    q.add_contexts ? row("Other model", "row-add", addField(q), h("div", { class: "pick", id: "add-quants", hidden: true }),
        h("p", { class: "row__about", id: "add-about" }, ADD_HINT), h("ul", { class: "warns", id: "add-no" })) : null,
    row("Quant", "row-quant", h("div", { class: "pick", id: "quant" }),
        h("p", { class: "row__about", id: "quant-about" })),
    row("Context", "row-context", h("div", { class: "seg", id: "contexts", role: "radiogroup", "aria-label": "Context" }),
        h("p", { class: "row__about", id: "context-about" })),
    row("Folder", "row-folder", folderField(q)),
    row("Speed test", "row-measure", h("label", { class: "tick" },
          h("input", { type: "checkbox", id: "measure", checked: true,
                        onchange: (e) => { form.measure = e.target.checked; } }),
          h("span", {}, q.measure_label)),
        h("p", { class: "row__about" }, q.measure_about)),
    q.tune_label ? row("Tuning", "row-tune", h("label", { class: "tick" },
          h("input", { type: "checkbox", id: "tune", checked: false,
                        onchange: (e) => { form.tune = e.target.checked; } }),
          h("span", {}, q.tune_label)),
        h("p", { class: "row__about" }, q.tune_about)) : null)].filter(Boolean);
}

/** The card after a change: what the model chosen offers (its quants, contexts), what it downloads. */
function drawChoices(q) {
  const m = chosenModel(q);
  if (form.quant >= m.quants.length) form.quant = m.quant;
  if (form.context >= m.contexts.length) form.context = m.context;
  const qu = chosenQuant(q);
  $("row-model").hidden = q.models.length < 2;
  segs($("models"), q.models.map((x) => [x.label, x.note]), form.model, (i) => {
    form.model = i; form.quant = q.models[i].quant; form.context = q.models[i].context; drawChoices(q); clearAdd();
  });
  $("model-about").textContent = m.about || "";
  $("model-warn").replaceChildren(...[...(m.warnings || []), ...(qu.warnings || [])].map((w) => h("li", {}, w)));
  $("row-quant").hidden = m.quants.length < 2;
  dropdown($("quant"), m.quants, form.quant, (i) => { form.quant = i; drawChoices(q); });
  $("quant-about").textContent = "A larger quant answers a little better, and takes more space and memory.";
  segs($("contexts"), m.contexts.map((c) => [c.label, c.note]), form.context, (i) => { form.context = i; drawChoices(q); });
  const memory = qu.memory ? qu.memory[form.context] : "";
  const ctx = m.contexts[form.context];
  $("context-about").textContent = [ctx.note ? cap(ctx.note) : "", ctx.about ? cap(ctx.about) : "", memory ? cap(memory) : ""]
    .filter(Boolean).join(". ") ||
    "How much text the model sees at once: the chat, files, tool output.";
  $("row-measure").hidden = !m.measure;
  const left = Math.round(qu.left_gb ?? (qu.on_pc ? 0 : qu.size_gb));
  $("total").textContent = !qu.on_pc ? `About ${left || 1} GB to download`
    : left ? `Already on this PC: about ${left} GB more to download` : "Already on this PC: nothing to download for the model";
  checkFolder(form.folder);
}

/** Another model, by its Hugging Face repository or a .gguf file on this PC: its header read on this PC, then, when
    it runs here, one more model on the card, chosen; a repository or a folder first lists its files to pick one. */
function addField(q) {
  const input = h("input", { class: "field", id: "add", type: "text", spellcheck: "false", autocomplete: "off",
                             placeholder: "Repository, .gguf file or folder",
                             title: ADD_TIP, "aria-label": "Another model" });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); lookAdd(q, input.value); }
  });
  input.addEventListener("input", () => { add.text = input.value.trim(); if (!add.text) clearAdd(); });
  return h("div", { class: "folder" }, input,
           q.can_pick ? browseButton("add-browse", input, (path) => { add.text = path; lookAdd(q, path); }) : null,
           h("button", { class: "btn", id: "add-go", onclick: () => lookAdd(q, input.value) }, "Check"));
}

/** Browse… beside a field for a model: this PC's own dialog, a file or its folder. */
function browseButton(id, input, picked) {
  return h("button", { class: "btn", id, onclick: async (e) => {
    const b = e.currentTarget;
    b.disabled = true;
    try {
      const r = await api("/api/pick-model", { start: input.value });
      if (r.path) { input.value = r.path; picked(r.path); }
    } finally { b.disabled = false; }
  } }, h("span", { class: "ico-folder", html: ICON.folder, "aria-hidden": "true" }), "Browse…");
}

// what is typed in Other model (text), the one of its models chosen (at), and what the page said of it when none was (said)
let add = { text: "", at: "", said: "" };

/** Another model of the card is chosen: what was typed in Other model no longer counts. */
function clearAdd() {
  if (!$("add")) return;
  $("add").value = "";
  add = { text: "", at: "", said: "" };
  $("add-quants").hidden = true;
  $("add-no").replaceChildren();
  $("add-about").textContent = ADD_HINT;
  $("add-about").classList.remove("is-bad");
}

/** Install: what the card says.  A model typed in Other model and not checked yet is checked first; one that can't be
    installed stops here, never another model in its place. */
async function install(q) {
  if (add.text && add.at !== add.text) {
    if (!add.said || add.said !== add.text) await lookAdd(q, add.text);
    if (shownQ !== q.id) return;
    if (add.at !== add.text) {
      const hint = `${$("add-quants").hidden ? "Clear" : "Pick one of its files, or clear"} the field to install ${chosenModel(q).label}.`;
      const about = $("add-about");
      if (!about.textContent.endsWith(hint)) about.textContent += ` ${hint}`;
      about.classList.add("is-bad");
      $("row-add").scrollIntoView({ block: "center" });
      $("add").focus({ preventScroll: true });
      return;
    }
  }
  answer(q, { ...form });
}

const ADD_HINT = "A chat model in GGUF, from Hugging Face or this PC.";
const ADD_TIP = "A repository, its link, or the path of a file or a folder. Only the header is read before the download.";

/** quant: one of a repository's files; picked: source is one of a folder's (the list stays). */
async function lookAdd(q, source, quant, picked = !!quant) {
  source = String(source || "").trim();
  if (!source) return;
  const typed = $("add").value.trim();
  Object.assign(add, { text: typed, at: "", said: "" });
  const about = $("add-about"), files = $("add-quants"), go = $("add-go");
  const say = (text, isBad) => { about.textContent = text || ADD_HINT; about.classList.toggle("is-bad", !!isBad); };
  say("Reading its header…");
  if (!picked) { files.hidden = true; $("add-no").replaceChildren(); }
  go.disabled = true;
  try {
    const r = await api(`/api/look?source=${encodeURIComponent(source)}${quant ? `&quant=${encodeURIComponent(quant)}` : ""}`);
    if (r.error) return say(r.error, true);
    add.said = typed;
    const v = r.verdict;
    if (v.kind === "repo") {
      const items = v.quants.map((x) => ({ label: x.quant, size_gb: x.size_gb }));
      const pickFile = (i) => { dropdown(files, items, i, pickFile); lookAdd(q, v.repo, items[i].label); };
      dropdown(files, items, -1, pickFile);
      files.hidden = false;
      return say(v.need_token ? "The repository is gated. Accept its terms on Hugging Face and set HF_TOKEN on this PC."
        : "A smaller file leaves more memory for the context.", v.need_token);
    }
    if (v.kind === "folder") {
      const items = v.files.filter((x) => x.ok !== false).map((x) => ({ label: x.name, size_gb: x.size_gb, path: x.path }));
      const pickFile = (i) => { dropdown(files, items, i, pickFile); lookAdd(q, items[i].path, null, true); };
      dropdown(files, items, -1, pickFile);
      files.hidden = !items.length;
      $("add-no").replaceChildren(...v.files.filter((x) => x.ok === false).map((x) => h("li", {}, h("b", {}, x.name), " ", sentences(x.problems))));
      return say(!items.length ? "No model in this folder runs here." : v.partial ? MORE_THERE : "Pick one of this folder's models.", !items.length);
    }
    if (!v.ok) return say(`${v.file_name} won't run here: ${v.problems.join("; ")}.`, true);
    q.models = r.models;
    form.model = r.index; form.quant = r.quant || 0; form.context = r.models[r.index].context;
    add.at = typed;
    say(v.need_token ? "The repository is gated. Accept its terms on Hugging Face and set HF_TOKEN on this PC."
        : r.quant != null ? "It is already in the list, and now chosen." : "", v.need_token);
    drawChoices(q);
  } catch (e) {
    say("Mantissa couldn't read it. Try again.", true);
  } finally { go.disabled = false; }
}

/** A list to pick one from, drawn like the page (Windows' own menu of a <select> is white and blue): the one chosen
    on a button, the others in a panel under it - the name, its size, "Recommended" on the one for this PC. */
function dropdown(box, items, on, pick) {
  const line = (x) => [h("span", { class: "pick__name" }, x.label),
                       h("span", { class: "pick__size" }, `${x.size_gb.toFixed(1)} GB`),
                       x.note ? h("span", { class: "opt__note" }, cap(x.note)) : null];
  const close = () => { box.classList.remove("is-open"); btn.setAttribute("aria-expanded", "false"); };
  const btn = h("button", { class: "pick__btn", type: "button", "aria-haspopup": "listbox", "aria-expanded": "false",
                            onclick: () => {
                              const open = !box.classList.contains("is-open");
                              box.classList.toggle("is-open", open);
                              btn.setAttribute("aria-expanded", String(open));
                              if (open) (list.querySelector(".is-on") || list.firstChild).focus();
                            } },
                ...(on >= 0 ? line(items[on]) : [h("span", { class: "pick__name pick__ph" }, "Pick a file")]),
                h("span", { class: "pick__caret", "aria-hidden": "true" }));
  const list = h("ul", { class: "pick__list", role: "listbox" }, items.map((x, i) => h("li", {
    class: `pick__item${i === on ? " is-on" : ""}`, role: "option", "aria-selected": String(i === on), tabindex: "-1",
    onclick: () => { close(); pick(i); },
    onkeydown: (e) => {
      const all = [...list.children], k = all.indexOf(e.currentTarget);
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault(); e.stopPropagation();
        all[(k + (e.key === "ArrowDown" ? 1 : all.length - 1)) % all.length].focus();
      } else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); e.stopPropagation(); close(); pick(k); }
      else if (e.key === "Escape") { e.preventDefault(); close(); btn.focus(); }
    },
  }, ...line(x))));
  box.replaceChildren(btn, list);
}
document.addEventListener("click", (e) => {
  for (const b of document.querySelectorAll(".pick.is-open")) if (!b.contains(e.target)) b.classList.remove("is-open");
});

/** The model not found: where the user has it (a folder, or the file) - typed or picked with Browse. */
function haveField(q, go) {
  const input = h("input", { class: "field", id: "have", type: "text", spellcheck: "false", autocomplete: "off",
                             placeholder: "The folder with the model's .gguf files", "aria-label": "Where the model is" });
  let timer = null;
  input.addEventListener("input", () => {
    form.have = input.value.trim();
    clearTimeout(timer); timer = setTimeout(checkHave, 250);
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !bad.have) { e.preventDefault(); answer(q, form.have); }
  });
  const browse = browseButton("browse", input, (path) => { form.have = path; checkHave(); });
  return h("div", {}, h("div", { class: "folder" }, input, q.can_pick ? browse : null, go),
           h("p", { class: "folder__info", id: "have-info" }));
}

async function checkHave() {
  const el = $("have-info");
  if (!form.have) { el.textContent = ""; bad.have = true; gate(); return; }
  try {
    const r = await api(`/api/have?path=${encodeURIComponent(form.have)}`);
    el.classList.toggle("is-bad", !r.exists);
    el.textContent = r.exists ? "" : "This folder is not on this PC.";
    bad.have = !r.exists;
    gate();
  } catch (e) { /* typed on */ }
}

/** The models in the folder shown that are not the one being set up: each with its button, or why it can't run. */
function modelsThere(q) {
  const t = q.there;
  return h("div", { class: "way way--col" },
    h("div", { class: "way__text" }, h("div", { class: "way__name" }, "Models in this folder"),
      t.note ? h("p", { class: "way__about" }, t.note) : null),
    h("ul", { class: "there" }, t.models.map((m) => h("li", { class: "there__m", title: m.path },
      h("div", { class: "there__text" }, h("span", { class: "there__name" }, m.name),
        m.ok === false ? h("span", { class: "there__why" }, sentences(m.problems)) : null),
      h("span", { class: "pick__size" }, m.size_gb ? `${m.size_gb.toFixed(1)} GB` : ""),
      m.ok === false ? null : h("button", { class: "btn", onclick: () => answer(q, { model: m.path }) }, "Use it")))),
    t.partial ? h("p", { class: "way__about" }, MORE_THERE) : null);
}
const MORE_THERE = "This folder holds more. Choose one inside it to see the rest.";
const sentences = (list) => (list || []).map((x) => `${cap(x)}.`).join(" ");

function segs(box, items, on, pick) {
  box.replaceChildren(...items.map(([label, note], i) => h("button", {
    class: `seg__btn${i === on ? " is-on" : ""}${note ? " is-rec" : ""}`, role: "radio", "aria-checked": String(i === on),
    title: note ? cap(note) : null, onclick: () => pick(i),
  }, label)));
}

async function checkFolder(path) {
  const q = S && S.question;
  const more = q && q.kind === "choices" ? `&need=${chosenQuant(q).need_gb}&sub=${encodeURIComponent(chosenQuant(q).sub)}` : "";
  try { showFolder(await api(`/api/folder?path=${encodeURIComponent(path)}${more}`)); } catch (e) { /* typed on */ }
}

function showFolder(info) {
  const el = $("folder-info");
  if (!el || !info) return;
  el.classList.toggle("is-bad", !!info.error);
  el.textContent = info.error || `${Math.round(info.free_gb)} GB free there · the model needs about ${Math.round(info.need_gb)} GB`;
  if (S && S.question && S.question.kind === "choices") el.textContent = info.error || `${Math.round(info.free_gb)} GB free there`;
  bad.folder = !!info.error;
  gate();
}

const bad = { folder: false, have: false };   // (what keeps Install or Continue off)
function gate() {
  const go = $("go");
  if (go) go.disabled = bad.folder || bad.have;
  const q = S && S.question;
  if (go && q && q.kind === "locate") {          // (one orange button: Use it once a place is chosen, else the next step)
    go.classList.toggle("btn--pri", !bad.have);
    for (const id of ["whole", "download"]) {
      const b = $(id);
      if (b) b.classList.toggle("btn--pri", bad.have && (id === "whole" || !$("whole")));
    }
  }
}

/** A text with its web addresses as links: they open in the user's browser. */
function linked(t) {
  return t.split(/(https:\/\/[^\s,;)]*[^\s,;.)])/).map((x, i) => i % 2
    ? h("a", { href: x, target: "_blank", rel: "noreferrer" }, x.replace(/^https:\/\/(www\.)?/, "")) : x);
}

function cap(t) { t = String(t || "").trim(); return t.charAt(0).toUpperCase() + t.slice(1); }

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
    const value = ["choose", "folder", "choices", "locate"].includes(q.kind) ? i : valueOf(q, i);
    const r = await api("/api/answer", { id: q.id, value });
    if (!r.ok && (q.kind === "folder" || q.kind === "choices")) {
      for (const b of $("ask").querySelectorAll("button")) b.disabled = false;
      checkFolder(q.kind === "folder" ? value : value.folder);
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
