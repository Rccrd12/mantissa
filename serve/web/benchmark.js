// serve/web/benchmark.js - the Benchmark page (from the Models page): what the model does in one second on this PC, each
// token a mark.  The server measures (serve/benchmark.py); this page starts it, plays the running round back
// (benchmark-core.js) and keeps the result: as text, or as a picture (benchmark-card.js).
import {html, useEffect, useRef, useState} from "./preact.js";
import {api, download, fmt, here, isPhone, modelName} from "./lib.js";
import {P, PENALTIES, S, copyText, covering, emit, toast} from "./state.js";
import {newChat} from "./chats.js";
import {Icon, Seg, trapTab} from "./ui.js";
import {showView} from "./sidebar.js";
import {Mn} from "./monitor.js";
import {LANES, Player, boxOf, cpuShort, dayOf, drafterOf, field, fieldScale, gpuShort, lowBecause, marks, notches, readFrame,
        resultText, secs, settingsOf, stripScale, track} from "./benchmark-core.js";
import {H, W, drawCard} from "./benchmark-card.js";

const B = {data: null, at: 0, err: null, stopping: false, top: 0, player: new Player(), share: false};
const pages = new Set();                                // (the page alone is drawn again at every look, not the whole app)
const tick = () => { for (const f of pages) f(); };
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

// ------------------------------------------------------------------ the server's side
let timer = 0, looking = false;
// the running round's speed since its first token, once that says something (B.top: what the strips must hold)
const meanOf = (live) => { const ms = live && live.t.length ? live.t[live.t.length - 1] : 0; return ms > 1500 ? (live.n - 1) / ms * 1000 : 0; };
function got(d, now) {
  const ran = B.data && B.data.running;
  B.data = d;
  B.at = now;
  B.err = null;
  if (d.running) {
    if (!ran) { B.player = new Player(); B.top = 0; }
    if (d.phase === "write") B.player.feed(`${d.lane} ${d.round}`, d.live, now);
    B.top = Math.max(B.top, d.phase === "write" ? meanOf(d.live) : 0, ...Object.values(d.lanes).flatMap((l) => l.rounds));
  } else {
    B.stopping = false;
    if (ran && S.view !== "benchmark" && (d.error || (d.result && d.result.at * 1000 > Date.now() - 60000))) {
      toast(d.error ? "error" : "success", d.error ? "The benchmark did not finish" : "The benchmark is done", d.error || "", 9000,
            {label: "Show", run: () => showView("benchmark")});
    }
  }
}
async function look() {
  if (looking) return;
  looking = true;
  clearTimeout(timer);
  try { got(await api("api/benchmark"), performance.now()); } catch (e) { B.err = e.message; }
  looking = false;
  tick();
  const here_ = S.view === "benchmark" && !document.hidden, running = B.data && B.data.running;
  if (running || S.view === "benchmark") timer = setTimeout(look, running ? (here_ ? 200 : 2000) : 2000);
}
// the sampling as this page's chats send it (chats.js)
export function samplingOf(p) {
  const out = p.temperature > 0 ? {temperature: +p.temperature, top_p: +p.top_p, top_k: Math.max(0, +p.top_k || 0), min_p: Math.max(0, +p.min_p || 0)}
    : {temperature: 0};
  for (const k of PENALTIES) if (p[k] !== "" && p[k] != null && Number.isFinite(+p[k])) out[k] = +p[k];
  return out;
}
async function start() {
  try {
    got(await api("api/benchmark", {method: "POST", body: {sampling: samplingOf(P)}}), performance.now());
  } catch (e) { toast("error", "The benchmark did not start", e.message, 7000); }
  tick();
  look();
}
async function stop() {
  B.stopping = true;
  tick();
  try { got(await api("api/benchmark/stop", {method: "POST", body: {}}), performance.now()); } catch (e) { toast("error", "It did not stop", e.message, 7000); }
  look();
}

// ------------------------------------------------------------------ a second of writing, a second of reading
const Svg = ({s, label, cls, children}) => html`<svg class=${cls} viewBox=${`0 0 ${boxOf(s).join(" ")}`} preserveAspectRatio="none" role="img"
  aria-label=${label}>${children}</svg>`;

function Strip({s, tokens = "", ends = [], live, label}) {
  const now = [useRef(null), useRef(null)], before = [useRef(null), useRef(null)];
  useEffect(() => {
    if (!live) return;
    let id = 0, last = 0, drawn = "";
    const draw = (t) => {
      id = requestAnimationFrame(draw);
      if (t - last < 30) return;                        // (thirty times a second: the measure needs the PC more)
      last = t;
      const f = B.player.frame(performance.now()), n = still() ? 0 : Math.round(f.now.length / s.per), key = `${n} ${f.before}`;
      if (key === drawn || [...now, ...before].some((x) => !x.current)) return;   // (none: its row is drawn anew)
      drawn = key;
      [0, 1].forEach((k) => {
        now[k].current.setAttribute("d", n ? marks(f.now, s, k) : "M0 0");
        before[k].current.setAttribute("d", marks(f.before, s, k, n));
      });
    };
    id = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(id);
  }, [live, s.cols, s.per]);
  // (a key for each: a path drawn by hand is never taken over for the one drawn once)
  return html`<${Svg} key=${live ? "live" : "still"} s=${s} cls="bm-strip" label=${label}>
    <path class="bm-track" d=${track(s)}/><path class="bm-end" d=${notches(ends, s)}/>
    ${live ? html`<g class="bm-before"><path ref=${before[1]} class="bm-guess"/><path ref=${before[0]} class="bm-own"/></g>
      <path ref=${now[1]} class="bm-guess"/><path ref=${now[0]} class="bm-own"/>`
      : html`<path class="bm-guess" d=${marks(tokens, s, 1)}/><path class="bm-own" d=${marks(tokens, s, 0)}/>`}<//>`;
}
function Field({s, n = 0, live, label}) {
  const now = useRef(null), before = useRef(null);
  useEffect(() => {
    if (!live) return;
    const from = B.at - live.waited;
    let id = 0, last = 0;
    const draw = (t) => {
      id = requestAnimationFrame(draw);
      if (t - last < 30 || !now.current || !before.current) return;
      last = t;
      const f = still() ? {now: 0, before: live.v} : readFrame(performance.now() - from, live.v, live.total);
      now.current.setAttribute("d", field(f.now, s));
      before.current.setAttribute("d", field(f.before, s));
    };
    id = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(id);
  }, [live && live.key, s.cols, s.rows, s.per]);
  return html`<${Svg} key=${live ? "live" : "still"} s=${s} cls="bm-field" label=${label}>
    <path class="bm-dots" d=${field(s.cols * s.rows * s.per, s)}/>
    ${live ? html`<path ref=${before} class="bm-dots bm-dots--on bm-before"/><path ref=${now} class="bm-dots bm-dots--on"/>`
      : html`<path class="bm-dots bm-dots--on" d=${field(n, s)}/>`}<//>`;
}

// ------------------------------------------------------------------ the page's parts
const Row = ({name, sub, on, off, tone = "", children, v}) => html`<div class=${`bm-row${on ? " is-on" : ""}${off ? " is-off" : ""} ${tone}`}>
  <div class="bm-row__l"><b>${name}</b><span>${sub}</span></div>${children}
  <${Mn} v=${v} d=${0} unit="tok/s" cls="bm-row__v"/></div>`;

function Lanes({d, r}) {
  const run = d.running, speeds = r ? r.lanes.map((l) => l.tok_s) : [B.top];
  const s = stripScale(Math.max(...speeds) || 160);
  const v = r ? r.reads : (run && (Math.max(d.read_v || 0, ...(d.read_rounds || [])))) || 2700, f = fieldScale(v);
  const idle = !run && !r;
  const reading = run && d.phase === "read";
  const tokens = `a ${fmt(Math.round((r || d).read_tokens / 100) * 100)}-token text`;
  return html`<div class="bm-rows">
    ${LANES.map((l) => {
      const got_ = r ? r.lanes.find((x) => x.id === l.id) : (d.lanes || {})[l.id];
      const on = run && d.lane === l.id, done = !on && got_;
      const val = done ? got_.tok_s : on ? (d.live && d.live.tok_s) || (got_ && got_.tok_s) || null : null;
      return html`<${Row} key=${l.id} name=${l.name} sub=${on ? (d.phase === "wait" ? "waiting" : `round ${d.round} of ${d.rounds}`) : l.about} on=${on}
        off=${!idle && !done && !on} v=${val}>
        <${Strip} s=${s} tokens=${done ? got_.second : ""} ends=${on && got_ ? got_.rounds : []} live=${on}
          label=${`${l.name}${val ? `, ${fmt(val)} tokens in one second` : ""}`}/><//>`;
    })}
    <div class="bm-rows__read"><${Row} name="Reading" sub=${reading ? `round ${d.round} of ${d.rounds}` : tokens} on=${reading} tone="is-read"
        off=${run && !reading} v=${r ? r.reads : reading ? d.reads || (d.read_v ? Math.round(d.read_v) : null) : null}>
      <${Field} s=${f} n=${r ? r.reads : 0} label=${`Reading${r ? `, ${fmt(r.reads)} tokens in one second` : ""}`}
        live=${reading && d.read_v && d.live ? {key: `${d.round}`, waited: d.live.waited || 0, v: d.read_v, total: d.read_tokens} : null}/><//></div>
  </div>`;
}

function Hero({writes, reads, drafters, per, dots}) {
  const by = drafterOf(drafters);
  return html`<div class="bm-hero">
    <div class="bm-hero__n"><div><span class="bm-hero__l"><i class="key key--decode"></i>Writes</span><${Mn} v=${writes} d=${1} cls="bm-hero__v"/>
        <span class="bm-hero__u">tokens a second<span class="bm-wide">, on average</span></span></div>
      <div><span class="bm-hero__l"><i class="key key--prefill"></i>Reads</span><${Mn} v=${reads} d=${0} cls="bm-hero__v"/>
        <span class="bm-hero__u">tokens a second</span></div></div>
    <div class="bm-key"><b>${per > 1 ? `Every mark is ${fmt(per)} tokens.` : "Every mark is a token."}${dots > 1 && dots !== per ? ` Every dot is ${fmt(dots)}.` : ""}</b>
      <span><i class="bm-key__own"></i>written by the model</span>
      ${by ? html`<span><i class="bm-key__guess"></i>guessed ahead by ${by}</span>` : null}</div>
  </div>`;
}

const minutes = (s) => { const m = Math.max(1, Math.round(s / 60)); return m === 1 ? "About a minute" : `About ${m} minutes`; };
const left = (s) => (s > 90 ? `About ${Math.round(s / 60)} min left` : `About ${s > 20 ? Math.ceil(s / 5) * 5 : s} s left`);
function Idle({d}) {
  return html`<div class="bm-hero bm-hero--idle"><div><h2>How much fits in one second?</h2>
      <p>Mantissa writes four kinds of text, then reads a long document.</p></div>
    <div class="bm-go"><button type="button" class="btn btn--primary bm-start" onClick=${start}>Start</button>
      <span>${minutes(d.result ? d.result.took_s : 100)}</span></div></div>`;
}
const Check = ({ok, children}) => html`<span class=${ok ? "is-ok" : "is-bad"}><${Icon} name=${ok ? "check" : "warning"} sm/>${children}</span>`;
function Checks({d}) {
  const c = d.checks || {}, live = (S.metrics && S.metrics.live) || {};
  return html`<div class="bm-foot bm-checks">
    ${c.plugged == null ? null : html`<${Check} ok=${c.plugged}>${c.plugged ? "Plugged in" : "On battery, so it runs slower"}<//>`}
    ${c.gpu_free == null ? null : html`<${Check} ok=${c.gpu_free}>${c.gpu_free ? "The GPU is free" : "Another app is using the GPU"}<//>`}
    <span>${live.state === "unloaded" ? "The model loads first." : "A question in a chat goes first, then the round runs again."}</span></div>`;
}
function Live({d}) {
  const say = B.stopping ? "Stopping."
    : d.phase === "load" ? `Loading the model${d.load_pct != null ? `, ${d.load_pct}%` : ""}.`
    : d.phase === "wait" ? "A question in a chat goes first."
    : d.phase === "read" ? `Reading a ${fmt(Math.round(d.read_tokens / 100) * 100)}-token document.`
    : d.phase === "write" ? null : "Warming up. This answer is not counted.";
  return html`<div class="bm-foot bm-live"><div><p>${say == null ? (d.live && d.live.text) || "" : say}<i>▍</i></p></div></div>`;
}
const Cell = ({label, v, d = 1, unit}) => html`<div><span>${label}</span><${Mn} v=${v} d=${d} unit=${unit}/></div>`;
const Cells = ({r}) => html`<div class="bm-cells">
  <${Cell} label="First word after a question" v=${secs(r.first_ms)} unit="s"/>
  <${Cell} label="First word after a long document" v=${secs(r.first_doc_ms)} unit="s"/>
  <${Cell} label="Rounds differ by up to" v=${Math.round(r.spread * 100)} d=${0} unit="%"/></div>`;

const Spec = ({r}) => html`<section class="bm-spec" aria-label="What was measured">
  ${[["Model", modelName(r.model)], ["Quant", r.quant && html`<code>${r.quant}</code>`],
     ["GPU", r.gpu && `${gpuShort(r.gpu)}${r.gpu_gb ? `, ${fmt(r.gpu_gb)} GB` : ""}`],
     ["CPU and RAM", [cpuShort(r.cpu), r.ram_gb && `${fmt(r.ram_gb)} GB`].filter(Boolean).join(", ")],
     ["Settings", settingsOf({...r, temperature: null}), settingsOf(r)], ["Mantissa", `${r.version}, ${dayOf(r.at)}`]]
    .filter(([, v]) => v).map(([k, v, tip]) => html`<div key=${k} title=${tip}><span>${k}</span>${v}</div>`)}</section>`;

const Note = ({icon = "warning", tone = "warn", children}) => html`<div class=${`callout callout--${tone}`} role="status"><${Icon} name=${icon} sm/><span>${children}</span></div>`;

export function BenchmarkPage() {
  const [, force] = useState(0);
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    const f = () => force((n) => n + 1);
    pages.add(f);
    look();
    return () => { pages.delete(f); };
  }, []);
  const phone = isPhone(), d = B.data, run = !!d && d.running, r = d && !run ? d.result : null, low = r ? lowBecause(r) : "";
  const copy = async () => { await copyText(resultText(r), true); setCopied(true); setTimeout(() => setCopied(false), 1600); };
  return html`<main class="mon bm">
    ${phone ? html`<header class="chat-head chat-head--float">
        <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
        <span class="model-btn model-btn--phone">Benchmark</span>
        <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></header>` : null}
    <div class="mon__scroll"><div class="mon__page bm__page">
      <div class="mon__head">
        <div><h1>Benchmark</h1><p>What this model does in one second on ${here("this PC", "your PC")}.</p></div>
        ${run ? html`<div class="mon__acts"><span class="bm-left" role="status">${B.stopping ? "Stopping" : left(d.left_s)}</span>
            <button type="button" class="btn btn--secondary" disabled=${B.stopping} onClick=${stop}><${Icon} name="stop" sm/>Stop</button></div>`
          : r ? html`<div class="mon__acts"><button type="button" class="btn btn--secondary" onClick=${start}>Run again</button>
            <button type="button" class="btn btn--secondary" onClick=${copy}>${copied ? "Copied" : "Copy as text"}</button>
            <button type="button" class="btn btn--primary" aria-haspopup="dialog" onClick=${() => { B.share = true; tick(); }}>Save image</button></div>` : null}
      </div>
      ${B.err && !d ? html`<div class="card mon__wait">${B.err}</div>` : !d ? null : html`
        ${d.error ? html`<${Note}>${d.error}<//>` : null}
        ${low ? html`<${Note}>These numbers may be low: ${low}. ${r.gpu_shared ? "Close it" : "Plug it in"} and run again.<//>` : null}
        <section class="bm-card" aria-label="One second">
          <div class="bm-main">
            ${run ? html`<${Hero} writes=${d.writes} reads=${d.reads} drafters=${d.drafters} per=${stripScale(B.top || 160).per} dots=${fieldScale(d.read_v || 2700).per}/>`
              : r ? html`<${Hero} writes=${r.writes} reads=${r.reads} drafters=${r.lanes.some((l) => l.second.includes("1")) ? r.drafters : []}
                  per=${stripScale(Math.max(...r.lanes.map((l) => l.tok_s))).per} dots=${fieldScale(r.reads).per}/>`
              : html`<${Idle} d=${d}/>`}
            <${Lanes} d=${d} r=${r}/>
          </div>
          ${run ? html`<${Live} d=${d}/>` : r ? html`<${Cells} r=${r}/>` : html`<${Checks} d=${d}/>`}
        </section>
        ${r ? html`<${Spec} r=${r}/>` : null}`}
    </div></div>
    ${B.share && r ? html`<${Share} r=${r}/>` : null}
  </main>`;
}

// ------------------------------------------------------------------ Save image
const share = {gpu: true, cpu: true, ram: true, theme: null};
const canCopy = () => typeof ClipboardItem !== "undefined" && !!(navigator.clipboard && navigator.clipboard.write);
function Share({r}) {
  const box = useRef(null), pic = useRef(null);
  const [o, setO] = useState({...share, theme: share.theme || (document.documentElement.dataset.theme === "light" ? "light" : "dark")});
  const [said, setSaid] = useState("");
  const close = () => { B.share = false; tick(); };
  const set = (x) => { Object.assign(share, x); setO({...o, ...x}); };
  const say = (x) => { setSaid(x); setTimeout(() => setSaid(""), 1800); };
  useEffect(() => { drawCard(pic.current, r, o); }, [o]);
  useEffect(() => { const b = box.current.querySelector(".btn--primary"); if (b) b.focus(); }, []);
  const blob = () => new Promise((ok, no) => pic.current.toBlob((b) => (b ? ok(b) : no(new Error("The picture is empty"))), "image/png"));
  const save = async () => {
    try {
      download(`mantissa-benchmark-${new Date(r.at * 1000).toISOString().slice(0, 10)}.png`, await blob(), "image/png");
      say("save");
    } catch (e) { toast("error", "The picture wasn't saved", e.message); }
  };
  const copy = async () => {
    try { await navigator.clipboard.write([new ClipboardItem({"image/png": blob()})]); say("copy"); }
    catch (e) { toast("error", "The picture wasn't copied", "Save it instead."); }
  };
  const keys = (e) => {
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape") { e.stopPropagation(); close(); }
  };
  const parts = [["gpu", "GPU", r.gpu], ["cpu", "CPU", r.cpu], ["ram", "RAM", r.ram_gb]].filter((x) => x[2]);
  return html`<div ref=${covering} class="dialog-scrim bm-share-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) close(); }}>
    <div ref=${box} class="dialog bm-share" role="dialog" aria-modal="true" aria-labelledby="bm-share-title" onKeyDown=${keys}>
      <div class="dialog__head"><h2 id="bm-share-title">Save image</h2>
        <button type="button" class="icon-btn" aria-label="Close" onClick=${close}><${Icon} name="close"/></button></div>
      <div class="bm-share__pic"><canvas ref=${pic} width=${W} height=${H} role="img" aria-label="The result as a picture"></canvas></div>
      <div class="bm-share__opts">
        ${parts.length ? html`<div role="group" aria-label="Shown on the image"><span>Show</span>${parts.map(([k, name]) => html`
          <button type="button" key=${k} class="bm-chip" aria-pressed=${String(o[k])} onClick=${() => set({[k]: !o[k]})}>${name}</button>`)}</div>` : html`<span></span>`}
        <${Seg} label="Colours" value=${o.theme} onChange=${(theme) => set({theme})} options=${[{id: "dark", label: "Dark"}, {id: "light", label: "Light"}]}/></div>
      <div class="dialog__actions bm-share__foot"><span>${here("It stays on your PC. Nothing is posted.", "Nothing is posted.")}</span>
        ${canCopy() ? html`<button type="button" class="btn btn--secondary" onClick=${copy}>${said === "copy" ? "Copied" : "Copy image"}</button>` : null}
        <button type="button" class="btn btn--primary" onClick=${save}>${said === "save" ? "Saved to Downloads" : "Save image"}</button></div>
    </div></div>`;
}
