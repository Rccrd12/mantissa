// serve/web/help.js - Settings' Help page: docs/TROUBLESHOOTING.md ("Didn't work as expected?") in the app.  Three parts:
// what looks wrong on this PC now (helpChecks: the poll's numbers - the RAM, the page file, the GPU's heat, drafting off,
// the model unloaded, never tuned), the usual problems (PROBLEMS: each one's causes, a sentence each, with the button that
// fixes it - Engine settings, Tune for this PC, Chat defaults ... - shown only where they apply: the server's OS, the
// models set up, the RAM), and how to tell us (the report, GitHub's forms).  The terminal's commands only where the app
// has no button, and then in a tooltip.
import {html, useEffect, useState} from "./preact.js";
import {GIB, api, fmt, modelName} from "./lib.js";
import {P, S, confirmDialog, copyText, emit, savePrefs, toast} from "./state.js";
import {fetchReport, speculationText} from "./server.js";
import {MS, canTune, loadModels, openModelSheet, tuneRunning} from "./models.js";
import {showView} from "./sidebar.js";
import {newChat} from "./chats.js";
import {hotOf} from "./monitor.js";
import {Icon, Switch} from "./ui.js";

const REPO = "https://github.com/Rccrd12/mantissa";
const DOC = (path) => `${REPO}/blob/main/docs/${path}`;

// ------------------------------------------------------------------ the buttons: where each fix is done
const leave = () => { S.settings = null; };
const ACTS = {
  engine: {label: "Engine settings", run: () => { leave(); openModelSheet("engine"); }},
  tune: {label: "Tune for this PC", run: () => { leave(); tuneRunning(); }},
  models: {label: "Models", run: () => { leave(); showView("models"); }},
  monitor: {label: "Open Monitor", run: () => { leave(); showView("monitor"); }},
  chat: {label: "Context size", run: () => { S.settings = "chat"; emit(); }},
  idle: {label: "Free the memory", run: () => { S.settings = "chat"; emit(); }},
  instr: {label: "Global instructions", run: () => { S.settings = "instr"; emit(); }},
  newchat: {label: "New chat", run: () => { leave(); newChat(); }},
  setup: {label: "Set up again", run: () => setUpAgain()},
};
async function setUpAgain() {
  const ok = await confirmDialog("Set Mantissa up again?",
    "<p>The model closes and the first-start setup opens here. Nothing downloads without asking.</p>" + (S.busy ? "<p>The current answer stops.</p>" : ""), "Set up again");
  if (!ok) return;
  try { await api("api/app/setup", {method: "POST", body: {}}); }
  catch (e) { toast("error", "The setup did not start", e.message, 6000); return; }
  S.hint = "The setup is starting…";
  emit();
  toast("info", "Setting Mantissa up again", "It opens here in a few seconds.", 10000);
}

// ------------------------------------------------------------------ what looks wrong now
// m: the poll's metrics; x: {conn, tuned: true / false / null (not known), restarts: Mantissa can restart the model}.
// Each: {tone, icon, label, sub, act?, tip?}.  Only what the numbers say for sure: a VRAM near full is how the expert
// cache works, not a problem, so it is not one here.
export const RAM_FULL = 0.92;
export function helpChecks(m, x = {}) {
  const out = [];
  if (x.conn === "down") {
    out.push({tone: "danger", icon: "error", label: "Mantissa isn't answering", sub: "Start Mantissa again, then reload this page."});
    return out;
  }
  if (!m) return out;
  const eng = m.engine || {}, hw = m.hardware || {}, live = m.live || {};
  if (live.tuning) {
    out.push({tone: "info", icon: "gauge", label: "Mantissa is tuning the model", sub: "A question you send waits for the end.", act: "models"});
  } else if (live.state === "unloaded") {
    out.push({tone: "info", icon: "info", label: "The model isn't loaded", sub: "It loads with your first message, or from Models.", act: "models"});
  }
  if (eng.gpu_commit_capped_gb > 0) {
    out.push({tone: "warn", icon: "warning", label: `${fmt(eng.gpu_commit_capped_gb)} GB of the model stay off the GPU`,
      sub: `Answers are slower. Set Windows' page file to ${fmt(eng.pagefile_hint_gb)} GB, then restart Mantissa.`,
      tip: "System › About › Advanced system settings › Performance › Advanced › Virtual memory"});
  }
  if (hw.ram_total && hw.ram_used != null && hw.ram_used / hw.ram_total >= RAM_FULL) {
    out.push({tone: "warn", icon: "warning", label: "The RAM is almost full",
      sub: "Answers slow down and the PC may stutter. Close apps or turn on Low memory.", act: "engine"});
  }
  const gpus = hw.gpus || [{index: null, temp: hw.gpu_temp, temp_slow: hw.gpu_temp_slow}];
  for (const g of gpus) {
    if (g.temp != null && g.temp >= hotOf(g)) {
      out.push({tone: "warn", icon: "warning", label: `${g.index == null ? "The GPU" : `GPU ${g.index}`} is at ${fmt(g.temp)} °C`,
        sub: "It may slow itself down to cool off."});
    }
  }
  if (speculationText(eng) === "off") {
    out.push({tone: "warn", icon: "warning", label: "Drafting is off", sub: "Answers are slower. Turn it on in Engine settings.", act: "engine"});
  }
  if (x.tuned === false && x.restarts && live.state !== "unloaded") {
    out.push({tone: "info", icon: "gauge", label: "Not tuned for this PC yet", sub: "A few minutes of measuring may make answers faster.", act: "tune"});
  }
  return out;
}

// ------------------------------------------------------------------ the usual problems
// c: {os: windows / linux / mac, fam: qwen / inkling / gemma, models: the families set up, ram: GiB or 0, cjk: the
// running model can block CJK characters, setup: the app can run the setup again}.  A fix's `only` keeps it to where it applies.
const famOf = (name) => (/inkling/i.test(name || "") ? "inkling" : /gemma/i.test(name || "") ? "gemma" : "qwen");
export const PROBLEMS = [
  {id: "slow", icon: "gauge", label: "Answers are slow", sub: "Most often a full GPU or RAM, or settings to tune.", fixes: [
    {label: "The GPU's memory is full", sub: "Close games and other apps that use the GPU, or raise VRAM kept free.", act: "engine",
     tip: "On Windows the driver then moves GPU memory to system RAM, and answers fall to a few tokens a second."},
    {label: "The RAM is full", sub: "Close apps that hold a lot of RAM, or pick a smaller quant.", act: "models",
     tip: (c) => (c.fam === "qwen" ? "Qwen4's experts need 11.3 GiB of RAM with GSQ-RCO IQ3_XXS, 16.2 GiB with UD-IQ4_XS." : "")},
    {label: "Drafting is off", sub: "Without it the model writes one token at a time.", act: "engine", only: (c) => c.fam !== "inkling"},
    {label: "Not tuned for this PC", sub: "Tuning measures for a few minutes and keeps what's faster.", act: "tune",
     tip: "By hand, with Mantissa stopped: python tools/calibrate.py mantissa-<model>.json"},
    {label: "16 GB of RAM", sub: "Part of the model is read from the SSD. Keep it on an NVMe drive.",
     only: (c) => c.ram > 0 && c.ram < 24 && c.fam === "qwen"},
    {label: "A new topic", sub: "Expected. It speeds up over the next answers as the model adapts.",
     tip: "The GPU's cache learns which experts the chat uses. After a load the warm start brings back the last runs' ones."},
    {label: "A long chat", sub: "Every token reads the whole chat. Start a new one for a new task.", act: "newchat"},
    {label: "A laptop on battery", sub: "Plug it in and choose the best performance power mode."},
    {label: "Someone else's model file", sub: "Fine-tunes and custom quants may be slower than the listed ones."},
  ], more: {label: "Compare with our speeds", href: `${REPO}#speed-at-a-glance`,
            tip: "./mantissa.sh --bench, or START-MANTISSA.bat --bench on Windows, runs the same test with Mantissa stopped."}},

  {id: "context", icon: "layers", label: "The context is short, or long prompts fail", sub: "Raise it while the GPU and RAM have room.", fixes: [
    {label: "Make the context longer", sub: "The model reloads with the new size. Nothing downloads.", act: "chat"},
    {label: "A long context leaves the GPU short", sub: "Choose a 4-bit KV cache. Same speed and recall.", act: "engine",
     only: (c) => c.fam === "qwen", tip: "Q4_0, or NVFP4 on an RTX 50. Prompts read a little slower."},
    {label: "32 GB of RAM at 128K is tight", sub: "Close apps, or go back to 64K.", act: "chat", only: (c) => c.ram >= 24 && c.ram < 48},
    {label: "An app says the prompt is too long", sub: "Its conversation outgrew the context. Raise it, or start a new session.",
     tip: "Mantissa never cuts a prompt. Most agents compact the conversation on that error."},
  ], more: {label: "Context sizes in detail", href: `${DOC("TROUBLESHOOTING.md")}#the-context-is-short-or-long-prompts-fail`}},

  {id: "crash", icon: "error", label: "It crashes or runs out of memory", sub: "The engine's log usually names the cause in its last lines.", fixes: [
    {label: "Out of GPU memory on a long prompt", sub: "Raise VRAM kept free to 1200-1500 MiB, then lower Prompt chunk to 2048.", act: "engine"},
    {label: "It stops while loading", sub: "Windows' page file is too small. Set its size by hand, then restart Windows.",
     only: (c) => c.os === "windows", tip: "START-MANTISSA.bat --check says the size it needs. Set at least that, even with System managed on.",
     href: `${DOC("WINDOWS.md")}#from-the-source`},
    {label: "The terminal closes while loading", sub: "systemd-oomd ended the session. Stop it for the run, or exempt your session.",
     only: (c) => c.os === "linux", href: `${DOC("SETUP.md")}#what-the-first-run-does`},
    {label: "It fails under WSL2", sub: "WSL2 can't pin enough RAM. Run Mantissa in Windows itself.", only: (c) => c.os === "linux"},
    {label: "Inkling 2 Mini says the RAM is short", only: (c) => c.models.includes("inkling"),
     sub: (c) => `Its experts need 14.7 GiB of RAM. Close apps or enlarge the ${c.os === "windows" ? "page file" : "swap"}.`},
    {label: "The engine won't start at all", sub: "It needs an RTX 20 or newer and NVIDIA's driver 580 or newer.",
     tip: "--check in a terminal lists what Mantissa found."},
  ], log: true},

  {id: "load", icon: "box", label: "The model doesn't load", sub: "Most often a file that changed, or a folder it can't write to.", fixes: [
    {label: "Nothing loads until you ask", sub: "Press Load on the Models page, or send a message.", act: "models"},
    {label: "Another version of a file", sub: "It changed since it was published. Let the setup download it again.",
     act: (c) => (c.setup ? "setup" : null)},
    {label: "The pack refuses the files", sub: "The model's files changed. Setting up again rebuilds it.",
     act: (c) => (c.setup ? "setup" : null), tip: "In a terminal: --setup --repack"},
    {label: "Someone else's model file", sub: "Add a model checks it first and says why when it can't run it.",
     act: "models", href: `${DOC("MODELS.md")}#another-model`, tip: "In a terminal: --setup --add-model ORG/NAME, or a .gguf file."},
    {label: "A repository that asks to accept its terms", sub: "Accept them on Hugging Face, then sign in with hf auth login."},
    {label: "A read-only model folder", sub: "Mantissa writes beside the model, so the folder must be writable."},
    {label: "A model on another drive", sub: "Without Developer Mode, Mantissa asks to copy it instead of linking it.",
     only: (c) => c.os === "windows"},
  ]},

  {id: "language", icon: "chat", label: "Answers in the wrong language", sub: "Ask for yours, or keep stray characters out.", fixes: [
    {label: "Chinese or Japanese characters in answers", sub: "Qwen4 slips them in on every engine. This keeps them out of answers.",
     only: (c) => c.cjk, cjk: true},
    {label: "Ask for your language", sub: "Say which language to answer in, in the global instructions.", act: "instr"},
    {label: "A model tuned for your language", sub: "Fine-tunes of the same model run on the same engine.",
     href: `${DOC("MODELS.md")}#files-of-anyone-elses`},
    {label: "The language correction", sub: "A small add-on that may help languages other than Italian.", only: (c) => c.fam === "qwen",
     tip: "--setup --langfix, a 30 MB download. On Italian it did not lower the errors in our test and cost 8% of the speed."},
  ]},

  {id: "stutter", icon: "cpu", label: "The PC stutters", sub: "The model holds memory and cores other apps need too.", fixes: [
    {label: "With the model loaded, even idle", sub: "Turn on Low memory to give RAM back when it runs low.", act: "engine"},
    {label: "While it answers", sub: "It works on every CPU core. Tuning finds how many it needs.", act: "tune",
     tip: "By hand: \"--pool-workers\", \"N\" in the config's args, N a few under the core count."},
    {label: "The screen runs on the same GPU", sub: "Raise VRAM kept free so the desktop has room.", act: "engine"},
    {label: "You want the PC back between uses", sub: "Let the model unload after a while. A message loads it again.", act: "idle",
     tip: "Unload on the Models page does it at once."},
  ]},
];
const val = (v, c) => (typeof v === "function" ? v(c) : v);
export const fixesFor = (p, c) => p.fixes.filter((f) => !f.only || f.only(c));

// ------------------------------------------------------------------ the page
const Btn = ({act}) => {
  const a = ACTS[act];
  return a ? html`<button type="button" class="btn btn--secondary btn--sm" onClick=${a.run}>${a.label}</button>` : null;
};
const Ext = ({href, label = "Read more"}) => html`<a class="btn btn--ghost btn--sm" href=${href} target="_blank" rel="noopener">
  ${label}<${Icon} name="external" sm/></a>`;

function CheckRow({k}) {
  return html`<div class=${`set-row help-check help-check--${k.tone}`} title=${k.tip || undefined}>
    <span class="set-tile" aria-hidden="true"><${Icon} name=${k.icon} sm/></span>
    <span class="set-row__text"><span class="set-row__label">${k.label}</span><span class="set-row__sub">${k.sub}</span></span>
    ${k.act ? html`<span class="set-row__ctl"><${Btn} act=${k.act}/></span>` : null}</div>`;
}

function Fix({f, c}) {
  const act = val(f.act, c), tip = val(f.tip, c);
  return html`<li class="help-fix">
    <span class="help-fix__text"><b>${f.label}${tip ? html`<span class="help-fix__tip" tabIndex="0" role="img" aria-label=${tip} title=${tip}>
        <${Icon} name="info" sm/></span>` : null}</b><span>${val(f.sub, c)}</span>
</span>
    ${f.cjk ? html`<${Switch} label="Block Chinese, Japanese and Korean characters" on=${!!P.block_cjk}
        onChange=${(v) => { savePrefs({block_cjk: v}); emit(); }}/>` : null}
    ${act || f.href ? html`<span class="help-fix__acts">${act ? html`<${Btn} act=${act}/>` : null}${f.href ? html`<${Ext} href=${f.href}/>` : null}</span>` : null}
  </li>`;
}

function Log() {
  const [log, setLog] = useState(null);
  const show = async () => {
    if (log != null) { setLog(null); return; }
    try { setLog(await fetchReport()); } catch (e) { toast("error", "No report", e.message, 5000); }
  };
  return html`<div class="help-more"><button type="button" class="btn btn--ghost btn--sm" onClick=${show}>
      <${Icon} name="log" sm/>${log != null ? "Hide the engine's log" : "Show the engine's log"}</button></div>
    ${log != null ? html`<pre class="report">${log}</pre>` : null}`;
}

function Problem({p, c}) {
  const fixes = fixesFor(p, c);
  return html`<details class="help-item">
    <summary><span class="set-tile" aria-hidden="true"><${Icon} name=${p.icon} sm/></span>
      <span class="set-row__text"><span class="set-row__label">${p.label}</span><span class="set-row__sub">${p.sub}</span></span>
      <${Icon} name="chevron" sm cls="chev"/></summary>
    <ul class="help-fixes">${fixes.map((f) => html`<${Fix} key=${f.label} f=${f} c=${c}/>`)}</ul>
    ${p.more ? html`<div class="help-more" title=${p.more.tip || undefined}><${Ext} href=${p.more.href} label=${p.more.label}/></div>` : null}
    ${p.log ? html`<${Log}/>` : null}
  </details>`;
}

export function Help() {
  const [app, setApp] = useState(null);
  useEffect(() => {
    api("api/app").then(setApp, () => setApp({}));
    if (!MS.data) loadModels();
  }, []);
  const m = S.metrics, hw = (m && m.hardware) || {};
  const tunes = MS.data && canTune(MS.data.models.find((x) => x.running));
  const checks = helpChecks(m, {conn: S.conn, tuned: tunes ? !!MS.data.tuned : null, restarts: MS.data && MS.data.restarts});
  const models = [...new Set(((MS.data && MS.data.models) || []).map((x) => famOf(x.model || x.file)))];
  const c = {os: (app && app.os) || "", fam: famOf(S.health.model), models, ram: hw.ram_total ? hw.ram_total / GIB : 0,
             cjk: !!(S.health && S.health.block_cjk) && famOf(S.health.model) === "qwen", setup: !!(app && app.setup)};
  const report = async () => {
    try { await copyText(await fetchReport(), true); toast("success", "Report copied", "Paste it into the bug report."); }
    catch (e) { toast("error", "No report", e.message, 5000); }
  };
  return html`<section class="set-sec"><div class="set-cap-row"><span class="set-cap">On this PC now</span></div>
      <div class="set-group">
        ${checks.length ? checks.map((k) => html`<${CheckRow} key=${k.label} k=${k}/>`)
          : html`<${CheckRow} k=${{tone: "ok", icon: "check", label: "Nothing looks wrong", sub: `${m ? modelName(S.health.model) : "Mantissa"} runs as expected right now.`}}/>`}
        <${CheckRow} k=${{tone: "", icon: "activity", label: "Monitor", sub: "Each answer's speed, and how full the GPU and RAM are.", act: "monitor"}}/>
      </div></section>
    <section class="set-sec"><div class="set-cap-row"><span class="set-cap">The usual problems</span></div>
      <div class="set-group help-list">${PROBLEMS.map((p) => html`<${Problem} key=${p.id} p=${p} c=${c}/>`)}</div></section>
    <section class="set-sec"><div class="set-cap-row"><span class="set-cap">Still stuck?</span></div>
      <div class="set-group">
        <div class="set-row set-row--wrap"><span class="set-tile" aria-hidden="true"><${Icon} name="report" sm/></span>
          <span class="set-row__text"><span class="set-row__label">Copy a report</span>
            <span class="set-row__sub">Hardware, setup and the engine's last lines. Never the API key.</span></span>
          <span class="set-row__ctl"><button type="button" class="btn btn--primary btn--sm" onClick=${report}><${Icon} name="copy" sm/>Copy report</button></span></div>
        <div class="set-row"><span class="set-tile" aria-hidden="true"><${Icon} name="error" sm/></span>
          <span class="set-row__text"><span class="set-row__label">Report a bug</span>
            <span class="set-row__sub">Attach the report and say what you expected.</span></span>
          <span class="set-row__ctl"><${Ext} href=${`${REPO}/issues/new?template=bug_report.yml`} label="Bug report"/></span></div>
        <div class="set-row"><span class="set-tile" aria-hidden="true"><${Icon} name="gauge" sm/></span>
          <span class="set-row__text"><span class="set-row__label">Share your speed</span>
            <span class="set-row__sub">Slow or fast, your card's numbers help us.</span></span>
          <span class="set-row__ctl"><${Ext} href=${`${REPO}/issues/new?template=speed_report.yml`} label="Speed report"/></span></div>
        <div class="set-row"><span class="set-tile" aria-hidden="true"><${Icon} name="chat" sm/></span>
          <span class="set-row__text"><span class="set-row__label">Ask a question</span>
            <span class="set-row__sub">Questions and ideas go to Discussions.</span></span>
          <span class="set-row__ctl"><${Ext} href=${`${REPO}/discussions`} label="Discussions"/></span></div>
      </div><p class="set-foot-note">Nothing is sent from here. You choose what to post.</p></section>`;
}
