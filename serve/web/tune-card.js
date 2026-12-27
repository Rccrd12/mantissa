// serve/web/tune-card.js - Tune for this PC, offered in the update card's corner after a model's first answers, where it may
// help (the server decides: Service.offer_tuning, GET /metrics' "tune").  Tune now runs it behind the chat: the card shows
// how far it is, a message stops it and it runs again when the PC is idle, and at the end the card says what it found.
import {html, useEffect, useRef} from "./preact.js";
import {api, fmt, isPhone} from "./lib.js";
import {S, covering, emit, toast} from "./state.js";
import {MS, lastTuning, showLastTuning, tuneFromCard} from "./models.js";
import {Icon} from "./ui.js";

const show = (how) => { S.tuneShow = how; emit(); };
const close = () => { S.tuneDone = null; emit(); };
const minutes = (s) => Math.max(1, Math.round(s / 60));
const about = (s) => `about ${minutes(s)} minute${minutes(s) === 1 ? "" : "s"}`;

// the card's words for what the server says (unit-tested): t is /metrics' "tune", or a finished tuning's record as {done}
export function tuneWords(t, name) {
  if (t.done) {
    const r = t.done, gain = r.tok_s && r.gain > 1 && Object.keys(r.settings || {}).length ? Math.round((r.gain - 1) * 100) : 0;
    return r.failed ? {title: "The tuning did not finish", lead: "The engine settings stay as they were."}
      : gain ? {title: "Tuned for this PC", lead: `${name} writes ${fmt(gain, 0)}% faster than with the default settings.`}
      : {title: "Tuned for this PC", lead: `The default settings are already the fastest for ${name}.`};
  }
  if (t.phase === "offer") return {title: "Tune for this PC?",
    lead: `${name} may answer faster after ${t.seconds ? about(t.seconds) : "a few minutes"} of measuring.`};
  if (t.phase === "waiting") return {title: "The tuning is waiting", lead: "It starts again when the PC is idle."};
  return {title: "Tuning for this PC", lead: "A new question stops it and gets its answer.",
          left: t.phase === "cancelling" ? "Stopping…" : t.phase === "saving" ? "Loading the model again"
            : t.eta_s ? `${about(t.eta_s).replace("a", "A")} left` : "Getting ready"};
}

async function post(path, body, failed) {
  try {
    await api(path, {method: "POST", body});
    if (S.metrics) S.metrics.tune = null;               // (the next poll says what is so)
  } catch (e) { toast("error", failed, e.message, 8000); }
  emit();
}
const later = () => post("api/models/tune-later", {}, "Not saved");
async function start(t) {
  try { S.metrics.tune = {phase: "running", file: t.file}; emit(); await tuneFromCard(t.file); }
  catch (e) { S.metrics.tune = null; toast("error", "Not tuned", e.message, 8000); emit(); }
}
async function cancel(t) {
  if (t.phase === "waiting") return later();
  S.metrics.tune = {...t, phase: "cancelling"};
  emit();
  try { await api("api/models/tune/cancel", {method: "POST", body: {}}); toast("info", "Tuning cancelled", "Your previous settings were kept.", 8000); }
  catch (e) { toast("error", "Could not cancel tuning", e.message, 6000); }
}
async function finished() {
  const r = await lastTuning();
  if (r && r.time) { S.tuneDone = r; S.tuneShow = "card"; emit(); }
}

export function TuneCard() {
  const live = S.metrics && S.metrics.tune, phase = live ? live.phase : null, was = useRef(null);
  useEffect(() => {
    const before = was.current;
    was.current = phase;
    if (phase) { S.tuneShow = phase === "waiting" ? "pill" : "card"; emit(); }
    else if (["running", "saving"].includes(before) && !MS.tune) finished();   // (MS.tune: the Models page shows its own)
  }, [phase === "saving" ? "running" : phase]);
  const t = live || (S.tuneDone && {done: S.tuneDone});
  if (!t || S.settings || S.search || S.dialog || S.updateShow === "card" || S.updateWatch) return null;
  const running = ["running", "saving", "cancelling"].includes(phase);
  if (running && S.view === "models" && MS.tune) return null;
  const engine = (S.metrics && S.metrics.engine) || {}, name = String(engine.model_label || engine.model || "The model").split(" · ")[0];
  const w = tuneWords(t, name), pct = live && live.frac > 0.01 ? Math.round(100 * live.frac) : null;
  const wrap = `upd-wrap${S.view === "chat" ? " upd-wrap--chat" : ""}${S.updateShow === "pill" && !isPhone() ? " upd-wrap--low" : ""}`;
  if (S.tuneShow === "pill" && (running || phase === "waiting")) {
    if (isPhone()) return null;
    return html`<div class=${`${wrap} upd-wrap--pill`}><button type="button" class="upd-pill" onClick=${() => show("card")} title=${w.title}>
      <${Icon} name="gauge" sm/>${running ? `Tuning${pct ? ` ${pct}%` : "…"}` : "Tuning waits"}</button></div>`;
  }
  const [label, fold] = t.done ? ["Close", close] : phase === "offer" ? ["Later", later] : ["Hide", () => show("pill")];
  return html`<div class=${wrap}><section ref=${covering} class="upd" role=${running ? "status" : null} aria-label=${w.title}>
    <div class="upd__head"><span class="upd__tile"><${Icon} name="gauge"/></span>
      <span class="upd__title"><b>${w.title}</b><span>${w.lead}</span></span>
      <button type="button" class="icon-btn icon-btn--sm upd__x" aria-label=${label} title=${label} onClick=${fold}><${Icon} name="close" sm/></button></div>
    ${running ? html`<div class=${`upd__bar${pct == null ? " upd__bar--busy" : ""}`}><i style=${pct == null ? "" : `width: ${pct}%`}></i></div>
      <div class="upd__barline"><span>${w.left}</span></div>` : null}
    <div class="upd__foot"><small>${phase === "offer" ? "You can stop it at any time." : ""}</small>
      ${t.done ? html`<button type="button" class="btn btn--secondary btn--sm" onClick=${() => { close(); showLastTuning(); }}>See the result</button>`
        : phase === "offer" ? html`<button type="button" class="btn btn--secondary btn--sm" onClick=${later}>Later</button>
          <button type="button" class="btn btn--primary btn--sm" onClick=${() => start(t)}><${Icon} name="gauge" sm/>Tune now</button>`
        : html`<button type="button" class="btn btn--secondary btn--sm" disabled=${phase === "cancelling" || phase === "saving"}
          onClick=${() => cancel(t)}>Cancel</button>`}</div>
  </section></div>`;
}
