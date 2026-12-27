// serve/web/tune-card.js - Tune for this PC, offered in the update card's corner after a model's first answers, where it may
// help (the server decides: Service.offer_tuning, GET /metrics' "tune").  Tune now opens the Models page's own tuning.
import {html} from "./preact.js";
import {api, isPhone} from "./lib.js";
import {S, covering, emit, toast} from "./state.js";
import {isTuning, tuneRunning} from "./models.js";
import {Icon} from "./ui.js";

// the card's line (unit-tested): t is /metrics' "tune", {file, seconds}
export function tuneLead(t, name) {
  const min = Math.max(1, Math.round((t.seconds || 0) / 60));
  return `${name} may answer faster after ${t.seconds ? `about ${min} minute${min === 1 ? "" : "s"}` : "a few minutes"} of measuring.`;
}

async function later() {
  try {
    await api("api/models/tune-later", {method: "POST", body: {}});
    if (S.metrics) S.metrics.tune = null;               // (the next poll says what is so)
  } catch (e) { toast("error", "Not saved", e.message, 8000); }
  emit();
}

export function TuneCard() {
  const t = S.metrics && S.metrics.tune;
  if (!t || isTuning() || S.settings || S.search || S.dialog || S.updateShow === "card" || S.updateWatch) return null;
  const engine = S.metrics.engine || {}, name = String(engine.model_label || engine.model || "The model").split(" · ")[0];
  const low = S.updateShow === "pill" && !isPhone() ? " upd-wrap--low" : "";
  return html`<div class=${`upd-wrap${S.view === "chat" ? " upd-wrap--chat" : ""}${low}`}>
    <section ref=${covering} class="upd" aria-label="Tune for this PC?">
      <div class="upd__head"><span class="upd__tile"><${Icon} name="gauge"/></span>
        <span class="upd__title"><b>Tune for this PC?</b><span>${tuneLead(t, name)}</span></span>
        <button type="button" class="icon-btn icon-btn--sm upd__x" aria-label="Later" title="Later" onClick=${later}><${Icon} name="close" sm/></button></div>
      <div class="upd__foot"><small>You can stop it at any time.</small>
        <button type="button" class="btn btn--secondary btn--sm" onClick=${later}>Later</button>
        <button type="button" class="btn btn--primary btn--sm" aria-haspopup="dialog" onClick=${tuneRunning}><${Icon} name="gauge" sm/>Tune now</button></div>
    </section></div>`;
}
