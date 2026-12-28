// serve/web/update-card.js - a new version out: a card in the top right corner with what changed (the release's
// highlights, serve/update.py) and Update; Later folds it into a pill there.  While Mantissa updates, the same card shows
// how far it is.  Settings › About and updates keeps the details (the steps by hand, the check).
import {html} from "./preact.js";
import {isPhone} from "./lib.js";
import {S, covering, emit} from "./state.js";
import {startUpdate, updateLater, updateProgress} from "./server.js";
import {openSettings} from "./sidebar.js";
import {Icon} from "./ui.js";

// "10 December", with the year when it isn't this one
export function releaseDay(iso, now = new Date()) {
  const d = new Date(iso || "");
  if (isNaN(d)) return "";
  return d.toLocaleDateString("en-GB", {day: "numeric", month: "long", ...(d.getFullYear() === now.getFullYear() ? {} : {year: "numeric"})});
}

// the release's first sentence as plain text, for a release with no highlights
export const firstSentence = (text) =>
  String(text || "").replace(/\[([^\]]*)\]\([^)]*\)/g, "$1").replace(/[*_`]/g, "").split(/(?<=[.!?])\s/)[0].trim();

const show = (how) => { S.updateShow = how; emit(); };

function Head({title, sub, onClose, label}) {
  return html`<div class="upd__head"><span class="upd__tile"><${Icon} name="download"/></span>
    <span class="upd__title"><b>${title}</b>${sub ? html`<span>${sub}</span>` : null}</span>
    <button type="button" class="icon-btn icon-btn--sm upd__x" aria-label=${label} title=${label} onClick=${onClose}><${Icon} name="close" sm/></button>
  </div>`;
}

function Offer({u}) {
  const v = u.latest.version, day = releaseDay(u.latest.published);
  const list = u.latest.highlights || [];
  const lead = list.length ? "" : firstSentence(u.latest.summary);
  return html`<section ref=${covering} class="upd" aria-label=${`Mantissa ${v} is out`}>
    <${Head} title=${`Mantissa ${v} is out`} label="Later" onClose=${updateLater}
      sub=${html`You have <span class="upd__ver">${u.current}</span>${day ? ` · released ${day}` : ""}`}/>
    ${list.length ? html`<div class="upd__label">What's new</div>
      <ul class="upd__list">${list.map((t) => html`<li><${Icon} name="check" sm/><span>${t}</span></li>`)}</ul>`
      : lead ? html`<p class="upd__lead">${lead}</p>` : null}
    ${u.latest.url ? html`<a class="upd__more" href=${u.latest.url} target="_blank" rel="noopener">All the changes on GitHub<${Icon} name="external" sm/></a>` : null}
    <div class="upd__foot">
      <small>${!u.can_update ? "This install updates by hand." : u.app ? "Models, settings and chats stay." : "The model isn't downloaded again."}</small>
      <button type="button" class="btn btn--secondary btn--sm" onClick=${updateLater}>Later</button>
      ${u.can_update
        ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${startUpdate}><${Icon} name="download" sm/>Update now</button>`
        : html`<button type="button" class="btn btn--primary btn--sm" onClick=${() => { updateLater(); openSettings("about"); }}>How to update</button>`}
    </div>
  </section>`;
}

function Progress({w, app}) {
  const p = updateProgress(w, app);
  return html`<section ref=${covering} class="upd" role="status" aria-label=${`Updating to ${w.to}`}>
    <${Head} title=${`Updating to ${w.to}`} label="Hide" onClose=${() => show("pill")}
      sub=${app ? "Then Mantissa restarts by itself." : "It rebuilds and restarts, usually a few minutes."}/>
    <div class=${`upd__bar${p.pct == null ? " upd__bar--busy" : ""}`}><i style=${p.pct == null ? "" : `width: ${p.pct}%`}></i></div>
    <div class="upd__barline"><span>${p.text}</span>${p.size ? html`<b>${p.size}</b>` : null}</div>
    <div class="upd__foot"><small>${w.down ? "This page reloads when it's done." : "You can keep chatting meanwhile."}</small>
      <button type="button" class="btn btn--secondary btn--sm" onClick=${() => show("pill")}>Hide</button></div>
  </section>`;
}

export function UpdateCard() {
  const u = S.update, w = S.updateWatch;
  if (!S.updateShow || S.settings || S.search || S.dialog) return null;
  const offer = !w && u && u.newer && u.latest;
  if (!w && !offer) return null;
  const app = !!(u && u.app), phone = isPhone();
  const side = S.view === "chat" ? " upd-wrap--chat" : "";
  if (S.updateShow === "pill") {
    if (phone) return null;                          // (the phone: Settings' dot, in the chats)
    const p = w && updateProgress(w, app);
    return html`<div class=${`upd-wrap${side} upd-wrap--pill`}><button type="button" class="upd-pill" onClick=${() => show("card")}
      title=${w ? `Updating to ${w.to}` : `Mantissa ${u.latest.version} is out`}><${Icon} name="download" sm/>${w
        ? `Updating${p.pct != null && p.pct < 100 ? ` ${p.pct}%` : "…"}` : `Update to ${u.latest.version}`}${w ? null : html`<i></i>`}</button></div>`;
  }
  return html`<div class=${`upd-wrap${side}`}>${w ? html`<${Progress} w=${w} app=${app}/>` : html`<${Offer} u=${u}/>`}</div>`;
}
