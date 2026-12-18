// serve/web/tip.js - the app's tooltips: every title="..." shows as a small rounded label in the theme's colours instead of
// the browser's grey box.  One listener for the whole page: on hover or keyboard focus the title moves to data-tip (so
// the browser's own tooltip never shows) and the label appears after a short pause.  An icon button keeps its name for
// screen readers through aria-label.

const DELAY = 450;      // ms before the label shows
const QUICK = 80;       // ms when another label was just showing: moving along a toolbar feels immediate
const GAP = 8;          // px between the control and the label

let tip = null, owner = null, timer = 0, lastHide = 0;

function label() {
  if (!tip) {
    tip = document.createElement("div");
    tip.className = "tip";
    tip.setAttribute("role", "tooltip");
    tip.id = "mt-tip";
    document.body.append(tip);
  }
  return tip;
}

// the element that has (or had) a title, from the event's target
function target(el) {
  for (; el && el !== document.body; el = el.parentElement) {
    if (!(el instanceof Element)) return null;
    const t = el.getAttribute("title");
    if (t != null) {
      el.removeAttribute("title");
      if (!t.trim()) return null;
      el.dataset.tip = t;
      if (!el.hasAttribute("aria-label") && !el.textContent.trim()) { el.setAttribute("aria-label", t); el.dataset.tipAria = ""; }
      return el;
    }
    if (el.dataset && el.dataset.tip) return el;
  }
  return null;
}

function place() {
  if (!owner || !owner.isConnected) return hide();
  const r = owner.getBoundingClientRect();
  if (!r.width && !r.height) return hide();
  const t = label();
  t.textContent = owner.dataset.tip;
  t.style.left = "0px"; t.style.top = "0px";
  t.classList.add("is-on");
  const w = t.offsetWidth, h = t.offsetHeight, vw = innerWidth, vh = innerHeight;
  let top = r.bottom + GAP;                                     // below, like the system's own
  if (top + h > vh - 4) top = r.top - GAP - h;                  // above when it would leave the window
  let left = r.left + r.width / 2 - w / 2;
  left = Math.max(6, Math.min(left, vw - w - 6));
  t.style.left = `${Math.round(left)}px`;
  t.style.top = `${Math.round(Math.max(4, top))}px`;
}

function show(el) {
  if (el === owner) return;
  hide();
  const quick = performance.now() - lastHide < 300;
  owner = el;
  owner.setAttribute("aria-describedby", "mt-tip");
  timer = setTimeout(place, quick ? QUICK : DELAY);
}

function hide() {
  clearTimeout(timer);
  if (owner) {
    if (owner.getAttribute("aria-describedby") === "mt-tip") owner.removeAttribute("aria-describedby");
    owner = null;
  }
  if (tip && tip.classList.contains("is-on")) {
    tip.classList.remove("is-on");
    lastHide = performance.now();
  }
}

export function installTips() {
  const fine = matchMedia("(hover: hover) and (pointer: fine)");
  document.addEventListener("pointerover", e => {
    if (e.pointerType !== "mouse" && e.pointerType !== "pen") return;
    const el = target(e.target);
    if (el) show(el);
    else if (owner && !owner.contains(e.target)) hide();
  }, true);
  document.addEventListener("pointerout", e => {
    if (owner && !owner.contains(e.relatedTarget)) hide();
  }, true);
  document.addEventListener("focusin", e => {
    // only keyboard focus: a click already focuses the button under the mouse
    const el = e.target instanceof Element && e.target.matches(":focus-visible") ? target(e.target) : null;
    if (el && fine.matches) show(el);
  }, true);
  document.addEventListener("focusout", e => { if (e.target === owner) hide(); }, true);
  // a touch or a click starts something: the label goes
  document.addEventListener("pointerdown", () => hide(), true);
  // touch screens: strip the title before a long press can show the grey box
  document.addEventListener("touchstart", e => target(e.target), {capture: true, passive: true});
  // a title that changes while it's shown ("Copy" to "Copied") updates the label, never the browser's box
  new MutationObserver(list => {
    for (const m of list) {
      const el = m.target;
      if (!(el instanceof Element) || !el.hasAttribute("title")) continue;
      const t = el.getAttribute("title");
      el.removeAttribute("title");
      if (t.trim()) el.dataset.tip = t; else delete el.dataset.tip;
      if ("tipAria" in el.dataset && t.trim()) el.setAttribute("aria-label", t);
      if (el === owner) t.trim() ? tip?.classList.contains("is-on") && place() : hide();
    }
  }).observe(document.body, {attributes: true, attributeFilter: ["title"], subtree: true});
  document.addEventListener("keydown", e => { if (e.key === "Escape" && owner) hide(); }, true);
  addEventListener("scroll", () => hide(), true);
  addEventListener("blur", () => hide());
  addEventListener("resize", () => hide());
}
