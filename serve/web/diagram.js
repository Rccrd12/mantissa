// serve/web/diagram.js - a finished ```mermaid block of an answer as its drawing (md.js makes the block, as code): drawn
// by diagram-worker.js, off the page, and shown as a picture, so nothing in it can run here.  While the block is being
// written it is code like any other; one that can't be drawn, even once its usual mistakes are mended (diagram-fix.js),
// stays code, with a button that asks the model for it again (chat-view.js).  Nothing loads until a chat has a diagram.
import {SPRITE, download, esc} from "./lib.js";
import {toast} from "./state.js";
import {openViewer} from "./attachments.js";

const FONT = `"Segoe UI", system-ui, -apple-system, Roboto, "Helvetica Neue", Arial, sans-serif`;
const LONGEST_MS = 8000;        // past this the drawing is given up: the block stays code
const KEEP = 80;                // drawings kept, so a chat opened again shows them at once

// ------------------------------------------------------------------ the app's colours
// the parts of a pie, the branches of a mind map, the sections of a timeline: quiet tints, told apart at a glance
const DARK = {tints: ["#2f4a66", "#2c5547", "#6a5128", "#66405a", "#474878", "#6c4038", "#2d5560", "#4f5a2e"], deep: null,
  bg: "#191919", box: "#262626", edge: "#4d4d4d", ink: "#ededed", soft: "#c6c6c6", line: "#8c8c8c", group: "#1f1f1f", rim: "#383838",
  row: "#202020", note: "#33302a", noteEdge: "#5a5240", on: "#ededed"};
const LIGHT = {tints: ["#d3e4f5", "#cfe9dc", "#f6e3bd", "#f2d5e5", "#dcdcf5", "#f6d8d0", "#cfe6ec", "#e2e9c8"],
  deep: ["#b3d0ec", "#addbc4", "#eecf92", "#e7b9d3", "#c3c3ee", "#eebbaf", "#aed6e0", "#cdd99f"],      // (where Mermaid pales them)
  bg: "#ffffff", box: "#f4f4f4", edge: "#bdbdbd", ink: "#191919", soft: "#3d3d3d", line: "#7a7a7a", group: "#fafafa", rim: "#dcdcdc",
  row: "#fafafa", note: "#fbf4e2", noteEdge: "#e2d3a8", on: "#191919"};
function configOf(theme) {
  const c = theme === "light" ? LIGHT : DARK, deep = c.deep || c.tints, v = {
    darkMode: theme !== "light", fontFamily: FONT, fontSize: "14px", background: c.bg, primaryColor: c.box, primaryBorderColor: c.edge,
    primaryTextColor: c.ink, secondaryColor: c.group, secondaryBorderColor: c.rim, secondaryTextColor: c.ink, tertiaryColor: c.group,
    tertiaryBorderColor: c.rim, tertiaryTextColor: c.ink, lineColor: c.line, textColor: c.ink, titleColor: c.ink, mainBkg: c.box,
    nodeBorder: c.edge, nodeTextColor: c.ink, clusterBkg: c.group, clusterBorder: c.rim, edgeLabelBackground: c.bg,
    noteBkgColor: c.note, noteBorderColor: c.noteEdge, noteTextColor: c.ink,
    actorBkg: c.box, actorBorder: c.edge, actorTextColor: c.ink, actorLineColor: c.edge, signalColor: c.soft, signalTextColor: c.ink,
    labelBoxBkgColor: c.box, labelBoxBorderColor: c.edge, labelTextColor: c.ink, loopTextColor: c.soft, activationBkgColor: c.edge,
    activationBorderColor: c.line, sequenceNumberColor: c.bg, rowOdd: c.row, rowEven: c.box, attributeBackgroundColorOdd: c.row,
    attributeBackgroundColorEven: c.box, erMarkerFill: c.bg, sectionBkgColor: c.group, altSectionBkgColor: c.bg, sectionBkgColor2: c.group, gridColor: c.rim,
    taskBkgColor: c.tints[0], taskBorderColor: c.tints[0], taskTextColor: c.on, taskTextLightColor: c.on, taskTextDarkColor: c.on,
    taskTextOutsideColor: c.ink, taskTextClickableColor: c.on, activeTaskBkgColor: c.tints[4], activeTaskBorderColor: c.tints[4],
    doneTaskBkgColor: c.rim, doneTaskBorderColor: c.rim, critBkgColor: c.tints[5], critBorderColor: c.tints[5], todayLineColor: c.line,
    pieTitleTextSize: "16px", pieTitleTextColor: c.ink, pieSectionTextSize: "13px", pieSectionTextColor: c.on, pieLegendTextSize: "13px",
    pieLegendTextColor: c.ink, pieStrokeColor: c.bg, pieStrokeWidth: "2px", pieOuterStrokeWidth: "0px", pieOpacity: "1",
    quadrant1Fill: c.box, quadrant2Fill: c.row, quadrant3Fill: c.group, quadrant4Fill: c.row, quadrant1TextFill: c.soft, quadrant2TextFill: c.soft,
    quadrant3TextFill: c.soft, quadrant4TextFill: c.soft, quadrantPointFill: c.line, quadrantPointTextFill: c.ink, quadrantXAxisTextFill: c.ink,
    quadrantYAxisTextFill: c.ink, quadrantTitleFill: c.ink, quadrantInternalBorderStrokeFill: c.rim, quadrantExternalBorderStrokeFill: c.edge,
    xyChart: {backgroundColor: c.bg, titleColor: c.ink, xAxisTitleColor: c.soft, xAxisLabelColor: c.soft, xAxisLineColor: c.edge,
      xAxisTickColor: c.edge, yAxisTitleColor: c.soft, yAxisLabelColor: c.soft, yAxisLineColor: c.edge, yAxisTickColor: c.edge,
      plotColorPalette: deep.slice(0, 6).join(",")},
  };
  for (let i = 0; i < 12; i++) {
    const t = c.tints[i % c.tints.length];
    Object.assign(v, {[`pie${i + 1}`]: t, [`cScale${i}`]: deep[i % deep.length], [`cScaleLabel${i}`]: c.on, [`cScaleInv${i}`]: c.edge, [`cScalePeer${i}`]: c.edge,
      [`fillType${i}`]: t});
    if (i < 8) Object.assign(v, {[`git${i}`]: c.tints[i], [`gitInv${i}`]: c.ink, [`gitBranchLabel${i}`]: c.on});
  }
  return {theme: "base", themeVariables: v, gantt: {useWidth: 720}, timeline: {useMaxWidth: true}};
}

// ------------------------------------------------------------------ drawing
const drawn = new Map(), asked = new Map(), waiting = [];
let worker = null, busy = null, count = 0;

// (a block being written: the drawing library is read in the meantime)
export const warmUp = () => { if (!worker) start(); };
function start() {
  worker = new Worker(new URL("./diagram-worker.js", import.meta.url), {type: "module"});
  worker.onmessage = (e) => { if (busy && e.data.id === busy.id) finish(e.data); };
  worker.onerror = () => finish({error: "the drawing library did not load"});
}
function finish(r) {
  const j = busy;
  busy = null;
  if (j) { clearTimeout(j.timer); j.done(r); }
  next();
}
function next() {
  if (busy || !waiting.length) return;
  busy = waiting.shift();
  warmUp();
  busy.timer = setTimeout(() => { worker.terminate(); worker = null; finish({error: "it took too long to draw"}); }, LONGEST_MS);
  worker.postMessage({id: busy.id, code: busy.code, config: configOf(busy.theme)});
}
function draw(code, theme) {
  const key = `${theme}\n${code}`;
  if (asked.has(key)) return asked.get(key);
  const p = new Promise((done) => { waiting.push({id: ++count, code, theme, done}); next(); }).then((r) => {
    asked.delete(key);
    if (r.svg) r.url = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(r.svg)}`;
    drawn.set(key, r);
    if (drawn.size > KEEP) drawn.delete(drawn.keys().next().value);
    return r;
  });
  asked.set(key, p);
  return p;
}

// ------------------------------------------------------------------ in the answer
const themeNow = () => document.documentElement.dataset.theme === "light" ? "light" : "dark";
const codeOf = (el) => el.querySelector("pre code").textContent;
const sources = new WeakMap();                          // a block's own code, as the model wrote it
let watching = false;

// the blocks of `el` not drawn yet (every repaint of an answer asks: md.js patchHtml)
export function drawDiagrams(el) {
  for (const b of el.querySelectorAll(".code--diagram:not([data-drawn])")) paint(b);
}
function paint(b) {
  const theme = themeNow(), code = sources.get(b) || codeOf(b), was = drawn.get(`${theme}\n${code}`);
  sources.set(b, code);
  b.dataset.drawn = theme;
  if (!watching) {                                      // (the theme changed: every drawing in the other colours)
    watching = true;
    new MutationObserver(() => {
      for (const x of document.querySelectorAll(`.code--diagram[data-drawn]:not([data-drawn="${themeNow()}"])`)) paint(x);
    }).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
  }
  if (was) { put(b, was, true); return; }
  if (!worker && !b.querySelector(".diagram")) b.classList.add("is-waiting");   // (a chat just opened: not its code first)
  draw(code, theme).then((r) => { if (b.dataset.drawn === theme) put(b, r); });
}
function put(b, r, now = false) {
  // (a chat that was at its end stays there when a drawing taller than its code comes in)
  const s = now ? null : b.closest(".chat__scroll"), end = s && s.scrollHeight - s.scrollTop - s.clientHeight < 8;
  show(b, r);
  if (end) s.scrollTop = s.scrollHeight;
}
function show(b, r) {
  b.classList.remove("is-waiting");
  let pane = b.querySelector(".diagram");
  if (r.error) {
    if (pane) return;                                   // (drawn before, in the other theme: that one stays)
    b.classList.add("is-source", "is-undrawn");
    pane = document.createElement("div");
    pane.className = "diagram-off";
    pane.innerHTML = `<span>This diagram can't be drawn.</span><button type="button" class="btn btn--sm" data-a="diagram-fix">Ask for it again</button>`;
    pane.title = r.error;
    pane.dataset.why = r.error;                         // (what the model is told: chat-view.js)
    b.append(pane);
    return;
  }
  if (r.fixed && codeOf(b) !== r.fixed) {
    b.querySelector("pre code").textContent = r.fixed;
    const g = b.querySelector(".code__gut");
    if (g) g.textContent = r.fixed.split("\n").map((_, i) => i + 1).join("\n");
  }
  const kind = nameOf(r.svg);
  if (!pane) {
    pane = document.createElement("button");
    pane.type = "button";
    pane.className = "diagram";
    pane.dataset.diagram = "open";
    pane.title = "Open it larger";
    b.querySelector(".code__body").before(pane);
  }
  pane.innerHTML = `<img src="${esc(r.url)}" width="${r.w}" height="${r.h}" alt="${esc(kind)}" style="min-width:${Math.min(r.w, Math.round(r.w * 0.55))}px"/>`;
  b.classList.add("is-drawn");
}
const NAMES = {flowchart: "Flowchart", sequence: "Sequence diagram", classDiagram: "Class diagram", stateDiagram: "State diagram",
  er: "Entity diagram", gantt: "Gantt chart", pie: "Pie chart", mindmap: "Mind map", timeline: "Timeline"};
const nameOf = (svg) => {
  const k = (/aria-roledescription="([^"]+)"/.exec(svg) || ["", ""])[1], t = /<title[^>]*>([^<]+)<\/title>/.exec(svg);
  return `${NAMES[k] || "Diagram"}${t ? `: ${t[1]}` : ""}`;
};

// ------------------------------------------------------------------ its buttons (md.js onCodeClick)
export function onDiagramClick(btn) {
  const b = btn.closest(".code--diagram"), r = drawn.get(`${b.dataset.drawn}\n${sources.get(b)}`);
  const what = btn.dataset.diagram;
  if (what === "source") {
    const on = b.classList.toggle("is-source"), label = on ? "Show the diagram" : "Show the code";
    btn.setAttribute("aria-pressed", String(on));
    btn.setAttribute("aria-label", label);
    btn.title = label;
  } else if (!r || !r.url) return;
  else if (what === "open") openViewer([{url: r.url, name: nameOf(r.svg), kind: "diagram", w: r.w}]);
  else if (what === "save") savePicture(r, b.dataset.drawn);
}
// as a PNG at twice its size, on the page's own ground: it opens anywhere
function savePicture(r, theme) {
  const img = new Image(), pad = 24, k = Math.min(2, 8000 / Math.max(r.w, r.h));
  const failed = () => toast("error", "The picture wasn't saved");
  img.onerror = failed;
  img.onload = () => {
    const c = document.createElement("canvas"), g = c.getContext("2d");
    c.width = Math.round((r.w + 2 * pad) * k);
    c.height = Math.round((r.h + 2 * pad) * k);
    g.fillStyle = (theme === "light" ? LIGHT : DARK).bg;
    g.fillRect(0, 0, c.width, c.height);
    g.drawImage(img, pad * k, pad * k, r.w * k, r.h * k);
    c.toBlob((blob) => { if (blob) download("mantissa-diagram.png", blob, "image/png"); else failed(); }, "image/png");
  };
  img.src = r.url;
}
export const diagramButtons = () => {
  const b = (what, icon, title) => `<button type="button" class="code__btn" data-diagram="${what}" aria-label="${title}" title="${title}">` +
    `<svg class="st-icon st-icon--sm" aria-hidden="true"><use href="${SPRITE}#i-${icon}"/></svg></button>`;
  return b("source", "code", "Show the code") + b("open", "maximize", "Open it larger") + b("save", "download", "Download as a picture");
};
