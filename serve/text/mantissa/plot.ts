// Mantissa's own plot card, for a ```mantissa-plot block: Lumo reads the block and works out the curves
// (vendor/views/rich/calc.ts parsePlot, tracePlot, notablePoints), this file draws them in the page's own look, the
// Monitor's: an SVG in the page's colours and fonts, sharp at any size and in both themes, a grid both ways, the
// axes' numbers in the mono face, the reading under the pointer in a small pill, and
// each input a slider, the regions shaded in their colours; a drag moves the plane, Ctrl and the wheel, a pinch, a
// double click or its buttons zoom it.
import { h } from "../vendor/views/dom";
import { equalView, notablePoints, regionShape, roundStep, texName, tracePlot, type Plot, type NotablePoint, type View } from "../vendor/views/rich/calc";
import { remember, type RichContext } from "../vendor/views/rich/index";

const NS = "http://www.w3.org/2000/svg";
/** The curves' colours: the page's tokens, the accent first (mt-plot__c0…c5 in text.css). */
const COLOURS = 6;
/** The plot's height for its width: the chat's column is wide, so a plot has room to breathe (about 350 px there). */
const heightFor = (w: number) => Math.round(Math.max(220, Math.min(400, w * 0.46)));
/** Room for the numbers: under the x axis, and left of the plane for y's. */
const PAD = { top: 12, right: 14, bottom: 26, left: 44 };
const KIND = { zero: "Zero", max: "Maximum", min: "Minimum", cross: "Intersection" } as const;

function el<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number> = {}): SVGElementTagNameMap[K] {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
}

const numberFormat = new Intl.NumberFormat("en", { maximumFractionDigits: 6 });
/** A number with as many decimals as `step` needs. */
function num(v: number, step: number): string {
  const decimals = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
  const r = Math.round(v / step) * step || 0;
  const a = Math.abs(r);
  if (a !== 0 && (a >= 1e6 || a < 1e-4)) return r.toExponential(2).replace("e+", "e");
  return new Intl.NumberFormat("en", { maximumFractionDigits: decimals }).format(r).replace("-", "−");
}
const ticks = (lo: number, hi: number, step: number) => {
  const out: number[] = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-9 && out.length < 60; k++) out.push(k * step);
  return out;
};
/** How a curve's formula reads in its legend: sin(x)^2, 2·x. */
const plain = (s: string) => s.replace(/\*\*/g, "^").replace(/\s*\*\s*/g, "·").replace(/\bpi\b/g, "π");

/** The plot's card. `key`: its block's identity, so its sliders keep their places across redraws. */
export function renderMantissaPlot(plot: Plot, ctx: RichContext, key: string): HTMLElement {
  const values = remember<Record<string, number>>(`${key}#values`, () => Object.fromEntries(plot.inputs.map((i) => [i.name, i.value])));
  const card = h("div", { class: "rc-card mt-plot", role: "group", "aria-label": plot.title || "Plot" });

  // The top line: the title, and the formula on the right unless the title is the formula itself.
  const head = h("div", { class: "mt-plot__head" });
  const title = h("div", { class: "mt-plot__title" });
  const titleIsTex = /^\$[^$]+\$$/.test(plot.title.trim());
  if (plot.title) ctx.inline(title, plot.title);
  else if (plot.formula) title.append(ctx.math(plot.formula, false));
  head.append(title);
  if (plot.formula && plot.title && !titleIsTex) head.append(h("div", { class: "mt-plot__tex" }, ctx.math(plot.formula, false)));
  card.append(head);

  const box = h("div", { class: "mt-plot__box" });
  const svg = el("svg", { class: "mt-plot__svg", role: "img", "aria-label": plot.curves.map((c) => `y = ${c.source}`).join("; ") });
  const pill = h("div", { class: "mt-plot__pill", "aria-hidden": "true" });
  pill.hidden = true;
  box.append(svg, pill);
  card.append(box);

  if (plot.curves.length > 1) {
    card.append(h("div", { class: "mt-plot__legend" },
      ...plot.curves.map((c, i) => h("span", { class: `mt-plot__key mt-plot__c${i % COLOURS}` }, h("i"), h("span", { text: `y = ${plain(c.source)}` })))));
  }

  // The sliders, a row each: the symbol and its name, the value, the track.
  const draws: (() => void)[] = [];
  if (plot.inputs.length) {
    const rows = h("div", { class: "mt-plot__inputs" });
    for (const input of plot.inputs) {
      const value = h("span", { class: "mt-plot__val" });
      const show = () => (value.textContent = `${num(values[input.name], input.step)}${input.unit ? ` ${input.unit}` : ""}`);
      const range = h("input", { type: "range", class: "mt-plot__range", min: input.min, max: input.max, step: input.step,
                                 "aria-label": input.label || input.name }) as HTMLInputElement;
      range.value = String(values[input.name]);
      const fill = () => range.style.setProperty("--p", `${(100 * (values[input.name] - input.min)) / (input.max - input.min || 1)}%`);
      range.addEventListener("input", () => {
        values[input.name] = Number(range.value);
        show();
        fill();
        for (const d of draws) d();
      });
      show();
      fill();
      const name = h("span", { class: "mt-plot__name" }, ctx.math(texName(input.name), false));
      if (input.label) name.append(h("span", { text: input.label }));
      rows.append(h("label", { class: "mt-plot__input" }, h("span", { class: "mt-plot__top" }, name, value), range));
    }
    card.append(rows);
  }

  // Where the plane was moved or zoomed to, kept by the block across redraws; null: its own frame.
  const kept = remember<{ view: View | null }>(`${key}#view`, () => ({ view: null }));
  // The tools in the top corner: back to the frame (once moved), zoom in, zoom out; and the hint for the wheel.
  const button = (label: string, path: string, on: () => void) => {
    const b = h("button", { type: "button", class: "mt-plot__tool", title: label, "aria-label": label }) as HTMLButtonElement;
    const icon = el("svg", { viewBox: "0 0 24 24", width: 14, height: 14, "aria-hidden": "true" });
    icon.append(el("path", { d: path }));
    b.append(icon);
    b.addEventListener("click", (e) => { e.stopPropagation(); on(); });
    return b;
  };
  const reset = button("Back to the start", "M4 12a8 8 0 1 0 2.4-5.7M4 4v4.5h4.5", () => setView(null));
  const tools = h("div", { class: "mt-plot__tools" }, reset,
    button("Zoom in", "M12 5v14M5 12h14", () => zoomAt(1 / 1.5)),
    button("Zoom out", "M5 12h14", () => zoomAt(1.5)));
  const hint = h("div", { class: "mt-plot__hint", text: "Ctrl + scroll to zoom · drag to move" });
  hint.hidden = true;
  box.append(tools, hint);

  let width = 0;
  let points: NotablePoint[] = [];
  // the drawing's geometry, for the pointer: the size, the plane's box and the view
  let geo = { W: 0, H: 0, pw: 0, ph: 0, xs: 1, ys: 1, view: { x: plot.x, y: plot.y } as View };
  const base = (pw: number, ph: number): View => (plot.equal ? equalView({ x: plot.x, y: plot.y }, pw, ph) : { x: plot.x, y: plot.y });
  const X = (x: number) => PAD.left + ((x - geo.view.x[0]) / (geo.view.x[1] - geo.view.x[0])) * geo.pw;
  const Y = (y: number) => PAD.top + geo.ph - ((y - geo.view.y[0]) / (geo.view.y[1] - geo.view.y[0])) * geo.ph;

  const draw = () => {
    if (width <= 0) return;
    const W = width, H = heightFor(width);
    const pw = W - PAD.left - PAD.right, ph = H - PAD.top - PAD.bottom;
    const view = kept.view ?? base(pw, ph);
    const [x0, x1] = view.x, [y0, y1] = view.y;
    const xs = roundStep((x1 - x0) / Math.max(1, pw / 72)), ys = roundStep((y1 - y0) / Math.max(1, ph / 56));
    geo = { W, H, pw, ph, xs, ys, view };
    reset.hidden = kept.view === null;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("width", String(W));
    svg.setAttribute("height", String(H));
    const parts: SVGElement[] = [];

    // the grid both ways: a line at each round number, the axes a tone stronger; the numbers in the mono face
    const grid = el("g", { class: "mt-plot__grid" });
    for (const t of ticks(y0, y1, ys)) {
      grid.append(el("line", { x1: PAD.left, x2: W - PAD.right, y1: Y(t), y2: Y(t), class: Math.abs(t) < ys / 2 ? "is-axis" : "" }));
      const label = el("text", { x: PAD.left - 10, y: Y(t), class: "mt-plot__ny" });
      label.textContent = num(t, ys);
      grid.append(label);
    }
    for (const t of ticks(x0, x1, xs)) {
      grid.append(el("line", { x1: X(t), x2: X(t), y1: PAD.top, y2: PAD.top + ph, class: Math.abs(t) < xs / 2 ? "is-axis" : "" }));
      const label = el("text", { x: X(t), y: H - 7, class: "mt-plot__nx" });
      label.textContent = num(t, xs);
      grid.append(label);
    }
    parts.push(grid);

    // the regions and the curves, clipped to the plane (no area under a curve: a shaded area means a region)
    const clip = `mt-clip-${Math.random().toString(36).slice(2, 8)}`;
    const defs = el("defs");
    const cp = el("clipPath", { id: clip });
    cp.append(el("rect", { x: PAD.left, y: PAD.top - 2, width: pw, height: ph + 4 }));
    defs.append(cp);
    parts.push(defs);
    const plane = el("g", { "clip-path": `url(#${clip})` });
    plot.regions.forEach((region, r) => {
      const shape = regionShape(region, { ...values }, view, pw, ph);
      const at = (x: number, y: number) => `${(PAD.left + x).toFixed(1)},${(PAD.top + y).toFixed(1)}`;
      const fill = shape.fill.map((poly) => {
        let d = `M${at(poly[0], poly[1])}`;
        for (let k = 2; k < poly.length; k += 2) d += `L${at(poly[k], poly[k + 1])}`;
        return `${d}Z`;
      }).join("");
      const edge = shape.edge.map(([a, b, c, e]) => `M${at(a, b)}L${at(c, e)}`).join("");
      const cls = `mt-plot__c${(plot.curves.length + r) % COLOURS}`;
      if (fill) plane.append(el("path", { d: fill, class: `mt-plot__region ${cls}` }));
      if (edge) plane.append(el("path", { d: edge, class: `mt-plot__edge ${cls}` }));
    });
    tracePlot(plot, values, pw, ph, view).forEach((pieces, c) => {
      for (const piece of pieces) {
        if (piece.length < 2) continue;
        const d = piece.map(([px, py], i) => `${i ? "L" : "M"}${(PAD.left + px).toFixed(1)},${(PAD.top + py).toFixed(1)}`).join("");
        plane.append(el("path", { d, class: `mt-plot__line mt-plot__c${c % COLOURS}` }));
      }
    });
    parts.push(plane);

    // the notable points: small rings on the curve; their name and place under the pointer
    points = notablePoints(plot, values, view);
    const dots = el("g", { class: "mt-plot__dots" });
    for (const p of points) {
      if (p.y < y0 || p.y > y1) continue;
      dots.append(el("circle", { cx: X(p.x), cy: Y(p.y), r: 3.5, class: `mt-plot__dot mt-plot__c${p.curve % COLOURS}` }));
    }
    parts.push(dots);
    parts.push(el("g", { class: "mt-plot__cursor", visibility: "hidden" }));
    svg.replaceChildren(...parts);
  };
  // at most one drawing a frame, however fast the pointer or the wheel goes
  let queued = 0;
  const redraw = () => {
    if (queued) return;
    queued = requestAnimationFrame(() => { queued = 0; draw(); });
  };
  draws.push(redraw);
  const setView = (v: View | null) => {
    kept.view = v;
    hide();
    redraw();
  };

  // The pointer over the plane: where it is, in the drawing's units and on the plane.
  const local = (e: { clientX: number; clientY: number }) => {
    const r = svg.getBoundingClientRect();
    return { r, px: ((e.clientX - r.left) / r.width) * geo.W, py: ((e.clientY - r.top) / r.height) * geo.H };
  };
  /** Zooms by `f` (below 1: in) around the point at fx, fy of the plane (0..1 from its left and its top). */
  const zoomAt = (f: number, fx = 0.5, fy = 0.5) => {
    const v = geo.view;
    const ax = v.x[0] + fx * (v.x[1] - v.x[0]), ay = v.y[1] - fy * (v.y[1] - v.y[0]);
    const span = Math.max(1e-9, (v.x[1] - v.x[0]) * f), spanY = Math.max(1e-9, (v.y[1] - v.y[0]) * f);
    if (span > 1e7 || spanY > 1e7) return;
    setView({ x: [ax - fx * span, ax + (1 - fx) * span], y: [ay - (1 - fy) * spanY, ay + fy * spanY] });
  };
  const inPlane = (px: number, py: number) => px >= PAD.left && px <= geo.W - PAD.right && py >= PAD.top && py <= PAD.top + geo.ph;

  // a drag moves the plane
  let drag: { x: number; y: number; view: View; id: number } | null = null;
  svg.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    const { px, py } = local(e);
    if (!inPlane(px, py)) return;
    drag = { x: px, y: py, view: geo.view, id: e.pointerId };
    svg.setPointerCapture?.(e.pointerId);
    box.classList.add("is-dragging");
    hide();
  });
  const end = () => {
    drag = null;
    box.classList.remove("is-dragging");
  };
  svg.addEventListener("pointerup", end);
  svg.addEventListener("pointercancel", end);
  svg.addEventListener("pointermove", (e) => {
    const { r, px, py } = local(e);
    if (drag) {
      const v = drag.view;
      const dx = ((px - drag.x) / geo.pw) * (v.x[1] - v.x[0]), dy = ((py - drag.y) / geo.ph) * (v.y[1] - v.y[0]);
      setView({ x: [v.x[0] - dx, v.x[1] - dx], y: [v.y[0] + dy, v.y[1] + dy] });
      return;
    }
    if (!inPlane(px, py)) return hide();
    reading(r, px, py);
  });
  svg.addEventListener("pointerleave", () => { if (!drag) hide(); });
  // a double click zooms in where it is
  svg.addEventListener("dblclick", (e) => {
    const { px, py } = local(e);
    if (inPlane(px, py)) zoomAt(1 / 2, (px - PAD.left) / geo.pw, (py - PAD.top) / geo.ph);
  });
  // Ctrl and the wheel (a pinch on a touchpad) zoom where the pointer is; the wheel alone scrolls the chat, and says so
  let hintTimer: ReturnType<typeof setTimeout> | undefined;
  svg.addEventListener("wheel", (e) => {
    const { px, py } = local(e);
    if (!inPlane(px, py)) return;
    if (!(e.ctrlKey || e.metaKey)) {
      hint.hidden = false;
      clearTimeout(hintTimer);
      hintTimer = setTimeout(() => (hint.hidden = true), 1400);
      return;
    }
    e.preventDefault();
    hint.hidden = true;
    zoomAt(Math.exp(Math.max(-1, Math.min(1, e.deltaY * (e.deltaMode ? 0.05 : 0.002)))), (px - PAD.left) / geo.pw, (py - PAD.top) / geo.ph);
  }, { passive: false });
  // the keyboard, once the plane has it: arrows move it, + and - zoom, 0 goes back
  svg.setAttribute("tabindex", "0");
  svg.addEventListener("keydown", (e) => {
    const v = geo.view, sx = (v.x[1] - v.x[0]) / 10, sy = (v.y[1] - v.y[0]) / 10;
    const move: Record<string, [number, number]> = { ArrowLeft: [-sx, 0], ArrowRight: [sx, 0], ArrowUp: [0, sy], ArrowDown: [0, -sy] };
    if (move[e.key]) setView({ x: [v.x[0] + move[e.key][0], v.x[1] + move[e.key][0]], y: [v.y[0] + move[e.key][1], v.y[1] + move[e.key][1]] });
    else if (e.key === "+" || e.key === "=") zoomAt(1 / 1.5);
    else if (e.key === "-") zoomAt(1.5);
    else if (e.key === "0") setView(null);
    else return;
    e.preventDefault();
  });

  // the reading under the pointer: a hairline and the curves' dots there, the values in a pill beside the point read
  const reading = (r: DOMRect, px: number, py: number) => {
    const cursor = svg.querySelector(".mt-plot__cursor");
    if (!cursor) return;
    const { view, ph, xs, ys } = geo;
    const x = view.x[0] + ((px - PAD.left) / geo.pw) * (view.x[1] - view.x[0]);
    const near = points.find((p) => Math.hypot(X(p.x) - px, Y(p.y) - py) < 10);
    cursor.replaceChildren(el("line", { x1: near ? X(near.x) : px, x2: near ? X(near.x) : px, y1: PAD.top, y2: PAD.top + ph, class: "mt-plot__hair" }));
    const rows: string[] = [];
    let at = py;                                       // (the height the pill goes by: the point read, else the pointer)
    if (near) {
      at = Y(near.y);
      cursor.append(el("circle", { cx: X(near.x), cy: Y(near.y), r: 5, class: `mt-plot__on mt-plot__c${near.curve % COLOURS}` }));
      rows.push(`<b>${KIND[near.kind]}</b> ${num(near.x, xs / 100)}, ${num(near.y, ys / 100)}`);
    } else {
      rows.push(`<b>x</b> ${num(x, xs / 100)}`);
      const scope: Record<string, number> = { ...values, x };
      plot.curves.forEach((c, i) => {
        let y = NaN;
        try { y = c.expr.evaluate(scope); } catch { /* no value */ }
        if (!Number.isFinite(y)) return;
        if (y >= view.y[0] && y <= view.y[1]) {
          cursor.append(el("circle", { cx: px, cy: Y(y), r: 4.5, class: `mt-plot__on mt-plot__c${i % COLOURS}` }));
          if (rows.length === 1) at = Y(y);           // (the first curve shown)
        }
        rows.push(`<i class="mt-plot__c${i % COLOURS}"></i>${plot.curves.length > 1 ? "" : "<b>y</b> "}${num(y, ys / 100)}`);
      });
    }
    cursor.setAttribute("visibility", "visible");
    pill.innerHTML = rows.join("<span class=\"mt-plot__sep\"></span>");
    pill.hidden = false;
    const left = ((near ? X(near.x) : px) / geo.W) * r.width;
    pill.style.left = `${Math.max(4, Math.min(r.width - pill.offsetWidth - 4, left - pill.offsetWidth / 2))}px`;
    // above the point, or below it where the top of the chart leaves no room
    const y = (at / geo.H) * r.height, tall = pill.offsetHeight;
    pill.style.top = `${y - tall - 14 >= 0 ? y - tall - 14 : Math.min(r.height - tall, y + 14)}px`;
  };
  const hide = () => {
    pill.hidden = true;
    const c = svg.querySelector(".mt-plot__cursor");
    if (c) c.setAttribute("visibility", "hidden");
  };

  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver((entries) => {
      const w = Math.floor(entries[0].contentRect.width);
      if (w > 0 && w !== width) {
        width = w;
        draw();
      }
    }).observe(box);
  }
  return card;
}
