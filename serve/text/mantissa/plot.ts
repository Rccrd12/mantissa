// Mantissa's own plot card, for a ```mantissa-plot block: Lumo reads the block and works out the curves
// (lumo/views/rich/calc.ts parsePlot, tracePlot, notablePoints), this file draws them in the page's own look, the
// Monitor's: an SVG in the page's colours and fonts, sharp at any size and in both themes, the first curve's area in
// a soft wash of the accent, the axes' numbers in the mono face, the reading under the pointer in a small pill, and
// each input a slider. A plot with shaded regions or equal axes (a circle) is Lumo's card (shims/rich-index.ts).
import { h } from "../lumo/views/dom";
import { notablePoints, roundStep, texName, tracePlot, type Plot, type NotablePoint } from "../lumo/views/rich/calc";
import { remember, type RichContext } from "../lumo/views/rich/index";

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

  let width = 0;
  let points: NotablePoint[] = [];
  const draw = () => {
    if (width <= 0) return;
    const H = heightFor(width);
    const W = width;
    const pw = W - PAD.left - PAD.right, ph = H - PAD.top - PAD.bottom;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("width", String(W));
    svg.setAttribute("height", String(H));
    const [x0, x1] = plot.x, [y0, y1] = plot.y;
    const X = (x: number) => PAD.left + ((x - x0) / (x1 - x0)) * pw;
    const Y = (y: number) => PAD.top + ph - ((y - y0) / (y1 - y0)) * ph;
    const parts: SVGElement[] = [];

    // the grid: a line at each round number, the axes a tone stronger; the numbers in the mono face
    const xs = roundStep((x1 - x0) / Math.max(1, pw / 72)), ys = roundStep((y1 - y0) / Math.max(1, ph / 56));
    const grid = el("g", { class: "mt-plot__grid" });
    for (const t of ticks(y0, y1, ys)) {
      grid.append(el("line", { x1: PAD.left, x2: W - PAD.right, y1: Y(t), y2: Y(t), class: Math.abs(t) < ys / 2 ? "is-axis" : "" }));
      const label = el("text", { x: PAD.left - 10, y: Y(t), class: "mt-plot__ny" });
      label.textContent = num(t, ys);
      grid.append(label);
    }
    for (const t of ticks(x0, x1, xs)) {
      if (Math.abs(t) < xs / 2) grid.append(el("line", { x1: X(t), x2: X(t), y1: PAD.top, y2: PAD.top + ph, class: "is-axis" }));
      const label = el("text", { x: X(t), y: H - 7, class: "mt-plot__nx" });
      label.textContent = num(t, xs);
      grid.append(label);
    }
    parts.push(grid);

    // the curves, clipped to the plane; the first one's area in a wash of its colour, down to the x axis
    const clip = `mt-clip-${Math.random().toString(36).slice(2, 8)}`;
    const defs = el("defs");
    const cp = el("clipPath", { id: clip });
    cp.append(el("rect", { x: PAD.left, y: PAD.top - 2, width: pw, height: ph + 4 }));
    defs.append(cp);
    const grad = `${clip}-g`;
    const lg = el("linearGradient", { id: grad, x1: 0, y1: 0, x2: 0, y2: 1 });
    lg.append(el("stop", { offset: "0", class: "mt-plot__wash-top" }), el("stop", { offset: "1", class: "mt-plot__wash-end" }));
    defs.append(lg);
    parts.push(defs);
    const traces = tracePlot(plot, values, pw, ph, plot);
    const base = Math.max(PAD.top, Math.min(PAD.top + ph, Y(Math.max(y0, Math.min(y1, 0)))));
    const curves = el("g", { "clip-path": `url(#${clip})` });
    traces.forEach((pieces, c) => {
      for (const piece of pieces) {
        if (piece.length < 2) continue;
        const d = piece.map(([px, py], i) => `${i ? "L" : "M"}${(PAD.left + px).toFixed(1)},${(PAD.top + py).toFixed(1)}`).join("");
        if (c === 0 && plot.curves.length === 1) {
          const first = PAD.left + piece[0][0], last = PAD.left + piece[piece.length - 1][0];
          curves.append(el("path", { d: `${d}L${last.toFixed(1)},${base}L${first.toFixed(1)},${base}Z`, fill: `url(#${grad})`, class: "mt-plot__area" }));
        }
        curves.append(el("path", { d, class: `mt-plot__line mt-plot__c${c % COLOURS}` }));
      }
    });
    parts.push(curves);

    // the notable points: small rings on the curve; their name and place under the pointer
    points = notablePoints(plot, values, plot);
    const dots = el("g", { class: "mt-plot__dots" });
    for (const p of points) {
      if (p.y < y0 || p.y > y1) continue;
      dots.append(el("circle", { cx: X(p.x), cy: Y(p.y), r: 3.5, class: `mt-plot__dot mt-plot__c${p.curve % COLOURS}` }));
    }
    parts.push(dots);

    // the reading under the pointer: a hairline, the curves' dots there
    const cursor = el("g", { class: "mt-plot__cursor" });
    cursor.setAttribute("visibility", "hidden");
    parts.push(cursor);
    svg.replaceChildren(...parts);

    svg.onpointermove = (e) => {
      const r = svg.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * W, py = ((e.clientY - r.top) / r.height) * H;
      if (px < PAD.left || px > W - PAD.right) return hide();
      const x = x0 + ((px - PAD.left) / pw) * (x1 - x0);
      // close to a notable point: that point, named
      const near = points.find((p) => Math.hypot(X(p.x) - px, Y(p.y) - py) < 10);
      cursor.replaceChildren(el("line", { x1: near ? X(near.x) : px, x2: near ? X(near.x) : px, y1: PAD.top, y2: PAD.top + ph, class: "mt-plot__hair" }));
      const rows: string[] = [];
      if (near) {
        cursor.append(el("circle", { cx: X(near.x), cy: Y(near.y), r: 5, class: `mt-plot__on mt-plot__c${near.curve % COLOURS}` }));
        rows.push(`<b>${KIND[near.kind]}</b> ${num(near.x, xs / 100)}, ${num(near.y, ys / 100)}`);
      } else {
        rows.push(`<b>x</b> ${num(x, xs / 100)}`);
        const scope: Record<string, number> = { ...values, x };
        plot.curves.forEach((c, i) => {
          let y = NaN;
          try { y = c.expr.evaluate(scope); } catch { /* no value */ }
          if (!Number.isFinite(y)) return;
          if (y >= y0 && y <= y1) cursor.append(el("circle", { cx: px, cy: Y(y), r: 4.5, class: `mt-plot__on mt-plot__c${i % COLOURS}` }));
          rows.push(`<i class="mt-plot__c${i % COLOURS}"></i>${plot.curves.length > 1 ? "" : "<b>y</b> "}${num(y, ys / 100)}`);
        });
      }
      cursor.setAttribute("visibility", "visible");
      pill.innerHTML = rows.join("<span class=\"mt-plot__sep\"></span>");
      pill.hidden = false;
      const at = near ? X(near.x) : px;
      const left = (at / W) * r.width;
      pill.style.left = `${Math.max(4, Math.min(r.width - pill.offsetWidth - 4, left - pill.offsetWidth / 2))}px`;
    };
    svg.onpointerleave = hide;
  };
  const hide = () => {
    pill.hidden = true;
    const c = svg.querySelector(".mt-plot__cursor");
    if (c) c.setAttribute("visibility", "hidden");
  };
  draws.push(draw);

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
