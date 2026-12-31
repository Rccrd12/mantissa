// serve/web/benchmark-card.js - the benchmark's result as a picture, 1200 x 630 at twice its size: one second of the model.
// It is drawn here, on a canvas of the page: nothing leaves the PC.
import {ctxfmt, fmt, modelName} from "./lib.js";
import {LANES, boxOf, cpuShort, dayOf, field, fieldScale, gpuShort, lowBecause, marks, stripScale, track} from "./benchmark-core.js";

export const W = 1200, H = 630;
const COLOURS = {
  dark: {bg: "#141414", ink: "#ededed", muted: "#989898", accent: "#ff8a5b", read: "#6ea8dc", track: "#242424"},
  light: {bg: "#ffffff", ink: "#191919", muted: "#666666", accent: "#e8602f", read: "#2f7fc1", track: "#eeeeee"},
};
const POINT = (1.5).toLocaleString().charAt(1);
const FACE = 'Manrope, system-ui, "Segoe UI", sans-serif';

export async function drawCard(canvas, r, {theme = "dark", gpu = true, cpu = true, ram = true} = {}) {
  await Promise.all([500, 600].map((w) => document.fonts.load(`${w} 40px Manrope`))).catch(() => {});
  const c = COLOURS[theme], g = canvas.getContext("2d");
  canvas.width = W * 2;
  canvas.height = H * 2;
  g.setTransform(2, 0, 0, 2, 0, 0);
  g.fillStyle = c.bg;
  g.fillRect(0, 0, W, H);

  // a line of text; parts: [[text, colour], ...] side by side.  Its size goes down until it fits in `room`
  const put = (parts, x, y, {size, weight = 600, track: em = 0, align = "left", room = Infinity}) => {
    const list = typeof parts === "string" ? [[parts, c.ink]] : parts;
    let wide = 0;
    for (;;) {
      g.font = `${weight} ${size}px ${FACE}`;
      g.letterSpacing = `${em * size}px`;
      wide = list.reduce((a, [t]) => a + g.measureText(t).width, 0);
      if (wide <= room || size < 12) break;
      size *= 0.97;
    }
    let at = align === "right" ? x - wide - em * size : align === "center" ? x - wide / 2 : x;
    for (const [t, colour] of list) { g.fillStyle = colour; g.fillText(t, at, y); at += g.measureText(t).width; }
    return at;
  };
  const figure = (v, d) => {
    const s = fmt(v, d), k = d ? s.lastIndexOf(POINT) : -1;
    return k < 0 ? [[s, c.ink]] : [[s.slice(0, k), c.ink], [s[k], c.accent], [s.slice(k + 1), c.muted]];
  };
  const at = (x, y, w, h, scale, draw) => {
    const [bw, bh] = boxOf(scale);
    g.save();
    g.translate(x, y);
    g.scale(w / bw, h / bh);
    draw();
    g.restore();
  };
  const fill = (d, colour) => { g.fillStyle = colour; g.fill(new Path2D(d)); };
  const dots = (d, colour) => { g.strokeStyle = colour; g.lineWidth = 2.6; g.setLineDash([2, 2]); g.stroke(new Path2D(d)); g.setLineDash([]); };

  put(`One second of ${modelName(r.model)}`, 56, 85, {size: 38, track: -0.035, room: W - 112});
  put([[[r.quant, `${ctxfmt(r.context)} context`, gpu && r.gpu && `${gpuShort(r.gpu)}${r.gpu_gb ? ` ${fmt(r.gpu_gb)} GB` : ""}`,
         cpu && cpuShort(r.cpu), ram && r.ram_gb && `${fmt(r.ram_gb)} GB RAM`].filter(Boolean).join("  ·  "), c.muted]],
      56, 119, {size: 18, weight: 500, room: W - 112});

  // the two figures
  const head = (name, colour, y) => {
    g.fillStyle = colour;
    g.beginPath();
    g.roundRect(56, y - 8, 18, 4, 2);
    g.fill();
    const x = put(name, 84, y, {size: 18});
    put([["tokens a second", c.muted]], x + 6, y, {size: 18, weight: 500});
  };
  head("Writes", c.accent, 192);
  put(figure(r.writes, 1), 50, 334, {size: 144, track: -0.06, room: 384});
  head("Reads", c.read, 411);
  put(figure(r.reads, 0), 54, 489, {size: 76, track: -0.05, room: 372});

  // the marks
  const strip = stripScale(Math.max(...r.lanes.map((l) => l.tok_s))), dot = fieldScale(r.reads);
  r.lanes.forEach((l, i) => {
    const y = 175 + i * 52, name = (LANES.find((x) => x.id === l.id) || {name: l.id}).name;
    put(name, 472, y + 25, {size: 18});
    at(550, y, 520, 38, strip, () => {
      fill(track(strip), c.track);
      fill(marks(l.second, strip, 1), c.accent);
      fill(marks(l.second, strip, 0), c.ink);
    });
    put(fmt(l.tok_s), 1144, y + 29, {size: 27, track: -0.03, align: "right"});
  });
  at(550, 391, 520, 112, dot, () => { dots(field(dot.cols * dot.rows * dot.per, dot), c.track); dots(field(r.reads, dot), c.read); });

  // Mantissa's mark, what a mark is, the version and the day
  g.save();
  g.translate(56, 552);
  g.scale(34 / 32, 34 / 32);
  const box = (x, y, w, h, rad, colour, alpha = 1) => { g.globalAlpha = alpha; g.fillStyle = colour; g.beginPath(); g.roundRect(x, y, w, h, rad); g.fill(); g.globalAlpha = 1; };
  box(0, 0, 32, 32, 8, theme === "dark" ? "#232428" : "#17181b");
  box(5.5, 9, 3, 14, 1.5, "#ececee");
  g.fillStyle = "#ff8a5b";
  g.beginPath();
  g.arc(11.5, 21.1, 1.9, 0, 7);
  g.fill();
  box(14.5, 11, 3, 12, 1.5, "#ececee");
  box(19, 14, 3, 9, 1.5, "#ececee", 0.72);
  box(23.5, 17, 3, 6, 1.5, "#ececee", 0.45);
  g.restore();
  put("Mantissa", 102, 576, {size: 20});
  const low = lowBecause(r);
  put([[low ? low[0].toUpperCase() + low.slice(1) : strip.per > 1 ? `Every mark is ${strip.per} tokens` : "Every mark is a token", c.muted]],
      W / 2, 575, {size: 16, weight: 500, align: "center"});
  put([[`${r.version}, ${dayOf(r.at)}`, c.muted]], 1144, 575, {size: 16, weight: 500, align: "right"});
}
