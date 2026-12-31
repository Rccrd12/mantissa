// serve/web/benchmark-core.js - what the Benchmark page (benchmark.js) and its picture (benchmark-card.js) draw, worked out
// apart from the page (node runs it in the tests): one second as marks, the running round played back, the result in words.
import {ctxfmt, fmt, modelName} from "./lib.js";

export const LANES = [{id: "code", name: "Code", about: "a Python script"}, {id: "json", name: "JSON", about: "a list of books"},
                      {id: "chat", name: "Chat", about: "how a rainbow forms"}, {id: "story", name: "Story", about: "a night at sea"}];

// ------------------------------------------------------------------ one second as marks
// A strip is one second of writing: a column a token, or a few tokens where a second holds more than fit ({cols, per}).
// The field is one second of reading, row by row ({cols, rows, per}).  The least of them that holds `v` tokens.
const TOKENS = [1, 2, 5, 10, 20, 50, 100, 200, 500];
export function stripScale(v) {
  for (const per of TOKENS) for (const cols of per === 1 ? [40, 80, 120, 160, 200, 240] : [160, 200, 240]) if (cols * per >= v) return {cols, per};
  return {cols: 240, per: TOKENS[TOKENS.length - 1]};
}
export function fieldScale(v) {
  for (const per of TOKENS) {
    for (const [cols, rows] of per === 1 ? [[40, 4], [80, 8], [120, 13], [160, 17], [160, 20], [160, 25]] : [[160, 17], [160, 20], [160, 25]]) {
      if (cols * rows * per >= v) return {cols, rows, per};
    }
  }
  return {cols: 160, rows: 25, per: TOKENS[TOKENS.length - 1]};
}
export const STRIP_H = 28;
export const boxOf = (s) => [s.cols * 4 - 2, s.rows ? s.rows * 5 : STRIP_H];       // (an SVG's viewBox: a mark 2 wide every 4)
const NONE = "M0 0";
const bar = (i) => `M${i * 4} 0h2v${STRIP_H}h-2z`;
// the marks of `tokens` ("0" the model's own, "1" guessed ahead) of one kind, from column `from` on
export function marks(tokens, s, kind, from = 0) {
  let d = "";
  const n = Math.min(s.cols, Math.round(tokens.length / s.per));
  for (let i = from; i < n; i++) {
    let guessed = 0;
    const end = Math.min(tokens.length, (i + 1) * s.per);
    for (let k = i * s.per; k < end; k++) guessed += tokens[k] === "1";
    if ((guessed * 2 > end - i * s.per) === (kind === 1)) d += bar(i);
  }
  return d || NONE;
}
export const track = (s) => Array.from({length: s.cols}, (_, i) => bar(i)).join("");
// where the rounds before this one ended
export const notches = (speeds, s) => speeds.map((v) => bar(Math.max(0, Math.min(s.cols, Math.round(v / s.per)) - 1))).join("") || NONE;
// the first `n` tokens of the field, a dashed line a row
export function field(n, s) {
  let d = "", left = Math.round(Math.min(n / s.per, s.cols * s.rows));
  for (let r = 0; left > 0; r++, left -= s.cols) d += `M0 ${r * 5 + 2.5}H${Math.min(left, s.cols) * 4}`;
  return d || NONE;
}

// ------------------------------------------------------------------ the running round, played back
// The page looks five times a second and gets the round's last tokens with their times; it plays them a little late, so
// they come as evenly as they were written.  The strip fills for a second, then starts again over the one before.
const LATE_MS = 400;
export class Player {
  key = null; t = []; kinds = []; base = null; sec = -1; before = "";
  // key: the round; live: the server's {n, at, t, guessed} (at: how long ago its first token came)
  feed(key, live, now) {
    if (key !== this.key) {
      const last = this.second(this.sec, Infinity) || this.before;
      Object.assign(this, {key, t: [], kinds: [], base: null, sec: -1, before: last});
    }
    if (!live || !live.n) return;
    const from = live.n - live.t.length;
    live.t.forEach((t, i) => { this.t[from + i] = t; this.kinds[from + i] = live.guessed[i]; });
    this.base = this.base == null ? now - live.at : Math.min(this.base, now - live.at);   // (the quickest answer is the truest)
  }
  second(sec, upTo) {
    let out = "";
    if (sec < 0) return out;
    for (let i = this.t.length - 1; i >= 0; i--) {
      const t = this.t[i];
      if (t < sec * 1000) break;
      if (t < (sec + 1) * 1000 && t <= upTo) out = this.kinds[i] + out;
    }
    return out;
  }
  // {now: this second so far, before: the whole second before it}
  frame(now) {
    const at = this.base == null ? -1 : now - this.base - LATE_MS;
    if (at < 0) return {now: "", before: this.before};
    const sec = Math.floor(at / 1000);
    if (sec !== this.sec) {
      if (sec > 0) this.before = this.second(sec - 1, Infinity) || this.before;
      this.sec = sec;
    }
    return {now: this.second(sec, at), before: this.before};
  }
}
// the same for a reading round: how many tokens of this second, `v` a second, `ms` after it was sent
export function readFrame(ms, v, total) {
  const read = Math.min(total, Math.max(0, ms) * v / 1000), sec = Math.floor(read / v);
  return {now: read - sec * v, before: sec > 0 ? v : 0};
}

// ------------------------------------------------------------------ the result in words
export const gpuShort = (s) => String(s || "").replace(/NVIDIA |GeForce /g, "").replace(/ (Laptop )?GPU\b/g, (_, l) => (l ? " Laptop" : ""));
export const cpuShort = (s) => String(s || "").replace(/\((R|TM)\)/gi, "").replace(/\s+@.*$/, "").replace(/\s+\d+-Core.*$/i, "")
  .replace(/\b(CPU|Processor)\b/g, "").replace(/^\s*(Intel|AMD)\s+/, "").replace(/\s+/g, " ").trim();
export const SETUP = {default: "Default", tuned: "Tuned for this PC", turbo: "Turbo", custom: "Changed by hand"};
const temperature = (r) => (r.temperature == null ? "" : `temperature ${fmt(r.temperature, Number.isInteger(+r.temperature) ? 0 : +(+r.temperature).toFixed(1) === +r.temperature ? 1 : 2)}`);
export const settingsOf = (r) => [SETUP[r.settings], `${ctxfmt(r.context)} context`, temperature(r)].filter(Boolean).join(", ");
export const secs = (ms) => ms / 1000;
export const dayOf = (at) => new Date(at * 1000).toLocaleDateString("en-GB", {day: "numeric", month: "short", year: "numeric"});
export const lowBecause = (r) => (r.gpu_shared ? "another app was using the GPU" : r.on_battery ? "the PC was on battery" : "");
export const drafterOf = (names) => (names || []).join(" and ");
const cap = (s) => s && s[0].toUpperCase() + s.slice(1);

export function resultText(r) {
  const speeds = r.lanes.map((l) => `${l.id === "json" ? "JSON" : l.id} ${fmt(l.tok_s)}`).join(", ");
  const w = `${fmt(r.writes, 1)} tok/s`, d = `${fmt(r.reads)} tok/s`, wide = Math.max(w.length, d.length);
  return [
    `Mantissa ${r.version} benchmark, ${dayOf(r.at)}`,
    [modelName(r.model), r.quant, r.engine && `on ${r.engine}`].filter(Boolean).join(", "),
    [r.gpu && `${gpuShort(r.gpu)}${r.gpu_gb ? ` ${fmt(r.gpu_gb)} GB` : ""}`, cpuShort(r.cpu), r.ram_gb && `${fmt(r.ram_gb)} GB RAM`].filter(Boolean).join(", "),
    settingsOf(r).replace(/^Default,/, "Default settings,"),
    lowBecause(r) ? `${cap(lowBecause(r))}, so these may be low` : null,
    "",
    `Writes  ${w.padEnd(wide)}  ${speeds}`,
    `Reads   ${d.padEnd(wide)}  ${fmt(r.read_tokens)} tokens`,
    `First word  ${fmt(secs(r.first_ms), 1)} s after a question, ${fmt(secs(r.first_doc_ms), 1)} s after a document`,
  ].filter((x) => x || x === "").join("\n");
}
