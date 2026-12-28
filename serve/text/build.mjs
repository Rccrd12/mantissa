// Builds serve/web/text.js, Mantissa's text renderer, from Lumo's sources in
// vendor/ (copied as they are in Lumo's repo) and the shims that stand for the
// parts of Lumo's app they import. The few changes to markdown.ts are made
// here, each one checked, so a newer copy of Lumo's files drops in as it is.
//
//   npm i --no-save esbuild && node serve/text/build.mjs
import { build } from "esbuild";
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const shims = {
  "../core/bridge": "shims/bridge.ts",
  "../i18n/i18n": "shims/i18n.ts",
  "../../i18n/i18n": "shims/i18n.ts",
  "./rich/index": "shims/rich-index.ts",
  "./rich/image": "shims/rich-image.ts",
  "./image": "shims/rich-image.ts",
  "./diff-card": "shims/rich-diff.ts",
  "../../core/state": "shims/state.ts",
  "../../core/chats": "shims/chats.ts",
};

/** [what Lumo wrote, what Mantissa's build makes of it] in views/markdown.ts. */
const PATCHES = [
  // The cards' blocks are Mantissa's: ```mantissa-quiz (cards-note.js teaches it); Lumo's ```lumo-quiz still reads.
  ['[!lumo-(${RICH_KINDS', '[!(?:mantissa|lumo)-(${RICH_KINDS'],
  [']*lumo-(${RICH_KINDS', ']*(?:mantissa|lumo)-(${RICH_KINDS'],
  [')?lumo-cards(', ')?(?:mantissa|lumo)-cards('],
  ['lang: `lumo-${block.type}`', 'lang: `mantissa-${block.type}`'],
  ['|lumo-checklist/', '|(?:mantissa|lumo)-checklist/'],
  ['"lumo-graph", "text"', '"lumo-graph", "mantissa-graph", "text"'],
  // Fenced code goes to Mantissa's own block (shims/code.ts).
  ['import { renderMath } from "./math";',
   'import { renderMath } from "./math";\nimport { alignCell, codeBlockOf, narrowTables, tableAlign } from "../../shims/code";'],
  ['  | { kind: "code"; lang: string; code: string }', '  | { kind: "code"; lang: string; code: string; open?: boolean }'],
  ['else blocks.push({ kind: "code", lang, code: code.join("\\n") });',
   'else blocks.push({ kind: "code", lang, code: code.join("\\n"), ...(i >= lines.length ? { open: true } : {}) });'],
  ['return diff ?? h("div", { class: "md-pre" }',
   'return diff ?? codeBlockOf(block.lang, block.code, !block.open) ?? h("div", { class: "md-pre" }'],
  // A table keeps its columns' alignment (|---:|), and is drawn row by row only on a narrow screen (shims/code.ts).
  ['  | { kind: "table"; head: string[]; rows: string[][] }', '  | { kind: "table"; head: string[]; rows: string[][]; align?: string[] }'],
  ['      const head = tableCells(line);', '      const head = tableCells(line), align = tableAlign(lines[i + 1]);'],
  ['blocks.push({ kind: "table", head, rows });', 'blocks.push({ kind: "table", head, rows, ...(align ? { align } : {}) });'],
  ['if (width > WIDE_TABLE) {', 'if (width > WIDE_TABLE && narrowTables()) {'],
  ['(_, n) => cell(tag, cells[n] ?? ""))', '(_, n) => alignCell(cell(tag, cells[n] ?? ""), block.align?.[n]))'],
  // The page keeps the HTML, not the nodes: the copy button carries its text (md.js onCodeClick)...
  ['const btn = h("button", { class: cls, title: t(STRINGS.copy)', 'const btn = h("button", { class: cls, "data-copy": text, type: "button", title: t(STRINGS.copy)'],
  // ...and a link opens on its own, in a new tab.
  ['const a = h("a", { class: "md-link", href: url, title: url });',
   'const a = h("a", { class: "md-link", href: url, title: url, target: "_blank", rel: "noopener noreferrer" });'],
];

const vendor = {
  name: "vendor",
  setup(b) {
    b.onResolve({ filter: /^\.\.?\// }, (args) => {
      if (args.importer.startsWith(join(here, "vendor")) && shims[args.path]) return { path: join(here, shims[args.path]) };
      const p = resolve(args.resolveDir, args.path);
      return { path: /\.(?:[cm]?[jt]s|css)$/.test(p) ? p : `${p}.ts` };
    });
    // The plot's numbers, drawn on its canvas: a size up, as the cards' text in cards.css (Mantissa's chat is larger)
    b.onLoad({ filter: /vendor[\\/]views[\\/]rich[\\/]calc\.ts$/ }, (args) => {
      let src = readFileSync(args.path, "utf8");
      for (const [from, to] of [["g.font = `500 9.5px ${fontFamily(g)}`;", "g.font = `500 11px ${fontFamily(g)}`;"],
                                ["g.font = `500 10px ${fontFamily(g)}`;", "g.font = `500 11.5px ${fontFamily(g)}`;"]]) {
        if (!src.includes(from)) throw new Error(`calc.ts changed, patch no longer applies: ${from}`);
        src = src.split(from).join(to);
      }
      return { contents: src, loader: "ts" };
    });
    b.onLoad({ filter: /vendor[\\/]views[\\/]markdown\.ts$/ }, (args) => {
      let src = readFileSync(args.path, "utf8");
      for (const [from, to] of PATCHES) {
        if (src.split(from).length !== 2) throw new Error(`markdown.ts changed, patch no longer applies: ${from}`);
        src = src.replace(from, () => to);
      }
      return { contents: src, loader: "ts" };
    });
  },
};

const out = process.argv[2] ?? join(here, "..", "web", "text.js");
await build({
  entryPoints: [join(here, "entry.ts")],
  bundle: true,
  format: "esm",
  target: "es2020",
  outfile: out,
  plugins: [vendor],
  loader: { ".css": "empty" },   // (the cards' styles: cards.css, below)
  legalComments: "inline",
  banner: {
    js: "// Mantissa's text renderer: Markdown and TeX (as MathML). Built by serve/text/build.mjs: don't edit, rebuild.",
  },
  logLevel: "warning",
});
console.log(`wrote ${out}`);

// The cards' styles, Lumo's (vendor/views/rich/*.css) in Mantissa's colours: serve/web/cards.css. Lumo's island is dark
// and blue; the page has a light theme and a violet accent, so each colour Lumo writes becomes the page's token for
// the same role (white ink and its washes the page's ink, Lumo's blue the accent), each one checked.
const CSS = ["rich", "checklist", "steps", "cards", "calc", "quiz", "chart", "timeline"];
const pct = (a) => `${Math.round(parseFloat(a) * 1000) / 10}%`;
const mix = (v, a) => `color-mix(in srgb, var(${v}) ${pct(a)}, transparent)`;
const COLOURS = [
  [/rgba\(255, 255, 255, ([\d.]+)\)/g, (_, a) => mix("--st-ink", a)],
  [/rgba\(143, 199, 255, ([\d.]+)\)/g, (_, a) => mix("--rc-accent", a)],
  [/rgba\(52, 211, 153, ([\d.]+)\)/g, (_, a) => mix("--st-ok", a)],
  [/rgba\(255, 141, 151, ([\d.]+)\)/g, (_, a) => mix("--st-danger", a)],
  [/rgba\(245, 165, 36, ([\d.]+)\)/g, (_, a) => mix("--st-warn", a)],
  [/#8fc7ff\b/gi, "var(--rc-accent)"], [/#34d399\b/gi, "var(--st-ok)"], [/#f5a524\b/gi, "var(--st-warn)"],
  [/color: (#000|#0b1a2a);/g, "color: var(--st-accent-ink);"],
  [/#(e8e9ec|f1f2f4)\b/gi, "var(--st-ink)"], [/#(c9ccd2|d6d9de)\b/gi, "var(--st-ink-soft)"],
  [/#(b0b5be|9aa0aa|9398a1|8e939c)\b/gi, "var(--st-ink-muted)"],
  [/#(7d838e|6b7079|5f646d)\b/gi, "var(--mt-ink-faint, var(--st-ink-muted))"],
  [/#(0e0f11|0b0c0e)\b/gi, "var(--st-inset)"], [/#141518\b/gi, "var(--st-card)"],
  [/#(1a1b1f|1b1d21|23252a)\b/gi, "var(--st-fill)"], [/#2e3137\b/gi, "var(--st-fill-hover)"],
  [/#3f444c\b/gi, "var(--st-line-strong)"],
];
let css = "/* serve/web/cards.css - the cards in the answers: Lumo's (github.com/Rccrd12/Lumo, windows/src/views/rich, MIT), " +
  "in the page's colours.\n   Built by serve/text/build.mjs from serve/text/vendor/views/rich/*.css: don't edit, rebuild. */\n";
// rich.css: Mantissa's alerts keep the page's own look (text.css), so their rules stay out; the accent is the page's
// chart.css: the rows not under the pointer dimmed through a variable on their lane: with the rule ending in a bare `i`,
// every change of the page looked at each icon and dot of a long chat again
const CSS_PATCHES = {
  chart: [
    [".rc-brow:not(:hover) .rc-brow-lane i {\n  opacity: 0.35;", ".rc-brow:not(:hover) .rc-brow-lane {\n  --rc-lane: 0.35;"],
    ["border-radius: 2px 4px 4px 2px;\n  opacity: 0.9;", "border-radius: 2px 4px 4px 2px;\n  opacity: var(--rc-lane, 0.9);"],
  ],
  rich: [
    [".rc-card,\n.rc-callout {\n  content-visibility", ".rc-card {\n  content-visibility"],
    ["  --rc-accent: #8fc7ff;\n", "  --rc-accent: var(--st-accent);\n"],
    [/\/\* ── GitHub's alerts[\s\S]*$/, ".rc-title strong {\n  color: inherit;\n  font-weight: 800;\n}\n"],
  ],
};
for (const name of CSS) {
  let src = readFileSync(join(here, "vendor", "views", "rich", `${name}.css`), "utf8").replace(/\r\n/g, "\n");
  for (const [from, to] of CSS_PATCHES[name] || []) {
    const next = src.replace(from, to);
    if (next === src) throw new Error(`${name}.css changed, patch no longer applies: ${from}`);
    src = next;
  }
  for (const [from, to] of COLOURS) src = src.replace(from, to);
  // Lumo's island is small: its text a size up for the chat's column (a font's size, never a box's)
  src = src.replace(/(font(?:-size)?:[^;]*?)\b(\d+(?:\.\d+)?)px/g, (_, before, n) => `${before}${Math.round(n * 1.15 * 2) / 2}px`);
  css += `\n/* ---------------------------------------------------------------- ${name}.css */\n${src}`;
}
const cssOut = process.argv[3] ?? join(here, "..", "web", "cards.css");
writeFileSync(cssOut, css);
console.log(`wrote ${cssOut}`);
