# Mantissa's text renderer

How an answer's text is drawn in Mantissa's page: paragraphs, headings, lists, quotes, tables, GitHub's alerts
(`> [!NOTE]`…), task lists (`- [ ]`), links and TeX (`$…$`, `$$…$$`, `\(…\)`, `\[…\]`) drawn as MathML,
with no math library. It is Lumo's (github.com/Rccrd12/Lumo, `windows/src/views`), MIT: see `lumo/LICENSE`.

- `lumo/` holds Lumo's files as they are in its repository (commit 4970ae4): `views/markdown.ts`, `math.ts`,
  `scan.ts`, `dom.ts`, `icons.ts`, `rich/callout.ts` and `core/checklists.ts`.
- `shims/` stand for the parts of Lumo's app those files import: its i18n (English only here), its Rust bridge
  (a link is a plain `<a target="_blank">`), and its cards (```lumo-…` blocks show as code; a task list is a list
  with ticks; an image line is a link, so the page loads nothing by itself).
- `build.mjs` bundles them into `serve/web/text.js`, making the few changes Mantissa needs to `markdown.ts` (code
  blocks drawn by `md.js`, copy buttons and links that work once the HTML is serialized), each one checked.
- `test/` holds Lumo's tests of the same code, run on the build (left out: the ones for Lumo's own cards and bridge).
- The page's styles are in `serve/web/text.css`; the math rules come from Lumo's `06-markdown.css`. The math font is
  Latin Modern Math (`serve/web/fonts/latinmodern-math.woff2`, Lumo's OTF in a WOFF2 wrapper, GUST Font License).

To take a newer Lumo: copy its files over the ones in `lumo/`, then

    npm i --no-save esbuild   # once, here
    node build.mjs
    node --test test/*.test.mjs

If Lumo changed a line `build.mjs` patches, the build stops and names it.
