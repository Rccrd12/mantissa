# Mantissa's text renderer

How an answer's text is drawn in Mantissa's page: paragraphs, headings, lists, quotes, tables, GitHub's alerts
(`> [!NOTE]`…), task lists (`- [ ]`), links and TeX (`$…$`, `$$…$$`, `\(…\)`, `\[…\]`) drawn as MathML,
with no math library. It is Lumo's (github.com/Rccrd12/Lumo, `windows/src/views`), MIT: see `vendor/LICENSE`.

- `vendor/` holds Lumo's files as they are in its repository (`views/markdown.ts`, `math.ts`, `scan.ts`, `dom.ts` and
  `icons.ts` from commit 4970ae4; the cards in `views/rich/` with `core/checklists.ts`, `expr.ts` and `clip.ts` from
  commit 4844ca0).
- `shims/` stand for the parts of Lumo's app those files import: its i18n (English only here), its Rust bridge
  (a link is a plain `<a target="_blank">`), its app state and saved chats, and `rich-index.ts`, which puts Lumo's
  cards in the page. The page keeps an answer's HTML, not its nodes, and a card lives by its listeners: so a
  ```mantissa-…` block (Lumo's ```lumo-…` names read too) or a task list is an empty slot in the HTML, and `hydrateCards` (md.js, after each paint) puts the
  live card in it; `md.js` keeps a live card while its slot stays the same. A plot of curves is drawn by Mantissa's own
  `mantissa/plot.ts` (an SVG in the page's look), with Lumo reading the block and working out the curves. A block no card reads is still its code;
  a ```diff` block is a code block, and an image line a link, so the page loads nothing by itself. A checklist's ticks
  stay while the page is open. The model learns the cards from `serve/web/cards-note.js`, in the chat's system message.
- `build.mjs` bundles them into `serve/web/text.js`, making the few changes Mantissa needs to `markdown.ts` (code
  blocks drawn by `md.js`, copy buttons and links that work once the HTML is serialized), each one checked.
- `test/` holds Lumo's tests of the same code, run on the build (left out: the ones for Lumo's bridge; a card shows as its slot there).
- `build.mjs` also writes `serve/web/cards.css`: the cards' styles, Lumo's, in the page's colours (each colour Lumo
  writes becomes the page's token for the same role, each one checked), without its alerts, which keep the page's look.
- The page's styles are in `serve/web/text.css`; the math rules come from Lumo's `06-markdown.css`. The math font is
  Latin Modern Math (`serve/web/fonts/latinmodern-math.woff2`, Lumo's OTF in a WOFF2 wrapper, GUST Font License).

To take a newer Lumo: copy its files over the ones in `vendor/`, then

    npm i --no-save esbuild   # once, here
    node build.mjs
    node --test test/*.test.mjs

If Lumo changed a line `build.mjs` patches, the build stops and names it.
