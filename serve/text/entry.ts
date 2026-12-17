// Mantissa's text renderer: Lumo's (github.com/Rccrd12/Lumo, MIT, see
// vendor/LICENSE), its Markdown and its TeX drawn as MathML, built into
// serve/web/text.js by build.mjs. md.js renders an answer through it.
import { renderMarkdown } from "./vendor/views/markdown";

export { parseMarkdown, parseInline, renderMarkdown, safeWebUrl, checklistsIn } from "./vendor/views/markdown";
export { renderMath } from "./vendor/views/math";
export { MARKS, protect, scan } from "./vendor/views/scan";
export { setCodeBlock } from "./shims/code";
export { hydrate as hydrateCards } from "./shims/rich-index";

/**
 * The Markdown as HTML, for md.js's patchHtml: drawn as Lumo draws it (DOM
 * nodes from text only, never markup from the model), then serialized. Its
 * buttons work by delegation (md.js onCodeClick: data-copy), its links are
 * plain <a target="_blank">. `streaming`: the text is still being written, its
 * last line may be cut short. `scope`: the message, so the same card in two
 * answers keeps its own state (its cards are drawn live by hydrateCards).
 */
export function markdownHtml(text: string, streaming = false, scope = ""): string {
  const box = document.createElement("div");
  renderMarkdown(box, text, { streaming, scope });
  return box.innerHTML;
}
