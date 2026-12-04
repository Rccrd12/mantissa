// Mantissa's text renderer: Lumo's (github.com/Rccrd12/Lumo, MIT, see
// lumo/LICENSE), its Markdown and its TeX drawn as MathML, built into
// serve/web/text.js by build.mjs. md.js renders an answer through it.
import { renderMarkdown } from "./lumo/views/markdown";

export { parseMarkdown, parseInline, renderMarkdown, safeWebUrl, checklistsIn } from "./lumo/views/markdown";
export { renderMath } from "./lumo/views/math";
export { MARKS, protect, scan } from "./lumo/views/scan";
export { setCodeBlock } from "./shims/code";

/**
 * The Markdown as HTML, for md.js's patchHtml: drawn as Lumo draws it (DOM
 * nodes from text only, never markup from the model), then serialized. Its
 * buttons work by delegation (md.js onCodeClick: data-copy), its links are
 * plain <a target="_blank">. `streaming`: the text is still being written, its
 * last line may be cut short.
 */
export function markdownHtml(text: string, streaming = false): string {
  const box = document.createElement("div");
  renderMarkdown(box, text, { streaming });
  return box.innerHTML;
}
