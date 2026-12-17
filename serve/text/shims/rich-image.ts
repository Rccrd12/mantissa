// Lumo downloads a line that is only an image; in Mantissa it is a link to it, so the page loads nothing by itself.
import { h } from "../vendor/views/dom";

export const MAX_PER_ANSWER = 8;

export function renderImage(alt: string, url: string, _before: number): HTMLElement {
  const a = h("a", { class: "md-link", href: url, title: url, target: "_blank", rel: "noopener noreferrer", text: alt || url });
  return h("div", { class: "md-p md-image-link" }, a);
}
