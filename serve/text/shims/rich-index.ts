// What Lumo's markdown.ts takes from views/rich: GitHub's alerts (Lumo's own
// callout.ts) and task lists, drawn as a list with ticks. Lumo's ```lumo-…
// cards are its app's, not Mantissa's: renderRich draws none, so such a
// block shows as the code it is (but a checklist's, a task list). A ```diff block is a code block too, and a
// line that is only an image a link to it (the page loads nothing by itself).
import { h, svg } from "../lumo/views/dom";
import { parseChecklist, type Checklist } from "../lumo/core/checklists";
export { renderCallout } from "../lumo/views/rich/callout";

export const CALLOUT_TYPES = ["note", "tip", "important", "warning", "caution"] as const;
export type CalloutType = (typeof CALLOUT_TYPES)[number];
export const RICH_KINDS = ["steps", "cards", "calc", "plot", "quiz", "chart", "timeline", "checklist"] as const;

export interface RichContext {
  markdown: (into: HTMLElement, text: string) => void;
  inline: (into: HTMLElement, text: string) => void;
  math: (tex: string, display: boolean) => Element;
  copyButton: (text: string) => HTMLElement;
  scope: string;
  message: string;
  list: number;
  send?: (text: string) => void;
}

/** A ```lumo-checklist block, closed, is its task list; every other card shows as code. */
export function renderRich(block: { type: string; title: string; body: string; open: boolean }, ctx: RichContext): HTMLElement | null {
  if (block.type !== "checklist" || block.open) return null;
  const list = parseChecklist(block.title, block.body);
  if (!list) return null;
  return renderChecklist(list, ctx);
}

export function renderDiffCard(_code: string, _file: string, _ctx: RichContext): HTMLElement | null {
  return null;
}

const TICK = "M5 12.5l4.2 4.2L19 7";

export function renderChecklist(list: Checklist, ctx: RichContext): HTMLElement {
  let title: HTMLElement | null = null;
  if (list.title) {
    title = h("div", { class: "md-tasks-title" });
    ctx.inline(title, list.title);
  }
  return h(
    "div",
    { class: "md-tasks" },
    title,
    ...list.items.map((item) => {
      const text = h("span", { class: "md-p" });
      ctx.inline(text, item.text);
      const box = h("span", { class: item.done ? "md-task-box done" : "md-task-box" }, item.done ? svg(TICK, 10, { stroke: 2.6 }) : null);
      const row = h("div", { class: item.done ? "md-item md-task done" : "md-item md-task" }, box, text);
      if (item.indent) row.style.paddingLeft = `${item.indent * 12}px`;
      return row;
    }),
  );
}

export function renderImage(alt: string, url: string, _before: number): HTMLElement {
  const a = h("a", { class: "md-link", href: url, title: url, target: "_blank", rel: "noopener noreferrer", text: alt || url });
  return h("div", { class: "md-p md-image-link" }, a);
}
