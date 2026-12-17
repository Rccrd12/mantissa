// What Lumo's markdown.ts takes from views/rich: GitHub's alerts and Lumo's
// cards (```lumo-steps, -cards, -calc, -plot, -quiz, -chart, -timeline and
// -checklist, and task lists), Lumo's own files in lumo/views/rich.
//
// Mantissa's page keeps an answer's HTML, not its nodes (entry.ts
// markdownHtml), and a card lives by its listeners: so a card that can be read
// is drawn here as an empty slot that names it, and hydrate() puts the live
// card in its place once the HTML is in the page (md.js). A card keeps its
// state by its text and its place (rich/index.ts remember), so drawing it again
// costs nothing but the drawing. A block no card can read is still the code it
// was written as. A ```diff block is a code block, and a line that is only an
// image a link to it (the page loads nothing by itself).
import { h } from "../lumo/views/dom";
import { parseChecklist, type Checklist } from "../lumo/core/checklists";
import * as rich from "../lumo/views/rich/index";
import { parseSteps } from "../lumo/views/rich/steps";
import { parseCards } from "../lumo/views/rich/cards";
import { parseCalc, parsePlot } from "../lumo/views/rich/calc";
import { parseQuiz } from "../lumo/views/rich/quiz";
import { parseChart } from "../lumo/views/rich/chart";
import { parseTimeline } from "../lumo/views/rich/timeline";
import { renderMantissaPlot } from "../mantissa/plot";

export { renderCallout } from "../lumo/views/rich/callout";
export { renderImage } from "./rich-image";
export const CALLOUT_TYPES = rich.CALLOUT_TYPES;
export type CalloutType = rich.CalloutType;
export const RICH_KINDS = rich.RICH_KINDS;
export type RichContext = rich.RichContext;
type Block = { type: string; title: string; body: string; open: boolean };

/** A ```diff block stays a code block. */
export function renderDiffCard(_code: string, _file: string, _ctx: RichContext): HTMLElement | null {
  return null;
}

// The cards the slots in the page stand for, by their name: the newest kept, the oldest dropped past LIMIT.
const LIMIT = 400;
const cards = new Map<string, () => HTMLElement | null>();

/** A short name for `text` (FNV-1a, with its length): the same text, the same name. */
function nameOf(text: string): string {
  let x = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) x = Math.imul(x ^ text.charCodeAt(i), 0x01000193) >>> 0;
  return `${x.toString(36)}${text.length.toString(36)}`;
}

function slot(key: string, draw: () => HTMLElement | null): HTMLElement {
  const name = nameOf(key);
  cards.delete(name);
  cards.set(name, draw);
  if (cards.size > LIMIT) cards.delete(cards.keys().next().value as string);
  return h("div", { class: "rc-slot", "data-rich": name });
}

/** Whether a card can read the block (rich/index.ts renderRich, without drawing it). */
function readable(b: Block): boolean {
  try {
    switch (b.type) {
      case "steps": return !!parseSteps(b.title, b.body);
      case "cards": return !!parseCards(b.title, b.body);
      case "calc": return !!parseCalc(b.title, b.body);
      case "plot": return !!parsePlot(b.title, b.body);
      case "quiz": return !!parseQuiz(b.title, b.body);
      case "chart": return !!parseChart(b.title, b.body);
      case "timeline": return !!parseTimeline(b.title, b.body);
      case "checklist": return !!parseChecklist(b.title, b.body);
    }
  } catch {
    /* a block no card reads: its code */
  }
  return false;
}

/**
 * A title written as bare TeX, as models do for a formula ("y = \\sin x"): a formula, as if between $…$. A title with
 * its own $ or no TeX command stays as written.
 */
export function texTitle(title: string): string {
  return title && !title.includes("$") && /\\[A-Za-z]+/.test(title) ? `$${title}$` : title;
}

/** A ```lumo-… block: its slot, the card's placeholder while it is written (nothing live in it), or null (its code). */
export function renderRich(given: Block, ctx: RichContext): HTMLElement | null {
  if (!(RICH_KINDS as readonly string[]).includes(given.type)) return null;
  const block = { ...given, title: texTitle(given.title) };
  if (block.open) return rich.renderRich(block, ctx);
  if (!readable(block)) return null;
  const key = rich.keyOf(block, ctx);
  return slot(key, () => draw(block, ctx, key));
}

/** A card, live: a plot of curves is Mantissa's own (mantissa/plot.ts), one with regions or equal axes Lumo's, as the rest. */
function draw(block: Block, ctx: RichContext, key: string): HTMLElement | null {
  if (block.type === "plot") {
    const plot = parsePlot(block.title, block.body);
    if (plot && !plot.regions.length && !plot.equal) return renderMantissaPlot(plot, ctx, key);
  }
  return rich.renderRich(block, ctx);
}

/** A task list: the checklist card, live. */
export function renderChecklist(list: Checklist, ctx: RichContext): HTMLElement {
  const body = list.items.map((i) => `${"  ".repeat(i.indent || 0)}- [${i.done ? "x" : " "}] ${i.text}`).join("\n");
  return slot(rich.keyOf({ type: "tasks", title: list.title, body }, ctx), () => rich.renderChecklist(list, ctx));
}

/** The live cards in place of the slots under `root`; each keeps its slot's name, so md.js patchHtml keeps it. */
export function hydrate(root: ParentNode): void {
  for (const el of Array.from(root.querySelectorAll<HTMLElement>(".rc-slot[data-rich]"))) {
    const name = el.dataset.rich as string;
    const draw = cards.get(name);
    let card: HTMLElement | null = null;
    try {
      card = draw ? draw() : null;
    } catch {
      card = null;
    }
    if (!card) continue;
    card.dataset.rich = name;
    el.replaceWith(card);
  }
}
