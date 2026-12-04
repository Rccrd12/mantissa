// How a fenced code block is drawn: Mantissa's own block (md.js codeBlock,
// with its highlighting and its Preview, Wrap, Download and Copy buttons) once
// md.js hands it over; Lumo's plain block until then (the tests).
export type CodeBlock = (lang: string, code: string, complete: boolean) => HTMLElement | null;
let drawer: CodeBlock | null = null;
export function setCodeBlock(fn: CodeBlock | null): void {
  drawer = fn;
}
export function codeBlockOf(lang: string, code: string, complete: boolean): HTMLElement | null {
  return drawer ? drawer(lang, code, complete) : null;
}
