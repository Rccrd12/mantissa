// Lumo keeps a checklist's ticks with its saved chat (core/chats.ts). Mantissa's cards have no chat scope
// (shims/rich-index.ts), so a checklist keeps its ticks in the page (rich/index.ts remember): these are not called.
export type ChatChecklists = Record<string, unknown>;
export function chatChecklists(_id: string): any {
  return {};
}
export function setChatChecklists(_id: string, _checklists: unknown): void {}
