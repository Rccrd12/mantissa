// Lumo's i18n, reduced to what its text renderer uses: Mantissa's page is in
// one language, so a string is its English key, with {name} filled in.
export type Vars = Record<string, string | number>;
export const N_ = <T extends string>(key: T): T => key;
export function t(key: string, vars?: Vars): string {
  return vars ? key.replace(/\{(\w+)\}/g, (all, name) => (name in vars ? String(vars[name]) : all)) : key;
}
export class Msg {
  readonly key: string;
  readonly vars?: Vars;
  constructor(key: string, vars?: Vars) {
    this.key = key;
    this.vars = vars;
  }
  toString(): string {
    return t(this.key, this.vars);
  }
}
export function onLanguageChange(_listener: (lang: string) => void): () => void {
  return () => {};
}
