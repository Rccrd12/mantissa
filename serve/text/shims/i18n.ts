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
// (the cards': English plurals, and the language for numbers and dates)
export function tn(one: string, other: string, count: number, vars?: Vars): string {
  return t(count === 1 ? one : other, { ...vars, count });
}
export function language(): string {
  return "en";
}
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export function dayMonth(month: number, day: number): string {
  return `${MONTHS[month] ?? ""} ${day}`;
}
