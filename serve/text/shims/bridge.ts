// Lumo opens a link through its Rust side; in Mantissa's page a link is a
// plain <a target="_blank"> (an http(s) address only, markdown.ts checks).
export const Bridge = {
  openUrl(url: string): void {
    if (/^https?:\/\//i.test(url)) window.open(url, "_blank", "noopener,noreferrer");
  },
};
