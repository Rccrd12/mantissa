// Lumo's tests read the commands its webview sent to Rust; in Mantissa's page
// a link opens on its own (shims/bridge.ts), so there are none to read.
export const calls = [];
export const sent = (cmd) => calls.filter(([name]) => name === cmd).map(([, args]) => args);
