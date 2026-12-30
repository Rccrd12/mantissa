// serve/web/notify.js - the notice when an answer ends, or needs a click, while the user is in another window (Settings ›
// Appearance, off by default): a native Windows toast in Mantissa for Windows (packaging/windows/app, under Mantissa's
// own AppUserModelID without 127.0.0.1:8080), or the browser's own notification elsewhere.
import {api, coarse, store} from "./lib.js";
import {emit, toast} from "./state.js";

// (Mantissa for Windows' window, not a browser: it has no address bar to allow a page's notifications from)
const inWindow = () => !!(window.chrome && window.chrome.webview);
const nativeNotify = () => inWindow() && typeof window.__mantissaNotifyUrl === "string" && !!window.__mantissaNotifyUrl;
const openByTag = new Map();

// (a phone's browser shows them only through a service worker; a plain http address other than this PC's, never)
export const canNotify = () => (nativeNotify() || ("Notification" in window && window.isSecureContext)) && !coarse();
export const notifyOn = () => canNotify() && store.get("notify", false) && (nativeNotify() || Notification.permission === "granted");
export async function setNotify(on) {
  if (on && !nativeNotify() && await Notification.requestPermission() !== "granted") {
    toast("warn", "Notifications are blocked", inWindow() ? "Restart Mantissa, then turn this on again."
      : "Allow them for this page, then turn this on again.", 6000);
    on = false;
  }
  store.set("notify", !!on);
  emit();
  // allowed for the page, but Windows shows none of them: said now, not missed at the first answer
  if (on && inWindow() && (await api("api/app").catch(() => ({}))).notifications_off)
    toast("warn", "Windows is hiding notifications", "Turn them on in Windows Settings › System › Notifications.", 8000);
}
export function notifyClicked(tag) {
  const fn = openByTag.get(String(tag || ""));
  if (fn) fn();
}
// one a chat (its id the tag: a newer one takes its place); a click brings the window up with that chat open
export function notify(title, body, tag, open) {
  if (!notifyOn() || (document.hasFocus() && !document.hidden)) return;
  if (nativeNotify()) {
    const k = String(tag || "");
    if (open) openByTag.set(k, open);
    const q = new URLSearchParams({title: String(title || ""), body: String(body || ""), tag: k});
    location.href = `${window.__mantissaNotifyUrl}?${q}`;
    return;
  }
  try {
    const n = new Notification(title, {body, tag, icon: "web/icon-192.png"});
    n.onclick = () => { window.focus(); open(); n.close(); };
  } catch (e) { /* not shown: the answer is in the chat all the same */ }
}
