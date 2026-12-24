// serve/web/notify.js - the notice when an answer ends, or needs a click, while the user is in another window (Settings ›
// Appearance, off by default): the browser's own notification - in Mantissa for Windows WebView2's, a Windows one.
import {coarse, store} from "./lib.js";
import {emit, toast} from "./state.js";

// (a phone's browser shows them only through a service worker; a plain http address other than this PC's, never)
export const canNotify = () => "Notification" in window && window.isSecureContext && !coarse();
export const notifyOn = () => canNotify() && store.get("notify", false) && Notification.permission === "granted";
export async function setNotify(on) {
  if (on && await Notification.requestPermission() !== "granted") {
    toast("warn", "Notifications are blocked", "Allow them for this page, then turn this on again.", 6000);
    on = false;
  }
  store.set("notify", !!on);
  emit();
}
// one a chat (its id the tag: a newer one takes its place); a click brings the window up with that chat open
export function notify(title, body, tag, open) {
  if (!notifyOn() || (document.hasFocus() && !document.hidden)) return;
  try {
    const n = new Notification(title, {body, tag, icon: "web/icon-192.png"});
    n.onclick = () => { window.focus(); open(); n.close(); };
  } catch (e) { /* not shown: the answer is in the chat all the same */ }
}
