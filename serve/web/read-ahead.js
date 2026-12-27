// serve/web/read-ahead.js - a picture put in the message box is read by the server while its question is being typed
// (POST /api/pictures, serve/read_ahead.py).  Where the server doesn't read ahead (health.read_ahead) nothing is sent.
import {api, uid} from "./lib.js";
import {S, onChange} from "./state.js";

let told = [];                // [{url, id}]: the pictures the server was told of that are still in the box
let seen = null, was = false, line = Promise.resolve();

// one request after the other: a scanned PDF is many pictures
const post = (body) => { line = line.then(() => api("api/pictures", {method: "POST", body})).catch(() => { /* read when sent */ }); };
// a picture that left the box because its message was sent: its request reads it, or finds it read
const sent = (url) => !!S.current && S.current.messages.some((m) => (m.images || []).some((a) => a.url === url));

export function tellPictures() {
  const on = !!S.health.read_ahead;
  if (S.attachments === seen && on === was) return;
  seen = S.attachments;
  if (on !== was) told = [];  // (another start of the server: it knows none of them)
  was = on;
  if (!on) return;
  const box = S.attachments.filter((a) => a.kind === "image" && a.url && a.url.startsWith("data:image/"));
  const gone = told.filter((t) => !box.some((a) => a.url === t.url));
  told = told.filter((t) => !gone.includes(t));
  const drop = gone.filter((t) => !sent(t.url)).map((t) => t.id);
  if (drop.length) post({drop});
  for (const a of box) {
    if (told.some((t) => t.url === a.url)) continue;
    const t = {url: a.url, id: uid()};
    told.push(t);
    post({id: t.id, url: t.url});
  }
}
onChange(tellPictures);
