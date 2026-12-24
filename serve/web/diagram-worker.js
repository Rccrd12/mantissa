// serve/web/diagram-worker.js - draws a diagram off the page (diagram.js asks): Mermaid needs no page to draw, so whatever
// a model writes can neither freeze the chat nor touch it.  What comes back is a picture: an SVG's text, with its size.
import "./mermaid-13.0.0.js";
import {repair, tidy} from "./diagram-fix.js";

const TRIES = 6;
self.onmessage = async (e) => {
  const {id, code, config} = e.data;
  let text = tidy(code), err = null, k = 0;
  self.mermaid.initialize({startOnLoad: false, securityLevel: "strict", htmlLabels: false, ...config});
  for (; k < TRIES; k++) {
    try {
      if (text.split("\n").filter((l) => l.trim()).length < 2) throw new Error("There is nothing in it yet.");
      const {svg} = await self.mermaid.render(`d${id}`, text);
      const box = /viewBox="([-\d.\s]+)"/.exec(svg), [, , w, h] = box ? box[1].trim().split(/\s+/).map(Number) : [];
      if (!(w > 0 && h > 0)) throw new Error("The drawing came out empty.");
      // (its own size, which a picture has and an SVG "100% wide" doesn't)
      const sized = svg.replace(/^<svg([^>]*?) width="[^"]*"/, "<svg$1").replace(/^<svg/, `<svg width="${Math.ceil(w)}" height="${Math.ceil(h)}"`);
      // (the code as Mermaid takes it, when it did not take the model's: that is the one worth copying)
      const own = !k && (text === code.trimEnd() || await self.mermaid.parse(code, {suppressErrors: true}));
      self.postMessage({id, svg: sized, w: Math.ceil(w), h: Math.ceil(h), fixed: own ? null : text});
      return;
    } catch (x) {
      err = x;
      const next = repair(text, x, k);
      if (next === null || next === text) break;
      text = next;
    }
  }
  self.postMessage({id, error: String((err && err.message) || err).split("\n")[0].slice(0, 300)});
};
