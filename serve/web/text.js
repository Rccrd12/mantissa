// Mantissa's text renderer: Markdown and TeX (as MathML). Built by serve/text/build.mjs: don't edit, rebuild.
var __defProp = Object.defineProperty;
var __defNormalProp = (obj, key, value) => key in obj ? __defProp(obj, key, { enumerable: true, configurable: true, writable: true, value }) : obj[key] = value;
var __publicField = (obj, key, value) => __defNormalProp(obj, typeof key !== "symbol" ? key + "" : key, value);

// serve/text/shims/bridge.ts
var Bridge = {
  openUrl(url) {
    if (/^https?:\/\//i.test(url)) window.open(url, "_blank", "noopener,noreferrer");
  }
};

// serve/text/shims/i18n.ts
var N_ = (key) => key;
function t(key, vars) {
  return vars ? key.replace(/\{(\w+)\}/g, (all, name) => name in vars ? String(vars[name]) : all) : key;
}
var Msg = class {
  constructor(key, vars) {
    __publicField(this, "key");
    __publicField(this, "vars");
    this.key = key;
    this.vars = vars;
  }
  toString() {
    return t(this.key, this.vars);
  }
};
function onLanguageChange(_listener) {
  return () => {
  };
}
function tn(one2, other, count, vars) {
  return t(count === 1 ? one2 : other, { ...vars, count });
}
function language() {
  return "en";
}
var MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function dayMonth(month, day) {
  return `${MONTHS[month] ?? ""} ${day}`;
}

// serve/text/vendor/views/dom.ts
var bindings = /* @__PURE__ */ new Set();
var sincePrune = 0;
function read(node2, attr) {
  if (attr === "text") return node2.nodeType === 3 ? node2.data : node2.textContent;
  return node2.getAttribute(attr);
}
function write(node2, attr, value) {
  if (attr === "text") {
    if (node2.nodeType === 3) node2.data = value;
    else node2.textContent = value;
  } else {
    node2.setAttribute(attr, value);
  }
}
function bind(node2, attr, msg, shown2) {
  bindings.add({ node: new WeakRef(node2), attr, msg, shown: shown2 });
  if (++sincePrune >= 500) {
    sincePrune = 0;
    for (const b of bindings) if (!b.node.deref()) bindings.delete(b);
  }
}
function relabel() {
  for (const b of bindings) {
    const node2 = b.node.deref();
    if (!node2 || read(node2, b.attr) !== b.shown) {
      bindings.delete(b);
      continue;
    }
    const next = String(b.msg);
    if (next !== b.shown) {
      write(node2, b.attr, next);
      b.shown = next;
    }
  }
}
onLanguageChange(() => relabel());
function h(tag, attrs = {}, ...children) {
  const el2 = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (v instanceof Msg) {
      const text = String(v);
      write(el2, k, text);
      bind(el2, k, v, text);
      continue;
    }
    if (k === "class") el2.className = String(v);
    else if (k === "text") el2.textContent = String(v);
    else if (k.startsWith("on") && typeof v === "function") {
      el2.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (k === "style") el2.setAttribute("style", String(v));
    else el2.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children) {
    if (c == null || c === false) continue;
    if (c instanceof Msg) {
      const node2 = document.createTextNode(String(c));
      bind(node2, "text", c, String(c));
      el2.append(node2);
      continue;
    }
    el2.append(typeof c === "string" ? document.createTextNode(c) : c);
  }
  return el2;
}
function svg(path, size = 14, opts = {}) {
  const el2 = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  el2.setAttribute("viewBox", "0 0 24 24");
  el2.setAttribute("width", String(size));
  el2.setAttribute("height", String(size));
  if (size >= 10) {
    el2.style.width = el2.style.height = `calc(${size}px * var(--icon-scale, 1))`;
    el2.style.flex = "none";
  }
  el2.setAttribute("aria-hidden", "true");
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", path);
  if (opts.stroke) {
    p.setAttribute("fill", "none");
    p.setAttribute("stroke", "currentColor");
    p.setAttribute("stroke-width", String(opts.stroke));
    p.setAttribute("stroke-linecap", "round");
    p.setAttribute("stroke-linejoin", "round");
  } else {
    p.setAttribute("fill", opts.fill ?? "currentColor");
    if (opts.evenOdd) p.setAttribute("fill-rule", "evenodd");
  }
  el2.append(p);
  return el2;
}

// serve/text/vendor/views/icons.ts
var ICONS = {
  // minus (stroke): hides the island into its edge
  minus: "M6.5 12h11",
  // leaf (stroke): the energy-saving leaf, its vein running out as the stem
  leaf: "M20 4c-9 0-15 4-15 10 0 3 2 5 5 5 6 0 10-6 10-15zM4 20l9-9",
  // bubble.left.fill
  bubble: "M12 3.6c-5 0-9 3.3-9 7.4 0 2.3 1.3 4.4 3.3 5.7-.2 1.2-.8 2.4-1.7 3.4 1.9-.2 3.6-.9 4.9-1.9 .8.2 1.6.3 2.5.3 5 0 9-3.3 9-7.5s-4-7.4-9-7.4z",
  // paperclip (stroke)
  paperclip: "M20 11.5 12.2 19.3a5 5 0 0 1-7.1-7.1l8.2-8.2a3.3 3.3 0 0 1 4.7 4.7l-8.2 8.2a1.7 1.7 0 0 1-2.4-2.4l7.4-7.4",
  // chevron.left.forwardslash.chevron.right (stroke)
  code: "M8.5 7 3.5 12l5 5M15.5 7l5 5-5 5M13.5 4.5l-3 15",
  // power (stroke)
  power: "M12 3.5v8M7.1 6.6a7.5 7.5 0 1 0 9.8 0",
  // clock (stroke)
  clock: "M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM12 7.5V12l3 2",
  // folder (stroke): what goes with the chat's next question
  folder: "M3.5 7.5V18a1.5 1.5 0 0 0 1.5 1.5h14a1.5 1.5 0 0 0 1.5-1.5V9.5A1.5 1.5 0 0 0 19 8h-7l-2-2.5H5A1.5 1.5 0 0 0 3.5 7v.5z",
  // dot.radiowaves.left.and.right (stroke): what Lumo is listening to
  waves: "M12 10.7a1.3 1.3 0 1 1 0 2.6 1.3 1.3 0 0 1 0-2.6zM8.2 8.2a5.4 5.4 0 0 0 0 7.6M15.8 8.2a5.4 5.4 0 0 1 0 7.6M5.3 5.3a9.5 9.5 0 0 0 0 13.4M18.7 5.3a9.5 9.5 0 0 1 0 13.4",
  // calendar (stroke): the calendar and the services Lumo can listen to
  calendar: "M4.5 6h15v13.5h-15zM4.5 10h15M8.5 3.5v4M15.5 3.5v4",
  // trash (stroke)
  trash: "M4.5 6.5h15M9.5 6.5V4.5h5v2M6.5 6.5l1 13h9l1-13M10.2 10v6.5M13.8 10v6.5",
  // plus
  plus: "M11 4h2v7h7v2h-7v7h-2v-7H4v-2h7V4z",
  // gearshape
  gear: "M12 8.6a3.4 3.4 0 1 0 0 6.8 3.4 3.4 0 0 0 0-6.8zm0 1.8a1.6 1.6 0 1 1 0 3.2 1.6 1.6 0 0 1 0-3.2zM10.9 2h2.2l.35 2.1c.6.17 1.16.4 1.67.71l1.9-1 1.55 1.55-1 1.9c.3.5.54 1.07.7 1.67l2.13.35v2.2l-2.12.35c-.17.6-.4 1.16-.71 1.67l1 1.9-1.55 1.55-1.9-1c-.5.3-1.07.54-1.67.7L13.1 22h-2.2l-.35-2.12c-.6-.17-1.16-.4-1.67-.71l-1.9 1L5.43 18.6l1-1.9c-.3-.5-.54-1.07-.7-1.67L3.6 14.7v-2.2l2.12-.35c.17-.6.4-1.16.71-1.67l-1-1.9 1.55-1.55 1.9 1c.5-.3 1.07-.54 1.67-.7L10.9 2z",
  gearFill: "M10.9 2h2.2l.35 2.1c.6.17 1.16.4 1.67.71l1.9-1 1.55 1.55-1 1.9c.3.5.54 1.07.7 1.67l2.13.35v2.2l-2.12.35c-.17.6-.4 1.16-.71 1.67l1 1.9-1.55 1.55-1.9-1c-.5.3-1.07.54-1.67.7L13.1 22h-2.2l-.35-2.12c-.6-.17-1.16-.4-1.67-.71l-1.9 1L5.43 18.6l1-1.9c-.3-.5-.54-1.07-.7-1.67L3.6 14.7v-2.2l2.12-.35c.17-.6.4-1.16.71-1.67l-1-1.9 1.55-1.55 1.9 1c.5-.3 1.07-.54 1.67-.7L10.9 2zM12 8.2a3.8 3.8 0 1 0 0 7.6 3.8 3.8 0 0 0 0-7.6z",
  // speaker.wave.2
  speakerOn: "M11 4.5 6.5 8.2H3.4v7.6h3.1L11 19.5v-15zm3.2 3a5.3 5.3 0 0 1 0 9 .9.9 0 0 0 .9 1.55 7.1 7.1 0 0 0 0-12.1.9.9 0 0 0-.9 1.55zm2.6-3.1a8.9 8.9 0 0 1 0 15.2.9.9 0 0 0 .92 1.55 10.7 10.7 0 0 0 0-18.3.9.9 0 0 0-.92 1.55z",
  // speaker.slash
  speakerOff: "M11 4.5 6.5 8.2H3.4v7.6h3.1L11 19.5v-15zm3.6 4.1 1.27-1.27 2.33 2.33 2.33-2.33 1.27 1.27L19.47 11l2.33 2.33-1.27 1.27-2.33-2.33-2.33 2.33-1.27-1.27L16.93 11 14.6 8.6z",
  // arrow.up.right
  arrowUpRight: "M8.5 7h8.5v8.5h-2V10.4l-7.1 7.1-1.4-1.4 7.1-7.1H8.5V7z",
  // arrow.clockwise (stroke)
  arrowClockwise: "M19 12a7 7 0 1 1-2.05-4.95M19 4.5V8h-3.5",
  // chevron.right
  chevronRight: "M9 5.5 15.5 12 9 18.5",
  chevronLeft: "M15 5.5 8.5 12 15 18.5",
  // chevron.up
  chevronUp: "M5.5 15 12 8.5 18.5 15",
  // chevron.down
  chevronDown: "M5.5 9 12 15.5 18.5 9",
  // checkmark
  check: "M5 12.5 9.5 17 19 7.5",
  // arrow.up (send)
  arrowUp: "M12 4.5 5.5 11l1.5 1.5 4-4V19.5h2V8.5l4 4L18.5 11 12 4.5z",
  // arrow.down (back to the end of the chat)
  arrowDown: "M12 19.5 18.5 13 17 11.5l-4 4V4.5h-2v11l-4-4L5.5 13 12 19.5z",
  // exclamationmark.triangle (stroke): a problem worth a look, not a failure
  warning: "M10.3 4.4 2.7 17.9a2 2 0 0 0 1.7 3h15.2a2 2 0 0 0 1.7-3L13.7 4.4a2 2 0 0 0-3.4 0zM12 9.5v4M12 17.3v.1",
  // exclamationmark
  bang: "M11 4h2v10h-2V4zm0 12.2h2v2.2h-2v-2.2z",
  // xmark
  xmark: "M6.4 5 12 10.6 17.6 5 19 6.4 13.4 12 19 17.6 17.6 19 12 13.4 6.4 19 5 17.6 10.6 12 5 6.4 6.4 5z",
  // timer
  timer: "M12 4.2a7.8 7.8 0 1 0 0 15.6 7.8 7.8 0 0 0 0-15.6zm0 1.9a5.9 5.9 0 1 1 0 11.8 5.9 5.9 0 0 1 0-11.8zm-.95 2.3v4.2l3.3 2 .95-1.55-2.4-1.45V8.4h-1.85zM9.2 2h5.6v1.7H9.2V2z",
  // ellipsis
  ellipsis: "M6 10.4a1.6 1.6 0 1 0 0 3.2 1.6 1.6 0 0 0 0-3.2zm6 0a1.6 1.6 0 1 0 0 3.2 1.6 1.6 0 0 0 0-3.2zm6 0a1.6 1.6 0 1 0 0 3.2 1.6 1.6 0 0 0 0-3.2z",
  // star.fill
  star: "M12 3.2l2.6 5.55 5.9.82-4.3 4.3 1.05 6.13L12 17.1l-5.25 2.9L7.8 13.87 3.5 9.57l5.9-.82L12 3.2z",
  // square.stack.fill
  stack: "M5 8h14v11.5H5V8zm1.8-3h10.4v1.6H6.8V5zm1.6-2.6h7.2V4H8.4V2.4z",
  // doc.on.doc (copy)
  copy: "M9 3.5h8.5L21 7v10.5H9v-14zm1.8 1.8v10.4h8.4V7.8l-2.5-2.5h-5.9zM3 7.5h4.2v1.8H4.8v10.4h8.4v-2.2H15v4H3v-14z",
  // chevron.up.chevron.down
  chevronUpDown: "M8 9.5 12 5.5l4 4M8 14.5l4 4 4-4",
  // arrow.triangle.pull (stroked)
  pull: "M6 3a2.2 2.2 0 1 1 0 4.4A2.2 2.2 0 0 1 6 3zM6 7.4v9.2M6 16.6a2.2 2.2 0 1 1 0 4.4 2.2 2.2 0 0 1 0-4.4zM18 16.6a2.2 2.2 0 1 1 0 4.4 2.2 2.2 0 0 1 0-4.4zM18 16.6V9a3 3 0 0 0-3-3h-4.5M13 3.5 10.5 6 13 8.5",
  // eye (stroked)
  eye: "M2 12s3.6-6.5 10-6.5S22 12 22 12s-3.6 6.5-10 6.5S2 12 2 12zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
  // checkmark.seal.fill (even-odd)
  seal: "M12 1.8 14.23 3.69 17.1 3.17 18.08 5.92 20.83 6.9 20.31 9.77 22.2 12 20.31 14.23 20.83 17.1 18.08 18.08 17.1 20.83 14.23 20.31 12 22.2 9.77 20.31 6.9 20.83 5.92 18.08 3.17 17.1 3.69 14.23 1.8 12 3.69 9.77 3.17 6.9 5.92 5.92 6.9 3.17 9.77 3.69zM7.4 12.3 8.8 10.9 10.7 12.8 15.2 8.3 16.6 9.7 10.7 15.6z",
  // xmark.octagon.fill (even-odd)
  octagonX: "M21.61 15.98 15.98 21.61 8.02 21.61 2.39 15.98 2.39 8.02 8.02 2.39 15.98 2.39 21.61 8.02zM8.53 7.66 12 11.13 15.47 7.66 16.34 8.53 12.87 12 16.34 15.47 15.47 16.34 12 12.87 8.53 16.34 7.66 15.47 11.13 12 7.66 8.53z",
  // doc.text
  /** A file, drawn as a stroke (the bubble's icons for what went with a question). */
  docLine: "M7 3h7l4 4v14H7zM14 3v4h4M10 12.5h5M10 16h5",
  /** A picture, drawn as a stroke, for a picture file whose own picture isn't there. */
  photo: "M4 5h16v14H4zM4 16l4.5-4.5 4 4 2.5-2.5L20 18M15.5 9.5h.01",
  doc: "M6.5 2.6h7l4 4v14.8h-11V2.6zm6.6 1.6v3.3h3.3l-3.3-3.3zM8.6 11h6.8v1.5H8.6V11zm0 3.4h6.8v1.5H8.6v-1.5z",
  // display (stroke) — the chat's screen button
  display: "M3.5 4.5h17v11.5h-17zM12 16v3.5M8 19.5h8",
  // macwindow (stroke) — a window shared with the chat
  window: "M3.5 5h17v14h-17zM3.5 9h17",
  // globe (stroke) — a browser tab shared with the chat
  globe: "M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM3.5 12h17M12 3.5c-2.3 2.4-3.4 5.2-3.4 8.5s1.1 6.1 3.4 8.5M12 3.5c2.3 2.4 3.4 5.2 3.4 8.5s-1.1 6.1-3.4 8.5",
  // lock (stroke) — the address of an agent's browser tab (views/browser-watch.ts)
  lock: "M6.5 11h11v9h-11zM8.8 11V8a3.2 3.2 0 0 1 6.4 0v3",
  // arrow.up.left.and.arrow.down.right (stroke) — a picture opened larger
  expand: "M14.5 4.5h5v5M9.5 19.5h-5v-5M19.5 4.5l-6 6M4.5 19.5l6-6",
  // cursorarrow.click (stroke) — an agent's click, in the agents' browser
  pointer: "M9 9l5 12 1.8-5.2L21 14zM7.2 2.2 8 5.1M5.1 8 2.2 7.2M14 4.1 12 6.1M6.1 12l-2 2",
  // keyboard (stroke) — an agent typing, in the agents' browser
  keyboard: "M3.5 6.5h17v11h-17zM7 10h.01M10.3 10h.01M13.7 10h.01M17 10h.01M7.5 14h9",
  // arrow.down (stroke) — an agent scrolling, in the agents' browser
  scrollDown: "M12 4.5v15M6.5 14l5.5 5.5 5.5-5.5",
  // text.alignleft (stroke) — text selected in another app
  textLines: "M5 6.5h14M5 10.5h14M5 14.5h14M5 18.5h8",
  // Permissions: a shield, outlined like the display and the paperclip.
  shield: "M12 3.2 5 6v5.6c0 4.3 2.9 7.9 7 9.2 4.1-1.3 7-4.9 7-9.2V6l-7-2.8z",
  // stop.fill — the chat's send button while an answer is being written
  stop: "M8 6.5h8A1.5 1.5 0 0 1 17.5 8v8a1.5 1.5 0 0 1-1.5 1.5H8A1.5 1.5 0 0 1 6.5 16V8A1.5 1.5 0 0 1 8 6.5z",
  // pencil (stroke) — edit a message of the chat
  pencil: "M4.5 19.5l1-4.2L15.8 5a1.8 1.8 0 0 1 2.5 0l.7.7a1.8 1.8 0 0 1 0 2.5L8.7 18.5l-4.2 1zM13.8 7l3.2 3.2",
  // mic (stroke) — talk with Gemini Live
  /** Extended Thinking in Gemini Live (views/live.ts). */
  lightbulb: "M9.5 18h5M10.5 21h3M12 3a6 6 0 0 0-3.5 10.9c.7.5 1 1.2 1 2V16h5v-.1c0-.8.3-1.5 1-2A6 6 0 0 0 12 3z",
  mic: "M12 3.5a2.8 2.8 0 0 0-2.8 2.8v5.4a2.8 2.8 0 0 0 5.6 0V6.3A2.8 2.8 0 0 0 12 3.5zM6.5 11.2a5.5 5.5 0 0 0 11 0M12 16.7v3.8",
  // mic.slash (stroke) — the call's microphone, turned off
  micOff: "M14.8 9.6V6.3a2.8 2.8 0 0 0-5.5-.7M9.2 9.2v2.5a2.8 2.8 0 0 0 4.6 2.1M17.5 11.2a5.5 5.5 0 0 1-.7 2.7M6.5 11.2a5.5 5.5 0 0 0 8.9 4.3M12 16.7v3.8M4.5 4.5l15 15",
  // phone.down.fill — end the call
  phoneDown: "M12 9c-3.3 0-6.4 1-8.6 2.8-.6.5-.7 1.3-.3 2l1.2 1.8c.4.6 1.2.8 1.9.5l2.4-1.1c.5-.2.8-.7.8-1.3v-1.6c.8-.3 1.7-.4 2.6-.4s1.8.1 2.6.4v1.6c0 .6.3 1.1.8 1.3l2.4 1.1c.7.3 1.5.1 1.9-.5l1.2-1.8c.4-.7.3-1.5-.3-2C18.4 10 15.3 9 12 9z",
  // play.fill / pause.fill / forward.fill / backward.fill (the closed island's music).
  play: "M7.5 4.8v14.4a.8.8 0 0 0 1.2.7l11.4-7.2a.8.8 0 0 0 0-1.4L8.7 4.1a.8.8 0 0 0-1.2.7z",
  pause: "M6.5 4.5h3.6v15H6.5zM13.9 4.5h3.6v15h-3.6z",
  forward: "M3 6.2v11.6a.7.7 0 0 0 1.1.6L12 13v4.8a.7.7 0 0 0 1.1.6l8.2-5.8a.7.7 0 0 0 0-1.2l-8.2-5.8a.7.7 0 0 0-1.1.6V11L4.1 5.6a.7.7 0 0 0-1.1.6z",
  backward: "M21 6.2v11.6a.7.7 0 0 1-1.1.6L12 13v4.8a.7.7 0 0 1-1.1.6l-8.2-5.8a.7.7 0 0 1 0-1.2l8.2-5.8a.7.7 0 0 1 1.1.6V11l7.9-5.4a.7.7 0 0 1 1.1.6z",
  // square.grid.2x2 (the live activities, folded).
  activities: "M4.5 4.5h6v6h-6zM13.5 4.5h6v6h-6zM4.5 13.5h6v6h-6zM13.5 13.5h6v6h-6z",
  // list.bullet.clipboard (the agent's plan, folded).
  plan: "M8.5 5H6.5A1.5 1.5 0 0 0 5 6.5v12A1.5 1.5 0 0 0 6.5 20h11a1.5 1.5 0 0 0 1.5-1.5v-12A1.5 1.5 0 0 0 17.5 5h-2M9 3.8h6v2.7H9zM8.5 11l1.2 1.2 2-2.2M13.5 11.3h2.5M8.5 15.5h.01M11.5 15.5h4.5",
  // envelope (a new email).
  envelope: "M3.5 6h17v12h-17zM3.8 6.4 12 13l8.2-6.6",
  // wrench (stroke): a tool of the user's own (the Tools tab).
  wrench: "M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.8-3.8a6 6 0 0 1-7.9 7.9l-6.9 6.9a2.1 2.1 0 0 1-3-3l6.9-6.9a6 6 0 0 1 7.9-7.9z",
  // Claude Code in the terminal: a prompt and its cursor.
  terminal: "M4.5 7l5 5-5 5M12 17.5h7.5"
};

// serve/text/vendor/views/math.ts
var SYMBOLS = {
  // Greek
  alpha: "\u03B1",
  beta: "\u03B2",
  gamma: "\u03B3",
  delta: "\u03B4",
  epsilon: "\u03F5",
  varepsilon: "\u03B5",
  zeta: "\u03B6",
  eta: "\u03B7",
  theta: "\u03B8",
  vartheta: "\u03D1",
  iota: "\u03B9",
  kappa: "\u03BA",
  lambda: "\u03BB",
  mu: "\u03BC",
  nu: "\u03BD",
  xi: "\u03BE",
  pi: "\u03C0",
  varpi: "\u03D6",
  rho: "\u03C1",
  varrho: "\u03F1",
  sigma: "\u03C3",
  varsigma: "\u03C2",
  tau: "\u03C4",
  upsilon: "\u03C5",
  phi: "\u03D5",
  varphi: "\u03C6",
  chi: "\u03C7",
  psi: "\u03C8",
  omega: "\u03C9",
  Gamma: "\u0393",
  Delta: "\u0394",
  Theta: "\u0398",
  Lambda: "\u039B",
  Xi: "\u039E",
  Pi: "\u03A0",
  Sigma: "\u03A3",
  Upsilon: "\u03A5",
  Phi: "\u03A6",
  Psi: "\u03A8",
  Omega: "\u03A9",
  // Operators and relations
  cdot: "\u22C5",
  times: "\xD7",
  div: "\xF7",
  pm: "\xB1",
  mp: "\u2213",
  ast: "\u2217",
  star: "\u22C6",
  circ: "\u2218",
  bullet: "\u2022",
  leq: "\u2264",
  le: "\u2264",
  geq: "\u2265",
  ge: "\u2265",
  neq: "\u2260",
  ne: "\u2260",
  approx: "\u2248",
  sim: "\u223C",
  simeq: "\u2243",
  cong: "\u2245",
  equiv: "\u2261",
  propto: "\u221D",
  ll: "\u226A",
  gg: "\u226B",
  prec: "\u227A",
  succ: "\u227B",
  in: "\u2208",
  notin: "\u2209",
  ni: "\u220B",
  subset: "\u2282",
  supset: "\u2283",
  subseteq: "\u2286",
  supseteq: "\u2287",
  cup: "\u222A",
  cap: "\u2229",
  setminus: "\u2216",
  emptyset: "\u2205",
  varnothing: "\u2205",
  forall: "\u2200",
  exists: "\u2203",
  nexists: "\u2204",
  neg: "\xAC",
  lnot: "\xAC",
  land: "\u2227",
  wedge: "\u2227",
  lor: "\u2228",
  vee: "\u2228",
  oplus: "\u2295",
  otimes: "\u2297",
  odot: "\u2299",
  ominus: "\u2296",
  perp: "\u22A5",
  leqslant: "\u2A7D",
  geqslant: "\u2A7E",
  lesssim: "\u2272",
  gtrsim: "\u2273",
  nleq: "\u2270",
  ngeq: "\u2271",
  triangleq: "\u225C",
  doteq: "\u2250",
  coloneqq: "\u2254",
  asymp: "\u224D",
  models: "\u22A8",
  vdash: "\u22A2",
  dashv: "\u22A3",
  therefore: "\u2234",
  because: "\u2235",
  subsetneq: "\u228A",
  supsetneq: "\u228B",
  nsubseteq: "\u2288",
  sqsubseteq: "\u2291",
  sqcup: "\u2294",
  sqcap: "\u2293",
  uplus: "\u228E",
  owns: "\u220B",
  complement: "\u2201",
  bigcup: "\u22C3",
  bigcap: "\u22C2",
  bigoplus: "\u2A01",
  bigotimes: "\u2A02",
  bigodot: "\u2A00",
  biguplus: "\u2A04",
  bigsqcup: "\u2A06",
  bigvee: "\u22C1",
  bigwedge: "\u22C0",
  diamond: "\u22C4",
  lozenge: "\u25CA",
  blacksquare: "\u25A0",
  Box: "\u25A1",
  wp: "\u2118",
  imath: "\u0131",
  jmath: "\u0237",
  varkappa: "\u03F0",
  digamma: "\u03DD",
  colon: ":",
  cdotp: "\xB7",
  ldotp: ".",
  backslash: "\u2216",
  lvert: "|",
  rvert: "|",
  lVert: "\u2016",
  rVert: "\u2016",
  lbrack: "[",
  rbrack: "]",
  sharp: "\u266F",
  flat: "\u266D",
  natural: "\u266E",
  bowtie: "\u22C8",
  amalg: "\u2A3F",
  wr: "\u2240",
  oslash: "\u2298",
  parallel: "\u2225",
  mid: "\u2223",
  nmid: "\u2224",
  top: "\u22A4",
  bot: "\u22A5",
  // Calculus and the rest
  infty: "\u221E",
  partial: "\u2202",
  nabla: "\u2207",
  sum: "\u2211",
  prod: "\u220F",
  coprod: "\u2210",
  int: "\u222B",
  iint: "\u222C",
  iiint: "\u222D",
  oint: "\u222E",
  sqrt: "\u221A",
  ell: "\u2113",
  hbar: "\u210F",
  Re: "\u211C",
  Im: "\u2111",
  aleph: "\u2135",
  angle: "\u2220",
  degree: "\xB0",
  prime: "\u2032",
  dagger: "\u2020",
  triangle: "\u25B3",
  square: "\u25A1",
  checkmark: "\u2713",
  // Arrows
  to: "\u2192",
  rightarrow: "\u2192",
  leftarrow: "\u2190",
  gets: "\u2190",
  leftrightarrow: "\u2194",
  Rightarrow: "\u21D2",
  Leftarrow: "\u21D0",
  Leftrightarrow: "\u21D4",
  implies: "\u27F9",
  impliedby: "\u27F8",
  iff: "\u27FA",
  mapsto: "\u21A6",
  longrightarrow: "\u27F6",
  longleftarrow: "\u27F5",
  uparrow: "\u2191",
  downarrow: "\u2193",
  nearrow: "\u2197",
  searrow: "\u2198",
  hookrightarrow: "\u21AA",
  rightharpoonup: "\u21C0",
  Longrightarrow: "\u27F9",
  Longleftarrow: "\u27F8",
  Longleftrightarrow: "\u27FA",
  longleftrightarrow: "\u27F7",
  longmapsto: "\u27FC",
  Uparrow: "\u21D1",
  Downarrow: "\u21D3",
  updownarrow: "\u2195",
  nwarrow: "\u2196",
  swarrow: "\u2199",
  leadsto: "\u21DD",
  rightleftharpoons: "\u21CC",
  leftharpoonup: "\u21BC",
  hookleftarrow: "\u21A9",
  rightrightarrows: "\u21C9",
  circlearrowright: "\u21BB",
  // Dots, brackets, spaces
  dots: "\u2026",
  ldots: "\u2026",
  dotsc: "\u2026",
  dotsb: "\u22EF",
  dotsm: "\u22EF",
  dotsi: "\u22EF",
  dotso: "\u2026",
  cdots: "\u22EF",
  vdots: "\u22EE",
  ddots: "\u22F1",
  langle: "\u27E8",
  rangle: "\u27E9",
  lfloor: "\u230A",
  rfloor: "\u230B",
  lceil: "\u2308",
  rceil: "\u2309",
  lbrace: "{",
  rbrace: "}",
  vert: "|",
  Vert: "\u2016",
  "|": "\u2016",
  "{": "{",
  "}": "}",
  "%": "%",
  "$": "$",
  "&": "&",
  "#": "#",
  _: "_",
  quad: "\u2003",
  qquad: "\u2003\u2003",
  ",": "\u2009",
  ":": "\u205F",
  ";": "\u2004",
  "!": "",
  " ": " ",
  enspace: "\u2002",
  thinspace: "\u2009",
  medspace: "\u205F",
  thickspace: "\u2004",
  ">": "\u205F",
  negthinspace: "",
  // The number sets that notes define as macros of their own: \R, \N…
  R: "\u211D",
  N: "\u2115",
  Z: "\u2124",
  Q: "\u211A",
  C: "\u2102",
  // More Greek: the capitals that look Latin, the slanted capitals, Hebrew.
  Alpha: "A",
  Beta: "B",
  Epsilon: "E",
  Zeta: "Z",
  Eta: "H",
  Iota: "I",
  Kappa: "K",
  Mu: "M",
  Nu: "N",
  Omicron: "O",
  omicron: "\u03BF",
  Rho: "P",
  Tau: "T",
  Chi: "X",
  varGamma: "\u{1D6E4}",
  varDelta: "\u{1D6E5}",
  varTheta: "\u{1D6E9}",
  varLambda: "\u{1D6EC}",
  varXi: "\u{1D6EF}",
  varPi: "\u{1D6F1}",
  varSigma: "\u{1D6F4}",
  varUpsilon: "\u{1D6F6}",
  varPhi: "\u{1D6F7}",
  varPsi: "\u{1D6F9}",
  varOmega: "\u{1D6FA}",
  beth: "\u2136",
  gimel: "\u2137",
  daleth: "\u2138",
  // Letter-like symbols
  hslash: "\u210F",
  eth: "\xF0",
  mho: "\u2127",
  Finv: "\u2132",
  Game: "\u2141",
  Bbbk: "\u{1D55C}",
  backprime: "\u2035",
  // Operations
  ddagger: "\u2021",
  ddag: "\u2021",
  dag: "\u2020",
  Dagger: "\u2021",
  centerdot: "\u22C5",
  bigcirc: "\u25EF",
  bigtriangleup: "\u25B3",
  bigtriangledown: "\u25BD",
  triangleleft: "\u25C3",
  triangleright: "\u25B9",
  lhd: "\u22B2",
  rhd: "\u22B3",
  unlhd: "\u22B4",
  unrhd: "\u22B5",
  boxplus: "\u229E",
  boxminus: "\u229F",
  boxtimes: "\u22A0",
  boxdot: "\u22A1",
  circledast: "\u229B",
  circledcirc: "\u229A",
  circleddash: "\u229D",
  curlyvee: "\u22CE",
  curlywedge: "\u22CF",
  divideontimes: "\u22C7",
  dotplus: "\u2214",
  doublebarwedge: "\u2A5E",
  intercal: "\u22BA",
  leftthreetimes: "\u22CB",
  rightthreetimes: "\u22CC",
  ltimes: "\u22C9",
  rtimes: "\u22CA",
  smallsetminus: "\u2216",
  veebar: "\u22BB",
  barwedge: "\u22BC",
  Cap: "\u22D2",
  Cup: "\u22D3",
  minus: "\u2212",
  bigsqcap: "\u2A05",
  gt: ">",
  lt: "<",
  // Relations, and their negations
  approxeq: "\u224A",
  backsim: "\u223D",
  backsimeq: "\u22CD",
  bumpeq: "\u224F",
  Bumpeq: "\u224E",
  circeq: "\u2257",
  curlyeqprec: "\u22DE",
  curlyeqsucc: "\u22DF",
  doteqdot: "\u2251",
  Doteq: "\u2251",
  eqcirc: "\u2256",
  eqsim: "\u2242",
  eqslantgtr: "\u2A96",
  eqslantless: "\u2A95",
  fallingdotseq: "\u2252",
  risingdotseq: "\u2253",
  geqq: "\u2267",
  leqq: "\u2266",
  ggg: "\u22D9",
  gggtr: "\u22D9",
  lll: "\u22D8",
  llless: "\u22D8",
  gnapprox: "\u2A8A",
  gneq: "\u2A88",
  gneqq: "\u2269",
  gnsim: "\u22E7",
  gtrapprox: "\u2A86",
  gtrdot: "\u22D7",
  gtreqless: "\u22DB",
  gtreqqless: "\u2A8C",
  gtrless: "\u2277",
  lessapprox: "\u2A85",
  lessdot: "\u22D6",
  lesseqgtr: "\u22DA",
  lesseqqgtr: "\u2A8B",
  lessgtr: "\u2276",
  lnapprox: "\u2A89",
  lneq: "\u2A87",
  lneqq: "\u2268",
  lnsim: "\u22E6",
  ncong: "\u2247",
  ngtr: "\u226F",
  nless: "\u226E",
  nprec: "\u2280",
  nsucc: "\u2281",
  npreceq: "\u22E0",
  nsucceq: "\u22E1",
  nsim: "\u2241",
  nparallel: "\u2226",
  nshortmid: "\u2224",
  nshortparallel: "\u2226",
  nsupseteq: "\u2289",
  nsubset: "\u2284",
  nsupset: "\u2285",
  ntriangleleft: "\u22EA",
  ntriangleright: "\u22EB",
  ntrianglelefteq: "\u22EC",
  ntrianglerighteq: "\u22ED",
  nvdash: "\u22AC",
  nvDash: "\u22AD",
  nVdash: "\u22AE",
  nVDash: "\u22AF",
  precapprox: "\u2AB7",
  preccurlyeq: "\u227C",
  preceq: "\u2AAF",
  precsim: "\u227E",
  precnsim: "\u22E8",
  precneqq: "\u2AB5",
  succapprox: "\u2AB8",
  succcurlyeq: "\u227D",
  succeq: "\u2AB0",
  succsim: "\u227F",
  succnsim: "\u22E9",
  succneqq: "\u2AB6",
  sqsubset: "\u228F",
  sqsupset: "\u2290",
  sqsupseteq: "\u2292",
  Subset: "\u22D0",
  Supset: "\u22D1",
  subseteqq: "\u2AC5",
  supseteqq: "\u2AC6",
  subsetneqq: "\u2ACB",
  supsetneqq: "\u2ACC",
  thicksim: "\u223C",
  thickapprox: "\u2248",
  trianglelefteq: "\u22B4",
  trianglerighteq: "\u22B5",
  vartriangle: "\u25B3",
  vartriangleleft: "\u22B2",
  vartriangleright: "\u22B3",
  vDash: "\u22A8",
  Vdash: "\u22A9",
  Vvdash: "\u22AA",
  smile: "\u2323",
  frown: "\u2322",
  between: "\u226C",
  pitchfork: "\u22D4",
  shortmid: "\u2223",
  shortparallel: "\u2225",
  varpropto: "\u221D",
  backepsilon: "\u03F6",
  notni: "\u220C",
  nni: "\u220C",
  multimap: "\u22B8",
  eqqcolon: "\u2255",
  coloneq: "\u2254",
  Coloneqq: "\u2A74",
  eqcolon: "\u2255",
  lesseqslant: "\u2A7D",
  nleqslant: "\u2A7D\u0338",
  ngeqslant: "\u2A7E\u0338",
  nleqq: "\u2270",
  ngeqq: "\u2271",
  gtreqslant: "\u2A96",
  nmodels: "\u22AD",
  sqsubsetneq: "\u22E4",
  // Arrows
  Lleftarrow: "\u21DA",
  Rrightarrow: "\u21DB",
  Lsh: "\u21B0",
  Rsh: "\u21B1",
  curvearrowleft: "\u21B6",
  curvearrowright: "\u21B7",
  circlearrowleft: "\u21BA",
  downdownarrows: "\u21CA",
  upuparrows: "\u21C8",
  leftleftarrows: "\u21C7",
  leftrightarrows: "\u21C6",
  rightleftarrows: "\u21C4",
  leftrightharpoons: "\u21CB",
  leftrightsquigarrow: "\u21AD",
  rightsquigarrow: "\u21DD",
  looparrowleft: "\u21AB",
  looparrowright: "\u21AC",
  twoheadleftarrow: "\u219E",
  twoheadrightarrow: "\u21A0",
  leftarrowtail: "\u21A2",
  rightarrowtail: "\u21A3",
  downharpoonleft: "\u21C3",
  downharpoonright: "\u21C2",
  upharpoonleft: "\u21BF",
  upharpoonright: "\u21BE",
  restriction: "\u21BE",
  leftharpoondown: "\u21BD",
  rightharpoondown: "\u21C1",
  nleftarrow: "\u219A",
  nrightarrow: "\u219B",
  nLeftarrow: "\u21CD",
  nRightarrow: "\u21CF",
  nleftrightarrow: "\u21AE",
  nLeftrightarrow: "\u21CE",
  Updownarrow: "\u21D5",
  dashrightarrow: "\u21E2",
  dashleftarrow: "\u21E0",
  mapsfrom: "\u21A4",
  Longmapsto: "\u27FE",
  longmapsfrom: "\u27FB",
  righttoleftarrow: "\u21C4",
  // Big operators and integrals
  iiiint: "\u2A0C",
  oiint: "\u222F",
  oiiint: "\u2230",
  intop: "\u222B",
  smallint: "\u222B",
  bigplus: "\u2A01",
  // Brackets
  llbracket: "\u27E6",
  rrbracket: "\u27E7",
  lgroup: "\u27EE",
  rgroup: "\u27EF",
  ulcorner: "\u231C",
  urcorner: "\u231D",
  llcorner: "\u231E",
  lrcorner: "\u231F",
  lmoustache: "\u23B0",
  rmoustache: "\u23B1",
  lparen: "(",
  rparen: ")",
  // Shapes, suits and the rest
  measuredangle: "\u2221",
  sphericalangle: "\u2222",
  bigstar: "\u2605",
  blacklozenge: "\u29EB",
  blacktriangle: "\u25B2",
  blacktriangledown: "\u25BC",
  blacktriangleleft: "\u25C0",
  blacktriangleright: "\u25B6",
  triangledown: "\u25BF",
  clubsuit: "\u2663",
  diamondsuit: "\u2662",
  heartsuit: "\u2661",
  spadesuit: "\u2660",
  varclubsuit: "\u2667",
  vardiamondsuit: "\u2666",
  varheartsuit: "\u2665",
  varspadesuit: "\u2664",
  Diamond: "\u25CA",
  maltese: "\u2720",
  surd: "\u221A",
  copyright: "\xA9",
  textcopyright: "\xA9",
  pounds: "\xA3",
  yen: "\xA5",
  euro: "\u20AC",
  S: "\xA7",
  P: "\xB6",
  textdegree: "\xB0",
  circledR: "\xAE",
  circledS: "\u24C8",
  hdots: "\u2026",
  iddots: "\u22F0",
  adots: "\u22F0",
  And: "&",
  infin: "\u221E",
  diameter: "\u2300",
  Diamondblack: "\u25C6",
  textasciitilde: "~",
  textbackslash: "\\",
  textbar: "|",
  textendash: "\u2013",
  textemdash: "\u2014"
};
var FUNCTIONS = /* @__PURE__ */ new Set([
  "sin",
  "cos",
  "tan",
  "cot",
  "sec",
  "csc",
  "arcsin",
  "arccos",
  "arctan",
  "sinh",
  "cosh",
  "tanh",
  "log",
  "ln",
  "lg",
  "exp",
  "lim",
  "liminf",
  "limsup",
  "max",
  "min",
  "sup",
  "inf",
  "det",
  "dim",
  "ker",
  "deg",
  "gcd",
  "arg",
  "Pr",
  "mod",
  "rank",
  "tr",
  "sgn",
  "hom",
  "lcm",
  "Tr",
  "diag",
  "argmax",
  "argmin",
  "span",
  "Var",
  "Cov",
  "erf",
  "csch",
  "sech",
  "coth",
  "arccot",
  "arcsec",
  "arccsc",
  "sh",
  "ch",
  "th",
  "tg",
  "ctg",
  "cth",
  "arctg",
  "arcctg",
  "injlim",
  "projlim",
  "codim",
  "id",
  "sign",
  "ord",
  "lub",
  "glb",
  "Ker",
  "Im",
  "End",
  "Aut",
  "Hom",
  "supp",
  "dom",
  "cod",
  "card",
  "rk",
  "Res",
  "vol",
  "corr",
  "plim",
  "esssup",
  "essinf",
  "adj",
  "proj"
]);
var ACCENTS = {
  vec: "\u2192",
  hat: "\u02C6",
  tilde: "\u02DC",
  dot: "\u02D9",
  ddot: "\xA8",
  dddot: "\u22EF",
  acute: "\xB4",
  grave: "`",
  check: "\u02C7",
  breve: "\u02D8",
  bar: "\xAF",
  mathring: "\u02DA"
};
var WIDE_ACCENTS = {
  widehat: "\u0302",
  widetilde: "\u0303",
  widecheck: "\u030C",
  overrightarrow: "\u2192",
  overleftarrow: "\u2190",
  overleftrightarrow: "\u2194",
  Overrightarrow: "\u21D2",
  overgroup: "\u23E0",
  overlinesegment: "\u2194"
};
var WIDE_DRAWN = { "\u0303": "mx-widetilde", "\u030C": "mx-widecheck" };
var UNDER_ACCENTS = {
  underrightarrow: "\u2192",
  underleftarrow: "\u2190",
  underleftrightarrow: "\u2194",
  undergroup: "\u23E1",
  utilde: "\u02DC"
};
var DOUBLE = {
  C: "\u2102",
  H: "\u210D",
  N: "\u2115",
  P: "\u2119",
  Q: "\u211A",
  R: "\u211D",
  Z: "\u2124"
};
function doubleStruck(c) {
  if (DOUBLE[c]) return DOUBLE[c];
  if (/[A-Z]/.test(c)) return String.fromCodePoint(120120 + c.charCodeAt(0) - 65);
  if (/[a-z]/.test(c)) return String.fromCodePoint(120146 + c.charCodeAt(0) - 97);
  if (/[0-9]/.test(c)) return String.fromCodePoint(120792 + c.charCodeAt(0) - 48);
  return c;
}
function script(c) {
  const special = { B: "\u212C", E: "\u2130", F: "\u2131", H: "\u210B", I: "\u2110", L: "\u2112", M: "\u2133", R: "\u211B" };
  if (special[c]) return special[c];
  if (/[A-Z]/.test(c)) return String.fromCodePoint(119964 + c.charCodeAt(0) - 65);
  return c;
}
function fraktur(c) {
  const special = { C: "\u212D", H: "\u210C", I: "\u2111", R: "\u211C", Z: "\u2128" };
  if (special[c]) return special[c];
  if (/[A-Z]/.test(c)) return String.fromCodePoint(120068 + c.charCodeAt(0) - 65);
  if (/[a-z]/.test(c)) return String.fromCodePoint(120094 + c.charCodeAt(0) - 97);
  return c;
}
var DELIMS = {
  "(": "(",
  ")": ")",
  "[": "[",
  "]": "]",
  "|": "|",
  "/": "/",
  "<": "\u27E8",
  ">": "\u27E9",
  "\\{": "{",
  "\\}": "}",
  "\\|": "\u2016",
  "\\lbrace": "{",
  "\\rbrace": "}",
  "\\langle": "\u27E8",
  "\\rangle": "\u27E9",
  "\\vert": "|",
  "\\Vert": "\u2016",
  "\\lvert": "|",
  "\\rvert": "|",
  "\\lVert": "\u2016",
  "\\rVert": "\u2016",
  "\\lfloor": "\u230A",
  "\\rfloor": "\u230B",
  "\\lceil": "\u2308",
  "\\rceil": "\u2309",
  "\\lbrack": "[",
  "\\rbrack": "]",
  "\\backslash": "\u2216",
  "\\uparrow": "\u2191",
  "\\downarrow": "\u2193",
  "\\.": "",
  ".": ""
};
var BIG_SIZES = {
  big: 1.2,
  bigl: 1.2,
  bigr: 1.2,
  bigm: 1.2,
  Big: 1.6,
  Bigl: 1.6,
  Bigr: 1.6,
  Bigm: 1.6,
  bigg: 2,
  biggl: 2,
  biggr: 2,
  biggm: 2,
  Bigg: 2.4,
  Biggl: 2.4,
  Biggr: 2.4,
  Biggm: 2.4
};
var ENVIRONMENTS = {
  matrix: { open: "", close: "", kind: "matrix" },
  smallmatrix: { open: "", close: "", kind: "matrix" },
  array: { open: "", close: "", kind: "matrix" },
  subarray: { open: "", close: "", kind: "matrix" },
  pmatrix: { open: "(", close: ")", kind: "matrix" },
  bmatrix: { open: "[", close: "]", kind: "matrix" },
  Bmatrix: { open: "{", close: "}", kind: "matrix" },
  vmatrix: { open: "|", close: "|", kind: "matrix" },
  Vmatrix: { open: "\u2016", close: "\u2016", kind: "matrix" },
  cases: { open: "{", close: "", kind: "cases", align: "l" },
  dcases: { open: "{", close: "", kind: "cases", align: "l" },
  rcases: { open: "", close: "}", kind: "cases", align: "l" },
  aligned: { open: "", close: "", kind: "aligned", align: "rl" },
  align: { open: "", close: "", kind: "aligned", align: "rl" },
  alignat: { open: "", close: "", kind: "aligned", align: "rl" },
  alignedat: { open: "", close: "", kind: "aligned", align: "rl" },
  flalign: { open: "", close: "", kind: "aligned", align: "rl" },
  eqnarray: { open: "", close: "", kind: "aligned", align: "rcl" },
  split: { open: "", close: "", kind: "aligned", align: "rl" },
  gather: { open: "", close: "", kind: "aligned", align: "c" },
  gathered: { open: "", close: "", kind: "aligned", align: "c" },
  equation: { open: "", close: "", kind: "aligned", align: "c" },
  multline: { open: "", close: "", kind: "aligned", align: "c" }
};
var BIG_OPERATORS = /* @__PURE__ */ new Set(["\u2211", "\u220F", "\u2210", "\u22C3", "\u22C2", "\u2A01", "\u2A02", "\u2A00", "\u2A04", "\u2A06", "\u2A05", "\u22C1", "\u22C0"]);
var LIMIT_FUNCTIONS = /* @__PURE__ */ new Set(["lim", "liminf", "limsup", "max", "min", "sup", "inf", "argmax", "argmin", "injlim", "projlim", "det", "gcd", "Pr", "plim", "esssup", "essinf"]);
function environmentEnd(s, from) {
  const re = /\\(begin|end)\s*\{[^}]*\}/g;
  re.lastIndex = from;
  let depth2 = 1;
  let m2;
  while (m2 = re.exec(s)) {
    depth2 += m2[1] === "begin" ? 1 : -1;
    if (depth2 === 0) return { start: m2.index, end: m2.index + m2[0].length };
  }
  return null;
}
function splitTop(body, at2) {
  const parts = [];
  let depth2 = 0;
  let from = 0;
  for (let i = 0; i < body.length; i++) {
    const c = body[i];
    if (c === "{") depth2++;
    else if (c === "}") depth2--;
    else if (c === "\\") {
      if (body.startsWith("\\begin", i)) depth2++;
      else if (body.startsWith("\\end", i)) depth2--;
      if (body[i + 1] === "\\" && at2 === "row" && depth2 === 0) {
        parts.push(body.slice(from, i));
        i += 2;
        const space = /^\s*\[[^\]]*\]/.exec(body.slice(i));
        if (space) i += space[0].length;
        from = i;
        i--;
        continue;
      }
      i++;
    } else if (c === "&" && at2 === "cell" && depth2 === 0) {
      parts.push(body.slice(from, i));
      from = i + 1;
    }
  }
  parts.push(body.slice(from));
  return parts;
}
var Parser = class _Parser {
  constructor(s) {
    __publicField(this, "i", 0);
    /** How many one-argument \braket{a} drew their argument twice. */
    __publicField(this, "doubled", 0);
    __publicField(this, "s");
    /** How many \left are open: only then does \right end what is being read. */
    __publicField(this, "fences", 0);
    this.s = s;
  }
  parse() {
    const out = [];
    while (this.i < this.s.length) {
      const c = this.s[this.i];
      if (c === "}") break;
      if (/\s/.test(c)) {
        this.i++;
        continue;
      }
      if (this.fences > 0 && /^\\right(?![A-Za-z])/.test(this.s.slice(this.i, this.i + 7))) break;
      if (c === "^" || c === "_") {
        this.i++;
        const arg = this.atom();
        const last = out.pop() ?? null;
        if (c === "^" && last?.t !== "sup" && isPrimes(arg)) {
          if (last) out.push(last);
          out.push(...primes(arg));
          continue;
        }
        const node2 = last && last.t === "sup" && (c === "^" ? !last.sup : !last.sub) ? last : { t: "sup", base: last, sup: null, sub: null };
        if (c === "^") node2.sup = arg;
        else node2.sub = arg;
        out.push(node2);
        continue;
      }
      const atom = this.atom();
      if (atom) out.push(atom);
    }
    return out;
  }
  /** The whole formula: a "}" with no "{" is skipped, not the end of it. */
  parseAll() {
    const out = this.parse();
    while (this.i < this.s.length) {
      this.i++;
      out.push(...this.parse());
    }
    return out;
  }
  group() {
    this.i++;
    const fences = this.fences;
    this.fences = 0;
    const c = this.parse();
    this.fences = fences;
    if (this.s[this.i] === "}") this.i++;
    return { t: "group", c };
  }
  /** One argument: a group, a command, or one character. */
  atom() {
    const s = this.s;
    while (/\s/.test(s[this.i] ?? "")) this.i++;
    if (this.i >= s.length) return null;
    const c = s[this.i];
    if (c === "{") return this.group();
    if (c === "\\") return this.command();
    if (c === "'") {
      this.i++;
      return { t: "sym", v: "\u2032", upright: true };
    }
    this.i++;
    if (c === "~") return { t: "sym", v: " ", upright: true };
    if (c === "&") return null;
    if (c === "-") return { t: "sym", v: "\u2212", upright: true };
    return { t: "sym", v: c, upright: !/[A-Za-z]/.test(c) };
  }
  name() {
    const s = this.s;
    this.i++;
    const m2 = /^[A-Za-z]+/.exec(s.slice(this.i));
    if (m2) {
      this.i += m2[0].length;
      if (s[this.i] === "*") this.i++;
      return m2[0];
    }
    return s[this.i++] ?? "";
  }
  /** A delimiter after \left, \right, \middle or \big: "(" or "\langle", "." for none. */
  delimiter() {
    while (/\s/.test(this.s[this.i] ?? "")) this.i++;
    const s = this.s;
    if (s[this.i] === "\\") {
      const m2 = /^\\([A-Za-z]+|.)/.exec(s.slice(this.i));
      if (!m2) return "";
      this.i += m2[0].length;
      return DELIMS[m2[0]] ?? SYMBOLS[m2[1]] ?? "";
    }
    const c = s[this.i++] ?? "";
    return DELIMS[c] ?? c;
  }
  /** A braced argument read as words, unparsed: \color{red}, \hspace{1em}… */
  raw() {
    while (/\s/.test(this.s[this.i] ?? "")) this.i++;
    if (this.s[this.i] !== "{") return "";
    let depth2 = 0;
    const start = this.i + 1;
    for (; this.i < this.s.length; this.i++) {
      if (this.s[this.i] === "{") depth2++;
      else if (this.s[this.i] === "}" && --depth2 === 0) break;
    }
    const words2 = this.s.slice(start, this.i);
    this.i++;
    return words2;
  }
  command() {
    const name = this.name();
    const arg = () => this.atom() ?? { t: "group", c: [] };
    switch (name) {
      case "frac":
      case "cfrac":
        return { t: "frac", num: arg(), den: arg() };
      case "dfrac":
      case "tfrac":
        return { t: "frac", num: arg(), den: arg(), size: name === "dfrac" ? "display" : "text" };
      case "binom":
      case "dbinom":
      case "tbinom": {
        const top = arg();
        const bottom = arg();
        const size = name === "dbinom" ? "display" : name === "tbinom" ? "text" : void 0;
        return { t: "fence", open: "(", body: [{ t: "frac", num: top, den: bottom, line: false, size }], close: ")" };
      }
      case "pmod":
        return { t: "group", c: [{ t: "sym", v: "\u2003", upright: true }, this.fenced("(", { t: "group", c: [{ t: "op", name: "mod" }, arg()] }, ")")] };
      case "bmod":
        return { t: "group", c: [{ t: "sym", v: "\u205F", upright: true }, { t: "op", name: "mod" }, { t: "sym", v: "\u205F", upright: true }] };
      case "cancel":
      case "bcancel":
      case "xcancel":
      case "sout":
        return { t: "cancel", kind: name, body: arg() };
      case "substack": {
        const rows = splitTop(this.raw(), "row").map((r) => [{ t: "group", c: new _Parser(r.trim()).parseAll() }]);
        return { t: "matrix", rows, open: "", close: "", align: ["c"], kind: "matrix", small: true };
      }
      case "displaystyle":
      case "textstyle": {
        const body = { t: "group", c: this.parse() };
        return { t: "style", style: name === "displaystyle" ? "display" : "textstyle", body };
      }
      case "sqrt": {
        let index = null;
        if (this.s[this.i] === "[") {
          const end = this.s.indexOf("]", this.i);
          if (end > 0) {
            index = { t: "group", c: new _Parser(this.s.slice(this.i + 1, end)).parse() };
            this.i = end + 1;
          }
        }
        return { t: "sqrt", body: arg(), index };
      }
      case "overline":
        return { t: "over", body: arg() };
      case "underline":
        return { t: "over", body: arg(), under: true };
      // \vect{v} and \vv{v}: the vector macros of many notes and packages.
      case "vect":
      case "vv":
      case "Vec":
        return { t: "accent", mark: ACCENTS.vec, body: arg() };
      case "overbrace":
        return { t: "stack", top: { t: "sym", v: "\u23DE", upright: true }, body: arg(), bottom: null };
      case "underbrace":
        return { t: "stack", top: null, body: arg(), bottom: { t: "sym", v: "\u23DF", upright: true } };
      case "overset":
      case "stackrel": {
        const top = arg();
        return { t: "stack", top, body: arg(), bottom: null };
      }
      case "underset": {
        const bottom = arg();
        return { t: "stack", top: null, body: arg(), bottom };
      }
      case "xrightarrow":
      case "xleftarrow":
      case "xRightarrow":
      case "xLeftarrow":
      case "xleftrightarrow": {
        const below = this.optional();
        const arrows = { xrightarrow: "\u27F6", xleftarrow: "\u27F5", xRightarrow: "\u27F9", xLeftarrow: "\u27F8", xleftrightarrow: "\u27F7" };
        return { t: "stack", top: arg(), body: { t: "sym", v: arrows[name], upright: true }, bottom: below };
      }
      case "boxed":
      case "fbox":
        return { t: "box", body: arg() };
      case "mathbb":
      case "Bbb":
        return this.mapped(arg(), doubleStruck);
      case "mathcal":
      case "mathscr":
        return this.mapped(arg(), script);
      case "mathfrak":
        return this.mapped(arg(), fraktur);
      case "mathbf":
      case "bf":
      case "vb":
      case "vectorbold":
      case "textbf":
        return name === "textbf" ? this.text("bold") : { t: "style", style: "bold", body: arg() };
      case "boldsymbol":
      case "bm":
      case "pmb":
        return { t: "style", style: "boldit", body: arg() };
      case "mathit":
      case "it":
        return { t: "style", style: "italic", body: arg() };
      case "mathrm":
      case "operatorname":
      case "mathsf":
      case "mathtt":
      case "rm":
      case "mathup":
        return { t: "style", style: "upright", body: arg() };
      case "text":
      case "textrm":
      case "textit":
      case "mbox":
      case "textnormal":
      case "textsf":
      case "texttt":
      case "hbox":
        return this.text("text");
      case "left": {
        const open = this.delimiter();
        this.fences++;
        const body = this.parse();
        this.fences--;
        let close = "";
        if (this.s.startsWith("\\right", this.i)) {
          this.i += "\\right".length;
          close = this.delimiter();
        }
        return { t: "fence", open, body, close };
      }
      case "right": {
        const d = this.delimiter();
        return d ? { t: "sym", v: d, upright: true } : null;
      }
      case "middle":
        return { t: "delim", v: this.delimiter() };
      case "begin":
        return this.environment();
      case "end": {
        arg();
        return null;
      }
      case "\\":
      case "newline":
      case "cr": {
        const space = /^\s*\[[^\]]*\]/.exec(this.s.slice(this.i));
        if (space) this.i += space[0].length;
        return null;
      }
      case "scriptstyle":
      case "scriptscriptstyle":
      case "limits":
      case "nolimits":
      case "notag":
      case "nonumber":
      case "hline":
      case "hdashline":
      case "nobreak":
      case "allowbreak":
      case "relax":
      case "strut":
      case "centering":
      case "small":
      case "large":
      case "Large":
      case "normalsize":
      case "footnotesize":
      case "tiny":
      case "huge":
      case "Huge":
        return null;
      case "label":
      case "hspace":
      case "vspace":
      case "phantom":
      case "vphantom":
      case "hphantom":
      case "kern":
      case "mkern":
      case "hskip":
      case "mskip":
        if (/^\s*\{/.test(this.s.slice(this.i))) this.raw();
        else this.dimension();
        return name === "hspace" || name === "phantom" || name === "hphantom" ? { t: "sym", v: " ", upright: true } : null;
      case "color":
        this.raw();
        return null;
      case "textcolor":
      case "colorbox":
        this.raw();
        return arg();
      case "tag":
        return { t: "style", style: "upright", body: { t: "sym", v: `  (${this.raw()})`, upright: true } };
      // The physics package's notation, which answers copy from LaTeX sources:
      // \dd x, \dv{f}{x}, \pdv{f}{x}, \abs{x}, \norm{v}, \vb{F}, bra-kets…
      case "dd":
      case "differential": {
        const order = this.optional();
        const d = order ? { t: "sup", base: { t: "sym", v: "d", upright: true }, sup: order, sub: null } : { t: "sym", v: "d", upright: true };
        return this.s[this.i] === "{" ? { t: "group", c: [d, arg()] } : d;
      }
      case "dv":
      case "derivative":
        return this.derivative("d");
      case "pdv":
      case "partialderivative":
        return this.derivative("\u2202");
      case "abs":
      case "absolutevalue":
        return this.fenced("|", arg(), "|");
      case "norm":
        return this.fenced("\u2016", arg(), "\u2016");
      case "ev":
      case "expval":
      case "expectationvalue":
        return this.fenced("\u27E8", arg(), "\u27E9");
      case "bra":
        return this.fenced("\u27E8", arg(), "|");
      case "ket":
        return this.fenced("|", arg(), "\u27E9");
      case "braket": {
        const before = this.doubled;
        const a = arg();
        let b;
        if (this.s[this.i] === "{") b = arg();
        else if (this.doubled > before) b = { t: "sym", v: "\u2026", upright: true };
        else {
          b = a;
          this.doubled++;
        }
        return this.fenced("\u27E8", { t: "group", c: [a, { t: "sym", v: "|", upright: true }, b] }, "\u27E9");
      }
      case "vu":
      case "vectorunit":
        return { t: "style", style: "bold", body: { t: "accent", mark: ACCENTS.hat, body: arg() } };
      case "grad":
      case "gradient":
        return { t: "sym", v: "\u2207", upright: true };
      case "curl":
        return { t: "sym", v: "\u2207\xD7", upright: true };
      case "divergence":
        return { t: "sym", v: "\u2207\xB7", upright: true };
      case "order":
        return { t: "group", c: [{ t: "sym", v: "O", upright: false }, this.fenced("(", arg(), ")")] };
      case "qty":
      case "quantity":
        return this.s[this.i] === "{" ? this.fenced("{", arg(), "}") : null;
      case "not": {
        const next = this.atom();
        if (next && next.t === "sym") return { t: "sym", v: `${next.v}\u0338`, upright: true };
        return next;
      }
    }
    if (name in BIG_SIZES) {
      const v = this.delimiter();
      return v ? { t: "big", v, scale: BIG_SIZES[name] } : null;
    }
    if (ACCENTS[name]) return { t: "accent", mark: ACCENTS[name], body: arg() };
    if (WIDE_ACCENTS[name]) return { t: "accent", mark: WIDE_ACCENTS[name], body: arg(), stretchy: true };
    if (UNDER_ACCENTS[name]) return { t: "accent", mark: UNDER_ACCENTS[name], body: arg(), stretchy: true, under: true };
    if (FUNCTIONS.has(name)) return { t: "op", name };
    if (name in SYMBOLS) return { t: "sym", v: SYMBOLS[name], upright: true };
    while (this.s[this.i] === " ") this.i++;
    if (this.s[this.i] === "{") return arg();
    return { t: "sym", v: name, upright: true };
  }
  /** A TeX length right here (\kern 2pt, \hskip-1mu), skipped. */
  dimension() {
    const m2 = /^\s*-?[\d.]+\s*[a-z]{2}/.exec(this.s.slice(this.i));
    if (m2) this.i += m2[0].length;
  }
  /** `[…]` right here, if there is one: \dd[3]{x}, \dv[2]{f}{x}. */
  optional() {
    if (this.s[this.i] !== "[") return null;
    const end = this.s.indexOf("]", this.i);
    if (end < 0) return null;
    const inside = new _Parser(this.s.slice(this.i + 1, end)).parse();
    this.i = end + 1;
    return { t: "group", c: inside };
  }
  /** `open` body `close`, upright. */
  fenced(open, body, close) {
    return { t: "group", c: [{ t: "sym", v: open, upright: true }, body, { t: "sym", v: close, upright: true }] };
  }
  /** \dv{f}{x} as df/dx, \dv{x} as d/dx, \dv[2]{f}{x} as d²f/dx²; `d` is "d" or "∂". */
  derivative(d) {
    const order = this.optional();
    const mark = () => order ? { t: "sup", base: { t: "sym", v: d, upright: true }, sup: order, sub: null } : { t: "sym", v: d, upright: true };
    const first = this.atom() ?? { t: "group", c: [] };
    while (this.s[this.i] === " ") this.i++;
    if (this.s[this.i] !== "{") {
      const by2 = order ? { t: "sup", base: first, sup: order, sub: null } : first;
      return { t: "frac", num: mark(), den: { t: "group", c: [{ t: "sym", v: d, upright: true }, by2] } };
    }
    const by = this.atom() ?? { t: "group", c: [] };
    const den = { t: "group", c: [{ t: "sym", v: d, upright: true }, order ? { t: "sup", base: by, sup: order, sub: null } : by] };
    return { t: "frac", num: { t: "group", c: [mark(), first] }, den };
  }
  /** \text{…}: what is inside, as words; $…$ in it is math again. */
  text(style) {
    while (this.s[this.i] === " ") this.i++;
    if (this.s[this.i] !== "{") return { t: "group", c: [] };
    const words2 = this.raw();
    const parts = words2.split(/(?<!\\)\$((?:\\\$|[^$])*?)(?<!\\)\$/).map(
      (part, k) => k % 2 ? { t: "group", c: new _Parser(part).parseAll() } : { t: "sym", v: part.replace(/\\([{}$%&#_ ])/g, "$1"), upright: true }
    );
    const body = parts.length === 1 ? parts[0] : { t: "group", c: parts };
    if (style === "bold") return { t: "style", style: "text", body: { t: "style", style: "bold", body } };
    return { t: "style", style: "text", body };
  }
  mapped(node2, f) {
    const flat = flatten(node2);
    return { t: "sym", v: [...flat].map(f).join(""), upright: true };
  }
  /** \begin{pmatrix} a & b \\ c & d \end{pmatrix}, cases, aligned, array… */
  environment() {
    const env = this.raw().trim();
    const base = env.replace(/\*$/, "");
    const spec = ENVIRONMENTS[base] ?? { open: "", close: "", kind: "matrix" };
    let columns = spec.align ?? "";
    if (base === "array" || base === "subarray") columns = this.raw().replace(/[^lcr]/g, "");
    else if (base === "alignat" || base === "alignedat") this.raw();
    else if (env.endsWith("*") && this.s[this.i] === "[") {
      const end2 = this.s.indexOf("]", this.i);
      if (end2 > 0) {
        columns = this.s.slice(this.i + 1, end2).replace(/[^lcr]/g, "");
        this.i = end2 + 1;
      }
    }
    const end = environmentEnd(this.s, this.i);
    const body = this.s.slice(this.i, end ? end.start : void 0);
    this.i = end ? end.end : this.s.length;
    const rows = splitTop(body, "row").filter((r, k, all) => r.trim() !== "" || k < all.length - 1).map((r) => splitTop(r, "cell").map((cell) => ({ t: "group", c: new _Parser(cell.trim()).parseAll() })));
    const cols = Math.max(1, ...rows.map((r) => r.length));
    const align = [];
    for (let k = 0; k < cols; k++) {
      if (spec.kind === "aligned" && columns === "rl") align.push(k % 2 ? "l" : "r");
      else align.push(columns[k] ?? columns[columns.length - 1] ?? "c");
    }
    return { t: "matrix", rows, open: spec.open, close: spec.close, align, kind: spec.kind };
  }
};
function flatten(node2) {
  switch (node2.t) {
    case "sym":
      return node2.v;
    case "group":
      return node2.c.map(flatten).join("");
    case "style":
      return flatten(node2.body);
    default:
      return "";
  }
}
var MATHML = "http://www.w3.org/1998/Math/MathML";
function m(tag, attrs = {}, ...children) {
  const el2 = document.createElementNS(MATHML, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el2.className = v;
    else el2.setAttribute(k, v);
  }
  for (const c of children) if (c != null) el2.append(c);
  return el2;
}
var RELATIONS = /* @__PURE__ */ new Set([..."=<>\u2264\u2265\u2260\u2248\u223C\u2243\u2245\u2261\u221D\u226A\u226B\u227A\u227B\u2208\u2209\u220B\u2282\u2283\u2286\u2287\u228A\u228B\u2288\u2291\u2192\u2190\u2194\u21D2\u21D0\u21D4\u27F9\u27F8\u27FA\u21A6\u27F6\u27F5\u27F7\u27FC\u21DD\u21CC\u2225\u22A5\u225C\u2250\u2254\u224D\u22A8\u22A2\u22A3\u2272\u2273\u2A7D\u2A7E\u2270\u2271"]);
var BINARY = /* @__PURE__ */ new Set([..."+\u2212\xD7\xF7\xB1\u2213\xB7\u22C5\u2217\u22C6\u2218\u222A\u2229\u2216\u2227\u2228\u2295\u2296\u2297\u2299\u2298\u228E\u2294\u2293"]);
var INTEGRALS = /* @__PURE__ */ new Set([..."\u222B\u222C\u222D\u222E\u222F\u2230\u2A0C"]);
var BRACKETS = /* @__PURE__ */ new Set([..."()[]{}|\u2016\u27E8\u27E9\u230A\u230B\u2308\u2309\u27E6\u27E7\u27EE\u27EF\u231C\u231D\u231E\u231F\u23B0\u23B1"]);
var ORDINARY = /* @__PURE__ */ new Set([..."\u2202\u2207\u221E\u2205\u2220\u2221\u2222\u221F\u2234\u2235\u22A4\u22A5\u25B3\u25BD\u25CA\u25A1\u25A0\u2605"]);
var GREEK_SMALL = /^[α-ωϑϕϖϰϱϵϝ]$/u;
var UPRIGHT_LETTERS = /^[ΓΔΘΛΞΠΣΥΦΨΩ∇ℏℓ℘ℜℑℵℶℷℸð℧Ⅎ⅁]$/u;
var SPACE_WIDTHS = { "\u2009": 0.1667, "\u205F": 0.2222, "\u2004": 0.2778, "\u2002": 0.5, "\u2003": 1, " ": 0.3333 };
function isOperatorChar(c) {
  if (ORDINARY.has(c)) return false;
  if (RELATIONS.has(c) || BINARY.has(c) || BRACKETS.has(c) || INTEGRALS.has(c) || BIG_OPERATORS.has(c)) return true;
  if (",;:.!?/\u2032\u2033\u2034\u2200\u2203\u2204\xAC&".includes(c)) return true;
  const cp = c.codePointAt(0) ?? 0;
  return cp >= 8592 && cp <= 8703 || // arrows
  cp >= 8704 && cp <= 8959 || // mathematical operators
  cp >= 10224 && cp <= 10239 || // long arrows
  cp >= 10496 && cp <= 10623 || // more arrows
  cp >= 10752 && cp <= 11007 || // more operators
  cp >= 8968 && cp <= 8971 || // floor and ceiling
  cp >= 9182 && cp <= 9183;
}
var letterStyle = null;
var inText = false;
var ITALIC_HOLES = { h: "\u210E" };
function styled(c, style) {
  const upper = /[A-Z]/.test(c);
  const lower = /[a-z]/.test(c);
  const digit = /[0-9]/.test(c);
  const at2 = (base, from) => String.fromCodePoint(base + c.charCodeAt(0) - from.charCodeAt(0));
  switch (style) {
    case "bold":
      if (upper) return at2(119808, "A");
      if (lower) return at2(119834, "a");
      if (digit) return at2(120782, "0");
      return c;
    case "boldit":
      if (upper) return at2(119912, "A");
      if (lower) return at2(119938, "a");
      if (digit) return at2(120782, "0");
      return c;
    case "italic":
      if (ITALIC_HOLES[c]) return ITALIC_HOLES[c];
      if (upper) return at2(119860, "A");
      if (lower) return at2(119886, "a");
      return c;
    default:
      return c;
  }
}
function symbol(v, upright) {
  if (inText) return m("mtext", {}, v.replace(/ /g, "\xA0"));
  if (v === "") return m("mspace", { width: "-0.1667em" });
  if (/^\s+$/u.test(v)) {
    const width = [...v].reduce((sum, c) => sum + (SPACE_WIDTHS[c] ?? 0.25), 0);
    return m("mspace", { width: `${width.toFixed(4)}em` });
  }
  const chars = [...v];
  if (/^[0-9]+$/.test(v)) return m("mn", {}, letterStyle ? chars.map((c) => styled(c, letterStyle)).join("") : v);
  if (chars.length === 1 && /[A-Za-z]/.test(v)) {
    if (letterStyle && letterStyle !== "upright") return m("mi", { mathvariant: "normal" }, styled(v, letterStyle));
    if (letterStyle === "upright" || upright) return m("mi", { mathvariant: "normal" }, v);
    return m("mi", {}, v);
  }
  if (chars.length === 1 && isOperatorChar(v)) {
    const attrs = {};
    if (BRACKETS.has(v)) Object.assign(attrs, { stretchy: "false", lspace: "0", rspace: "0" });
    if (v === "/") Object.assign(attrs, { stretchy: "false", lspace: "0", rspace: "0" });
    if (RELATIONS.has(v)) attrs.class = "mx-rel";
    if ("\u27F9\u27F8\u27FA".includes(v)) Object.assign(attrs, { lspace: "0.5556em", rspace: "0.5556em" });
    if (INTEGRALS.has(v)) Object.assign(attrs, { lspace: "0.1667em", rspace: "0.0833em" });
    if (BIG_OPERATORS.has(v)) Object.assign(attrs, { lspace: "0.1667em", rspace: "0.1667em" });
    if (v === "\u2032" || v === "\u2033" || v === "\u2034") Object.assign(attrs, { class: "mx-prime", lspace: "0", rspace: "0" });
    return m("mo", attrs, v);
  }
  if (chars.length === 1) {
    if (GREEK_SMALL.test(v) && !letterStyle) return m("mi", {}, v);
    if (letterStyle === "bold" || letterStyle === "boldit") return m("mi", { mathvariant: "normal", class: "mx-bold" }, v);
    if (UPRIGHT_LETTERS.test(v) || upright) return m("mi", { mathvariant: "normal" }, v);
    return m("mi", {}, v);
  }
  if (/^\p{L}+$/u.test(v)) return m("mi", { mathvariant: "normal" }, v);
  if (chars.length <= 3 && chars.every((c) => isOperatorChar(c) || /\p{M}/u.test(c) || ORDINARY.has(c))) return m("mo", {}, v);
  return m("mtext", {}, v.replace(/ /g, "\xA0"));
}
var OP_NAMES = {
  liminf: "lim\u2009inf",
  limsup: "lim\u2009sup",
  argmax: "arg\u2009max",
  argmin: "arg\u2009min",
  injlim: "inj\u2009lim",
  projlim: "proj\u2009lim",
  esssup: "ess\u2009sup",
  essinf: "ess\u2009inf"
};
function opName(name) {
  return OP_NAMES[name] ?? name;
}
function isBigOperator(node2) {
  if (!node2) return false;
  if (node2.t === "sym") return BIG_OPERATORS.has(node2.v);
  if (node2.t === "op") return LIMIT_FUNCTIONS.has(node2.name);
  if (node2.t === "style") return node2.style === "upright" && LIMIT_FUNCTIONS.has(flatten(node2.body));
  return false;
}
var ACCENT_SKEW = {
  A: 175,
  B: 40,
  C: 238,
  D: 13,
  E: 114,
  F: 154,
  G: 203,
  H: 126,
  I: 127,
  J: 210,
  K: 120,
  L: 20,
  M: 140,
  N: 140,
  O: 114,
  P: 95,
  Q: 100,
  R: 18,
  S: 192,
  T: 106,
  U: 80,
  V: 122,
  W: 80,
  X: 114,
  Y: 108,
  Z: 144,
  a: 22,
  b: -50,
  c: 100,
  d: 182,
  e: 67,
  f: 219,
  g: 78,
  h: -75,
  i: 74,
  j: 153,
  k: -48,
  l: 35,
  m: -35,
  n: -35,
  o: 72,
  p: -6,
  q: 126,
  r: 22,
  s: 62,
  t: 44,
  u: 19,
  v: 52,
  w: 47,
  x: 43,
  y: 59,
  z: 104,
  \u03B1: 72,
  \u03B2: 154,
  \u03B4: 113,
  \u03B5: 51,
  \u03B6: 94,
  \u03B7: 24,
  \u03B8: 76,
  \u03B9: 7,
  \u03BA: 43,
  \u03BB: -54,
  \u03BC: 48,
  \u03BD: 50,
  \u03BE: 66,
  \u03C0: 43,
  \u03C1: 96,
  \u03C4: 50,
  \u03C5: 36,
  \u03C6: 28,
  \u03C7: 18,
  \u03C8: 144,
  \u03C9: 34,
  "\u03F5": 66,
  \u03D1: 116,
  \u03F0: 53,
  \u03D5: 125,
  \u03F1: 102,
  \u03D6: 39
};
var ACCENT_LIFT = {
  "\xAF": 125,
  "\u02C6": 65,
  "\u02DC": 95,
  "\u02D9": 93,
  "\xA8": 93,
  "\xB4": 50,
  "`": 50,
  "\u02C7": 64,
  "\u02D8": 65,
  "\u02DA": 62,
  "\u2192": 65
};
var VEC_SCALE = 0.72;
function accentSkew(node2, style) {
  if (node2.t === "group" && node2.c.length === 1) return accentSkew(node2.c[0], style);
  if (node2.t === "accent" && !node2.under && !node2.stretchy) return accentSkew(node2.body, style);
  if (node2.t === "style") return node2.style === "italic" ? accentSkew(node2.body, "italic") : 0;
  if (node2.t !== "sym") return 0;
  const slanted = GREEK_SMALL.test(node2.v) ? !style : !node2.upright && (!style || style === "italic");
  return slanted ? (ACCENT_SKEW[node2.v] ?? 0) / 1e3 : 0;
}
function accent(node2) {
  const wide = node2.stretchy && !node2.under ? WIDE_DRAWN[node2.mark] : void 0;
  if (wide) return m("mrow", { class: wide }, draw(node2.body));
  const vec = node2.mark === "\u2192" && !node2.stretchy;
  const mark = m("mo", { stretchy: node2.stretchy ? "true" : "false", class: vec ? "mx-vec" : "mx-accent" }, node2.mark);
  if (node2.under) return m("munder", { accentunder: "true" }, draw(node2.body), mark);
  if (!node2.stretchy) {
    const em = (x) => `${+(x / (vec ? VEC_SCALE : 1)).toFixed(3)}em`;
    const skew = accentSkew(node2.body, letterStyle);
    const lift = (ACCENT_LIFT[node2.mark] ?? 0) / 1e3;
    const style = [lift ? `padding-bottom: ${em(lift)}` : "", skew ? `transform: translateX(${em(skew)})` : ""].filter(Boolean);
    if (style.length) mark.setAttribute("style", style.join("; "));
  }
  return m("mover", { accent: "true", class: node2.mark === "\u2192" ? "mx-vecover" : "" }, draw(node2.body), mark);
}
function noSpace(mo) {
  mo.setAttribute("lspace", "0");
  mo.setAttribute("rspace", "0");
  return mo;
}
function draw(node2) {
  switch (node2.t) {
    case "sym":
      return symbol(node2.v, node2.upright);
    case "op":
      return m("mi", { mathvariant: "normal", class: "mx-op" }, opName(node2.name));
    case "group":
      return drawAll(node2.c);
    case "sup": {
      const base = !node2.base ? m("mrow") : node2.base.t === "big" ? m("mrow", {}, noSpace(draw(node2.base))) : draw(node2.base);
      if (isBigOperator(node2.base)) {
        const b = node2.base;
        const op = b.t === "sym" ? m("mo", { movablelimits: "true", class: "mx-bigop" }, b.v) : m("mo", { movablelimits: "true", lspace: "0.1667em", rspace: "0.1667em", class: "mx-op" }, b.t === "op" ? opName(b.name) : flatten(b));
        const tag = node2.sub && node2.sup ? "munderover" : node2.sub ? "munder" : "mover";
        return m(tag, { class: "mx-limits" }, op, node2.sub ? draw(node2.sub) : null, node2.sup ? draw(node2.sup) : null);
      }
      if (node2.base?.t === "stack") {
        const tag = node2.sub && node2.sup ? "munderover" : node2.sub ? "munder" : "mover";
        return m(tag, { class: "mx-limits mx-noted" }, base, node2.sub ? draw(node2.sub) : null, node2.sup ? draw(node2.sup) : null);
      }
      const cls = node2.base?.t === "sym" && INTEGRALS.has(node2.base.v) ? "mx-script mx-int" : "mx-script";
      if (node2.sup && node2.sub) return m("msubsup", { class: cls }, base, draw(node2.sub), draw(node2.sup));
      if (node2.sup) return m("msup", { class: cls }, base, draw(node2.sup));
      return m("msub", { class: cls }, base, node2.sub ? draw(node2.sub) : m("mrow"));
    }
    case "frac": {
      const attrs = { class: "mx-frac" };
      if (node2.line === false) attrs.linethickness = "0";
      const frac = m("mfrac", attrs, draw(node2.num), draw(node2.den));
      if (node2.size === "display") return m("mrow", { displaystyle: "true" }, frac);
      if (node2.size === "text") return m("mrow", { displaystyle: "false" }, frac);
      return frac;
    }
    case "sqrt": {
      const root = m("mrow", { class: "mx-sqrt" }, draw(node2.body));
      if (!node2.index) return root;
      return m("mrow", { class: "mx-root" }, m("mpadded", { voffset: "0.55em", class: "mx-root-index" }, draw(node2.index)), root);
    }
    case "accent":
      return accent(node2);
    case "over":
      return m("mrow", { class: node2.under ? "mx-underline" : "mx-overline" }, draw(node2.body));
    case "style": {
      if (node2.style === "text") {
        const was2 = inText;
        inText = true;
        try {
          return m("mrow", { class: "mx-text" }, draw(node2.body));
        } finally {
          inText = was2;
        }
      }
      if (node2.style === "display" || node2.style === "textstyle") {
        return m("mrow", { displaystyle: node2.style === "display" ? "true" : "false" }, draw(node2.body));
      }
      const was = letterStyle;
      letterStyle = node2.style;
      try {
        return m("mrow", { class: `mx-${node2.style}` }, draw(node2.body));
      } finally {
        letterStyle = was;
      }
    }
    case "cancel":
      return m("mrow", { class: `mx-cancel mx-${node2.kind}` }, draw(node2.body));
    case "fence":
      return m("mrow", { class: "mx-fence" }, fenceMark(node2.open, "prefix"), drawAll(node2.body), fenceMark(node2.close, "postfix"));
    case "delim":
      return m("mo", { stretchy: "true", symmetric: "true", class: "mx-delim" }, node2.v);
    case "big":
      return m("mo", { stretchy: "true", symmetric: "true", minsize: `${node2.scale}em`, maxsize: `${node2.scale}em`, class: "mx-delim" }, node2.v);
    case "stack": {
      const body = draw(node2.body);
      const stretch = (n) => n && n.t === "sym" && isOperatorChar(n.v) ? m("mo", { stretchy: "true" }, n.v) : n ? draw(n) : null;
      const base = node2.body.t === "sym" && isOperatorChar(node2.body.v) ? m("mo", { stretchy: "true", class: "mx-xarrow" }, node2.body.v) : body;
      if (node2.top?.t === "sym" && node2.top.v === "\u23DE") return m("mrow", { class: "mx-stack mx-overbrace" }, base);
      if (node2.bottom?.t === "sym" && node2.bottom.v === "\u23DF") return m("mrow", { class: "mx-stack mx-underbrace" }, base);
      if (node2.top && node2.bottom) return m("munderover", { class: "mx-stack" }, base, stretch(node2.bottom), stretch(node2.top));
      if (node2.top) return m("mover", { class: "mx-stack" }, base, stretch(node2.top));
      if (node2.bottom) return m("munder", { class: "mx-stack" }, base, stretch(node2.bottom));
      return base;
    }
    case "box":
      return m("mrow", { class: "mx-box" }, draw(node2.body));
    case "matrix":
      return matrix(node2);
  }
}
function fenceMark(v, form) {
  if (!v) return null;
  return m("mo", { stretchy: "true", symmetric: "false", fence: "true", form, class: "mx-delim" }, v);
}
function matrix(node2) {
  const cols = Math.max(1, ...node2.rows.map((r) => r.length));
  const attrs = { class: `mx-grid mx-grid-${node2.kind}` };
  if (node2.kind === "aligned") attrs.displaystyle = "true";
  if (node2.small) attrs.class += " mx-grid-small";
  const table = m("mtable", attrs);
  for (const row of node2.rows) {
    const tr = m("mtr");
    for (let k = 0; k < cols; k++) {
      const cell = m("mtd", { class: "mx-cell" }, row[k] ? draw(row[k]) : null);
      const align = node2.align[k] ?? "c";
      if (align !== "c") cell.style.textAlign = align === "l" ? "left" : "right";
      if (node2.kind === "aligned" && k > 0 && k % 2 === 0) cell.classList.add("mx-cell-pair");
      if (node2.kind === "aligned" && k % 2 === 1) cell.classList.add("mx-cell-right");
      tr.append(cell);
    }
    table.append(tr);
  }
  if (!node2.open && !node2.close) return m("mrow", { class: "mx-matrix" }, table);
  return m("mrow", { class: "mx-fence mx-matrix" }, fenceMark(node2.open, "prefix"), table, fenceMark(node2.close, "postfix"));
}
function isOperand(node2) {
  if (!node2) return false;
  if (node2.t === "op") return false;
  if (node2.t !== "sym") return node2.t !== "delim";
  return !RELATIONS.has(node2.v) && !BINARY.has(node2.v) && !"([{\u27E8,;:".includes(node2.v) && node2.v.trim() !== "";
}
function opensWithBracket(node2) {
  if (!node2) return true;
  if (node2.t === "fence" || node2.t === "big") return true;
  if (node2.t === "sup") return opensWithBracket(node2.base ?? void 0);
  if (node2.t === "sym") return "([{\u27E8|\u2016".includes(node2.v) || RELATIONS.has(node2.v) || BINARY.has(node2.v) || ",;.".includes(node2.v) || /^\s*$/.test(node2.v);
  return false;
}
function isDigit(node2) {
  return node2?.t === "sym" && /^[0-9]$/.test(node2.v);
}
function fractionMinus(before, after) {
  const glyph = m("mpadded", { width: "0.666em", height: "0", depth: "0" }, m("mo", { lspace: "0", rspace: "0" }, "\u2212"));
  const rule = m("mfrac", { displaystyle: "true" }, glyph, m("mrow"));
  return m("mpadded", {
    class: "mx-minus",
    lspace: `${before + 0.056}em`,
    width: `${before + 0.778 + after}em`,
    height: "0.3em",
    depth: "0"
  }, rule);
}
function drawAll(input, withFrac = input.some((x) => x.t === "frac")) {
  const nodes = input;
  const row = m("mrow");
  let prev = null;
  for (let i = 0; i < nodes.length; i++) {
    const n = nodes[i];
    if (!inText && isDigit(n)) {
      let v = n.v;
      for (; ; ) {
        const next = nodes[i + 1];
        const point = next?.t === "sym" && next.v === ".";
        const comma = next?.t === "group" && next.c.length === 1 && next.c[0].t === "sym" && next.c[0].v === ",";
        if (isDigit(next)) v += next.v;
        else if ((point || comma) && isDigit(nodes[i + 2])) v += point ? "." : ",";
        else break;
        i++;
      }
      row.append(m("mn", {}, letterStyle ? [...v].map((c) => styled(c, letterStyle)).join("") : v));
      prev = n;
      continue;
    }
    if (!inText && n.t === "sym" && n.upright && BINARY.has(n.v)) {
      const binary = isOperand(prev);
      const beforeFrac = nodes[i + 1]?.t === "frac";
      const el2 = n.v === "\u2212" && withFrac ? fractionMinus(binary ? 0.2222 : 0, binary ? 0.2222 : beforeFrac ? 0.1111 : 0) : m("mo", binary ? { class: "mx-bin", lspace: "0.2222em", rspace: "0.2222em" } : { form: "prefix", lspace: "0", rspace: beforeFrac ? "0.1111em" : "0" }, n.v);
      if (binary) el2.classList.add("mx-bin");
      row.append(el2);
      prev = n;
      continue;
    }
    const isOp = n.t === "op" || n.t === "sup" && n.base?.t === "op" && !isBigOperator(n.base);
    if (isOp && isOperand(prev)) row.append(m("mspace", { width: "0.1667em" }));
    row.append(draw(n));
    if (isOp && !opensWithBracket(nodes[i + 1])) row.append(m("mspace", { width: "0.1667em" }));
    prev = n;
  }
  return row;
}
function isPrimes(node2) {
  if (!node2) return false;
  if (node2.t === "sym") return node2.v === "\u2032";
  return node2.t === "group" && node2.c.length > 0 && node2.c.every(isPrimes);
}
function primes(node2) {
  return node2.t === "group" ? node2.c.flatMap(primes) : [node2];
}
var OPENS = /* @__PURE__ */ new Set([..."([{\u27E8"]);
var CLOSES = /* @__PURE__ */ new Set([...")]}\u27E9"]);
function lineBreaks(nodes) {
  const pieces = [];
  let piece = [];
  let prev = null;
  let depth2 = 0;
  for (let i = 0; i < nodes.length; i++) {
    const n = nodes[i];
    piece.push(n);
    const mark = n.t === "sup" ? n.base : n;
    if (mark?.t === "sym" && OPENS.has(mark.v)) depth2++;
    else if (mark?.t === "sym" && CLOSES.has(mark.v)) depth2 = Math.max(0, depth2 - 1);
    const after = nodes.slice(i + 1).find((x) => !(x.t === "sym" && x.v.trim() === ""));
    const relation = n.t === "sym" && RELATIONS.has(n.v) && !(after?.t === "sym" && RELATIONS.has(after.v));
    const binary = n.t === "sym" && n.upright === true && BINARY.has(n.v) && isOperand(prev);
    if ((relation || binary) && depth2 === 0 && after && piece.length > 1) {
      pieces.push(piece);
      piece = [];
    }
    prev = n;
  }
  if (piece.length) pieces.push(piece);
  return pieces;
}
function renderMath(tex, display = false, breakable = false) {
  try {
    const nodes = new Parser(tex.trim()).parseAll();
    const pieces = display || !breakable ? [nodes] : lineBreaks(nodes);
    if (pieces.length > 1) {
      const withFrac = nodes.some((x) => x.t === "frac");
      const wrap = h("span", { class: "mx-wrap", role: "math", "aria-label": tex.trim() });
      pieces.forEach((piece, k) => {
        if (k) wrap.append(h("wbr"));
        wrap.append(m("math", { class: "mx", "aria-hidden": "true" }, drawAll(piece, withFrac)));
      });
      return wrap;
    }
    const math = m("math", { class: display ? "mx mx-display" : "mx" }, drawAll(nodes));
    if (display) math.setAttribute("display", "block");
    math.setAttribute("alttext", tex.trim());
    return math;
  } catch {
    return h("span", { class: "md-code", text: tex });
  } finally {
    letterStyle = null;
    inText = false;
  }
}

// serve/text/shims/code.ts
var drawer = null;
function setCodeBlock(fn) {
  drawer = fn;
}
function codeBlockOf(lang, code, complete) {
  return drawer ? drawer(lang, code, complete) : null;
}
function narrowTables() {
  return typeof matchMedia === "function" && matchMedia("(max-width: 640px)").matches;
}
function tableAlign(rule) {
  if (!rule.includes(":")) return null;
  return rule.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => {
    const s = c.trim(), l = s.startsWith(":"), r = s.endsWith(":");
    return l && r ? "center" : r ? "right" : "";
  });
}
function alignCell(el2, align) {
  if (align) el2.className = `md-${align}`;
  return el2;
}

// serve/text/vendor/views/scan.ts
var MARK_BASE = 57344;
var MARK_LAST = 63743;
var MARKS = MARK_LAST - MARK_BASE + 1;
var isMark = (c) => c.length === 1 && c.charCodeAt(0) >= MARK_BASE && c.charCodeAt(0) <= MARK_LAST;
function scan(text, multiline = true) {
  const spans = [];
  const n = text.length;
  let i = 0;
  const missing = /* @__PURE__ */ new Set();
  const find = (closer, from) => {
    if (missing.has(closer)) return -1;
    const at2 = text.indexOf(closer, from);
    if (at2 < 0) missing.add(closer);
    return at2;
  };
  const lineEnd = (from) => {
    const e = text.indexOf("\n", from);
    return e < 0 ? n : e;
  };
  while (i < n) {
    const c = text[i];
    if (isMark(c)) {
      spans.push({ kind: "text", from: i, to: i + 1, text: c });
      i++;
      continue;
    }
    if (c === "\\") {
      const next = text[i + 1];
      if (next === "(" || next === "[") {
        const close = next === "(" ? "\\)" : "\\]";
        const end = find(close, i + 2);
        if (end > i + 2 && (multiline || !text.slice(i, end).includes("\n"))) {
          spans.push({ kind: "math", from: i, to: end + 2, tex: text.slice(i + 2, end), display: next === "[" });
          i = end + 2;
          continue;
        }
      }
      if (next != null && "$*_`~#".includes(next)) {
        spans.push({ kind: "text", from: i, to: i + 2, text: next });
        i += 2;
        continue;
      }
      i++;
      continue;
    }
    if (c === "`") {
      let k = i;
      while (text[k] === "`") k++;
      const ticks3 = k - i;
      const stop = lineEnd(k);
      let end = -1;
      for (let j = k; j < stop; ) {
        if (text[j] !== "`") {
          j++;
          continue;
        }
        let r = j;
        while (text[r] === "`") r++;
        if (r - j === ticks3) {
          end = j;
          break;
        }
        j = r;
      }
      if (end > k) {
        spans.push({ kind: "code", from: i, to: end + ticks3, text: text.slice(k, end) });
        i = end + ticks3;
        continue;
      }
      i = k;
      continue;
    }
    if (c === "$") {
      if (text[i + 1] === "$") {
        const end2 = find("$$", i + 2);
        if (end2 > i + 2 && (multiline || !text.slice(i, end2).includes("\n"))) {
          spans.push({ kind: "math", from: i, to: end2 + 2, tex: text.slice(i + 2, end2), display: true });
          i = end2 + 2;
          continue;
        }
        i += 2;
        continue;
      }
      const end = closingDollar(text, i);
      if (end != null) {
        spans.push({ kind: "math", from: i, to: end + 1, tex: text.slice(i + 1, end), display: false });
        i = end + 1;
        continue;
      }
    }
    i++;
  }
  return spans;
}
function closingDollar(text, at2) {
  if (/\d/.test(text[at2 - 1] ?? "")) return null;
  for (let j = at2 + 1; j < text.length; j++) {
    const c = text[j];
    if (c === "\n") return null;
    if (c === "\\") {
      j++;
      continue;
    }
    if (c !== "$") continue;
    const tex = text.slice(at2 + 1, j);
    if (!tex || /^\s|\s$/.test(tex) || tex.includes("**") || /\d/.test(text[j + 1] ?? "")) return null;
    return j;
  }
  return null;
}
function protect(text, spans = scan(text)) {
  if (!spans.length) return { masked: text, spans: [] };
  let tail = (t2) => t2;
  if (spans.length > MARKS) {
    spans = spans.slice(0, MARKS);
    tail = (t2) => t2.replace(/[\ue000-\uf8ff]/g, "\uFFFD");
  }
  let masked = "";
  let at2 = 0;
  spans.forEach((s, k) => {
    masked += text.slice(at2, s.from) + String.fromCharCode(MARK_BASE + k);
    at2 = s.to;
  });
  return { masked: masked + tail(text.slice(at2)), spans };
}
var spanOf = (mark, spans) => spans[mark.charCodeAt(0) - MARK_BASE];
function unprotect(masked, spans, source) {
  if (!spans.length) return masked;
  let out = "";
  for (const c of masked) {
    const s = isMark(c) ? spans[c.charCodeAt(0) - MARK_BASE] : void 0;
    out += s ? source.slice(s.from, s.to) : c;
  }
  return out;
}
function blankFences(text) {
  let open = "";
  return text.split("\n").map((line) => {
    const m2 = /^[ \t]*(`{3,}|~{3,})(.*)$/.exec(line);
    if (!open && !m2) return line;
    if (!open && m2) open = m2[1];
    else if (m2 && !m2[2].trim() && m2[1][0] === open[0] && m2[1].length >= open.length) open = "";
    return " ".repeat(line.length);
  }).join("\n");
}

// serve/text/vendor/core/checklists.ts
var TASK = /^([ \t]*)[-*+][ \t]+\[([ xX])\][ \t]+(\S.*)$/;
var MAX_ITEMS = 60;
function taskItem(line) {
  const m2 = TASK.exec(line.replace(/\s+$/, ""));
  if (!m2) return null;
  const spaces = m2[1].replace(/\t/g, "  ").length;
  return { text: m2[3].trim(), done: m2[2] !== " ", indent: Math.min(Math.floor(spaces / 2), 4) };
}
function parseChecklist(title, body) {
  const items = [];
  for (const raw of body.replace(/\r\n?/g, "\n").split("\n")) {
    if (!raw.trim()) continue;
    const task = taskItem(raw);
    if (task) {
      items.push(task);
    } else {
      const plain3 = /^([ \t]*)(?:[-*+]|\d+[.)])[ \t]+(.*)$/.exec(raw);
      const text = (plain3 ? plain3[2] : raw).trim();
      if (!text || /^`{3,}/.test(text)) continue;
      const spaces = plain3 ? plain3[1].replace(/\t/g, "  ").length : 0;
      items.push({ text, done: false, indent: Math.min(Math.floor(spaces / 2), 4) });
    }
    if (items.length >= MAX_ITEMS) break;
  }
  return items.length ? { title: title.trim(), items } : null;
}
function itemKey(text) {
  return text.normalize("NFC").replace(/[`*_~]/g, "").replace(/\s+/g, " ").trim().toLowerCase();
}
var placeKey = (message, ordinal) => `${message}:${ordinal}`;
function tickKey(list, i) {
  const key = itemKey(list.items[i].text);
  let n = 0;
  for (let j = 0; j < i; j++) if (itemKey(list.items[j].text) === key) n++;
  return n ? `${key}\0${n}` : key;
}
function itemsDone(list, at2, memory2) {
  return list.items.map((item, i) => {
    const tick = memory2?.ticks[tickKey(list, i)];
    if (tick && tick.at >= at2) return tick.done;
    if (item.done) return true;
    return tick?.done ?? false;
  });
}
function withTick(memory2, item, done, at2) {
  return { ...memory2, ticks: { ...memory2?.ticks, [itemKey(item)]: { done, at: at2 } } };
}
var known = /* @__PURE__ */ new Map();
var epoch = 0;
function slotOf(chatId, message, ordinal) {
  return known.get(chatId)?.slots.get(placeKey(message, ordinal)) ?? null;
}
function checklistsEpoch() {
  return epoch;
}
function scopeMessage(scope) {
  const m2 = /^(.*)#(\d+)$/.exec(scope);
  return m2 ? { chatId: m2[1], message: Number(m2[2]) } : null;
}

// serve/text/shims/state.ts
var State = { mode: "expanded" };

// serve/text/vendor/views/rich/resize.ts
var SETTLE_MS = 140;
var dragging = false;
var draggedAt = 0;
var DRAG_LAPSE_MS = 3e3;
function followingDrag() {
  if (!dragging) return false;
  const now = performance.now();
  if (now - draggedAt > DRAG_LAPSE_MS) return dragging = false;
  draggedAt = now;
  return true;
}
function onResize(el2, fit) {
  if (typeof ResizeObserver === "undefined") return null;
  let sized = false;
  let timer;
  let box = null;
  const settled = () => {
    timer = void 0;
    if (box && State.mode === "expanded") fit(box);
  };
  const watch = new ResizeObserver((entries) => {
    for (const entry of entries) if (entry.target === el2) box = entry.contentRect;
    if (!box) return;
    if (!sized) {
      if (box.width <= 0) return;
      sized = true;
      fit(box);
      return;
    }
    if (timer !== void 0) clearTimeout(timer);
    timer = void 0;
    if (followingDrag()) {
      fit(box);
      return;
    }
    timer = setTimeout(settled, SETTLE_MS);
  });
  watch.observe(el2);
  return watch;
}

// serve/text/vendor/views/rich/steps.ts
var STEPS_STRINGS = {
  previous: N_("Previous step"),
  next: N_("Next step"),
  all: N_("All steps"),
  step: N_("Step {n}"),
  start: N_("Where it starts")
};
var MIN_STEPS = 2;
var MAX_STEPS = 20;
var HEADING = /^ {0,3}#{1,6}(?!#)[ \t]*(.*)$/;
var FENCE = /^[ \t]*(`{3,}|~{3,})(.*)$/;
var NUMBERED = /^(?:\p{L}+[ \t]+)?\d+[ \t]*[.):\-–—][ \t]+(?=\S)/u;
var MARKER = /^(?:[-*+•]|\d+[.)])[ \t]+/;
function parseSteps(title, body) {
  const lines2 = body.replace(/\r\n?/g, "\n").split("\n");
  const code = inCode(lines2);
  const steps = lines2.some((l, i) => !code[i] && HEADING.test(l)) ? byHeadings(lines2, code) : byLines(lines2);
  if (steps.length < MIN_STEPS || steps.length > MAX_STEPS) return null;
  return { title: title.trim(), steps };
}
function inCode(lines2) {
  let open = "";
  return lines2.map((line) => {
    const m2 = FENCE.exec(line);
    if (!m2) return open !== "";
    if (!open) open = m2[1];
    else if (m2[2].trim() === "" && m2[1][0] === open[0] && m2[1].length >= open.length) open = "";
    return true;
  });
}
function byHeadings(lines2, code) {
  const steps = [];
  let label = null;
  let under = [];
  const flush = () => {
    if (label === null) return;
    const step = stepOf(label, under.join("\n"));
    if (step) steps.push(step);
  };
  for (const [i, line] of lines2.entries()) {
    const m2 = code[i] ? null : HEADING.exec(line);
    if (m2) {
      flush();
      label = cleanLabel(m2[1]);
      under = [];
    } else {
      under.push(line);
    }
  }
  flush();
  return steps;
}
function byLines(lines2) {
  const steps = [];
  for (let i = 0; i < lines2.length; i++) {
    let line = lines2[i].trim();
    if (!line) continue;
    const close = line === "$$" ? "$$" : line === "\\[" ? "\\]" : null;
    if (close) {
      const tex = [];
      for (i++; i < lines2.length && lines2[i].trim() !== close; i++) tex.push(lines2[i]);
      line = `$$${tex.join("\n")}$$`;
    }
    const step = stepOf("", line.replace(MARKER, ""));
    if (!step) continue;
    const words2 = [step.lead, step.text].filter(Boolean).join(" ");
    if (step.tex && words2 && !/\n|\$\$|\\\[/.test(words2)) {
      steps.push({ label: words2.replace(/[ \t]*[:：=]$/, ""), tex: step.tex, lead: "", text: "" });
    } else {
      steps.push(step);
    }
  }
  return steps;
}
function stepOf(label, markdown) {
  let text = markdown.trim();
  let tex = null;
  let lead = "";
  const found = stepFormula(text);
  if (found) {
    tex = found.tex;
    const tidy = (s) => s.trim().replace(/\n{3,}/g, "\n\n");
    lead = tidy(text.slice(0, found.from));
    text = tidy(text.slice(found.to));
  }
  if (!label && !tex && !lead && !text) return null;
  return { label, tex, lead, text };
}
function stepFormula(text) {
  const maths = scan(blankFences(text)).filter((s) => s.kind === "math" && s.tex.trim());
  const alone = (s) => {
    const start = text.lastIndexOf("\n", s.from - 1) + 1;
    const end = text.indexOf("\n", s.to);
    return !text.slice(start, s.from).trim() && !text.slice(s.to, end < 0 ? text.length : end).trim();
  };
  const m2 = maths.find((s) => s.kind === "math" && s.display) ?? maths.find(alone);
  return m2 && m2.kind === "math" ? { tex: m2.tex.trim(), from: m2.from, to: m2.to } : null;
}
function cleanLabel(raw) {
  const label = raw.replace(/[ \t]+#+[ \t]*$/, "").trim();
  return label.replace(NUMBERED, "") || label;
}
function stepsMarkdown(steps) {
  const parts = [];
  if (steps.title) parts.push(`**${steps.title}**`);
  steps.steps.forEach((s, i) => {
    const lines2 = [s.label ? `**${i + 1}. ${s.label}**` : `**${i + 1}.**`];
    if (s.lead) lines2.push(s.lead);
    if (s.tex) lines2.push(`$$${s.tex}$$`);
    if (s.text) lines2.push(s.text);
    parts.push(lines2.join("\n\n"));
  });
  return parts.join("\n\n");
}
var LIST = "M8 6.5h12M8 12h12M8 17.5h12M4 6.5h.01M4 12h.01M4 17.5h.01";
function renderSteps(steps, ctx, key) {
  const list = steps.steps;
  const last = list.length - 1;
  const place2 = remember(key, () => ({ at: 0, all: false }));
  place2.at = Math.min(Math.max(place2.at, 0), last);
  const count = h("span", { class: "rc-count", "aria-live": "polite" });
  const prev = navButton(svg(ICONS.chevronLeft, 12, { stroke: 2 }), t(STEPS_STRINGS.previous), () => go(place2.at - 1));
  const next = navButton(svg(ICONS.chevronRight, 12, { stroke: 2 }), t(STEPS_STRINGS.next), () => go(place2.at + 1));
  const toggle = navButton(svg(LIST, 12, { stroke: 1.8 }), t(STEPS_STRINGS.all), () => {
    place2.all = !place2.all;
    show();
  });
  const copy = ctx.copyButton(stepsMarkdown(steps));
  copy.classList.add("rc-steps-copy");
  const top = head("steps", steps.title, ctx, count, prev, next, toggle);
  const parts = [...top.childNodes];
  parts.splice(parts.findIndex((n) => n.classList?.contains("rc-sp")), 0, copy);
  top.replaceChildren(...parts);
  const body = h("div", { class: "rc-steps-body" });
  let listed = [];
  const stages = list.map((_, i) => stage(i));
  const deck = h("div", { class: "rc-steps-deck" }, ...stages);
  const segments = list.map((_, i) => {
    const label = t(STEPS_STRINGS.step, { n: i + 1 });
    return h("button", { class: "rc-seg", tabindex: -1, title: label, "aria-label": label, onclick: () => go(i) });
  });
  const bar = h("div", { class: "rc-bar" }, ...segments);
  const card = h(
    "div",
    { class: "rc-card rc-steps", tabindex: 0, role: "group", "aria-label": steps.title || t(RICH_STRINGS.steps) },
    top,
    body,
    bar
  );
  card.addEventListener("keydown", (e) => {
    const k = e;
    if (k.ctrlKey || k.altKey || k.metaKey || k.shiftKey) return;
    const row = place2.all ? listed.indexOf(document.activeElement) : -1;
    const from = row >= 0 ? row : place2.at;
    const back = k.key === "ArrowLeft" || place2.all && k.key === "ArrowUp";
    const ahead = k.key === "ArrowRight" || place2.all && k.key === "ArrowDown";
    const to = back ? from - 1 : ahead ? from + 1 : k.key === "Home" ? 0 : k.key === "End" ? last : null;
    if (to == null) return;
    k.preventDefault();
    k.stopPropagation();
    go(to);
  });
  function go(i) {
    const to = Math.min(Math.max(i, 0), last);
    if (to === place2.at) {
      if (place2.all && holdsFocus(body)) listed[to]?.focus();
      return;
    }
    place2.at = to;
    show();
  }
  function show() {
    const { at: at2, all } = place2;
    const hadFocus = holdsFocus(body);
    count.textContent = `${at2 + 1} / ${list.length}`;
    prev.disabled = at2 === 0;
    next.disabled = at2 === last;
    toggle.classList.toggle("on", all);
    toggle.setAttribute("aria-pressed", String(all));
    segments.forEach((s, i) => {
      s.className = i < at2 ? "rc-seg done" : i === at2 ? "rc-seg cur" : "rc-seg";
      if (i === at2) s.setAttribute("aria-current", "step");
      else s.removeAttribute("aria-current");
    });
    bar.hidden = all;
    stages.forEach((s, i) => {
      s.classList.toggle("on", i === at2);
      if (i === at2) s.removeAttribute("aria-hidden");
      else s.setAttribute("aria-hidden", "true");
      s.inert = i !== at2;
    });
    if (all) {
      const box = rows();
      body.replaceChildren(box);
      const row = listed[at2];
      if (row && box.scrollHeight > box.clientHeight) {
        const offset = row.getBoundingClientRect().top - box.getBoundingClientRect().top;
        box.scrollTop = Math.max(0, offset - (box.clientHeight - row.offsetHeight) / 2);
      }
    } else if (body.firstChild !== deck) {
      listed = [];
      body.replaceChildren(deck);
    }
    if (hadFocus && !holdsFocus(body)) {
      (all ? listed[at2] : card).focus();
    }
    const focused = typeof document !== "undefined" ? document.activeElement : null;
    if (focused === prev && prev.disabled || focused === next && next.disabled) card.focus();
  }
  function stage(at2) {
    const cur = list[at2];
    const before = list[at2 - 1];
    const from = h("div", { class: "rc-steps-prev" });
    if (!before) from.append(h("span", { class: "rc-steps-start", text: t(STEPS_STRINGS.start) }));
    else if (before.tex) from.append(fadeWhenWide(h("span", { class: "rc-steps-prev-tex" }, ctx.math(before.tex))));
    else from.append(oneLine(before.label || before.text));
    const main = h("div", { class: "rc-steps-cur" });
    if (cur.lead) {
      const lead = h("div", { class: "rc-steps-text" });
      ctx.markdown(lead, cur.lead);
      main.append(lead);
    }
    if (cur.tex) main.append(fadeWhenWide(h("div", { class: "rc-steps-formula" }, ctx.math(cur.tex, true))));
    const nameOnly = !cur.tex && !cur.text;
    if (cur.text) {
      const text = h("div", { class: cur.tex ? "rc-steps-text" : "rc-steps-text only" });
      ctx.markdown(text, cur.text);
      main.append(text);
    } else if (nameOnly) {
      const text = h("div", { class: "rc-steps-text only" });
      ctx.inline(text, cur.label);
      main.append(text);
    }
    const name = h("div", { class: "rc-steps-label" }, h("span", { class: "rc-num", text: String(at2 + 1) }));
    if (cur.label && !nameOnly) {
      const span = h("span", { class: "rc-steps-name" });
      ctx.inline(span, cur.label);
      name.append(span);
    }
    return h("div", { class: "rc-steps-stage" }, from, main, name);
  }
  function rows() {
    const named = list.some((s) => s.label);
    listed = list.map((s, i) => {
      const row = h(
        "button",
        { class: i === place2.at ? "rc-steps-row cur" : "rc-steps-row" },
        h("span", { class: "rc-num", text: String(i + 1) })
      );
      const line = h("span", { class: "rc-steps-row-body" });
      if (named) {
        const label = h("span", { class: "rc-steps-row-label" });
        ctx.inline(label, s.label);
        line.append(label);
      }
      const what = h("span", { class: s.tex ? "rc-steps-row-what tex" : "rc-steps-row-what" });
      if (s.tex) what.append(ctx.math(s.tex));
      else if (s.text) what.append(oneLine(s.text));
      line.append(what);
      row.append(line);
      row.addEventListener("click", () => {
        place2.at = i;
        place2.all = false;
        show();
        card.focus();
      });
      return row;
    });
    return h("div", { class: "rc-steps-list" }, ...listed);
  }
  function oneLine(markdown) {
    const el2 = h("span", { class: "rc-steps-line" });
    ctx.inline(el2, markdown.split("\n").find((l) => l.trim()) ?? "");
    return el2;
  }
  show();
  return card;
}
function fadeWhenWide(el2) {
  const sync = () => {
    const max = el2.scrollWidth - el2.clientWidth;
    el2.classList.toggle("fade-start", max > 1 && el2.scrollLeft > 1);
    el2.classList.toggle("fade-end", max > 1 && el2.scrollLeft < max - 1);
  };
  el2.addEventListener("scroll", sync, { passive: true });
  onResize(el2, sync);
  return el2;
}
function holdsFocus(el2) {
  if (typeof document === "undefined") return false;
  for (let n = document.activeElement ?? null; n; n = n.parentElement) if (n === el2) return true;
  return false;
}
function navButton(icon2, label, onClick) {
  return h("button", { class: "rc-nav", title: label, "aria-label": label, onclick: onClick }, icon2);
}

// serve/text/vendor/views/rich/cards.ts
var CARDS_STRINGS = {
  count: N_("{count} cards"),
  next: N_("Next card"),
  previous: N_("Previous card")
};
var MIN_CARDS = 2;
var MAX_CARDS = 8;
var COLORS = {
  blue: "#8fc7ff",
  green: "var(--green-2)",
  amber: "var(--amber)",
  yellow: "var(--amber)",
  orange: "#ff8a5b",
  red: "var(--red-text)",
  pink: "var(--pink)",
  indigo: "#a5b4fc",
  purple: "#a5b4fc",
  violet: "#a5b4fc",
  cyan: "var(--cyan)",
  gray: "var(--dim)",
  grey: "var(--dim)"
};
var DEFAULT_GLYPH_COLOR = COLORS.blue;
var DEFAULT_PLANET_COLOR = "#c9c2b8";
function cardColor(word) {
  if (/^#(?:[0-9a-f]{3}|[0-9a-f]{6})$/i.test(word)) return word.toLowerCase();
  const name = word.toLowerCase();
  return Object.hasOwn(COLORS, name) ? COLORS[name] : null;
}
function graphemes(text) {
  if (typeof Intl !== "undefined" && "Segmenter" in Intl) {
    return [...new Intl.Segmenter(void 0, { granularity: "grapheme" }).segment(text)].length;
  }
  return Array.from(text).length;
}
function parseIcon(spec) {
  const words2 = spec.trim().split(/\s+/).filter(Boolean);
  if (!words2.length) return null;
  if (/^planets?$/i.test(words2[0])) {
    let color2 = DEFAULT_PLANET_COLOR;
    let ring2 = false;
    for (const w of words2.slice(1)) {
      if (/^(?:ring|rings|ringed)$/i.test(w)) ring2 = true;
      else color2 = cardColor(w) ?? color2;
    }
    return { kind: "planet", color: color2, ring: ring2 };
  }
  let color = DEFAULT_GLYPH_COLOR;
  let text = "";
  for (const w of words2) {
    const c = cardColor(w);
    if (c && w.startsWith("#")) color = c;
    else if (!text) text = w;
    else if (c) color = c;
    else if (cardColor(text)) {
      color = cardColor(text);
      text = w;
    }
  }
  if (!text || graphemes(text) > 2) return null;
  return { kind: "glyph", text, color };
}
function bare(text) {
  return text.trim().replace(/^(\*\*|__|`)(.+)\1$/, "$2").trim();
}
function field(line) {
  const bold = /^\*\*([^*]+?):\*\*\s*(.*)$/.exec(line) ?? /^\*\*([^*]+?)\*\*\s*:\s*(.*)$/.exec(line);
  const m2 = bold ?? /^([^:]+?)\s*:(?:\s+(.*)|)$/.exec(line);
  if (!m2) return null;
  const key = bare(m2[1]);
  if (!key || key.length > (bold ? 40 : 24) || !bold && key.split(/\s+/).length > 3) return null;
  if (/[$`[\]]/.test(key) || /^https?$/i.test(key)) return null;
  return [key, (m2[2] ?? "").trim()];
}
var HEADING2 = /^#{1,4}(?:\s+(.*?)(?:\s+#+)?)?\s*$/;
var META = /^(?:[-*+•]\s+)?\**(sub|subtitle|icon)\**\s*:\**\s*(.*)$/i;
var BULLET = /^[-*+•]\s+(.*)$/;
var LISTED_NAME = /^[-*+•]\s+\*\*([^*]*[^*:\s])\*\*\s*(?:[—–-]\s*(.*))?$/;
var SUB_EMOJI = /^(.*?)\s*\|\s*(\S+)$/u;
function parseCards(title, body) {
  const cards2 = [];
  let card = null;
  const led = /* @__PURE__ */ new Set();
  const tint = /* @__PURE__ */ new Map();
  const lines2 = body.split(/\r?\n/);
  const headed = lines2.some((l) => HEADING2.test(l.trim()));
  for (const raw of lines2) {
    const line = raw.trim();
    if (!line) continue;
    const heading = HEADING2.exec(line);
    const listed = headed ? null : LISTED_NAME.exec(raw);
    if (heading || listed) {
      card = { title: bare((heading ? heading[1] : listed?.[1]) ?? ""), sub: bare(listed?.[2] ?? ""), icon: null, fields: [], text: [] };
      cards2.push(card);
      continue;
    }
    if (!card) continue;
    const meta = META.exec(line);
    if (meta) {
      const value = meta[2].trim();
      if (meta[1].toLowerCase() === "icon") {
        card.icon = parseIcon(value) ?? card.icon;
        const color = cardColor(value);
        if (color) tint.set(card, color);
      } else if (!card.sub) card.sub = bare(value);
      else card.text.push(value);
      continue;
    }
    const bullet = BULLET.exec(line);
    if (bullet) {
      const f = field(bullet[1]);
      if (f) card.fields.push(f);
      else card.text.push(`\u2022 ${bullet[1]}`);
      continue;
    }
    const strong = line.startsWith("**") ? field(line) : null;
    if (strong) card.fields.push(strong);
    else {
      if (!card.sub && !card.fields.length && !card.text.length) led.add(card);
      card.text.push(line);
    }
  }
  for (const c of led) {
    if (c.fields.length && !c.sub) c.sub = bare(c.text.shift() ?? "");
  }
  for (const c of cards2) {
    const m2 = SUB_EMOJI.exec(c.sub);
    if (!m2 || !/\p{Extended_Pictographic}/u.test(m2[2]) || graphemes(m2[2]) > 2) continue;
    c.sub = m2[1];
    c.icon ?? (c.icon = { kind: "glyph", text: m2[2], color: tint.get(c) ?? DEFAULT_GLYPH_COLOR });
  }
  const kept = cards2.filter((c) => c.title || c.sub || c.fields.length || c.text.length);
  if (kept.length < MIN_CARDS || kept.length > MAX_CARDS) return null;
  return { title: title.trim(), cards: kept };
}
var GAP_PX = 8;
var CARD_PX = 176;
function iconNode(icon2) {
  const el2 = icon2.kind === "planet" ? h("span", { class: icon2.ring ? "rc-planet ring" : "rc-planet", "aria-hidden": "true" }) : h("span", {
    class: /\p{Extended_Pictographic}/u.test(icon2.text) ? "rc-mono emoji" : "rc-mono",
    "aria-hidden": "true",
    text: icon2.text
  });
  el2.style.setProperty("--c", icon2.color);
  return el2;
}
function miniCard(card, ctx) {
  const title = h("span", { class: "rc-mini-title" });
  ctx.inline(title, card.title);
  let sub = null;
  if (card.sub) {
    sub = h("span", { class: "rc-mini-sub" });
    ctx.inline(sub, card.sub);
  }
  const el2 = h(
    "div",
    { class: "rc-mini-in" },
    h("div", { class: "rc-mini-top" }, card.icon && iconNode(card.icon), h("div", { class: "rc-mini-titles" }, title, sub))
  );
  for (const [key, value] of card.fields) {
    const val = h("span", { class: "rc-field-val" });
    ctx.inline(val, value);
    el2.append(h("div", { class: "rc-field" }, h("span", { class: "rc-field-key", text: key }), val));
  }
  if (card.text.length) {
    const text = h("div", { class: "rc-mini-text" });
    for (const line of card.text) {
      const p = h("span", { class: "rc-mini-line" });
      ctx.inline(p, line);
      text.append(p);
    }
    el2.append(text);
  }
  return h("div", { class: "rc-mini", role: "listitem" }, el2);
}
function clipped(card) {
  const inside = card.firstChild;
  card.classList.toggle("clipped", inside.scrollTop + inside.clientHeight < inside.scrollHeight - 1);
}
function renderCards(cards2, ctx, key) {
  const state = remember(key, () => ({ left: 0 }));
  const row = h("div", { class: "rc-cards-row", role: "list" }, ...cards2.cards.map((c) => miniCard(c, ctx)));
  const step = () => (row.firstChild?.offsetWidth || CARD_PX) + GAP_PX;
  const scrollBy = (left) => row.scrollBy({ left, behavior: "smooth" });
  const prev = h(
    "button",
    { class: "rc-cards-btn prev", type: "button", title: t(CARDS_STRINGS.previous), "aria-label": t(CARDS_STRINGS.previous), onclick: () => scrollBy(-step()) },
    svg(ICONS.chevronLeft, 12, { stroke: 2.2 })
  );
  const next = h(
    "button",
    { class: "rc-cards-btn next", type: "button", title: t(CARDS_STRINGS.next), "aria-label": t(CARDS_STRINGS.next), onclick: () => scrollBy(step()) },
    svg(ICONS.chevronRight, 12, { stroke: 2.2 })
  );
  const clip = h("div", { class: "rc-cards-clip" }, row, prev, next);
  const count = h("span", { class: "rc-count rc-cards-count", text: t(CARDS_STRINGS.count, { count: cards2.cards.length }) });
  const el2 = h("div", { class: "rc-card rc-cards" }, head("cards", cards2.title, ctx, count), clip);
  let restored = false;
  const sync = () => {
    const width = row.clientWidth;
    if (!width) return;
    if (!restored) {
      restored = true;
      if (state.left) row.scrollLeft = state.left;
    }
    const max = row.scrollWidth - width;
    el2.classList.toggle("more", max > 1);
    clip.classList.toggle("at-start", row.scrollLeft <= 1);
    clip.classList.toggle("at-end", row.scrollLeft >= max - 1);
    for (const c of row.children) clipped(c);
  };
  for (const c of row.children) c.firstChild.addEventListener("scroll", () => clipped(c));
  row.addEventListener("scroll", () => {
    sync();
    state.left = row.scrollLeft;
  });
  onResize(row, sync);
  return el2;
}

// serve/text/vendor/core/expr.ts
var ExprError = class extends Error {
  constructor(message) {
    super(message);
    this.name = "ExprError";
  }
};
var MAX_SOURCE = 1e3;
var MAX_DEPTH = 100;
var one = (fn) => ({ fn, min: 1, max: 1 });
var FUNCTIONS2 = Object.assign(/* @__PURE__ */ Object.create(null), {
  sin: one(Math.sin),
  cos: one(Math.cos),
  tan: one(Math.tan),
  asin: one(Math.asin),
  acos: one(Math.acos),
  atan: one(Math.atan),
  atan2: { fn: Math.atan2, min: 2, max: 2 },
  sinh: one(Math.sinh),
  cosh: one(Math.cosh),
  tanh: one(Math.tanh),
  exp: one(Math.exp),
  ln: one(Math.log),
  // log(x) is base 10; log(x, b) base b, as some write it.
  log: { fn: (x, b) => b === void 0 ? Math.log10(x) : Math.log(x) / Math.log(b), min: 1, max: 2 },
  log2: one(Math.log2),
  sqrt: one(Math.sqrt),
  cbrt: one(Math.cbrt),
  abs: one(Math.abs),
  floor: one(Math.floor),
  ceil: one(Math.ceil),
  round: one(Math.round),
  sign: one(Math.sign),
  min: { fn: Math.min, min: 1, max: Infinity },
  max: { fn: Math.max, min: 1, max: Infinity },
  pow: { fn: Math.pow, min: 2, max: 2 },
  hypot: { fn: Math.hypot, min: 1, max: Infinity }
});
var CONSTANTS = Object.assign(/* @__PURE__ */ Object.create(null), { pi: Math.PI, e: Math.E });
var GREEK = Object.assign(/* @__PURE__ */ Object.create(null), {
  \u03B1: "alpha",
  \u03B2: "beta",
  \u03B3: "gamma",
  \u03B4: "delta",
  \u03B5: "epsilon",
  "\u03F5": "epsilon",
  \u03B6: "zeta",
  \u03B7: "eta",
  \u03B8: "theta",
  \u03D1: "theta",
  \u03B9: "iota",
  \u03BA: "kappa",
  \u03BB: "lambda",
  \u03BC: "mu",
  \u00B5: "mu",
  \u03BD: "nu",
  \u03BE: "xi",
  \u03BF: "omicron",
  \u03C0: "pi",
  \u03C1: "rho",
  \u03C3: "sigma",
  \u03C2: "sigma",
  \u03C4: "tau",
  \u03C5: "upsilon",
  \u03C6: "phi",
  \u03D5: "phi",
  \u03C7: "chi",
  \u03C8: "psi",
  \u03C9: "omega",
  \u0393: "Gamma",
  \u0394: "Delta",
  \u0398: "Theta",
  \u039B: "Lambda",
  \u039E: "Xi",
  \u03A0: "Pi",
  \u03A3: "Sigma",
  \u03A5: "Upsilon",
  \u03A6: "Phi",
  \u03A8: "Psi",
  \u03A9: "Omega"
});
function isFunction(name) {
  return Object.hasOwn(FUNCTIONS2, name);
}
function isConstant(name) {
  return Object.hasOwn(CONSTANTS, name);
}
var isDigit2 = (c) => c >= "0" && c <= "9";
var isLatin = (c) => c >= "a" && c <= "z" || c >= "A" && c <= "Z" || c === "_";
var NAME_REST = /[A-Za-z0-9_]/;
var PRIMES = { "'": "'", "\u2019": "'", "\u2032": "'", "\u02B9": "'", "\u2033": "''", "\u2034": "'''" };
var SAME_AS = { "\xD7": "*", "\xB7": "*", "\u22C5": "*", "\u2217": "*", "\xF7": "/", "\u2212": "-", "\u2013": "-" };
var SUPERSCRIPT = { "\xB2": "2", "\xB3": "3" };
function tokenize(source) {
  const tokens = [];
  let i = 0;
  while (i < source.length) {
    const c = source[i];
    if (/\s/.test(c)) {
      i++;
      continue;
    }
    const at2 = i;
    if (isDigit2(c) || c === "." && isDigit2(source[i + 1] ?? "")) {
      let j = i;
      while (isDigit2(source[j] ?? "")) j++;
      if (source[j] === "." && source[j + 1] !== ".") {
        j++;
        while (isDigit2(source[j] ?? "")) j++;
      }
      const exp = /^[eE][+-]?\d+/.exec(source.slice(j));
      if (exp) j += exp[0].length;
      tokens.push({ t: "num", v: Number(source.slice(i, j)), at: at2 });
      i = j;
      continue;
    }
    if (isLatin(c) || GREEK[c]) {
      let name = GREEK[c] ?? c;
      let j = i + 1;
      for (; j < source.length; j++) {
        const g = GREEK[source[j]];
        if (g) name += g;
        else if (NAME_REST.test(source[j])) name += source[j];
        else break;
      }
      while (PRIMES[source[j] ?? ""]) {
        name += PRIMES[source[j]];
        j++;
      }
      tokens.push({ t: "name", v: name, at: at2 });
      i = j;
      continue;
    }
    if (SUPERSCRIPT[c]) {
      tokens.push({ t: "op", v: "^", at: at2 }, { t: "num", v: Number(SUPERSCRIPT[c]), at: at2 });
      i++;
      continue;
    }
    if (c === "*" && source[i + 1] === "*") {
      tokens.push({ t: "op", v: "^", at: at2 });
      i += 2;
      continue;
    }
    const op = SAME_AS[c] ?? c;
    if ("+-*/^(),\u221A".includes(op)) {
      tokens.push({ t: "op", v: op, at: at2 });
      i++;
      continue;
    }
    throw new ExprError(`Unexpected "${c}" at ${at2 + 1}`);
  }
  tokens.push({ t: "end", at: source.length });
  return tokens;
}
function group(s, at2) {
  if (s[at2] !== "{") return null;
  let depth2 = 0;
  for (let i = at2; i < s.length; i++) {
    if (s[i] === "{") depth2++;
    else if (s[i] === "}" && --depth2 === 0) return { inside: s.slice(at2 + 1, i), end: i + 1 };
  }
  return null;
}
function fromTeX(source) {
  if (!/[\\{}$]/.test(source)) return source;
  let s = source.replace(/\$/g, "").replace(/\\(?:left|right|q?quad)\b|\\[,;!: ]/g, " ");
  s = s.replace(/\^\s*\{((?:\s*\\prime)+)\s*\}|\^\s*\\prime(?![A-Za-z])/g, (_, p) => "'".repeat(p ? p.split("\\prime").length - 1 : 1));
  s = s.replace(/\\(?:cdot|times|ast)(?![A-Za-z])/g, "*").replace(/\\div(?![A-Za-z])/g, "/");
  s = s.replace(/\\(?:leq?|leqslant)(?![A-Za-z])/g, "<=").replace(/\\(?:geq?|geqslant)(?![A-Za-z])/g, ">=");
  s = s.replace(/\\lt(?![A-Za-z])/g, "<").replace(/\\gt(?![A-Za-z])/g, ">").replace(/\\(?:land|wedge)(?![A-Za-z])/g, " and ");
  s = s.replace(/\\(?:operatorname|mathrm|text|mathit)\s*\{([A-Za-z]+)\}/g, "$1");
  for (let guard = 0; guard < 100; guard++) {
    const m2 = /\\(d?frac|sqrt)\s*(\[[^\]]*\])?\s*(?=\{)/.exec(s);
    if (!m2) break;
    const first = group(s, m2.index + m2[0].length);
    if (!first) break;
    if (m2[1] === "sqrt") {
      const n = m2[2]?.slice(1, -1).trim();
      s = s.slice(0, m2.index) + (n ? `((${first.inside})^(1/(${n})))` : `sqrt(${first.inside})`) + s.slice(first.end);
      continue;
    }
    const second = group(s, first.end);
    if (!second) break;
    s = s.slice(0, m2.index) + `((${first.inside})/(${second.inside}))` + s.slice(second.end);
  }
  s = s.replace(/_\{([A-Za-z0-9]+)\}/g, "_$1");
  s = s.replace(/\\([A-Za-z]+)/g, "$1");
  s = s.replace(/(?<![A-Za-z])(sinh|cosh|tanh|sin|cos|tan|ln|log|exp|arcsin|arccos|arctan)\s+([A-Za-z0-9_.]+)/g, "$1($2)");
  s = s.replace(/(?<![A-Za-z])arc(sin|cos|tan)\b/g, "a$1");
  return s.replace(/\{/g, "(").replace(/\}/g, ")");
}
function compile(source) {
  if (typeof source !== "string") throw new ExprError("Not a formula");
  if (source.length > MAX_SOURCE) throw new ExprError(`Longer than ${MAX_SOURCE} characters`);
  const tokens = tokenize(source);
  const vars = [];
  let pos = 0;
  let depth2 = 0;
  const peek = () => tokens[pos];
  const isOp = (tok, v) => tok.t === "op" && tok.v === v;
  const describe = (tok) => tok.t === "end" ? "the end" : `"${tok.t === "num" ? String(tok.v) : tok.v}" at ${tok.at + 1}`;
  const fail = (tok) => {
    throw new ExprError(`Unexpected ${describe(tok)}`);
  };
  const deeper = () => {
    if (++depth2 > MAX_DEPTH) throw new ExprError(`Nested more than ${MAX_DEPTH} deep`);
  };
  const expect = (v) => {
    const tok = peek();
    if (!isOp(tok, v)) {
      throw new ExprError(tok.t === "end" ? `Missing "${v}"` : `Expected "${v}" instead of ${describe(tok)}`);
    }
    pos++;
  };
  function sum() {
    let left = product();
    for (; ; ) {
      const tok = peek();
      if (isOp(tok, "+") || isOp(tok, "-")) {
        pos++;
        const a = left;
        const b = product();
        left = tok.v === "+" ? (s) => a(s) + b(s) : (s) => a(s) - b(s);
      } else return left;
    }
  }
  function product() {
    let left = signed();
    for (; ; ) {
      const tok = peek();
      const prev = tokens[pos - 1];
      const implicit = prev.t === "num" && (tok.t === "name" || isOp(tok, "(") || isOp(tok, "\u221A")) || isOp(prev, ")") && isOp(tok, "(");
      if (isOp(tok, "*") || isOp(tok, "/") || implicit) {
        if (!implicit) pos++;
        const a = left;
        const b = signed();
        left = isOp(tok, "/") ? (s) => a(s) / b(s) : (s) => a(s) * b(s);
      } else return left;
    }
  }
  function signed() {
    const tok = peek();
    if (isOp(tok, "-") || isOp(tok, "+")) {
      pos++;
      deeper();
      const a = signed();
      depth2--;
      return tok.v === "-" ? (s) => -a(s) : a;
    }
    return power();
  }
  function power() {
    const base = atom();
    if (!isOp(peek(), "^")) return base;
    pos++;
    deeper();
    const exponent = signed();
    depth2--;
    return (s) => Math.pow(base(s), exponent(s));
  }
  function atom() {
    const tok = peek();
    pos++;
    if (tok.t === "num") {
      const v = tok.v;
      return () => v;
    }
    if (tok.t === "name") {
      if (isOp(peek(), "(")) return call(tok.v);
      return variable(tok.v);
    }
    if (isOp(tok, "(")) {
      deeper();
      const inner = sum();
      expect(")");
      depth2--;
      return inner;
    }
    if (isOp(tok, "\u221A")) {
      deeper();
      const a = atom();
      depth2--;
      return (s) => Math.sqrt(a(s));
    }
    return fail(tok);
  }
  function call(name) {
    if (!isFunction(name)) throw new ExprError(`Unknown function "${name}"`);
    const spec = FUNCTIONS2[name];
    pos++;
    deeper();
    const args = [];
    if (!isOp(peek(), ")")) {
      args.push(sum());
      while (isOp(peek(), ",")) {
        pos++;
        args.push(sum());
      }
    }
    expect(")");
    depth2--;
    if (args.length < spec.min || args.length > spec.max) {
      const wants = spec.min === spec.max ? String(spec.min) : spec.max === Infinity ? `at least ${spec.min}` : `${spec.min} or ${spec.max}`;
      throw new ExprError(`${name}() takes ${wants} argument${wants === "1" ? "" : "s"}, not ${args.length}`);
    }
    const fn = spec.fn;
    switch (args.length) {
      case 1: {
        const [a] = args;
        return (s) => fn(a(s));
      }
      case 2: {
        const [a, b] = args;
        return (s) => fn(a(s), b(s));
      }
      default:
        return (s) => fn(...args.map((a) => a(s)));
    }
  }
  function variable(name) {
    const constant2 = isConstant(name) ? CONSTANTS[name] : void 0;
    if (constant2 === void 0 && !vars.includes(name)) vars.push(name);
    return (s) => {
      if (Object.hasOwn(s, name)) return Number(s[name]);
      if (constant2 !== void 0) return constant2;
      throw new ExprError(`No value for "${name}"`);
    };
  }
  if (peek().t === "end") throw new ExprError("Empty formula");
  const root = sum();
  if (peek().t !== "end") fail(peek());
  return { vars, evaluate: (scope) => root(scope) };
}
function normalizeName(text) {
  let s = text.trim().replace(/^\$+|\$+$/g, "").trim();
  s = s.replace(/\^\{?((?:\s*\\prime)+)\s*\}?$/, (_, p) => "'".repeat(p.split("\\prime").length - 1));
  s = s.replace(/^\\/, "").replace(/[{}]/g, "");
  s = [...s].map((c) => PRIMES[c] ?? GREEK[c] ?? c).join("");
  return /^[A-Za-z_][A-Za-z0-9_]*'*$/.test(s) ? s : null;
}

// serve/text/vendor/views/rich/calc.ts
function compile2(source) {
  return compile(fromTeX(source));
}
var MAX_CALC_INPUTS = 6;
var MAX_CALC_OUTPUTS = 6;
var MAX_PLOT_INPUTS = 4;
var MAX_CURVES = 6;
var MAX_REGIONS = 3;
var PLOT_HEIGHT = 92;
var PLOT_WANT_HEIGHT = 150;
var PLOT_MAX_HEIGHT = 460;
function plotHeight(log, chrome, want = PLOT_MAX_HEIGHT) {
  const room = Math.min(PLOT_MAX_HEIGHT, log - chrome - 12);
  return Math.round(Math.max(PLOT_HEIGHT, Math.min(want, room)));
}
function idealHeight(plot) {
  const [x0, x1] = plot.x;
  const [y0, y1] = plot.y;
  const scope = /* @__PURE__ */ Object.create(null);
  for (const i of plot.inputs) scope[i.name] = i.value;
  const n = 240;
  let want = PLOT_WANT_HEIGHT;
  for (const curve of plot.curves) {
    const at2 = [];
    for (let i = 0; i <= n; i++) {
      scope.x = x0 + (x1 - x0) * i / n;
      const v = safe(curve.expr, scope);
      if (Number.isFinite(v) && v >= y0 && v <= y1) at2.push(v);
    }
    if (at2.length < 12) continue;
    at2.sort((a, b) => a - b);
    const span = at2[at2.length - 1] - at2[0];
    if (!(span > 1e-9 * Math.max(1, Math.abs(at2[0])))) continue;
    const band = Math.max(0.02, (at2[Math.floor(at2.length * 0.75)] - at2[Math.floor(at2.length * 0.25)]) / span);
    const share = span / (y1 - y0);
    const shape = PLOT_HEIGHT * Math.max(1, (0.5 / band) ** 2);
    const room = Math.min(MAX_ROOM_GROWTH, Math.max(1, FULL_SHARE / share));
    want = Math.max(want, shape, Math.min(shape * room, MAX_ROOM_GROWTH * PLOT_WANT_HEIGHT));
  }
  return want;
}
var FULL_SHARE = 0.75;
var MAX_ROOM_GROWTH = 1.75;
var CURVE_COLORS = ["#8fc7ff", "#34d399", "#f5a524", "#f472b6", "#a5b4fc", "#f87171"];
var LINE = /^[ \t]*(?:[-*+•][ \t]+)?([A-Za-z]+)[ \t]*[:=][ \t]*(.*\S)?[ \t]*$/;
var FORMULA_KEYS = /* @__PURE__ */ new Set(["formula", "tex", "equation", "latex"]);
var INPUT_KEYS = /* @__PURE__ */ new Set(["input", "in", "slider", "param", "parameter", "var", "variable"]);
var OUTPUT_KEYS = /* @__PURE__ */ new Set(["output", "out", "result"]);
var CURVE_KEYS = /* @__PURE__ */ new Set(["y", "f", "curve", "plot"]);
var X_KEYS = /* @__PURE__ */ new Set(["x", "xrange", "domain"]);
var Y_KEYS = /* @__PURE__ */ new Set(["yrange", "range"]);
var REGION_KEYS = /* @__PURE__ */ new Set(["region", "area", "fill", "shade"]);
var SCALE_KEYS = /* @__PURE__ */ new Set(["scale", "aspect", "axes"]);
var COMPARE = /(<=|>=|=<|=>|≤|≥|⩽|⩾|<|>)/;
function parseRegion(text, known2) {
  const pieces = fromTeX(text).split(/\s+and\s+|&&|∧|;/i).flatMap((p) => fieldsOf(p)).map((p) => p.trim()).filter(Boolean);
  if (!pieces.length) return null;
  const conditions = [];
  for (const piece of pieces) {
    const bits = piece.split(COMPARE);
    if (bits.length < 3) return null;
    const parts = [];
    const ops = [];
    for (let i = 0; i < bits.length; i += 2) {
      let expr;
      try {
        expr = compile2(bits[i]);
      } catch {
        return null;
      }
      if (!expr.vars.every((v) => known2.has(v))) return null;
      parts.push(expr);
      if (i + 1 < bits.length) ops.push(/[<≤⩽]/.test(bits[i + 1]) ? "le" : "ge");
    }
    conditions.push({ parts, ops });
  }
  return { conditions, source: text.trim() };
}
var FIELD_KEYS = /* @__PURE__ */ new Set(["symbol", "sym", "id", "name", "label", "min", "max", "range", "value", "default", "initial", "unit", "units", "step", "expression", "expr"]);
var GROUP_KEYS = /* @__PURE__ */ new Set(["inputs", "sliders", "params", "parameters", "variables", "outputs", "results"]);
function fieldwise(found) {
  if (!found.some((l) => l.key === "symbol" || l.key === "sym")) return found;
  if (found.some((l) => (INPUT_KEYS.has(l.key) || OUTPUT_KEYS.has(l.key)) && l.value.trim())) return found;
  const out = [];
  let group2 = null;
  let outputs = false;
  const flush = () => {
    if (!group2) return;
    const f = (...keys) => keys.map((k) => group2.get(k)).find((v) => v !== void 0 && v !== "") ?? "";
    const symbol2 = f("symbol", "sym", "id") || f("name");
    const label = f("symbol", "sym", "id") ? f("name", "label") : f("label");
    const expression = f("expression", "expr");
    const range = f("range") || (f("min") && f("max") ? `${f("min")}..${f("max")}` : "");
    if (expression || outputs && !range) out.push({ key: "output", value: [symbol2, label, expression || f("value"), f("unit", "units")].join(" | ") });
    else {
      const step = f("step");
      out.push({ key: "input", value: [symbol2, label, range + (step ? ` step ${step}` : ""), f("value", "default", "initial"), f("unit", "units")].join(" | ") });
    }
    group2 = null;
  };
  for (const line of found) {
    if (GROUP_KEYS.has(line.key) && /^[|>-]?$/.test(line.value.trim())) {
      flush();
      outputs = line.key === "outputs" || line.key === "results";
    } else if (line.key === "symbol" || line.key === "sym" || line.key === "id") {
      flush();
      group2 = /* @__PURE__ */ new Map([[line.key, line.value]]);
    } else if (group2 && FIELD_KEYS.has(line.key) && !group2.has(line.key)) group2.set(line.key, line.value);
    else {
      flush();
      out.push(line);
    }
  }
  flush();
  return out;
}
function lines(body) {
  const out = [];
  for (const raw of body.replace(/\r\n?/g, "\n").split("\n")) {
    const m2 = LINE.exec(raw);
    if (m2) out.push({ key: m2[1].toLowerCase(), value: m2[2] ?? "" });
  }
  return out;
}
function constant(text) {
  try {
    const expr = compile2(text);
    if (expr.vars.length) return null;
    const v = expr.evaluate({});
    return Number.isFinite(v) ? v : null;
  } catch {
    return null;
  }
}
var MAX_RANGE = 200;
function parseRange(text) {
  if (text.length > MAX_RANGE) return null;
  text = text.replace(/\s+/g, " ").trim();
  const m2 = /^\[?\s*(.+?)\s*(?:\.\.\.?|…|\bto\b|–|—)\s*(.+?)\s*\]?\s*(?:\bstep\s*[:=]?\s*(.+?))?\s*$/i.exec(text);
  if (!m2) return null;
  let min = constant(m2[1]);
  let max = constant(m2[2]);
  if (min === null || max === null || min === max) return null;
  if (min > max) [min, max] = [max, min];
  const step = m2[3] != null ? constant(m2[3]) : null;
  return { min, max, step: step !== null && step > 0 ? step : null };
}
function roundStep(raw) {
  const p = 10 ** Math.floor(Math.log10(raw));
  const m2 = raw / p;
  return (m2 < 1.5 ? 1 : m2 < 3.5 ? 2 : m2 < 7.5 ? 5 : 10) * p;
}
function niceStep(span) {
  if (span >= 2 && span < 50) return 0.1;
  return roundStep(span / 100);
}
function fieldsOf(text) {
  if (text.includes("|")) return text.split("|").map((f) => f.trim());
  const fields = [];
  let depth2 = 0;
  let from = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === "(" || c === "[" || c === "{") depth2++;
    else if ((c === ")" || c === "]" || c === "}") && depth2 > 0) depth2--;
    else if (c === "," && depth2 === 0) {
      fields.push(text.slice(from, i).trim());
      from = i + 1;
    }
  }
  fields.push(text.slice(from).trim());
  return fields;
}
function parseInput(text) {
  const fields = fieldsOf(text);
  const name = normalizeName(fields[0] ?? "");
  if (!name) return null;
  const at2 = fields.findIndex((f, i) => i > 0 && parseRange(f) !== null);
  if (at2 < 0) return null;
  const range = parseRange(fields[at2]);
  const label = fields.slice(1, at2).filter(Boolean).join(" \xB7 ");
  const rest = fields.slice(at2 + 1);
  let value = null;
  let unit = "";
  let step = range.step;
  if (rest.length) {
    value = constant(rest[0]);
    if (value === null) {
      const m2 = /^([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)\s*(.*)$/i.exec(rest[0]);
      if (m2) {
        value = Number(m2[1]);
        unit = m2[2];
      } else unit = rest[0];
      rest.shift();
    } else rest.shift();
  }
  if (rest.length && !unit) unit = rest.shift();
  if (rest.length && step === null) {
    const s = constant(rest[0]);
    if (s !== null && s > 0) step = s;
  }
  const span = range.max - range.min;
  if (step === null || step > span) step = niceStep(span);
  if (value === null) value = range.min + span / 2;
  value = Math.min(range.max, Math.max(range.min, value));
  return { name, label, min: range.min, max: range.max, step, value, unit };
}
var SHOWN_SYMBOL = /^[^|=]{1,24}$/;
function parseOutput(text, index = 0) {
  const fields = fieldsOf(text);
  let name;
  let label = "";
  let source;
  let unit = "";
  const eq = fields[0].indexOf("=");
  if (eq > 0) {
    name = normalizeName(fields[0].slice(0, eq));
    source = fields[0].slice(eq + 1);
    [label = "", unit = ""] = fields.slice(1);
  } else if (fields.length >= 3) {
    name = normalizeName(fields[0]);
    [label, source, unit = ""] = fields.slice(1);
    if (!name && SHOWN_SYMBOL.test(fields[0].trim())) {
      try {
        return { name: `_out${index}`, shown: fields[0].trim().replace(/^\$+|\$+$/g, ""), label, expr: compile2(source), unit };
      } catch {
        return null;
      }
    }
  } else if (fields.length === 2) {
    name = normalizeName(fields[0]);
    source = fields[1];
  } else return null;
  if (!name) return null;
  try {
    return { name, label, expr: compile2(source), unit };
  } catch {
    return null;
  }
}
function formulaOf(text) {
  const s = text.trim();
  const m2 = /^\$\$?([\s\S]+?)\$?\$$/.exec(s) ?? /^\\\(([\s\S]+)\\\)$/.exec(s) ?? /^\\\[([\s\S]+)\\\]$/.exec(s);
  return (m2 ? m2[1] : s).trim();
}
function inputsOf(found, max) {
  const inputs = [];
  for (const line of found) {
    if (!INPUT_KEYS.has(line.key)) continue;
    const input = parseInput(line.value);
    if (!input || inputs.some((i) => i.name === input.name)) return null;
    inputs.push(input);
  }
  return inputs.length <= max ? inputs : null;
}
function parseCalc(title, body) {
  const found = fieldwise(lines(body));
  const inputs = inputsOf(found, MAX_CALC_INPUTS);
  if (!inputs || !inputs.length) return null;
  const known2 = new Set(inputs.map((i) => i.name));
  const outputs = [];
  let formula = "";
  for (const line of found) {
    if (FORMULA_KEYS.has(line.key)) formula || (formula = formulaOf(line.value));
    if (!OUTPUT_KEYS.has(line.key)) continue;
    const output = parseOutput(line.value, outputs.length);
    if (!output || known2.has(output.name)) return null;
    if (!output.expr.vars.every((v) => known2.has(v))) return null;
    known2.add(output.name);
    outputs.push(output);
  }
  if (!outputs.length || outputs.length > MAX_CALC_OUTPUTS) return null;
  return { title: title.trim(), formula, inputs, outputs };
}
function parsePlot(title, body) {
  const found = fieldwise(lines(body));
  const inputs = inputsOf(found, MAX_PLOT_INPUTS);
  if (!inputs || inputs.some((i) => i.name === "x")) return null;
  const known2 = /* @__PURE__ */ new Set(["x", ...inputs.map((i) => i.name)]);
  const curves = [];
  const regions = [];
  let equal = false;
  let x = [-10, 10];
  let y = null;
  let formula = "";
  for (const line of found) {
    if (FORMULA_KEYS.has(line.key)) formula || (formula = formulaOf(line.value));
    else if (X_KEYS.has(line.key)) {
      const r = parseRange(line.value);
      if (!r) return null;
      x = [r.min, r.max];
    } else if (Y_KEYS.has(line.key) || CURVE_KEYS.has(line.key) && parseRange(line.value)) {
      const r = parseRange(line.value);
      if (!r) return null;
      y = [r.min, r.max];
    } else if (CURVE_KEYS.has(line.key)) {
      const found2 = curvesOf(line.value);
      if (!found2 || !found2.every((c) => c.expr.vars.every((v) => known2.has(v)))) return null;
      curves.push(...found2);
    } else if (REGION_KEYS.has(line.key)) {
      if (inputs.some((i) => i.name === "y")) return null;
      const region = parseRegion(line.value, /* @__PURE__ */ new Set([...known2, "y"]));
      if (!region) return null;
      regions.push(region);
    } else if (SCALE_KEYS.has(line.key)) {
      equal = /equal|same|1\s*:\s*1/i.test(line.value);
    }
  }
  if (!curves.length && !regions.length || curves.length > MAX_CURVES || regions.length > MAX_REGIONS) return null;
  const plot = { title: title.trim(), formula, curves, x, y: y ?? [-1, 1], inputs, regions, equal: equal || regions.length > 0 };
  if (!y && !curves.length) plot.y = [...x];
  else if (!y) {
    let frame = FRAMES.get(body);
    if (!frame) {
      frame = autoRange(plot, startValues(inputs));
      if (FRAMES.size >= 64) FRAMES.delete(FRAMES.keys().next().value);
      FRAMES.set(body, frame);
    }
    plot.y = [...frame];
  }
  return plot;
}
function curvesOf(text) {
  try {
    return [{ expr: compile2(text), source: text.trim() }];
  } catch {
    if (text.includes("|") || /\d,\d/.test(text)) return null;
  }
  const parts = fieldsOf(text);
  if (parts.length < 2 || parts.some((p) => !p)) return null;
  const curves = [];
  for (const source of parts) {
    try {
      curves.push({ expr: compile2(source), source });
    } catch {
      return null;
    }
  }
  return curves;
}
var FRAMES = /* @__PURE__ */ new Map();
function startValues(inputs) {
  const values = /* @__PURE__ */ Object.create(null);
  for (const i of inputs) values[i.name] = i.value;
  return values;
}
function autoRange(plot, values) {
  const start = spanOf2(plot, [values], 240);
  if (!start) return [-1, 1];
  const inputs = plot.inputs ?? [];
  let frame = start;
  if (inputs.length) {
    let scopes = [{ ...values }];
    for (const i of inputs) {
      const at2 = [.../* @__PURE__ */ new Set([i.min, values[i.name] ?? i.value, i.max])];
      scopes = scopes.flatMap((scope) => at2.map((v) => ({ ...scope, [i.name]: v })));
    }
    const n = Math.max(40, Math.min(240, Math.round(1e4 / (scopes.length * plot.curves.length))));
    const all = spanOf2(plot, scopes, n);
    const flat = start[1] - start[0] < 1e-9 * Math.max(1, Math.abs(start[1]));
    if (all && (flat || all[1] - all[0] <= 20 * (start[1] - start[0]))) frame = all;
  }
  const [lo, hi] = frame;
  if (hi - lo < 1e-9 * Math.max(1, Math.abs(hi))) {
    const pad2 = Math.abs(hi) / 2 || 1;
    return [lo - pad2, hi + pad2];
  }
  const pad = (hi - lo) / 20;
  return [lo - pad, hi + pad];
}
function spanOf2(plot, scopes, n) {
  const [x0, x1] = plot.x;
  const at2 = (i) => x0 + (x1 - x0) * i / n;
  let lo = Infinity;
  let hi = -Infinity;
  const values = new Float64Array(n + 1);
  const seen = [];
  for (const place2 of scopes) {
    const scope = { ...place2, x: 0 };
    for (const curve of plot.curves) {
      seen.length = 0;
      let top = -1;
      let bottom = -1;
      for (let i = 0; i <= n; i++) {
        scope.x = at2(i);
        const v = safe(curve.expr, scope);
        values[i] = v;
        if (!Number.isFinite(v)) continue;
        seen.push(v);
        if (top < 0 || v > values[top]) top = i;
        if (bottom < 0 || v < values[bottom]) bottom = i;
      }
      if (!seen.length) continue;
      seen.sort((a, b) => a - b);
      let least = seen[0];
      let most = seen[seen.length - 1];
      const qlo = seen[Math.floor(seen.length * 0.05)];
      const qhi = seen[Math.ceil(seen.length * 0.95) - 1];
      if (most - least > 4 * (qhi - qlo) && qhi > qlo) {
        const near = (i) => [at2(Math.max(0, i - 1)), at2(Math.min(n, i + 1))];
        if (pole(curve.expr, scope, ...near(top), 1, most)) most = qhi;
        if (pole(curve.expr, scope, ...near(bottom), -1, least)) least = qlo;
      }
      lo = Math.min(lo, least);
      hi = Math.max(hi, most);
    }
  }
  return lo <= hi ? [lo, hi] : null;
}
function pole(expr, scope, a, b, sign, seen) {
  const f = (x) => {
    scope.x = x;
    const v = safe(expr, scope) * sign;
    return Number.isNaN(v) ? -Infinity : v;
  };
  let most = seen * sign;
  for (let k = 0; k < 48 && b - a > 1e-12 * Math.max(1, Math.abs(a)); k++) {
    const m1 = a + (b - a) / 3;
    const m2 = b - (b - a) / 3;
    const f1 = f(m1);
    const f2 = f(m2);
    most = Math.max(most, f1, f2);
    if (most === Infinity) return true;
    if (f1 < f2) a = m1;
    else b = m2;
  }
  return most - seen * sign > 1e3 * Math.max(Math.abs(seen), 1e-300);
}
function safe(expr, scope) {
  try {
    return expr.evaluate(scope);
  } catch {
    return NaN;
  }
}
var formats = /* @__PURE__ */ new Map();
function formatter(options) {
  const id = `${language()}|${JSON.stringify(options)}`;
  let f = formats.get(id);
  if (!f) {
    try {
      f = new Intl.NumberFormat(language(), options);
    } catch {
      f = new Intl.NumberFormat(void 0, options);
    }
    formats.set(id, f);
  }
  return f;
}
function format(options, n) {
  return formatter(options).format(n);
}
var SUPERSCRIPT2 = { "-": "\u207B", "\u2212": "\u207B", "0": "\u2070", "1": "\xB9", "2": "\xB2", "3": "\xB3", "4": "\u2074", "5": "\u2075", "6": "\u2076", "7": "\u2077", "8": "\u2078", "9": "\u2079" };
function scientific(options, n) {
  const parts = formatter({ ...options, notation: "scientific" }).formatToParts(n);
  const at2 = parts.findIndex((p) => p.type === "exponentSeparator");
  if (at2 < 0) return parts.map((p) => p.value).join("");
  const mantissa = parts.slice(0, at2).map((p) => p.value).join("");
  const exponent = parts.slice(at2 + 1).map((p) => p.value).join("");
  const sup = [...exponent].map((c) => SUPERSCRIPT2[c] ?? "");
  if (sup.some((c) => !c)) return parts.map((p) => p.value).join("");
  if (exponent === "0") return mantissa;
  return `${mantissa}\u202F\xD7\u202F${format({ maximumFractionDigits: 0 }, 10)}${sup.join("")}`;
}
function formatNumber(n) {
  if (!Number.isFinite(n)) return "\u2014";
  if (n === 0) return format({ maximumFractionDigits: 0 }, 0);
  const a = Math.abs(n);
  if (a >= 1e6 || a < 1e-4) return scientific({ minimumSignificantDigits: 3, maximumSignificantDigits: 3 }, n);
  if (a >= 1e3) return format({ maximumFractionDigits: 0 }, n);
  return format({ minimumSignificantDigits: 3, maximumSignificantDigits: 4 }, n);
}
function formatValue(n, step, own = true) {
  const need = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  if (need > 6) {
    if (n === 0) return format({ maximumFractionDigits: 0 }, 0);
    const digits = Math.min(21, Math.max(1, Math.floor(Math.log10(Math.abs(n)) + 1e-9) + need + 1));
    return scientific({ minimumSignificantDigits: digits, maximumSignificantDigits: digits }, n);
  }
  const mine = own ? /\.(\d{1,4})$/.exec(String(n))?.[1].length ?? 0 : 0;
  const shown2 = Math.min(6, Math.max(need, mine));
  return format({ minimumFractionDigits: shown2, maximumFractionDigits: shown2 }, n);
}
var GREEK_NAMES = new Set(Object.values(GREEK));
function texName(name) {
  const primes2 = /'*$/.exec(name)[0];
  if (primes2) return texName(name.slice(0, -primes2.length)) + primes2;
  const cut = name.indexOf("_");
  const base = cut > 0 ? name.slice(0, cut) : name;
  const sub = cut > 0 ? name.slice(cut + 1) : "";
  const part = (s) => GREEK_NAMES.has(s) && s !== "omicron" ? `\\${s}` : s.length > 1 ? `\\mathit{${s}}` : s;
  const subTex = sub.split("_").filter(Boolean).map((s) => GREEK_NAMES.has(s) ? `\\${s}` : s).join(",");
  return subTex ? `${part(base)}_{${subTex}}` : part(base);
}
function headFormula(formula, ctx) {
  if (!formula) return null;
  return h("span", { class: "rc-head-tex", title: formula }, ctx.math(formula));
}
function slider(input, values, ctx, changed) {
  const chip = h("span", { class: "rc-slider-val" });
  const stops = (input.max - input.min) / input.step;
  const whole = Math.abs(stops - Math.round(stops)) < 1e-6;
  const end = whole ? input.max : Number((input.min + Math.ceil(stops) * input.step).toPrecision(12));
  const range = h("input", {
    class: "rc-range",
    type: "range",
    // The track fills from the left, in Arabic too, as a scale of numbers does.
    dir: "ltr",
    min: input.min,
    max: end,
    step: input.step,
    value: values[input.name],
    "aria-label": input.label || input.name
  });
  const show = () => {
    const v = values[input.name];
    const text = `${formatValue(v, input.step)}${input.unit ? ` ${input.unit}` : ""}`;
    chip.textContent = text;
    range.setAttribute("aria-valuetext", text);
    const share = (v - input.min) / (input.max - input.min);
    range.style.setProperty("--p", `${Math.round(Math.min(1, Math.max(0, share)) * 1e3) / 10}%`);
  };
  range.addEventListener("input", () => {
    const v = Number(range.value);
    if (!Number.isFinite(v)) return;
    values[input.name] = Math.min(input.max, v);
    show();
    changed();
  });
  show();
  const top = h("div", { class: "rc-slider-top" }, h("span", { class: "rc-slider-sym" }, ctx.math(texName(input.name))));
  if (input.label) top.append(h("span", { class: "rc-slider-name", text: input.label, title: input.label }));
  top.append(h("span", { class: "rc-sp" }), chip);
  return h("div", { class: "rc-slider" }, top, range);
}
function valuesFor(key, inputs) {
  const values = remember(key, () => startValues(inputs));
  for (const i of inputs) if (!Number.isFinite(values[i.name])) values[i.name] = i.value;
  return values;
}
function evaluateCalc(calc, values) {
  const scope = /* @__PURE__ */ Object.create(null);
  for (const i of calc.inputs) scope[i.name] = values[i.name] ?? i.value;
  const results = /* @__PURE__ */ Object.create(null);
  for (const o of calc.outputs) {
    const v = safe(o.expr, scope);
    scope[o.name] = v;
    results[o.name] = v;
  }
  return results;
}
function renderCalc(calc, ctx, key) {
  const values = valuesFor(key, calc.inputs);
  const numbers = /* @__PURE__ */ new Map();
  const outs = calc.outputs.map((o) => {
    const num2 = h("span", { class: "rc-out-num" });
    numbers.set(o.name, num2);
    const name = h("div", { class: "rc-out-name" }, h("span", { class: "rc-out-sym" }, ctx.math(o.shown ?? texName(o.name))));
    if (o.label) name.append(h("span", { class: "rc-out-label", text: o.label, title: o.label }));
    const row = h("div", { class: "rc-out-row" }, num2);
    if (o.unit) row.append(h("span", { class: "rc-out-unit", text: o.unit, title: o.unit }));
    return h("div", { class: "rc-out" }, name, row);
  });
  const update = () => {
    const results = evaluateCalc(calc, values);
    for (const [name, num2] of numbers) num2.textContent = formatNumber(results[name]);
  };
  const sliders = calc.inputs.map((i) => slider(i, values, ctx, update));
  update();
  return h(
    "div",
    { class: "rc-card rc-calc" },
    head("calc", calc.title, ctx, headFormula(calc.formula, ctx)),
    h(
      "div",
      { class: "rc-calc-body" },
      h("div", { class: "rc-calc-in" }, ...sliders),
      h("div", { class: "rc-calc-out" + (calc.outputs.length > 3 ? " two" : "") }, ...outs)
    )
  );
}
var PLOT_STRINGS = {
  zoomIn: N_("Zoom in"),
  zoomOut: N_("Zoom out"),
  reset: N_("Reset view"),
  zero: N_("Zero"),
  max: N_("Maximum"),
  min: N_("Minimum"),
  cross: N_("Intersection")
};
function scopeOf(plot, values) {
  const scope = /* @__PURE__ */ Object.create(null);
  for (const i of plot.inputs) scope[i.name] = values[i.name] ?? i.value;
  return scope;
}
function jumps(expr, scope, a, va, b, vb, span) {
  if (!(Math.abs(vb - va) > span / 50)) return false;
  for (let k = 0; k < 40 && b - a > 1e-9 * Math.max(1, Math.abs(a)); k++) {
    const m2 = (a + b) / 2;
    scope.x = m2;
    const vm = safe(expr, scope);
    if (!Number.isFinite(vm)) return true;
    if (Math.abs(vm - va) > Math.abs(vb - vm)) {
      b = m2;
      vb = vm;
    } else {
      a = m2;
      va = vm;
    }
  }
  return Math.abs(vb - va) > span / 200;
}
function tracePlot(plot, values, width, height, view = plot) {
  const [x0, x1] = view.x;
  const [y0, y1] = view.y;
  const scope = scopeOf(plot, values);
  const n = Math.max(2, Math.min(1200, Math.round(width)));
  return plot.curves.map((curve) => {
    const pieces = [];
    let piece = [];
    let side = 0;
    let px = NaN, pv = NaN;
    for (let i = 0; i <= n; i++) {
      const x = x0 + (x1 - x0) * i / n;
      scope.x = x;
      const v = safe(curve.expr, scope);
      if (!Number.isFinite(v)) {
        if (piece.length) pieces.push(piece);
        piece = [];
        px = pv = NaN;
        continue;
      }
      const now = v > y1 ? 1 : v < y0 ? -1 : 0;
      if (piece.length && (now && side === -now || jumps(curve.expr, scope, px, pv, x, v, y1 - y0))) {
        pieces.push(piece);
        piece = [];
      }
      side = now;
      px = x;
      pv = v;
      const py = Math.min(2 * height, Math.max(-height, height - (v - y0) / (y1 - y0) * height));
      piece.push([width * i / n, py]);
    }
    if (piece.length) pieces.push(piece);
    return pieces;
  });
}
var MAX_POINTS = 8;
function notablePoints(plot, values, view, n = 400) {
  const [x0, x1] = view.x;
  const [y0, y1] = view.y;
  const span = y1 - y0;
  if (!(x1 > x0) || !(span > 0)) return [];
  const scope = scopeOf(plot, values);
  const at2 = (c, x) => {
    scope.x = x;
    return safe(plot.curves[c].expr, scope);
  };
  const xs = Array.from({ length: n + 1 }, (_, i) => x0 + (x1 - x0) * i / n);
  const samples = plot.curves.map((_, c) => xs.map((x) => at2(c, x)));
  const inside = (y) => Number.isFinite(y) && y >= y0 && y <= y1;
  const near = span * 1e-3;
  const crossing = (g, a, ga, b) => {
    for (let k = 0; k < 60; k++) {
      const m2 = (a + b) / 2;
      const gm = g(m2);
      if (!Number.isFinite(gm)) return null;
      if (gm === 0) return m2;
      if (Math.sign(gm) === Math.sign(ga)) {
        a = m2;
        ga = gm;
      } else b = m2;
    }
    return (a + b) / 2;
  };
  const peak = (g, a, b) => {
    const r = (Math.sqrt(5) - 1) / 2;
    for (let k = 0; k < 60; k++) {
      const m1 = b - (b - a) * r;
      const m2 = a + (b - a) * r;
      if (g(m1) > g(m2)) b = m2;
      else a = m1;
    }
    return (a + b) / 2;
  };
  const signChanges = (v, g) => {
    const out = [];
    if (v[0] === 0) out.push(xs[0]);
    for (let i = 1; i <= n; i++) {
      const a = v[i - 1];
      const b = v[i];
      if (b === 0) {
        if (a !== 0) out.push(xs[i]);
        continue;
      }
      if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
      if (a === 0 || Math.sign(a) === Math.sign(b)) continue;
      const x = crossing(g, xs[i - 1], a, xs[i]);
      if (x !== null && Math.abs(g(x)) <= near) out.push(x);
    }
    return out;
  };
  const points = [];
  plot.curves.forEach((_, c) => {
    const v = samples[c];
    const f = (x) => at2(c, x);
    const zeros = signChanges(v, f).map((x) => ({ kind: "zero", x, y: 0, curve: c })).filter((p) => inside(p.y));
    if (zeros.length <= MAX_POINTS) points.push(...zeros);
    const turns = [];
    const flat = span * 1e-9;
    for (let i = 1; i < n; i++) {
      const a = v[i - 1];
      const b = v[i];
      const d = v[i + 1];
      if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(d)) continue;
      const up = b - a;
      const down = d - b;
      if (Math.abs(up) < flat || Math.abs(down) < flat) continue;
      const kind = up > 0 && down < 0 ? "max" : up < 0 && down > 0 ? "min" : null;
      if (!kind) continue;
      const sign = kind === "max" ? 1 : -1;
      const x = peak((t2) => sign * f(t2), xs[i - 1], xs[i + 1]);
      const y = f(x);
      if (inside(y) && Math.abs(y - b) <= span) turns.push({ kind, x, y, curve: c });
    }
    if (turns.length <= MAX_POINTS) points.push(...turns);
    for (let d = c + 1; d < plot.curves.length; d++) {
      const g = (x) => at2(c, x) - at2(d, x);
      const diff = v.map((y, i) => y - samples[d][i]);
      const crosses = signChanges(diff, g).map((x) => ({ kind: "cross", x, y: at2(c, x), curve: c })).filter((p) => inside(p.y));
      if (crosses.length <= MAX_POINTS) points.push(...crosses);
    }
  });
  return points;
}
function gridStep(lo, hi, size, px) {
  return roundStep((hi - lo) / Math.max(1, size / px));
}
function multiples(lo, hi, step) {
  const out = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-9 && out.length < 400; k++) out.push(k * step);
  return out;
}
function axisNumber(v, step) {
  const need = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
  const rounded = Math.round(v / step) * step || 0;
  const a = Math.abs(rounded);
  if (a !== 0 && (a >= 1e6 || a < 1e-4)) return scientific({ maximumSignificantDigits: 3 }, rounded);
  return format({ maximumFractionDigits: need }, rounded);
}
function pairText(x, y, view, width, H) {
  const xs = roundStep((view.x[1] - view.x[0]) / width / 10);
  const ys = roundStep((view.y[1] - view.y[0]) / H / 10);
  const comma = formatter({ minimumFractionDigits: 1 }).format(1.5).includes(",");
  return `(${axisNumber(x, xs)}${comma ? "; " : ", "}${axisNumber(y, ys)})`;
}
var LABEL_COLOR = "rgba(255, 255, 255, 0.45)";
var HALO = "rgba(14, 15, 17, 0.9)";
function fontFamily(g) {
  try {
    return getComputedStyle(g.canvas).fontFamily || "system-ui, 'Segoe UI', sans-serif";
  } catch {
    return "system-ui, 'Segoe UI', sans-serif";
  }
}
function haloText(g, text, x, y, color) {
  g.lineWidth = 3;
  g.strokeStyle = HALO;
  g.lineJoin = "round";
  g.strokeText(text, x, y);
  g.fillStyle = color;
  g.fillText(text, x, y);
}
function drawGrid(g, view, width, H) {
  const [x0, x1] = view.x;
  const [y0, y1] = view.y;
  const X = (x) => (x - x0) / (x1 - x0) * width;
  const Y = (y) => H - (y - y0) / (y1 - y0) * H;
  const crisp = (v) => Math.round(v) + 0.5;
  const xStep = gridStep(x0, x1, width, 80);
  const yStep = gridStep(y0, y1, H, 46);
  const lines2 = (stepX, stepY, style) => {
    g.strokeStyle = style;
    g.beginPath();
    for (const t2 of multiples(x0, x1, stepX)) {
      g.moveTo(crisp(X(t2)), 0);
      g.lineTo(crisp(X(t2)), H);
    }
    for (const t2 of multiples(y0, y1, stepY)) {
      g.moveTo(0, crisp(Y(t2)));
      g.lineTo(width, crisp(Y(t2)));
    }
    g.stroke();
  };
  g.lineWidth = 1;
  const minor = (step) => step / (Math.round(step / 10 ** Math.floor(Math.log10(step) + 1e-9)) === 2 ? 4 : 5);
  const mx = minor(xStep);
  const my = minor(yStep);
  if (mx / (x1 - x0) * width >= 9 && my / (y1 - y0) * H >= 9) lines2(mx, my, "rgba(255, 255, 255, 0.03)");
  lines2(xStep, yStep, "rgba(255, 255, 255, 0.075)");
  const ax = X(0);
  const ay = Y(0);
  g.strokeStyle = "rgba(255, 255, 255, 0.32)";
  g.beginPath();
  if (ay >= 0 && ay <= H) {
    g.moveTo(0, crisp(ay));
    g.lineTo(width, crisp(ay));
  }
  if (ax >= 0 && ax <= width) {
    g.moveTo(crisp(ax), 0);
    g.lineTo(crisp(ax), H);
  }
  g.stroke();
  g.font = `500 11px ${fontFamily(g)}`;
  g.textAlign = "center";
  g.textBaseline = "top";
  const ly = Math.min(H - 13, Math.max(2, ay + 4));
  let right = -Infinity;
  for (const t2 of multiples(x0, x1, xStep)) {
    if (Math.abs(t2) < xStep / 2) continue;
    const text = axisNumber(t2, xStep);
    const w = g.measureText(text).width;
    const at2 = X(t2);
    if (at2 - w / 2 < 2 || at2 + w / 2 > width - 2 || at2 - w / 2 < right + 6) continue;
    haloText(g, text, at2, ly, LABEL_COLOR);
    right = at2 + w / 2;
  }
  g.textAlign = "right";
  g.textBaseline = "middle";
  for (const t2 of multiples(y0, y1, yStep)) {
    if (Math.abs(t2) < yStep / 2) continue;
    const at2 = Y(t2);
    if (at2 < 7 || at2 > H - 7 || at2 > ay - 9 && at2 < ly + 20) continue;
    const text = axisNumber(t2, yStep);
    const w = g.measureText(text).width;
    const lx = Math.min(width - 2, Math.max(w + 2, ax - 5));
    haloText(g, text, lx, at2, LABEL_COLOR);
  }
  if (ax >= 0 && ax <= width && ay >= 0 && ay <= H) {
    g.textAlign = "right";
    g.textBaseline = "top";
    haloText(g, axisNumber(0, xStep), Math.max(8, ax - 4), Math.min(H - 13, ay + 4), LABEL_COLOR);
  }
}
var REGION_CELL = 3;
var REGION_EDGE_ALPHA = 0.8;
function regionDepth(region, scope) {
  let depth2 = Infinity;
  for (const c of region.conditions) {
    let a = safe(c.parts[0], scope);
    for (let i = 0; i < c.ops.length; i++) {
      const b = safe(c.parts[i + 1], scope);
      const holds = c.ops[i] === "le" ? a <= b : a >= b;
      const d = c.ops[i] === "le" ? b - a : a - b;
      const link = holds ? d >= 0 ? d : 0 : d < 0 ? d : -Infinity;
      if (link < depth2) depth2 = link;
      a = b;
    }
  }
  return depth2;
}
function regionShape(region, scope, view, width, H, cell = REGION_CELL) {
  const cols = Math.max(1, Math.ceil(width / cell));
  const rows = Math.max(1, Math.ceil(H / cell));
  const cw = width / cols;
  const ch = H / rows;
  const local = { ...scope };
  const depth2 = new Float64Array((cols + 1) * (rows + 1));
  for (let j = 0; j <= rows; j++) {
    local.y = view.y[1] - j / rows * (view.y[1] - view.y[0]);
    for (let i = 0; i <= cols; i++) {
      local.x = view.x[0] + i / cols * (view.x[1] - view.x[0]);
      depth2[j * (cols + 1) + i] = regionDepth(region, local);
    }
  }
  const fill = [];
  const edge = [];
  const cross = (da, db, ax, ay, bx, by) => {
    let t2 = Number.isFinite(da) && Number.isFinite(db) ? da / (da - db) : 0.5;
    if (!(t2 >= 0 && t2 <= 1)) t2 = 0.5;
    return [ax + (bx - ax) * t2, ay + (by - ay) * t2];
  };
  for (let j = 0; j < rows; j++) {
    const top = j * ch;
    const bottom = (j + 1) * ch;
    let run = -1;
    const flush = (i) => {
      if (run < 0) return;
      fill.push([run * cw, top, i * cw, top, i * cw, bottom, run * cw, bottom]);
      run = -1;
    };
    for (let i = 0; i < cols; i++) {
      const tl = depth2[j * (cols + 1) + i];
      const tr = depth2[j * (cols + 1) + i + 1];
      const bl = depth2[(j + 1) * (cols + 1) + i];
      const br = depth2[(j + 1) * (cols + 1) + i + 1];
      const inside = [tl >= 0, tr >= 0, br >= 0, bl >= 0];
      const count = inside.filter(Boolean).length;
      if (count === 4) {
        if (run < 0) run = i;
        continue;
      }
      flush(i);
      if (count === 0) continue;
      const left = i * cw;
      const right = (i + 1) * cw;
      const corners = [[left, top], [right, top], [right, bottom], [left, bottom]];
      const sides = [
        () => cross(tl, tr, left, top, right, top),
        () => cross(tr, br, right, top, right, bottom),
        () => cross(bl, br, left, bottom, right, bottom),
        () => cross(tl, bl, left, top, left, bottom)
      ];
      const pieces = [];
      const saddle = count === 2 && inside[0] === inside[2];
      const middle = (tl + tr + br + bl) / 4;
      if (saddle && !(middle >= 0)) {
        for (let k = 0; k < 4; k++) {
          if (!inside[k]) continue;
          const before = sides[(k + 3) % 4]();
          const after = sides[k]();
          pieces.push([
            { x: before[0], y: before[1], onEdge: true },
            { x: corners[k][0], y: corners[k][1], onEdge: false },
            { x: after[0], y: after[1], onEdge: true }
          ]);
        }
      } else {
        const piece = [];
        for (let k = 0; k < 4; k++) {
          if (inside[k]) piece.push({ x: corners[k][0], y: corners[k][1], onEdge: false });
          if (inside[k] !== inside[(k + 1) % 4]) {
            const [x, y] = sides[k]();
            piece.push({ x, y, onEdge: true });
          }
        }
        pieces.push(piece);
      }
      for (const piece of pieces) {
        fill.push(piece.flatMap((p) => [p.x, p.y]));
        for (let k = 0; k < piece.length; k++) {
          const p = piece[k];
          const q = piece[(k + 1) % piece.length];
          if (p.onEdge && q.onEdge) edge.push([p.x, p.y, q.x, q.y]);
        }
      }
    }
    flush(cols);
  }
  return { fill, edge };
}
var regionPaths = /* @__PURE__ */ new WeakMap();
function drawRegions(g, canvas, plot, values, view, width, H) {
  if (!plot.regions.length || typeof Path2D === "undefined") return;
  const id = `${view.x}|${view.y}|${width}x${H}|${plot.inputs.map((i) => values[i.name]).join(",")}`;
  let kept = regionPaths.get(canvas);
  if (kept?.id !== id) {
    const scope = scopeOf(plot, values);
    const paths = plot.regions.map((region) => {
      const shape = regionShape(region, scope, view, width, H);
      const fill = new Path2D();
      for (const poly of shape.fill) {
        fill.moveTo(poly[0], poly[1]);
        for (let k = 2; k < poly.length; k += 2) fill.lineTo(poly[k], poly[k + 1]);
        fill.closePath();
      }
      const edge = new Path2D();
      for (const [x0, y0, x1, y1] of shape.edge) {
        edge.moveTo(x0, y0);
        edge.lineTo(x1, y1);
      }
      return { fill, edge };
    });
    kept = { id, paths };
    regionPaths.set(canvas, kept);
  }
  g.save();
  g.lineWidth = 1.25;
  g.lineCap = "round";
  kept.paths.forEach(({ fill, edge }, r) => {
    const color = CURVE_COLORS[r % CURVE_COLORS.length];
    g.globalAlpha = 0.22;
    g.fillStyle = color;
    g.fill(fill);
    g.globalAlpha = REGION_EDGE_ALPHA;
    g.strokeStyle = color;
    g.stroke(edge);
  });
  g.restore();
}
function equalView(frame, width, height) {
  if (!(width > 0) || !(height > 0)) return frame;
  const per = Math.max((frame.x[1] - frame.x[0]) / width, (frame.y[1] - frame.y[0]) / height);
  const cx = (frame.x[0] + frame.x[1]) / 2;
  const cy = (frame.y[0] + frame.y[1]) / 2;
  return { x: [cx - per * width / 2, cx + per * width / 2], y: [cy - per * height / 2, cy + per * height / 2] };
}
var SNAP_PX = 9;
function drawPlot(canvas, plot, values, view, width, H, hover, points) {
  const g = canvas.getContext?.("2d");
  if (!g || width <= 0) return;
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  const pw = Math.round(width * dpr);
  const ph = Math.round(H * dpr);
  if (canvas.width !== pw) canvas.width = pw;
  if (canvas.height !== ph) canvas.height = ph;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, width, H);
  drawGrid(g, view, width, H);
  drawRegions(g, canvas, plot, values, view, width, H);
  const traces = tracePlot(plot, values, width, H, view);
  g.lineWidth = 2;
  g.lineJoin = "round";
  g.lineCap = "round";
  for (let c = traces.length - 1; c >= 0; c--) {
    const color = CURVE_COLORS[c % CURVE_COLORS.length];
    g.strokeStyle = color;
    g.shadowColor = color + "99";
    g.shadowBlur = 6;
    g.beginPath();
    for (const piece of traces[c]) {
      piece.forEach(([px, py], i) => i ? g.lineTo(px, py) : g.moveTo(px, py));
      if (piece.length === 1) g.lineTo(piece[0][0] + 0.01, piece[0][1]);
    }
    g.stroke();
  }
  g.shadowBlur = 0;
  const X = (x) => (x - view.x[0]) / (view.x[1] - view.x[0]) * width;
  const Y = (y) => H - (y - view.y[0]) / (view.y[1] - view.y[0]) * H;
  let snapped = null;
  let best = SNAP_PX;
  for (const p of points) {
    const px = X(p.x);
    const py = Y(p.y);
    if (hover) {
      const d = Math.hypot(px - hover.x, py - hover.y);
      if (d <= best) {
        best = d;
        snapped = p;
      }
    }
    g.beginPath();
    g.arc(px, py, 3, 0, 2 * Math.PI);
    g.fillStyle = "#0e0f11";
    g.fill();
    g.lineWidth = 1.5;
    g.strokeStyle = CURVE_COLORS[p.curve % CURVE_COLORS.length];
    g.stroke();
  }
  if (snapped) drawPoint(g, snapped, view, width, H);
  else if (hover !== null) drawReading(g, plot, values, view, traces, width, H, Math.min(width, Math.max(0, hover.x)));
}
function drawLabel(g, parts, left, top, widths, w) {
  const gap = 8;
  g.fillStyle = "#0e0f11";
  g.strokeStyle = "rgba(255, 255, 255, 0.08)";
  g.lineWidth = 1;
  g.beginPath();
  if (g.roundRect) g.roundRect(Math.round(left) + 0.5, top + 0.5, w, 16, 5);
  else g.rect(Math.round(left) + 0.5, top + 0.5, w, 16);
  g.fill();
  g.stroke();
  g.textBaseline = "middle";
  g.textAlign = "left";
  let at2 = Math.round(left) + 6.5;
  parts.forEach((p, i) => {
    g.fillStyle = p.color;
    g.fillText(p.text, at2, top + 8.5);
    at2 += widths[i] + gap;
  });
}
function measure(g, parts) {
  const widths = parts.map((p) => g.measureText(p.text).width);
  return { widths, w: Math.ceil(widths.reduce((a, b) => a + b, 0) + 8 * (parts.length - 1) + 12) };
}
function drawPoint(g, p, view, width, H) {
  const px = (p.x - view.x[0]) / (view.x[1] - view.x[0]) * width;
  const py = H - (p.y - view.y[0]) / (view.y[1] - view.y[0]) * H;
  const color = CURVE_COLORS[p.curve % CURVE_COLORS.length];
  g.beginPath();
  g.arc(px, py, 5, 0, 2 * Math.PI);
  g.fillStyle = color;
  g.fill();
  g.lineWidth = 1.5;
  g.strokeStyle = "#0e0f11";
  g.stroke();
  g.font = `500 11.5px ${fontFamily(g)}`;
  const parts = [
    { text: t(PLOT_STRINGS[p.kind]), color },
    { text: pairText(p.x, p.y, view, width, H), color: "#e8e9ec" }
  ];
  const { widths, w } = measure(g, parts);
  const left = px + 10 + w <= width ? px + 10 : Math.max(0, px - 10 - w);
  const top = py - 26 >= 0 ? py - 26 : Math.min(H - 17, py + 10);
  drawLabel(g, parts, left, top, widths, w);
}
function drawReading(g, plot, values, view, traces, width, H, px) {
  const [x0, x1] = view.x;
  const [y0, y1] = view.y;
  const x = x0 + (x1 - x0) * px / width;
  const scope = scopeOf(plot, values);
  scope.x = x;
  const ys = plot.curves.map((c) => safe(c.expr, scope));
  g.strokeStyle = "rgba(255, 255, 255, 0.22)";
  g.lineWidth = 1;
  g.beginPath();
  g.moveTo(Math.round(px) + 0.5, 0);
  g.lineTo(Math.round(px) + 0.5, H);
  g.stroke();
  ys.forEach((v, c) => {
    if (!Number.isFinite(v) || v < y0 || v > y1) return;
    g.beginPath();
    g.arc(px, H - (v - y0) / (y1 - y0) * H, 3.5, 0, 2 * Math.PI);
    g.fillStyle = CURVE_COLORS[c % CURVE_COLORS.length];
    g.fill();
    g.lineWidth = 1.5;
    g.strokeStyle = "#0e0f11";
    g.stroke();
  });
  const xStep = roundStep((x1 - x0) / width);
  const yStep = roundStep((y1 - y0) / H);
  const fixed = (v, step) => formatValue(Math.round(v / step) * step || 0, step, false);
  const parts = [{ text: `x = ${fixed(x, xStep)}`, color: "rgba(255, 255, 255, 0.6)" }];
  ys.forEach(
    (v, c) => parts.push({
      text: `y = ${Number.isFinite(v) ? fixed(v, yStep) : "\u2014"}`,
      color: plot.curves.length > 1 ? CURVE_COLORS[c % CURVE_COLORS.length] : "#e8e9ec"
    })
  );
  g.font = `500 11.5px ${fontFamily(g)}`;
  const { widths, w } = measure(g, parts);
  const left = px + 8 + w <= width ? px + 8 : Math.max(0, px - 8 - w);
  let crossing = 0;
  for (const pieces of traces)
    for (const piece of pieces)
      for (const [qx, qy] of piece) if (qx >= left - 2 && qx <= left + w + 2) crossing += qy <= 23 ? 1 : qy >= H - 23 ? -1 : 0;
  const top = crossing > 0 ? H - 20 : 4;
  drawLabel(g, parts, left, top, widths, w);
}
var ZOOM_LIMIT = 1e4;
var ZOOM_STEP = 1.5;
function zoomView(view, factor, fx = 0.5, fy = 0.5, frame = view) {
  const sx = view.x[1] - view.x[0];
  const fsx = frame.x[1] - frame.x[0];
  const k = Math.min(fsx * ZOOM_LIMIT, Math.max(fsx / ZOOM_LIMIT, sx * factor)) / sx;
  const cx = view.x[0] + sx * fx;
  const cy = view.y[1] - (view.y[1] - view.y[0]) * fy;
  return {
    x: [cx - (cx - view.x[0]) * k, cx + (view.x[1] - cx) * k],
    y: [cy - (cy - view.y[0]) * k, cy + (view.y[1] - cy) * k]
  };
}
function panView(view, dx, dy, width, height) {
  const sx = (view.x[1] - view.x[0]) / width * dx;
  const sy = (view.y[1] - view.y[0]) / height * dy;
  return { x: [view.x[0] - sx, view.x[1] - sx], y: [view.y[0] + sy, view.y[1] + sy] };
}
function zoomButton(label, icon2, onClick) {
  const b = h("button", { class: "rc-plot-btn", type: "button", title: label, "aria-label": label }, svg(icon2, 12, { stroke: 2 }));
  b.addEventListener("click", (e) => {
    e.stopPropagation();
    onClick();
  });
  return b;
}
function renderPlot(plot, ctx, key) {
  const values = valuesFor(key, plot.inputs);
  const kept = remember(`${key}#view`, () => ({ view: null }));
  const view = () => kept.view ?? (plot.equal ? equalView(plot, width, height) : plot);
  const canvas = h("canvas", {
    class: "rc-plot-canvas",
    role: "img",
    tabindex: 0,
    "aria-label": plot.curves.map((c) => `y = ${c.source}`).join("; "),
    height: PLOT_HEIGHT
  });
  let width = 0;
  let height = PLOT_HEIGHT;
  let hover = null;
  let found = null;
  const pointsNow = () => {
    const v = view();
    const id = `${v.x}|${v.y}|${plot.inputs.map((i) => values[i.name]).join(",")}`;
    if (found?.id !== id) found = { id, points: notablePoints(plot, values, v) };
    return found.points;
  };
  const draw3 = () => {
    if (width > 0) drawPlot(canvas, plot, values, view(), width, height, hover, pointsNow());
  };
  const reset = zoomButton(t(PLOT_STRINGS.reset), ICONS.arrowClockwise, () => setView(null));
  reset.hidden = kept.view === null;
  const setView = (v) => {
    kept.view = v;
    reset.hidden = v === null;
    draw3();
  };
  const zoom = (factor, fx = 0.5, fy = 0.5) => setView(zoomView(view(), factor, fx, fy, plot));
  const tools = h(
    "div",
    { class: "rc-plot-tools" },
    reset,
    zoomButton(t(PLOT_STRINGS.zoomIn), ICONS.plus, () => zoom(1 / ZOOM_STEP)),
    zoomButton(t(PLOT_STRINGS.zoomOut), ICONS.minus, () => zoom(ZOOM_STEP))
  );
  const frame = h("div", { class: "rc-plot-frame" }, canvas, tools);
  const sliders = plot.inputs.map((i) => slider(i, values, ctx, draw3));
  const local = (e) => {
    const r = canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    drag = { from: local(e), view: view(), moved: false };
    canvas.setPointerCapture?.(e.pointerId);
    hover = local(e);
    draw3();
  });
  canvas.addEventListener("pointermove", (e) => {
    const at2 = local(e);
    if (drag) {
      const dx = at2.x - drag.from.x;
      const dy = at2.y - drag.from.y;
      if (drag.moved || Math.hypot(dx, dy) >= 3) {
        drag.moved = true;
        frame.classList.add("dragging");
        hover = null;
        setView(panView(drag.view, dx, dy, width, height));
        return;
      }
    }
    hover = at2;
    draw3();
  });
  const release = (e) => {
    if (!drag) return;
    drag = null;
    frame.classList.remove("dragging");
    canvas.releasePointerCapture?.(e.pointerId);
    hover = e.type === "pointerup" ? local(e) : null;
    draw3();
  };
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("lostpointercapture", release);
  canvas.addEventListener("pointerleave", () => {
    if (drag) return;
    hover = null;
    draw3();
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!e.ctrlKey || !width) return;
      e.preventDefault();
      e.stopPropagation();
      const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * height : e.deltaY;
      const at2 = local(e);
      zoom(Math.exp(Math.max(-1, Math.min(1, dy * 25e-4))), at2.x / width, at2.y / height);
    },
    { passive: false }
  );
  canvas.addEventListener("keydown", (e) => {
    const step = 40;
    const moves = { ArrowLeft: [step, 0], ArrowRight: [-step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] };
    if (moves[e.key]) setView(panView(view(), moves[e.key][0], moves[e.key][1], width || 1, height));
    else if (e.key === "+" || e.key === "=") zoom(1 / ZOOM_STEP);
    else if (e.key === "-" || e.key === "_") zoom(ZOOM_STEP);
    else if (e.key === "0") setView(null);
    else return;
    e.preventDefault();
  });
  const el2 = h("div", { class: "rc-card rc-plot" }, head("plot", plot.title, ctx, headFormula(plot.formula, ctx)), frame);
  if (sliders.length) el2.append(h("div", { class: "rc-plot-in" + (sliders.length > 2 ? " many" : "") }, ...sliders));
  let log = null;
  const watch = onResize(frame, () => {
    if (!el2.isConnected) {
      if (log) watch?.unobserve(log);
      log = null;
      return;
    }
    if (!log && (log = el2.closest(".chat-log"))) watch?.observe(log);
    const w = Math.floor(canvas.getBoundingClientRect().width);
    const chrome = el2.getBoundingClientRect().height - canvas.getBoundingClientRect().height;
    const want = plot.equal ? Math.max(idealHeight(plot), w * (plot.y[1] - plot.y[0]) / (plot.x[1] - plot.x[0])) : idealHeight(plot);
    const ht = log ? plotHeight(log.clientHeight, chrome, want) : PLOT_HEIGHT;
    if (w === width && ht === height) return;
    width = w;
    if (ht !== height) {
      height = ht;
      canvas.style.height = `${ht}px`;
    }
    draw3();
  });
  return el2;
}

// serve/text/vendor/views/rich/quiz.ts
var QUIZ_STRINGS = {
  hint: N_("Pick an answer \xB7 keys 1\u2013{n}"),
  answer: N_("Answer {letter}"),
  right: N_("Right."),
  wrong: N_("Not {letter}."),
  wrongIs: N_("Not {letter}: it's {right}."),
  next: N_("Next"),
  result: N_("See the result"),
  finished: N_("Finished"),
  perfect: N_("Perfect: all right."),
  oneWrong: N_("Good: just one wrong."),
  score: N_("Right answers: {score} of {total}."),
  andMore: N_("and {n} more"),
  retryOne: N_("Retry the wrong one"),
  retryAll: N_("Retry the wrong ones"),
  restart: N_("Start over"),
  more: N_("{n} more questions"),
  moreAsk: N_("Quiz me with {n} more questions on the same subject.")
};
var MIN_OPTIONS = 2;
var MAX_OPTIONS = 6;
var MAX_QUESTIONS = 10;
var MISSED_SHOWN = 3;
var LETTERS = "ABCDEF";
var QUESTION = /^\?\s*(.*)$/;
var OPTION = /^([-+*])\s+(.*)$/;
var TICKED = /^[-*+]\s+\[([ xX])\]\s+(.*)$/;
var WHY = /^>\s?(.*)$/;
var SHORT = /^=\s+(.*)$/;
var NUMBERED2 = /^(?:Q\s*)?\d+[.):]\s+(?=\S)/i;
var LETTERED = /^(?:[A-Fa-f]|[1-6])[.)]\s+(?=\S)/;
function parseQuiz(title, body) {
  const drafts = [];
  let cur = null;
  let last = null;
  const start = (text) => {
    const draft = { text: text ? [text] : [], options: [], why: [], short: [] };
    drafts.push(draft);
    last = draft.text;
    return draft;
  };
  for (const raw of body.replace(/\r\n?/g, "\n").split("\n")) {
    const line = raw.trim();
    if (!line) continue;
    const indented = /^[ \t]/.test(raw);
    const ticked = TICKED.exec(line);
    const option = ticked ? null : OPTION.exec(line);
    const question = QUESTION.exec(line);
    const why = WHY.exec(line);
    const short = SHORT.exec(line);
    if (question) {
      cur = start(question[1].trim().replace(NUMBERED2, ""));
    } else if (ticked || option) {
      cur ?? (cur = start(""));
      const text = [(ticked ?? option)[2].trim()];
      cur.options.push({ text, right: ticked ? ticked[1] !== " " : option[1] === "+" });
      last = text;
    } else if (why) {
      if (!cur) continue;
      cur.why.push(why[1].trim());
      last = cur.why;
    } else if (short) {
      if (!cur) continue;
      cur.short.push(short[1].trim());
      last = cur.short;
    } else if (indented && last) {
      last.push(line);
    } else if (cur && cur.options.length === 0) {
      cur.text.push(line);
    } else {
      cur = start(line.replace(NUMBERED2, ""));
    }
  }
  const questions = [];
  for (const d of drafts) {
    unletter(d);
    const q = questionOf(d);
    if (q) questions.push(q);
  }
  if (questions.length === 0 || questions.length > MAX_QUESTIONS) return null;
  return { title: title.trim(), questions };
}
function unletter(d) {
  const marks = d.options.map((o) => LETTERED.exec(o.text[0])?.[0].trim()[0].toUpperCase());
  const inOrder = (first) => marks.every((m2, i) => m2 === String.fromCharCode(first.charCodeAt(0) + i));
  if (marks.length === 0 || !(inOrder("A") || inOrder("1"))) return;
  for (const o of d.options) o.text[0] = o.text[0].replace(LETTERED, "").trim();
}
function questionOf(d) {
  const options = d.options.map((o) => ({ text: joinLines(o.text), right: o.right })).filter((o) => o.text);
  if (options.length < MIN_OPTIONS || options.length > MAX_OPTIONS) return null;
  const rights = options.flatMap((o, i) => o.right ? [i] : []);
  if (!rights.length || rights.length === options.length) return null;
  const text = joinLines(d.text);
  if (!text) return null;
  const q = { text, options: options.map((o) => o.text), right: rights[0], why: joinLines(d.why), short: joinLines(d.short) };
  if (rights.length > 1) q.rights = rights;
  return q;
}
function isRight(q, i) {
  return i != null && (q.rights ? q.rights.includes(i) : i === q.right);
}
function joinLines(lines2) {
  return lines2.map((l) => l.trim()).filter(Boolean).join(" ");
}
function renderQuiz(quiz, ctx, key) {
  const list = quiz.questions;
  const play = remember(key, () => fresh(list.length));
  if (play.picks.length !== list.length || play.round.some((i) => i >= list.length) || play.round.length === 0) {
    Object.assign(play, fresh(list.length));
  }
  play.at = Math.min(Math.max(play.at, 0), play.round.length - 1);
  const count = h("span", { class: "rc-count", "aria-live": "polite" });
  const stages = list.map((q) => stage(q));
  const deck = h("div", { class: "rc-quiz-deck" }, ...stages.map((s) => s.el));
  const foot = h("div", { class: "rc-quiz-foot", "aria-live": "polite" });
  const end = h("div", { class: "rc-quiz-end" });
  const segments = list.map(() => h("i"));
  const bar = h("div", { class: "rc-quiz-bar", "aria-hidden": "true" }, ...segments);
  const card = h(
    "div",
    { class: "rc-card rc-quiz", tabindex: 0, role: "group", "aria-label": quiz.title || t(RICH_STRINGS.quiz) },
    head("quiz", quiz.title, ctx, count),
    deck,
    end,
    bar
  );
  card.addEventListener("keydown", (e) => {
    const k = e;
    if (k.ctrlKey || k.altKey || k.metaKey) return;
    if (play.done) return;
    const q = play.round[play.at];
    const n = Number(k.key);
    if (play.picks[q] == null && Number.isInteger(n) && n >= 1 && n <= list[q].options.length) {
      k.preventDefault();
      k.stopPropagation();
      pick(n - 1);
      return;
    }
    if (play.picks[q] != null && (k.key === "ArrowRight" || k.key === "Enter" && k.target === card)) {
      k.preventDefault();
      k.stopPropagation();
      next();
    }
  });
  function pick(option) {
    const q = play.round[play.at];
    if (play.done || play.picks[q] != null) return;
    play.picks[q] = option;
    show();
    if (holdsFocus2(card)) foot.querySelector("button")?.focus();
  }
  function next() {
    if (play.at < play.round.length - 1) play.at++;
    else play.done = true;
    const had = holdsFocus2(card);
    show();
    if (had) (play.done ? end.querySelector("button") ?? card : card).focus();
  }
  function again(round2) {
    for (const i of round2) play.picks[i] = null;
    play.round = round2;
    play.at = 0;
    play.done = false;
    const had = holdsFocus2(card);
    show();
    if (had) card.focus();
  }
  function show() {
    const q = play.round[play.at];
    const picked = play.picks[q];
    count.textContent = play.done ? t(QUIZ_STRINGS.finished) : `${q + 1} / ${list.length}`;
    card.classList.toggle("done", play.done);
    stages.forEach((s, i) => {
      const on = !play.done && i === q;
      s.el.classList.toggle("on", on);
      if (on) s.el.removeAttribute("aria-hidden");
      else s.el.setAttribute("aria-hidden", "true");
      s.el.inert = !on;
      s.mark(play.picks[i]);
    });
    deck.hidden = play.done;
    end.hidden = !play.done;
    segments.forEach((seg, i) => {
      const p = play.picks[i];
      seg.className = p != null ? isRight(list[i], p) ? "ok" : "ko" : !play.done && i === q ? "cur" : "";
    });
    if (play.done) {
      foot.replaceChildren();
      end.replaceChildren(...result());
    } else {
      end.replaceChildren();
      foot.replaceChildren(picked == null ? hint(list[q]) : why(list[q], picked));
      if (foot.parentElement !== stages[q].el) stages[q].el.append(foot);
    }
  }
  function stage(q) {
    const text = h("div", { class: "rc-quiz-q" });
    ctx.inline(text, q.text);
    const keys = [];
    const buttons = q.options.map((o, i) => {
      const label = t(QUIZ_STRINGS.answer, { letter: LETTERS[i] });
      const keyEl = h("span", { class: "rc-opt-key" });
      keys.push(keyEl);
      const words2 = h("span", { class: "rc-opt-text" });
      ctx.inline(words2, o);
      return h("button", { class: "rc-opt", type: "button", title: label, onclick: () => pick(i) }, keyEl, words2);
    });
    const el2 = h("div", { class: "rc-quiz-stage" }, text, h("div", { class: "rc-quiz-opts" }, ...buttons));
    return {
      el: el2,
      mark(picked) {
        buttons.forEach((b, i) => {
          const state = picked == null ? "" : isRight(q, i) ? " right" : i === picked ? " wrong" : " dim";
          b.className = "rc-opt" + state;
          b.disabled = picked != null;
          const icon2 = picked == null ? null : isRight(q, i) ? svg(ICONS.check, 11, { stroke: 2.6 }) : i === picked ? svg(ICONS.xmark, 11) : null;
          keys[i].replaceChildren(icon2 ?? LETTERS[i]);
        });
      }
    };
  }
  function hint(q) {
    return h("div", { class: "rc-quiz-hint", text: t(QUIZ_STRINGS.hint, { n: q.options.length }) });
  }
  function why(q, picked) {
    const ok = isRight(q, picked);
    const text = h("div", { class: "rc-quiz-why-text" });
    const verdict = ok ? t(QUIZ_STRINGS.right) : q.why ? t(QUIZ_STRINGS.wrong, { letter: LETTERS[picked] }) : t(QUIZ_STRINGS.wrongIs, { letter: LETTERS[picked], right: (q.rights ?? [q.right]).map((r) => LETTERS[r]).join(" / ") });
    text.append(h("b", { text: verdict + (q.why ? " " : "") }));
    if (q.why) ctx.inline(text, q.why);
    const last = play.at === play.round.length - 1;
    const label = t(last ? QUIZ_STRINGS.result : QUIZ_STRINGS.next);
    const go = h("button", { class: "rc-quiz-btn primary", type: "button", text: label, title: label, onclick: () => next() });
    return h("div", { class: ok ? "rc-quiz-why ok" : "rc-quiz-why" }, text, go);
  }
  function result() {
    const total = list.length;
    const missed = list.map((_, i) => i).filter((i) => !isRight(list[i], play.picks[i]));
    const score = total - missed.length;
    const title = missed.length === 0 ? t(QUIZ_STRINGS.perfect) : missed.length === 1 && total > 2 ? t(QUIZ_STRINGS.oneWrong) : t(QUIZ_STRINGS.score, { score, total });
    const body = h("div", { class: "rc-quiz-end-body" }, h("span", { class: "rc-quiz-end-title", text: title }));
    for (const i of missed.slice(0, MISSED_SHOWN)) {
      const words2 = h("span", { class: "rc-quiz-miss-text" });
      ctx.inline(words2, list[i].short || list[i].text);
      body.append(h("span", { class: "rc-quiz-miss" }, svg(ICONS.xmark, 10), words2));
    }
    if (missed.length > MISSED_SHOWN) {
      body.append(h("span", { class: "rc-quiz-miss more", text: t(QUIZ_STRINGS.andMore, { n: missed.length - MISSED_SHOWN }) }));
    }
    const buttons = h("div", { class: "rc-quiz-btns" });
    if (missed.length) {
      const label = t(missed.length === 1 ? QUIZ_STRINGS.retryOne : QUIZ_STRINGS.retryAll);
      buttons.append(h("button", { class: "rc-quiz-btn primary", type: "button", text: label, title: label, onclick: () => again(missed) }));
    }
    const restart = t(QUIZ_STRINGS.restart);
    const restartButton = (primary) => h("button", { class: primary ? "rc-quiz-btn primary" : "rc-quiz-btn", type: "button", text: restart, title: restart, onclick: () => again(list.map((_, i) => i)) });
    const send = ctx.send;
    if (send) {
      const n = Math.max(3, total);
      const label = t(QUIZ_STRINGS.more, { n });
      buttons.append(h("button", { class: missed.length ? "rc-quiz-btn" : "rc-quiz-btn primary", type: "button", text: label, title: label, onclick: () => send(t(QUIZ_STRINGS.moreAsk, { n })) }));
      if (!missed.length) buttons.append(restartButton(false));
    } else {
      buttons.append(restartButton(!missed.length));
    }
    body.append(buttons);
    return [ring(score, total), body];
  }
  show();
  return card;
}
function fresh(n) {
  return { picks: Array.from({ length: n }, () => null), round: Array.from({ length: n }, (_, i) => i), at: 0, done: false };
}
var SVG_NS = "http://www.w3.org/2000/svg";
var RING_R = 24;
function ring(score, total) {
  const box = document.createElementNS(SVG_NS, "svg");
  box.setAttribute("width", "60");
  box.setAttribute("height", "60");
  box.setAttribute("viewBox", "0 0 60 60");
  box.setAttribute("aria-hidden", "true");
  const circle = (cls) => {
    const c = document.createElementNS(SVG_NS, "circle");
    c.setAttribute("class", cls);
    c.setAttribute("cx", "30");
    c.setAttribute("cy", "30");
    c.setAttribute("r", String(RING_R));
    c.setAttribute("fill", "none");
    c.setAttribute("stroke-width", "5");
    return c;
  };
  box.append(circle("rc-quiz-ring-track"));
  if (score > 0) {
    const around = 2 * Math.PI * RING_R;
    const lit = score === total ? around : Math.max(0.5, around * score / total - 2);
    const arc = circle("rc-quiz-ring-lit");
    arc.setAttribute("stroke-linecap", "round");
    arc.setAttribute("stroke-dasharray", `${lit.toFixed(2)} ${around.toFixed(2)}`);
    arc.setAttribute("transform", "rotate(-90 30 30)");
    box.append(arc);
  }
  return h(
    "div",
    { class: "rc-quiz-ring", role: "img", "aria-label": `${score}/${total}` },
    box,
    h("span", {}, h("b", { text: String(score) }), h("i", { text: `/${total}` }))
  );
}
function holdsFocus2(el2) {
  if (typeof document === "undefined") return false;
  for (let n = document.activeElement ?? null; n; n = n.parentElement) if (n === el2) return true;
  return false;
}

// serve/text/vendor/core/clip.ts
function clipUnits(text, max) {
  if (text.length <= max) return text;
  const end = Math.max(0, max);
  const code = text.charCodeAt(end - 1);
  return text.slice(0, code >= 55296 && code <= 56319 ? end - 1 : end);
}

// serve/text/vendor/views/rich/chart.ts
var CHART_STRINGS = {
  bars: N_("Bars"),
  lines: N_("Lines"),
  table: N_("Table"),
  showChart: N_("Show as a chart"),
  showTable: N_("Show as a table")
};
var MIN_LABELS = 2;
var MAX_LABELS = 30;
var MAX_SERIES = 4;
var ACCENT = "#8fc7ff";
var SERIES_COLORS = ["#ff9a6b", "#8fc7ff", "#34d399", "#a5b4fc"];
var LINES_HEIGHT = 128;
var words = (list) => new Set(list.split(" "));
var BAR_WORDS = words("bar bars barre barra barchart hbar column columns");
var LINE_WORDS = words("line lines linee linea linechart trend");
var UNIT_KEYS = words("unit units unita");
var SERIES_KEYS = words("series serie legend legenda columns");
var X_KEYS2 = words("x labels label etichette categories categorie");
var TYPE_KEYS = words("type kind tipo chart");
var MISSING = /^(?:-|–|—|\?|…|\.\.\.|n\/?a|null|none|nd|n\.d\.|)$/i;
var keyName = (k) => k.trim().toLowerCase().normalize("NFD").replace(/\p{M}/gu, "");
function kindOf(word) {
  const w = keyName(word).replace(/[:,;]$/, "");
  return BAR_WORDS.has(w) ? "bar" : LINE_WORDS.has(w) ? "line" : null;
}
function plain(text) {
  return text.replace(/\*\*|__|`/g, "").replace(/^\*(.+)\*$/, "$1").trim();
}
var NUMBER = /^([^\p{L}\p{N}\s+\-−.,]{0,2})\s*([+\-−]?)\s*(\d{1,3}(?:[   '’]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)*|[.,]\d+)(?:[eE]([+\-]?\d+))?\s*(.*)$/u;
function parseNumber(text) {
  const m2 = NUMBER.exec(text.trim());
  if (!m2) return null;
  const [, before, sign, raw, exp, after] = m2;
  if (/^[,;]?\s*[+\-−]?\p{N}/u.test(after)) return null;
  let digits = raw.replace(/[   '’]/g, "");
  const dot = digits.lastIndexOf(".");
  const comma = digits.lastIndexOf(",");
  let decimal = "";
  if (dot >= 0 && comma >= 0) decimal = dot > comma ? "." : ",";
  else if (dot >= 0 || comma >= 0) {
    const mark = dot >= 0 ? "." : ",";
    const parts = digits.split(mark);
    const grouped = parts.length > 2 || mark === "," && parts[0].length > 0 && parts[0].length <= 3 && !parts[0].startsWith("0") && parts[1].length === 3;
    decimal = grouped ? "" : mark;
    if (parts.length > 2 && parts.slice(1).some((p) => p.length !== 3)) return null;
  }
  const other = decimal === "." ? "," : decimal === "," ? "." : null;
  if (other) digits = digits.split(other).join("");
  else digits = digits.replace(/[.,]/g, "");
  const at2 = decimal ? digits.indexOf(decimal) : -1;
  if (at2 >= 0 && digits.indexOf(decimal, at2 + 1) >= 0) return null;
  const written = at2 >= 0 ? digits.length - at2 - 1 : 0;
  const number = Number((sign && sign !== "+" ? "-" : "") + digits.replace(",", ".") + (exp ? `e${exp}` : ""));
  if (!Number.isFinite(number)) return null;
  const decimals = Math.max(0, written - (exp ? Number(exp) : 0));
  return { value: number, decimals, unit: (after || before).trim() };
}
function readValue(text) {
  const s = text.trim();
  if (MISSING.test(s)) return null;
  return parseNumber(s) ?? void 0;
}
function splitLabels(text) {
  const s = text.trim();
  const parts = /[;|\t]/.test(s) ? s.split(/\s*[;|\t]\s*/) : s.includes(",") ? s.split(/\s*,\s*/) : s.split(/\s+/);
  return parts.map(plain).filter(Boolean);
}
function splitValues(text, many) {
  const s = text.trim().replace(/^\[(.*)\]$/, "$1");
  if (/[;|\t]/.test(s)) return s.split(/\s*[;|\t]\s*/);
  if (/,\s/.test(s)) return s.split(/\s*,\s+/);
  const words2 = s.split(/\s+/);
  if (words2.length > 1 && words2.every((w) => readValue(w) !== void 0)) return words2;
  if (many && s.includes(",")) return s.split(/\s*,\s*/);
  return [s];
}
function splitLine(line) {
  const s = line.replace(/^\s*(?:[-*•+]\s+|\d+[.)]\s+)/, "").trim();
  const bar = /^(?:(?:label|row|item|point)\s*[:=]\s*)?([^|:=]+?)\s*\|\s*(.+)$/i.exec(s);
  if (bar && readValue(bar[1]) === void 0 && splitValues(bar[2], true).every((c) => readValue(c) !== void 0)) return { label: bar[1], value: bar[2] };
  const m2 = /^(.+?)\s*[:=]\s*(.*)$/.exec(s);
  if (!m2) return null;
  const last = /^(.+)[:=]\s*(.*)$/.exec(s);
  return { label: m2[1], value: m2[2], ...keyLike(m2[1]) ? {} : { label: last[1].trim(), value: last[2] } };
}
var keyLike = (k) => {
  const n = keyName(k);
  return UNIT_KEYS.has(n) || SERIES_KEYS.has(n) || X_KEYS2.has(n) || TYPE_KEYS.has(n);
};
var ATTRIBUTE = /(?:^|\s)(\p{L}+)\s*=\s*(?:"([^"]*)"|'([^']*)'|“([^”]*)”|([^\s"'“”]+))(?=\s|$)/gu;
var TITLE_KEYS = words("title titolo name nome caption");
function attributes(line) {
  const found = [...line.matchAll(ATTRIBUTE)].map((m2) => {
    const key = keyName(m2[1]);
    const quoted = m2[5] === void 0;
    return { all: m2[0], key, value: (m2[2] ?? m2[3] ?? m2[4] ?? m2[5] ?? "").trim(), quoted, title: TITLE_KEYS.has(key) };
  });
  const ours = found.filter((a) => a.title || keyLike(a.key));
  if (!ours.some((a) => a.title || a.quoted)) return null;
  let rest = line;
  for (const a of ours) rest = rest.replace(a.all, " ");
  return { rest: rest.trim(), title: ours.find((a) => a.title)?.value ?? null, keys: ours.filter((a) => !a.title).map((a) => [a.key, a.value]) };
}
function parseChart(title, body) {
  let name = title.trim();
  const attrs = attributes(name);
  if (attrs) {
    name = attrs.title === null ? attrs.rest : `${attrs.rest.split(/\s+/).filter((w) => kindOf(w)).join(" ")} ${attrs.title}`.trim();
    body = [...attrs.keys.map(([k, v]) => `${k}: ${v}`), body].join("\n");
  }
  let kind = null;
  const first = /^(\S+)\s*(.*)$/.exec(name);
  if (first && first[1] === first[1].toLowerCase() && (kind = kindOf(first[1]))) name = first[2].trim();
  let unit = "";
  let seriesNames = null;
  let xLabels = null;
  let xLines = 0;
  const rows = [];
  for (const raw of body.replace(/\r\n?/g, "\n").split("\n")) {
    const line = raw.trim();
    if (!line || /^```/.test(line) || /^#/.test(line)) continue;
    const row = splitLine(line);
    if (!row) continue;
    const key = keyName(row.label);
    if (X_KEYS2.has(key) && splitValues(row.value, true).some((c) => readValue(c) === void 0)) xLines++;
    const bare2 = parseNumber(row.value)?.unit === "";
    if (UNIT_KEYS.has(key) && !unit && !bare2) unit = plain(row.value);
    else if (TYPE_KEYS.has(key) && kindOf(row.value)) kind = kindOf(row.value);
    else if (SERIES_KEYS.has(key) && !seriesNames && !bare2) seriesNames = splitLabels(row.value);
    else if (X_KEYS2.has(key) && !xLabels && splitLabels(row.value).length >= MIN_LABELS) xLabels = splitLabels(row.value);
    else rows.push({ label: plain(row.label), value: row.value });
  }
  const readings = [];
  let labels;
  let series;
  if (xLines > 1) xLabels = null;
  if (xLabels) {
    labels = xLabels;
    series = [];
    for (const row of rows) {
      const cells = splitValues(row.value, true).map(readValue);
      if (cells.some((c) => c === void 0) || cells.every((c) => c === null)) continue;
      const values = labels.map((_, i) => cells[i]?.value ?? NaN);
      readings.push(...cells.slice(0, labels.length));
      series.push({ name: row.label, values });
    }
  } else {
    const count = seriesNames?.length || Math.max(1, ...rows.slice(0, 1).map((r) => parseNumber(r.value) ? 1 : splitValues(r.value, false).length));
    if (count > MAX_SERIES) return null;
    if (!seriesNames && count > 1) seriesNames = Array.from({ length: count }, (_, i) => String(i + 1));
    labels = [];
    series = Array.from({ length: count }, (_, i) => ({ name: seriesNames?.[i] ?? "", values: [] }));
    for (const row of rows) {
      const cells = (count > 1 ? splitValues(row.value, true) : [row.value]).map(readValue);
      if (cells.some((c) => c === void 0)) continue;
      labels.push(row.label);
      series.forEach((s, i) => s.values.push(cells[i]?.value ?? NaN));
      readings.push(...cells.slice(0, count));
    }
  }
  if (labels.length < MIN_LABELS || labels.length > MAX_LABELS) return null;
  if (!series.length || series.length > MAX_SERIES) return null;
  if (!series.every((s) => s.values.some(Number.isFinite))) return null;
  const read2 = readings.filter((r) => r !== null);
  if (!unit && read2.length && read2[0].unit && read2.every((r) => r.unit === read2[0].unit)) unit = read2[0].unit;
  const digits = Math.min(4, Math.max(0, ...read2.map((r) => r.decimals)));
  return { kind: kind ?? "bar", title: name, unit, labels, series, digits };
}
var formats2 = /* @__PURE__ */ new Map();
function format2(options, n) {
  const id = `${language()}|${JSON.stringify(options)}`;
  let f = formats2.get(id);
  if (!f) {
    try {
      f = new Intl.NumberFormat(language(), options);
    } catch {
      f = new Intl.NumberFormat(void 0, options);
    }
    formats2.set(id, f);
  }
  return f.format(n);
}
function formatValue2(n, digits) {
  if (!Number.isFinite(n)) return "\u2013";
  const a = Math.abs(n);
  if (a >= 1e12 || a > 0 && a < 1e-4) return minus(format2({ notation: "scientific", maximumSignificantDigits: 3 }, n));
  return minus(format2({ minimumFractionDigits: digits, maximumFractionDigits: digits }, n));
}
var minus = (s) => s.replace(/-/g, "\u2212");
function valueAxis(lo, hi) {
  if (!(hi - lo > Math.max(Math.abs(lo), Math.abs(hi)) * 1e-12)) {
    const pad = Math.abs(lo) || 1;
    lo -= pad / 2;
    hi += pad / 2;
  }
  const raw = (hi - lo) / 3;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m2 = raw / p;
  const step = (m2 < 1.5 ? 1 : m2 < 3.5 ? 2 : m2 < 7.5 ? 5 : 10) * p;
  const half = step / 2;
  const min = Math.floor((lo - step / 4) / half) * half;
  const max = Math.ceil((hi + step / 4) / half) * half;
  const ticks3 = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9 && ticks3.length < 50; v += step) ticks3.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return { min, max, ticks: ticks3, step };
}
function tickLabel(v, step, big) {
  if (big) return minus(format2({ notation: "compact", maximumFractionDigits: 1 }, v));
  const digits = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
  return minus(format2({ minimumFractionDigits: digits, maximumFractionDigits: digits }, v));
}
function monthNames(labels) {
  if (labels.length !== 12) return null;
  const names = (lang) => {
    try {
      const f = new Intl.DateTimeFormat(lang, { month: "long", timeZone: "UTC" });
      return Array.from({ length: 12 }, (_, i) => f.format(new Date(Date.UTC(2020, i, 1))));
    } catch {
      return null;
    }
  };
  const ours = names(language());
  for (const list of [ours, names("en")]) {
    if (!list) continue;
    const fits = labels.every((l, i) => {
      const s = l.toLocaleLowerCase().replace(/\.$/, "");
      return s.length > 0 && list[i].toLocaleLowerCase().startsWith(s);
    });
    if (fits && ours) return ours.map((n) => n.charAt(0).toLocaleUpperCase(language()) + n.slice(1));
  }
  return null;
}
function chartCsv(chart) {
  const cell = (s) => /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  const one2 = chart.series.length === 1;
  const header = ["", ...chart.series.map((s) => one2 ? s.name || chart.unit || chart.title : s.name)];
  const lines2 = [header.map(cell).join(",")];
  chart.labels.forEach((l, i) => lines2.push([cell(l), ...chart.series.map((s) => Number.isFinite(s.values[i]) ? String(s.values[i]) : "")].join(",")));
  return lines2.join("\n") + "\n";
}
var colorOf = (chart, i) => chart.series.length === 1 ? ACCENT : SERIES_COLORS[i % SERIES_COLORS.length];
var swatch = (color) => h("i", { class: "rc-chart-sw", style: `background:${color}` });
function renderChart(chart, ctx, key) {
  const view = remember(key, () => ({ table: false }));
  const many = chart.series.length > 1;
  const legend = many ? h("span", { class: "rc-chart-legend", title: chart.series.map((s) => s.name).join(", ") }, ...chart.series.map((s, i) => h("span", {}, swatch(colorOf(chart, i)), h("span", { text: s.name })))) : chart.unit ? h("span", { class: "rc-chart-unit", text: chart.unit, title: chart.unit }) : null;
  const chartLabel = t(chart.kind === "line" ? CHART_STRINGS.lines : CHART_STRINGS.bars);
  const chartBtn = h("button", { type: "button", text: chartLabel, title: t(CHART_STRINGS.showChart) });
  const tableBtn = h("button", { type: "button", text: t(CHART_STRINGS.table), title: t(CHART_STRINGS.showTable) });
  const toggle = h("span", { class: "rc-chart-view", role: "group" }, chartBtn, tableBtn);
  const copy = ctx.copyButton(chartCsv(chart));
  const body = h("div", { class: "rc-chart-body" });
  const card = h("div", { class: `rc-card rc-chart rc-chart-${chart.kind}` }, head("chart", chart.title, ctx, legend, toggle, copy), body);
  let built = { chart: null, table: null };
  const show = () => {
    chartBtn.classList.toggle("on", !view.table);
    tableBtn.classList.toggle("on", view.table);
    chartBtn.setAttribute("aria-pressed", String(!view.table));
    tableBtn.setAttribute("aria-pressed", String(view.table));
    const part = view.table ? built.table ?? (built.table = renderTable(chart)) : built.chart ?? (built.chart = chart.kind === "line" ? renderLines(chart) : renderBars(chart, body));
    body.replaceChildren(part);
  };
  chartBtn.addEventListener("click", () => {
    view.table = false;
    show();
  });
  tableBtn.addEventListener("click", () => {
    view.table = true;
    show();
  });
  show();
  return card;
}
function tooltip(chart, title, i) {
  const unit = chart.unit ? ` ${chart.unit}` : "";
  return h(
    "div",
    { class: "rc-chart-tip" },
    h("b", { text: title }),
    ...chart.series.map(
      (s, n) => h("span", {}, swatch(colorOf(chart, n)), s.name ? h("span", { text: s.name }) : null, h("em", { text: formatValue2(s.values[i], chart.digits) + unit }))
    )
  );
}
function renderBars(chart, body) {
  const many = chart.series.length > 1;
  const all = chart.series.flatMap((s) => s.values.filter(Number.isFinite));
  const lo = Math.min(0, ...all);
  const hi = Math.max(0, ...all);
  const span = hi - lo || 1;
  const box = h("div", { class: "rc-bars" + (many ? ` many s${chart.series.length}` : "") });
  const unit = chart.unit ? ` ${chart.unit}` : "";
  let tip = null;
  chart.labels.forEach((label, i) => {
    const track = h("span", { class: "rc-brow-track" });
    chart.series.forEach((s, n) => {
      const v = s.values[i];
      const bar = h("i", {});
      if (Number.isFinite(v)) {
        const left = (Math.min(v, 0) - lo) / span * 100;
        const width = Math.abs(v) / span * 100;
        bar.setAttribute("style", `margin-left:${left.toFixed(3)}%;width:${width.toFixed(3)}%;background:${colorOf(chart, n)}`);
      } else bar.className = "gap";
      track.append(h("span", { class: "rc-brow-lane" }, bar));
    });
    const row = h("div", { class: "rc-brow" }, h("span", { class: "rc-brow-k", text: label, title: label }), track);
    if (!many) row.append(h("span", { class: "rc-brow-v", text: formatValue2(chart.series[0].values[i], chart.digits) }));
    else {
      row.setAttribute("aria-label", `${label}: ${chart.series.map((s) => `${s.name} ${formatValue2(s.values[i], chart.digits)}${unit}`).join(", ")}`);
      row.addEventListener("pointerenter", () => {
        tip?.remove();
        tip = tooltip(chart, label, i);
        body.append(tip);
        place2(tip, row, track, i);
      });
      row.addEventListener("pointerleave", () => {
        tip?.remove();
        tip = null;
      });
    }
    box.append(row);
  });
  function place2(tip2, row, track, i) {
    if (typeof track.getBoundingClientRect !== "function") return;
    const b = body.getBoundingClientRect();
    const r = track.getBoundingClientRect();
    const end = Math.max(...chart.series.map((s) => Number.isFinite(s.values[i]) ? (Math.max(s.values[i], 0) - lo) / span : 0));
    let left = r.left - b.left + r.width * end + 12;
    if (left + tip2.offsetWidth > body.clientWidth - 4) left = Math.max(4, r.left - b.left + r.width * end - 12 - tip2.offsetWidth);
    const above = b.top - (body.parentElement?.getBoundingClientRect().top ?? b.top) - 4;
    const room = body.clientHeight + Math.max(0, above);
    if (tip2.offsetHeight + 2 > room) body.style.minHeight = `${body.clientHeight + tip2.offsetHeight + 2 - room}px`;
    let top = row.getBoundingClientRect().top - b.top - 6;
    top = Math.min(top, body.clientHeight - tip2.offsetHeight - 2);
    tip2.style.left = `${left}px`;
    tip2.style.top = `${Math.max(-Math.max(0, above), top)}px`;
  }
  return box;
}
var SVG_NS2 = "http://www.w3.org/2000/svg";
function node(tag, attrs, text) {
  const el2 = document.createElementNS(SVG_NS2, tag);
  for (const [k, v] of Object.entries(attrs)) el2.setAttribute(k, String(v));
  if (text !== void 0) el2.textContent = text;
  return el2;
}
function renderLines(chart) {
  const H = LINES_HEIGHT;
  const B = 16;
  const T = 6;
  const n = chart.labels.length;
  const all = chart.series.flatMap((s) => s.values.filter(Number.isFinite));
  const axis = valueAxis(Math.min(...all), Math.max(...all));
  const big = Math.max(...axis.ticks.map(Math.abs)) >= 1e4;
  const ticks3 = axis.ticks.map((v) => ({ v, text: tickLabel(v, axis.step, big) }));
  const L = Math.max(26, Math.max(...ticks3.map((t2) => t2.text.length)) * 5.4 + 10);
  const R = 12;
  const months = monthNames(chart.labels);
  const longest = Math.max(...chart.labels.map((l) => Math.min(l.length, 12)));
  const svgEl = node("svg", { height: H, role: "img", "aria-label": chart.title || chart.labels.join(", ") });
  const frame = h("div", { class: "rc-lines", tabindex: 0 });
  frame.append(svgEl);
  let width = 0;
  let hover = -1;
  let tip = null;
  const draw3 = () => {
    if (width <= 0) return;
    const pw = Math.max(10, width - L - R);
    const ph = H - B - T;
    const X = (i) => L + (n > 1 ? i / (n - 1) * pw : pw / 2);
    const Y = (v) => T + ph - (v - axis.min) / (axis.max - axis.min) * ph;
    svgEl.setAttribute("width", String(width));
    svgEl.setAttribute("viewBox", `0 0 ${width} ${H}`);
    const parts = [];
    for (const tk of ticks3) {
      const y = Y(tk.v).toFixed(1);
      parts.push(node("line", { x1: L, x2: L + pw, y1: y, y2: y, class: tk.v === 0 ? "zero" : "grid" }));
      parts.push(node("text", { x: L - 6, y: Number(y) + 3, "text-anchor": "end" }, tk.text));
    }
    const every = Math.max(1, Math.ceil((longest * 5.6 + 8) / (pw / Math.max(1, n - 1))));
    chart.labels.forEach((label, i) => {
      if (i % every && i !== hover) return;
      if (i !== hover && hover >= 0 && Math.abs(i - hover) < every) return;
      const text = label.length > 12 ? clipUnits(label, 11) + "\u2026" : label;
      parts.push(node("text", { x: X(i).toFixed(1), y: H - 3, "text-anchor": "middle", class: i === hover ? "on" : "" }, text));
    });
    if (hover >= 0) parts.push(node("line", { x1: X(hover).toFixed(1), x2: X(hover).toFixed(1), y1: T, y2: T + ph, class: "cursor" }));
    chart.series.forEach((s, c) => {
      const color = colorOf(chart, c);
      let d = "";
      let pen = false;
      s.values.forEach((v, i) => {
        if (!Number.isFinite(v)) {
          pen = false;
          return;
        }
        d += `${pen ? "L" : "M"}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`;
        if (!pen && !Number.isFinite(s.values[i + 1])) parts.push(node("circle", { cx: X(i).toFixed(1), cy: Y(v).toFixed(1), r: 2, fill: color }));
        pen = true;
      });
      if (d) parts.push(node("path", { d, fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    });
    if (hover >= 0) {
      chart.series.forEach((s, c) => {
        const v = s.values[hover];
        if (Number.isFinite(v)) parts.push(node("circle", { cx: X(hover).toFixed(1), cy: Y(v).toFixed(1), r: 4, fill: colorOf(chart, c), class: "dot" }));
      });
    }
    svgEl.replaceChildren(...parts);
    tip?.remove();
    tip = null;
    if (hover < 0) return;
    tip = tooltip(chart, months?.[hover] ?? chart.labels[hover], hover);
    frame.append(tip);
    const firstV = chart.series.map((s) => s.values[hover]).find(Number.isFinite) ?? axis.min;
    const fw = frame.clientWidth || width + 12;
    const tw = tip.offsetWidth || 0;
    let left = X(hover) + 24;
    if (left + tw > fw - 4) left = Math.max(4, X(hover) - 12 - tw);
    const th = tip.offsetHeight || 0;
    const top = Math.max(2, Math.min(Y(firstV) + 2, T + ph + 8 - th));
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  };
  const at2 = (clientX) => {
    if (typeof svgEl.getBoundingClientRect !== "function" || n < 2) return 0;
    const pw = Math.max(10, width - L - R);
    const x = clientX - svgEl.getBoundingClientRect().left;
    return Math.min(n - 1, Math.max(0, Math.round((x - L) / pw * (n - 1))));
  };
  const point = (i) => {
    if (i === hover) return;
    hover = i;
    draw3();
  };
  frame.addEventListener("pointermove", (e) => point(at2(e.clientX)));
  frame.addEventListener("pointerdown", (e) => point(at2(e.clientX)));
  frame.addEventListener("pointerleave", () => point(-1));
  frame.addEventListener("blur", () => point(-1));
  frame.addEventListener("keydown", (e) => {
    const k = e;
    if (k.ctrlKey || k.altKey || k.metaKey) return;
    const to = k.key === "ArrowLeft" ? Math.max(0, (hover < 0 ? n : hover) - 1) : k.key === "ArrowRight" ? Math.min(n - 1, hover + 1) : k.key === "Escape" && hover >= 0 ? -1 : null;
    if (to == null) return;
    k.preventDefault();
    k.stopPropagation();
    point(to);
  });
  if (typeof ResizeObserver !== "undefined") {
    onResize(frame, (box) => {
      const w = Math.floor(box.width);
      if (w === width) return;
      width = w;
      draw3();
    });
  } else {
    width = 560;
    draw3();
  }
  return frame;
}
function renderTable(chart) {
  const many = chart.series.length > 1;
  const num2 = (v) => h("td", { class: "v", text: formatValue2(v, chart.digits) });
  const seriesHead = (s, i) => h("span", { class: "rc-chart-th" }, swatch(colorOf(chart, i)), h("span", { text: s.name || chart.unit }));
  let table;
  if (chart.kind === "line") {
    table = h(
      "table",
      {},
      h("thead", {}, h("tr", {}, h("th", {}), ...chart.labels.map((l) => h("th", { class: "v", text: l })))),
      h("tbody", {}, ...chart.series.map((s, i) => h("tr", {}, h("td", { class: "k" }, seriesHead(s, i)), ...s.values.map(num2))))
    );
  } else {
    const headRow = many ? h("thead", {}, h("tr", {}, h("th", {}), ...chart.series.map((s, i) => h("th", { class: "v" }, seriesHead(s, i))))) : null;
    table = h(
      "table",
      {},
      headRow,
      h("tbody", {}, ...chart.labels.map((l, i) => h("tr", {}, h("td", { class: "k", text: l }), ...chart.series.map((s) => num2(s.values[i])))))
    );
  }
  return h("div", { class: "rc-chart-table" + (chart.kind === "line" ? " across" : "") }, table);
}

// serve/text/vendor/views/rich/timeline.ts
var TIMELINE_STRINGS = {
  hint: N_("Click a point to read what happened \xB7 \u2190 \u2192 to move"),
  previous: N_("Previous event"),
  next: N_("Next event"),
  phase: N_("phase {n} of {total}"),
  today: N_("today"),
  bc: N_("{year} BC")
};
var MIN_DATES = 2;
var MAX_DATES = 20;
var ISO_DAY = /^(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)/;
var ISO_MONTH = /^(\d{4})-(\d{1,2})(?![\d/]|\.(?!\.))/;
var SLASHED = /^(\d{1,2})[/.](\d{1,2})(?:[/.](\d{4}|\d{2}))?(?![\d/])/;
var YEAR = /^(-?\d{1,6})(?:\s?(B\.?\s?C\.?(?:E\.?)?|a\.?\s?C\.?|av\.\s?J\.?-?C\.?|v\.\s?Chr\.?|A\.?D\.?|C\.?E\.?|d\.\s?C\.?))?(?![\d\p{L}])/iu;
var RANGE = /^(?:\s*(?:–|—|\.\.\.?|…|→|->|\bto\b)\s*|\s+-\s+|-(?=\d))/;
var MILESTONE = /^[◆♦⬥◇]\s*/;
var MARKER2 = /^(?:[-*+•]|\d{1,2}[.)])\s+(?=\S)/;
var DETAIL = /\s+[—–-]\s+|:\s+/;
function parseTimeline(title, body, now = /* @__PURE__ */ new Date()) {
  const lines2 = [];
  let indent = 0;
  for (const raw of body.replace(/\r\n?/g, "\n").split("\n")) {
    if (!raw.trim()) continue;
    const depth2 = raw.length - raw.trimStart().length;
    const line = lines2.length && depth2 > indent ? null : readLine(raw);
    if (line) {
      lines2.push(line);
      indent = depth2;
    } else if (lines2.length) {
      lines2[lines2.length - 1].detail.push(raw.trim());
    }
    if (lines2.length > MAX_DATES) return null;
  }
  if (lines2.length < MIN_DATES) return null;
  const order = slashOrder(lines2);
  const items = [];
  let near = localDay(now);
  for (const l of lines2) {
    let from;
    let to = null;
    if (l.to && l.from.short && l.to.unit === "day") {
      to = settle(l.to, order, near);
      from = to && dayOf(to, l.from.year);
    } else {
      from = settle(l.from, order, near);
      if (l.to && from) {
        if (l.to.short && from.unit === "day") to = dayOf(from, l.to.year);
        else if (l.to.short && from.unit === "month" && l.to.year >= 1 && l.to.year <= 12) to = when("month", from.year, l.to.year - 1, 1);
        else if (l.to.short && from.unit === "year" && from.year >= 100) to = when("year", centuryOf(from.year, l.to.year), 0, 1);
        else to = settle(l.to, order, from.start);
      }
    }
    if (!from || l.to && !to) continue;
    near = from.start;
    items.push({ from, to, label: l.label, detail: l.detail.join(" ").trim(), milestone: l.milestone });
  }
  if (items.length < MIN_DATES) return null;
  for (const it of items) if (it.to && it.to.start < it.from.start) [it.from, it.to] = [it.to, it.from];
  items.sort((a, b) => a.from.start - b.from.start);
  const ranges = items.filter((i) => i.to).length;
  const today = localDay(now);
  const around = today >= items[0].from.start && today < Math.max(...items.map((i) => (i.to ?? i.from).end));
  const kind = ranges && (ranges * 2 >= items.length || around) ? "plan" : "events";
  if (kind === "plan") {
    for (const i of items) if (!i.to) i.milestone = true;
  }
  return { title: title.trim(), kind, items };
}
function readLine(raw) {
  let s = raw.trim().replace(MARKER2, "");
  let milestone = false;
  const mark = () => {
    const m2 = MILESTONE.exec(s);
    if (m2) {
      milestone = true;
      s = s.slice(m2[0].length);
    }
  };
  mark();
  s = s.replace(/^\*\*([^*]+)\*\*/, "$1");
  const first = readDate(s);
  if (!first) return null;
  s = s.slice(first.length);
  let to = null;
  const sep = RANGE.exec(s);
  if (sep) {
    const second = readDate(s.slice(sep[0].length));
    if (second) {
      to = second.raw;
      s = s.slice(sep[0].length + second.length);
    }
  }
  if (s && !/^(?:[\s:,·*◆♦⬥◇)\]]|\.(?:\s|$))/.test(s)) return null;
  s = s.replace(/^\*\*/, "").replace(/^[\s:,.·)\]]+/, "");
  mark();
  s = s.replace(/^[-–—]\s+/, "");
  let label = s.trim();
  let detail = "";
  const split = DETAIL.exec(label);
  if (split && split.index > 0) {
    detail = label.slice(split.index + split[0].length).trim();
    label = label.slice(0, split.index).trim();
  }
  label = label.replace(/\*\*|__|`/g, "").trim();
  return { from: first.raw, to, label, detail: detail ? [detail] : [], milestone };
}
function readDate(s) {
  let m2 = ISO_DAY.exec(s);
  if (m2) {
    const raw = { unit: "day", year: +m2[1], month: +m2[2] - 1, day: +m2[3] };
    return valid(raw) ? { raw, length: m2[0].length } : null;
  }
  m2 = ISO_MONTH.exec(s);
  if (m2 && +m2[2] >= 1 && +m2[2] <= 12) return { raw: { unit: "month", year: +m2[1], month: +m2[2] - 1, day: 1 }, length: m2[0].length };
  m2 = SLASHED.exec(s);
  if (m2) {
    let year = NaN;
    if (m2[3]) year = m2[3].length === 2 ? (+m2[3] < 70 ? 2e3 : 1900) + +m2[3] : +m2[3];
    return { raw: { unit: "day", year, month: 0, day: 1, slashed: [+m2[1], +m2[2]] }, length: m2[0].length };
  }
  m2 = YEAR.exec(s);
  if (m2) {
    let year = +m2[1];
    if (m2[2] && !/^(?:A\.?D|C\.?E|d\.)/i.test(m2[2])) year = -Math.abs(year);
    return { raw: { unit: "year", year, month: 0, day: 1, short: /^\d{1,2}$/.test(m2[1]) && !m2[2] }, length: m2[0].length };
  }
  return null;
}
function slashOrder(lines2) {
  const pairs = lines2.flatMap((l) => [l.from.slashed, l.to?.slashed]).filter((p) => !!p);
  if (pairs.some(([a]) => a > 12)) return "dm";
  if (pairs.some(([, b]) => b > 12)) return "md";
  return language() === "en" ? "md" : "dm";
}
function settle(raw, order, near) {
  let { year, month, day } = raw;
  if (raw.slashed) {
    const [a, b] = raw.slashed;
    [day, month] = order === "dm" ? [a, b - 1] : [b, a - 1];
  }
  if (Number.isNaN(year)) {
    const around = new Date(near * DAY).getUTCFullYear();
    let best = around;
    for (const y of [around - 1, around + 1]) {
      if (Math.abs(dayNumber(y, month, day) - near) < Math.abs(dayNumber(best, month, day) - near)) best = y;
    }
    year = best;
  }
  const r = { unit: raw.unit, year, month, day };
  return valid(r) ? when(r.unit, year, month, day) : null;
}
function centuryOf(year, yy) {
  const y = year - year % 100 + yy;
  return y < year ? y + 100 : y;
}
function dayOf(w, day) {
  return valid({ unit: "day", year: w.year, month: w.month, day }) ? when("day", w.year, w.month, day) : null;
}
function valid(r) {
  if (!Number.isFinite(r.year) || Math.abs(r.year) > MAX_YEAR) return false;
  if (r.unit === "year") return true;
  if (r.month < 0 || r.month > 11) return false;
  if (r.unit === "month") return true;
  return r.day >= 1 && r.day <= new Date(dayNumber(r.year, r.month + 1, 1) * DAY - DAY).getUTCDate();
}
var DAY = 864e5;
var MAX_YEAR = 27e4;
function dayNumber(year, month, day) {
  const d = /* @__PURE__ */ new Date(0);
  d.setUTCFullYear(year, month, day);
  return Math.round(d.getTime() / DAY);
}
function when(unit, year, month, day) {
  const start = dayNumber(year, month, day);
  const end = unit === "year" ? dayNumber(year + 1, 0, 1) : unit === "month" ? dayNumber(year, month + 1, 1) : start + 1;
  return { unit, year, month, day, start, end };
}
function localDay(now) {
  return dayNumber(now.getFullYear(), now.getMonth(), now.getDate());
}
function yearText(year) {
  return year < 0 ? t(TIMELINE_STRINGS.bc, { year: -year }) : String(year);
}
function intl(options, w) {
  if (w.year < 1) return null;
  try {
    return new Intl.DateTimeFormat(language(), { ...options, timeZone: "UTC" }).format(new Date(w.start * DAY));
  } catch {
    return null;
  }
}
function dateText(w, withYear = true) {
  if (w.unit === "year" || w.year < 1) return yearText(w.year);
  if (w.unit === "month") return intl({ month: "short", year: "numeric" }, w) ?? `${w.year}-${String(w.month + 1).padStart(2, "0")}`;
  if (!withYear) return dayMonth(w.month, w.day);
  return intl({ day: "numeric", month: "short", year: "numeric" }, w) ?? `${w.year}-${String(w.month + 1).padStart(2, "0")}-${String(w.day).padStart(2, "0")}`;
}
function renderTimeline(tl, ctx, key, now = /* @__PURE__ */ new Date()) {
  return tl.kind === "plan" ? renderPlan(tl, now, ctx) : renderEvents(tl, ctx, key);
}
function at(f, left, right = left) {
  return `calc(${left}px + ${round(f)} * (100% - ${left + right}px))`;
}
var EVENTS_LEFT = 22;
var EVENTS_RIGHT = 10;
var PLAN_LEFT = 12;
var DOT = 10;
var DOT_GAP = 14;
var EDGE = 8;
var NARROW = 480;
function round(f) {
  return Math.round(Math.min(Math.max(f, 0), 1) * 1e5) / 1e5;
}
function finest(items) {
  const units2 = items.flatMap((i) => [i.from.unit, i.to?.unit]);
  return units2.includes("day") ? "day" : units2.includes("month") ? "month" : "year";
}
function shift(day, unit, n) {
  if (unit === "day" || n === 0) return day + n;
  const d = new Date(day * DAY);
  if (unit === "month") d.setUTCMonth(d.getUTCMonth() + n);
  else d.setUTCFullYear(d.getUTCFullYear() + n);
  return Math.round(d.getTime() / DAY);
}
function units(a, b, unit) {
  if (unit === "day") return b - a;
  const x = new Date(a * DAY);
  const y = new Date(b * DAY);
  const months = (y.getUTCFullYear() - x.getUTCFullYear()) * 12 + y.getUTCMonth() - x.getUTCMonth();
  return unit === "month" ? months : months / 12;
}
function renderEvents(tl, ctx, key) {
  const items = tl.items;
  const last = items.length - 1;
  const place2 = remember(key, () => ({ at: -1 }));
  if (place2.at > last) place2.at = -1;
  const unit = finest(items);
  const first = items[0].from.start;
  const end = Math.max(...items.map((i) => (i.to ?? i.from).end));
  const pad = Math.round(units(first, end, unit) * 0.05);
  const lo = shift(first, unit, -pad);
  const hi = shift(end, unit, pad);
  const span = Math.max(hi - lo, 1);
  const sameYear = items.every((i) => i.from.year === items[0].from.year);
  const dates = items.map((i) => i.to ? `${dateText(i.from, !sameYear && i.from.year !== i.to.year)} \u2013 ${dateText(i.to, !sameYear)}` : dateText(i.from, !sameYear));
  const latest = items.reduce((a, i) => (i.to ?? i.from).end > (a.to ?? a.from).end ? i : a);
  const range = unit === "year" ? `${yearText(new Date(lo * DAY).getUTCFullYear())} \u2013 ${yearText(new Date(hi * DAY).getUTCFullYear())}` : `${dateText(items[0].from, !sameYear)} \u2013 ${dateText(latest.to ?? latest.from, !sameYear)}`;
  const line = h("div", { class: "rc-tl-line" });
  const stretches = items.filter((i) => i.to).map((i) => {
    const a = (i.from.start - lo) / span;
    const b = (i.to.end - lo) / span;
    return h("div", {
      class: "rc-tl-span",
      style: `left:${at(a, EVENTS_LEFT, EVENTS_RIGHT)};width:calc(${round(b - a)} * (100% - ${EVENTS_LEFT + EVENTS_RIGHT}px))`
    });
  });
  const points = items.map((it, i) => {
    const point = h(
      "button",
      {
        class: `rc-tl-ev ${i % 2 === 0 ? "up" : "down"}`,
        style: `left:${at((it.from.start - lo) / span, EVENTS_LEFT, EVENTS_RIGHT)}`,
        "aria-label": it.label ? `${dates[i]} ${it.label}` : dates[i],
        onclick: () => open(place2.at === i ? -1 : i)
      },
      h("span", { class: "rc-tl-dot" }),
      h("span", { class: "rc-tl-lab" }, h("b", { text: dates[i] }), h("span", { text: it.label }))
    );
    return point;
  });
  const track = h("div", { class: "rc-tl-track", dir: "ltr" }, line, ...stretches, ...points);
  const prev = navButton2(ICONS.chevronLeft, t(TIMELINE_STRINGS.previous), () => open(place2.at <= 0 ? 0 : place2.at - 1));
  const next = navButton2(ICONS.chevronRight, t(TIMELINE_STRINGS.next), () => open(place2.at < 0 ? 0 : Math.min(place2.at + 1, last)));
  const hint = h("span", { text: t(TIMELINE_STRINGS.hint) });
  const stamp = h("span", { class: "rc-tl-year" });
  const text = h("div", { class: "rc-tl-text" });
  const detail = h("div", { class: "rc-tl-detail", "aria-live": "polite" }, hint, stamp, text, prev, next);
  const card = h(
    "div",
    { class: "rc-card rc-tl", tabindex: 0, role: "group", "aria-label": tl.title || t(RICH_STRINGS.timeline) },
    head("timeline", tl.title, ctx, h("span", { class: "rc-count", text: range })),
    track,
    detail
  );
  card.addEventListener("keydown", (e) => {
    const k = e;
    if (k.ctrlKey || k.altKey || k.metaKey || k.shiftKey) return;
    const cur = place2.at;
    const to = k.key === "ArrowLeft" ? cur < 0 ? last : Math.max(cur - 1, 0) : k.key === "ArrowRight" ? cur < 0 ? 0 : Math.min(cur + 1, last) : k.key === "Home" ? 0 : k.key === "End" ? last : k.key === "Escape" && cur >= 0 ? -1 : null;
    if (to == null) return;
    k.preventDefault();
    k.stopPropagation();
    open(to);
  });
  function open(i) {
    const focused = typeof document !== "undefined" ? document.activeElement : null;
    place2.at = i;
    show();
    if (i >= 0 && focused && focused !== points[i] && points.includes(focused)) points[i].focus();
  }
  function show() {
    const sel = place2.at;
    points.forEach((p, i) => {
      p.classList.toggle("sel", i === sel);
      p.classList.toggle("dim", sel >= 0 && i !== sel);
      p.setAttribute("aria-pressed", String(i === sel));
      p.tabIndex = i === Math.max(sel, 0) ? 0 : -1;
    });
    const it = items[sel];
    detail.classList.toggle("hint", !it);
    hint.hidden = !!it;
    for (const el2 of [stamp, text, prev, next]) el2.hidden = !it;
    if (it) {
      stamp.textContent = dates[sel];
      text.replaceChildren();
      if (it.label) text.append(h("b", { text: it.label }), " ");
      if (it.detail) ctx.inline(text, it.detail);
    }
    prev.disabled = !it || sel === 0;
    next.disabled = !it || sel === last;
    const focused = typeof document !== "undefined" ? document.activeElement : null;
    if (focused && (focused === prev || focused === next) && focused.disabled) card.focus();
    fit();
  }
  function fit() {
    const width2 = track.clientWidth;
    if (!width2) return;
    const xs = points.map((p) => p.offsetLeft + DOT / 2);
    const nx = [...xs];
    for (let i = 1; i < nx.length; i++) nx[i] = Math.max(nx[i], nx[i - 1] + DOT_GAP);
    nx[last] = Math.min(nx[last], Math.max(xs[last], width2 - DOT));
    for (let i = last - 1; i >= 0; i--) nx[i] = Math.min(nx[i], nx[i + 1] - DOT_GAP);
    points.forEach((p, i) => {
      const moved = nx[i] - xs[i];
      if (Math.abs(moved) > 0.25) p.style.setProperty("transform", `translateX(${moved.toFixed(2)}px)`);
      else p.style.removeProperty("transform");
    });
    const placed = { up: [], down: [] };
    const order = [...points.keys()].sort((a, b) => a === place2.at ? -1 : b === place2.at ? 1 : a - b);
    for (const i of order) {
      const p = points[i];
      const lab = p.lastElementChild;
      p.classList.remove("short", "bare");
      lab.style.removeProperty("--dx");
      const side = i % 2 === 0 ? "up" : "down";
      const x = nx[i];
      const year = lab.firstElementChild.offsetWidth;
      const full = lab.offsetWidth;
      const free = (w2) => {
        let a2 = x - w2 / 2;
        a2 = Math.max(Math.min(a2, width2 - w2 - EDGE), EDGE);
        const dx2 = a2 - (x - w2 / 2);
        return placed[side].every(([l, r]) => a2 + w2 + 6 <= l || a2 >= r + 6) ? dx2 : null;
      };
      let dx = free(full);
      let w = full;
      if (dx == null && i !== place2.at) {
        w = year;
        dx = free(year);
        p.classList.add(dx == null ? "bare" : "short");
      }
      if (dx == null) continue;
      if (Math.abs(dx) > 0.5) lab.style.setProperty("--dx", `${Math.round(dx)}px`);
      const a = x - w / 2 + dx;
      placed[side].push([a, a + w]);
    }
  }
  let width = 0;
  onResize(track, () => {
    if (track.clientWidth === width) return;
    width = track.clientWidth;
    fit();
  });
  show();
  return card;
}
function navButton2(path, label, onClick) {
  return h("button", { class: "rc-nav", title: label, "aria-label": label, onclick: onClick }, svg(path, 12, { stroke: 2 }));
}
var ROW = 22;
var TOP = 22;
function renderPlan(tl, now, ctx) {
  const items = tl.items;
  const unit = finest(items);
  const phases = items.filter((i) => i.to);
  const deadlines = items.filter((i) => !i.to);
  const first = Math.min(...items.map((i) => i.from.start));
  const lastEnd = Math.max(...items.map((i) => (i.to ?? i.from).end));
  const endsOnDeadline = deadlines.some((d) => d.from.end === lastEnd) && !phases.some((p) => p.to.end === lastEnd);
  const lo = first;
  const hi = lastEnd + (endsOnDeadline ? Math.max(1, Math.round((lastEnd - first) / 40)) : 0);
  const span = Math.max(hi - lo, 1);
  const X = (day) => (day - lo) / span;
  const right = endsOnDeadline ? 0 : PLAN_LEFT;
  const pos = (f) => at(f, PLAN_LEFT, right);
  const scale = `(100% - ${PLAN_LEFT + right}px)`;
  const today = localDay(now);
  const live = unit === "day" && today >= lo && today < hi;
  const rows = [];
  const rowEnds = [];
  for (const p of phases) {
    let r = phases.length > 6 ? rowEnds.findIndex((e) => e <= p.from.start) : -1;
    if (r < 0) r = rowEnds.push(0) - 1;
    rowEnds[r] = p.to.end;
    rows.push(r);
  }
  const need = deadlines.map((d) => d.label.length * 6.5 + 26);
  const leftwards = deadlines.map((d, i) => {
    const f = X(d.from.start);
    return f * NARROW >= need[i] || f > 0.5 && (1 - f) * NARROW < need[i];
  });
  const marks = [];
  const deadlineRows = deadlines.map((d, i) => {
    const room = need[i] / NARROW * span;
    const leftward = leftwards[i];
    const a = leftward ? d.from.start - room : d.from.start;
    const b = leftward ? d.from.end : d.from.start + room;
    let r = 0;
    for (; r < rowEnds.length; r++) {
      if (phases.every((p, i2) => rows[i2] !== r || p.to.end <= a || p.from.start >= b) && marks.every((m2) => m2.r !== r || m2.b <= a || m2.a >= b)) break;
    }
    if (r === rowEnds.length) rowEnds.push(0);
    marks.push({ r, a, b });
    return r;
  });
  const height = TOP + rowEnds.length * ROW + 8;
  const area = h("div", { class: "rc-tl-plan", dir: "ltr", style: `height:${height}px` });
  for (const [day, label] of ticks(lo, hi, unit)) {
    area.append(h("span", { class: "rc-tl-tick", style: `left:${pos(X(day))}`, text: label }));
  }
  let current = -1;
  phases.forEach((p, i) => {
    const from = p.from.start;
    const end = p.to.end;
    const state = !live ? "todo" : end <= today ? "done" : from <= today ? "cur" : "todo";
    if (state === "cur" && current < 0) current = i;
    const short = (X(end) - X(from)) * NARROW < Math.min(p.label.length * 6.5 + (state === "done" ? 32 : 18), 44);
    const beside = short ? X(end) > 0.6 ? " out left" : " out" : "";
    const bar = h(
      "div",
      {
        class: `rc-tl-bar ${state}${beside}`,
        style: `left:${pos(X(from))};width:calc(${round(X(end) - X(from))} * ${scale} - 3px);top:${TOP + rows[i] * ROW}px`,
        title: [p.label, `${dateText(p.from)} \u2013 ${dateText(p.to)}`, p.detail].filter(Boolean).join("\n")
      },
      state === "done" ? svg(ICONS.check, 10, { stroke: 2.6 }) : null,
      h("span", { text: p.label })
    );
    area.append(bar);
  });
  deadlines.forEach((d, i) => {
    const f = X(d.from.start);
    const leftward = leftwards[i];
    const edge = leftward ? `${round(1 - f)} * ${scale} + ${right + 6}px` : `${pos(f)} - 6px`;
    const side = `${leftward ? "right" : "left"}:calc(${edge});max-width:calc(100% - (${edge}) - 4px)`;
    area.append(
      h(
        "div",
        {
          class: leftward ? "rc-tl-mile" : "rc-tl-mile right",
          style: `${side};top:${TOP + deadlineRows[i] * ROW}px`,
          title: [d.label, dateText(d.from), d.detail].filter(Boolean).join("\n")
        },
        h("i"),
        h("span", { text: d.label })
      )
    );
  });
  if (live) {
    area.append(h("div", { class: "rc-tl-today", style: `left:${pos(X(today + 0.5))}` }, h("span", { text: t(TIMELINE_STRINGS.today) })));
  }
  const parts = [];
  if (live && current >= 0) parts.push(t(TIMELINE_STRINGS.phase, { n: current + 1, total: phases.length }));
  const due = deadlines.length ? deadlines[deadlines.length - 1].from.start : lastEnd - 1;
  if (live && due > today) parts.push(tn("{count} day left", "{count} days left", due - today));
  if (!parts.length) {
    const sameYear = items.every((i) => i.from.year === items[0].from.year && (i.to?.year ?? i.from.year) === items[0].from.year);
    const lastItem = items.reduce((a, b) => (b.to ?? b.from).end > (a.to ?? a.from).end ? b : a);
    parts.push(`${dateText(items[0].from, !sameYear)} \u2013 ${dateText(lastItem.to ?? lastItem.from, !sameYear)}`);
  }
  return h(
    "div",
    { class: "rc-card rc-tl", role: "group", "aria-label": tl.title || t(RICH_STRINGS.timeline) },
    head("timeline", tl.title, ctx, h("span", { class: "rc-count", text: parts.join(" \xB7 ") })),
    area
  );
}
function ticks(lo, hi, unit) {
  const span = hi - lo;
  const out = [];
  const keep = (day) => (day - lo) / span <= 0.93;
  if (unit === "day" && span <= 7 * 7 * 2) {
    const step2 = [1, 2, 7, 14].find((s) => span / s <= 7) ?? 14;
    for (let d = lo; d < hi && keep(d); d += step2) {
      const date = new Date(d * DAY);
      out.push([d, dayMonth(date.getUTCMonth(), date.getUTCDate())]);
    }
    return out;
  }
  const months = span / 30.44;
  if (months <= 6 * 12) {
    const step2 = [1, 2, 3, 6, 12].find((s) => months / s <= 7) ?? 12;
    const start = new Date(lo * DAY);
    let y = start.getUTCFullYear();
    let m2 = start.getUTCMonth() + (start.getUTCDate() > 1 ? 1 : 0);
    for (let i = 0; i < 40; i++, m2 += step2) {
      const d = dayNumber(y, m2, 1);
      if (d >= hi || !keep(d)) break;
      const date = new Date(d * DAY);
      const label = intl({ month: "short", ...date.getUTCMonth() === 0 || i === 0 ? { year: "numeric" } : {} }, when("month", date.getUTCFullYear(), date.getUTCMonth(), 1));
      out.push([d, label ?? String(date.getUTCFullYear())]);
    }
    return out;
  }
  const a = new Date(lo * DAY).getUTCFullYear();
  const b = new Date(hi * DAY).getUTCFullYear();
  const step = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1e3, 2e3, 5e3, 1e4].find((s) => (b - a) / s <= 6) ?? 1e4;
  for (let y = Math.ceil(a / step) * step; y < b; y += step) {
    const d = dayNumber(y, 0, 1);
    if (d < lo || !keep(d)) continue;
    out.push([d, yearText(y)]);
  }
  return out;
}

// serve/text/shims/chats.ts
function chatChecklists(_id) {
  return {};
}
function setChatChecklists(_id, _checklists) {
}

// serve/text/vendor/views/rich/checklist.ts
var CHECKLIST_STRINGS = {
  done: N_("Completed \xB7 {done}/{total}"),
  moved: N_("Updated below"),
  tick: N_("Mark as done"),
  untick: N_("Mark as not done"),
  open: N_("Show the list"),
  close: N_("Hide the list")
};
var CHEVRON_DOWN = "M5.5 9 12 15.5 18.5 9";
var ARROW_DOWN = "M12 5v14M6.5 13.5 12 19l5.5-5.5";
function renderChecklist(list, ctx) {
  const where = ctx.message ? scopeMessage(ctx.message) : null;
  const slot2 = where && ctx.list != null ? slotOf(where.chatId, where.message, ctx.list) : null;
  const key = keyOf({ type: "checklist", title: list.title, body: list.items.map((i) => `${i.done ? "x" : " "}${i.text}`).join("\n") }, ctx);
  const name = list.title || t(RICH_STRINGS.checklist);
  if (slot2 && !slot2.live) {
    return h(
      "div",
      { class: "rc-card rc-check folded moved", role: "group", "aria-label": name },
      head("checklist", list.title, ctx, h("span", { class: "rc-check-moved" }, svg(ARROW_DOWN, 11, { stroke: 2 }), h("span", { text: t(CHECKLIST_STRINGS.moved) })))
    );
  }
  let ticks3;
  if (slot2 && where) {
    const { chatId } = where;
    ticks3 = {
      done: () => itemsDone(list, slot2.message, chatChecklists(chatId)[slot2.id]),
      set: (i, done) => {
        const all = chatChecklists(chatId);
        all[slot2.id] = withTick(all[slot2.id], tickKey(list, i), done, slot2.message);
        setChatChecklists(chatId, all);
      }
    };
  } else {
    const own = remember(key, () => list.items.map((i) => i.done));
    ticks3 = { done: () => [...own], set: (i, done) => own[i] = done };
  }
  const fold = remember(slot2 && where ? `checklist\0${where.chatId}\0${slot2.id}` : `${key}\0fold`, () => ({ open: null }));
  const card = h("div", { class: "rc-card rc-check", role: "group", "aria-label": name });
  const count = h("span", { class: "rc-count", "aria-live": "polite" });
  const tools = h("span", { class: "rc-check-tools" });
  const top = head("checklist", list.title, ctx, tools);
  const bar = h("i");
  const boxes = [];
  const rows = list.items.map((item, i) => {
    const box = h("button", { class: "rc-box", role: "checkbox" });
    boxes.push(box);
    const text = h("span", { class: "rc-check-text" });
    ctx.inline(text, item.text);
    const row = h("div", { class: "rc-check-row" }, box, text);
    if (item.indent) row.style.paddingLeft = `${8 + item.indent * 16}px`;
    let down = null;
    row.addEventListener("pointerdown", (e) => {
      down = { x: e.clientX, y: e.clientY };
    });
    row.addEventListener("click", (e) => {
      const target = e.target;
      if (target?.closest?.("a")) return;
      const from = down;
      down = null;
      if (from && e.detail > 0 && Math.hypot(e.clientX - from.x, e.clientY - from.y) > 4) return;
      toggle(i);
    });
    return row;
  });
  const listEl = h("div", { class: "rc-check-list" }, ...rows);
  const progress = h("div", { class: "rc-check-prog" }, bar);
  function keyboardInside() {
    const focused = typeof document !== "undefined" ? document.activeElement : null;
    try {
      return !!focused && card.contains(focused) && focused.matches(":focus-visible");
    } catch {
      return false;
    }
  }
  function toggle(i) {
    const keyboard = keyboardInside();
    const done = ticks3.done();
    ticks3.set(i, !done[i]);
    show();
    if (keyboard && card.classList.contains("folded")) card.querySelector(".rc-check-fold")?.focus();
  }
  function toggleFold(open) {
    const keyboard = keyboardInside();
    fold.open = open;
    show();
    if (keyboard) card.querySelector(".rc-check-fold")?.focus();
  }
  function foldButton(open) {
    const label = t(open ? CHECKLIST_STRINGS.close : CHECKLIST_STRINGS.open);
    const icon2 = svg(CHEVRON_DOWN, 12, { stroke: 2 });
    const btn = h("button", { class: open ? "rc-nav rc-check-fold up" : "rc-nav rc-check-fold", title: label, "aria-label": label, "aria-expanded": String(open) }, icon2);
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleFold(!open);
    });
    return btn;
  }
  function show() {
    const done = ticks3.done();
    const total = list.items.length;
    const n = done.filter(Boolean).length;
    const finished = n === total;
    const open = fold.open ?? !finished;
    if (finished && !open) {
      card.className = "rc-card rc-check folded";
      const ok = h("span", { class: "rc-check-ok" }, svg(ICONS.check, 11, { stroke: 2.6 }), h("span", { text: t(CHECKLIST_STRINGS.done, { done: n, total }) }));
      tools.replaceChildren(ok, foldButton(false));
      if (card.childNodes.length !== 1) card.replaceChildren(top);
      return;
    }
    card.className = "rc-card rc-check";
    count.textContent = `${n} / ${total}`;
    const next = n > 0 ? done.indexOf(false) : -1;
    rows.forEach((row, i) => {
      row.className = done[i] ? "rc-check-row on" : i === next ? "rc-check-row next" : "rc-check-row";
      const box = boxes[i];
      box.setAttribute("aria-checked", String(done[i]));
      const label = t(done[i] ? CHECKLIST_STRINGS.untick : CHECKLIST_STRINGS.tick);
      box.title = label;
      box.setAttribute("aria-label", label);
      box.replaceChildren(...done[i] ? [svg(ICONS.check, 10, { stroke: 2.8 })] : []);
    });
    bar.style.width = `${n / total * 100}%`;
    const copy = ctx.copyButton(listMarkdown(list, done));
    tools.replaceChildren(count, copy, ...finished ? [foldButton(true)] : []);
    if (card.childNodes.length !== 3) card.replaceChildren(top, listEl, progress);
  }
  show();
  return card;
}
function listMarkdown(list, done) {
  const lines2 = list.items.map((item, i) => `${"  ".repeat(item.indent)}- [${done[i] ? "x" : " "}] ${item.text}`);
  return (list.title ? [list.title, ...lines2] : lines2).join("\n");
}

// serve/text/vendor/views/rich/callout.ts
var CALLOUT_STRINGS = {
  note: N_("Note"),
  tip: N_("Tip"),
  important: N_("Important"),
  warning: N_("Warning"),
  caution: N_("Caution")
};
var INFO = "M12 2.5a9.5 9.5 0 1 0 0 19 9.5 9.5 0 0 0 0-19zM11 7h2v2.2h-2zm0 4h2v6h-2z";
function icon(type) {
  switch (type) {
    case "note":
      return svg(INFO, 12, { evenOdd: true });
    case "tip":
      return svg(ICONS.lightbulb, 12, { stroke: 1.9 });
    case "important":
      return svg(ICONS.star, 12);
    case "warning":
      return svg(ICONS.bang, 12);
    case "caution":
      return svg(ICONS.octagonX, 12, { evenOdd: true });
  }
}
function renderCallout(type, title, body, inline2) {
  body.classList.add("rc-callout-body");
  const name = h("span", {});
  if (title && inline2) inline2(name, title);
  else name.textContent = title || t(CALLOUT_STRINGS[type]);
  return h(
    "div",
    { class: `rc-callout rc-${type}` },
    h("div", { class: "rc-callout-head" }, icon(type), name),
    body.childNodes.length ? body : null
  );
}

// serve/text/shims/rich-image.ts
var MAX_PER_ANSWER = 8;
function renderImage(alt, url, _before) {
  const a = h("a", { class: "md-link", href: url, title: url, target: "_blank", rel: "noopener noreferrer", text: alt || url });
  return h("div", { class: "md-p md-image-link" }, a);
}

// serve/text/vendor/views/rich/index.ts
var CALLOUT_TYPES = ["note", "tip", "important", "warning", "caution"];
var RICH_KINDS = ["steps", "cards", "calc", "plot", "quiz", "chart", "timeline", "checklist"];
var RICH_STRINGS = {
  steps: N_("Steps"),
  cards: N_("Comparison"),
  calc: N_("Calculator"),
  plot: N_("Chart"),
  quiz: N_("Quiz"),
  chart: N_("Chart"),
  timeline: N_("Timeline"),
  checklist: N_("Checklist"),
  writing: N_("Writing it\u2026")
};
function renderRich(block, ctx) {
  const kind = block.type;
  if (!RICH_KINDS.includes(kind)) return null;
  if (block.open) return pending(kind, block.title, ctx);
  const key = keyOf(block, ctx);
  try {
    switch (kind) {
      case "steps": {
        const steps = parseSteps(block.title, block.body);
        return steps && renderSteps(steps, ctx, key);
      }
      case "cards": {
        const cards2 = parseCards(block.title, block.body);
        return cards2 && renderCards(cards2, ctx, key);
      }
      case "calc": {
        const calc = parseCalc(block.title, block.body);
        return calc && renderCalc(calc, ctx, key);
      }
      case "plot": {
        const plot = parsePlot(block.title, block.body);
        return plot && renderPlot(plot, ctx, key);
      }
      case "quiz": {
        const quiz = parseQuiz(block.title, block.body);
        return quiz && renderQuiz(quiz, ctx, key);
      }
      case "chart": {
        const chart = parseChart(block.title, block.body);
        return chart && renderChart(chart, ctx, key);
      }
      case "timeline": {
        const timeline = parseTimeline(block.title, block.body);
        return timeline && renderTimeline(timeline, ctx, key);
      }
      case "checklist": {
        const list = parseChecklist(block.title, block.body);
        return list && renderChecklist(list, ctx);
      }
    }
  } catch {
    return null;
  }
}
function pending(kind, title, ctx) {
  return h(
    "div",
    { class: "rc-card rc-pending" },
    head(kind, title, ctx),
    h("div", { class: "rc-pending-line" }, h("i"), h("i"), h("i"), h("span", { text: t(RICH_STRINGS.writing) }))
  );
}
function head(kind, title, ctx, ...right) {
  const el2 = h("div", { class: "rc-head" }, h("span", { class: "rc-kind", text: t(RICH_STRINGS[kind]) }));
  if (title) {
    const name = h("span", { class: "rc-title" });
    if (ctx) ctx.inline(name, title);
    else name.textContent = title;
    name.setAttribute("title", name.textContent || title);
    el2.append(name);
  }
  el2.append(h("span", { class: "rc-sp" }));
  for (const r of right) if (r) el2.append(r);
  return el2;
}
var MEMORY_LIMIT = 300;
var memory = /* @__PURE__ */ new Map();
function keyOf(block, ctx) {
  return `${ctx?.scope ?? ""}\0${block.type}\0${block.title}\0${block.body}`;
}
function remember(key, init) {
  if (memory.has(key)) {
    const value2 = memory.get(key);
    memory.delete(key);
    memory.set(key, value2);
    return value2;
  }
  const value = init();
  memory.set(key, value);
  if (memory.size > MEMORY_LIMIT) memory.delete(memory.keys().next().value);
  return value;
}

// serve/text/mantissa/plot.ts
var NS = "http://www.w3.org/2000/svg";
var COLOURS = 6;
var heightFor = (w) => Math.round(Math.max(220, Math.min(400, w * 0.46)));
var PAD = { top: 12, right: 14, bottom: 26, left: 44 };
var KIND = { zero: "Zero", max: "Maximum", min: "Minimum", cross: "Intersection" };
function el(tag, attrs = {}) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
}
var numberFormat = new Intl.NumberFormat("en", { maximumFractionDigits: 6 });
function num(v, step) {
  const decimals = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
  const r = Math.round(v / step) * step || 0;
  const a = Math.abs(r);
  if (a !== 0 && (a >= 1e6 || a < 1e-4)) return r.toExponential(2).replace("e+", "e");
  return new Intl.NumberFormat("en", { maximumFractionDigits: decimals }).format(r).replace("-", "\u2212");
}
var ticks2 = (lo, hi, step) => {
  const out = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-9 && out.length < 60; k++) out.push(k * step);
  return out;
};
var plain2 = (s) => s.replace(/\*\*/g, "^").replace(/\s*\*\s*/g, "\xB7").replace(/\bpi\b/g, "\u03C0");
function renderMantissaPlot(plot, ctx, key) {
  const values = remember(`${key}#values`, () => Object.fromEntries(plot.inputs.map((i) => [i.name, i.value])));
  const card = h("div", { class: "rc-card mt-plot", role: "group", "aria-label": plot.title || "Plot" });
  const head2 = h("div", { class: "mt-plot__head" });
  const title = h("div", { class: "mt-plot__title" });
  const titleIsTex = /^\$[^$]+\$$/.test(plot.title.trim());
  if (plot.title) ctx.inline(title, plot.title);
  else if (plot.formula) title.append(ctx.math(plot.formula, false));
  head2.append(title);
  if (plot.formula && plot.title && !titleIsTex) head2.append(h("div", { class: "mt-plot__tex" }, ctx.math(plot.formula, false)));
  card.append(head2);
  const box = h("div", { class: "mt-plot__box" });
  const svg2 = el("svg", { class: "mt-plot__svg", role: "img", "aria-label": plot.curves.map((c) => `y = ${c.source}`).join("; ") });
  const pill = h("div", { class: "mt-plot__pill", "aria-hidden": "true" });
  pill.hidden = true;
  box.append(svg2, pill);
  card.append(box);
  if (plot.curves.length > 1) {
    card.append(h(
      "div",
      { class: "mt-plot__legend" },
      ...plot.curves.map((c, i) => h("span", { class: `mt-plot__key mt-plot__c${i % COLOURS}` }, h("i"), h("span", { text: `y = ${plain2(c.source)}` })))
    ));
  }
  const draws = [];
  if (plot.inputs.length) {
    const rows = h("div", { class: "mt-plot__inputs" });
    for (const input of plot.inputs) {
      const value = h("span", { class: "mt-plot__val" });
      const show = () => value.textContent = `${num(values[input.name], input.step)}${input.unit ? ` ${input.unit}` : ""}`;
      const range = h("input", {
        type: "range",
        class: "mt-plot__range",
        min: input.min,
        max: input.max,
        step: input.step,
        "aria-label": input.label || input.name
      });
      range.value = String(values[input.name]);
      const fill = () => range.style.setProperty("--p", `${100 * (values[input.name] - input.min) / (input.max - input.min || 1)}%`);
      range.addEventListener("input", () => {
        values[input.name] = Number(range.value);
        show();
        fill();
        for (const d of draws) d();
      });
      show();
      fill();
      const name = h("span", { class: "mt-plot__name" }, ctx.math(texName(input.name), false));
      if (input.label) name.append(h("span", { text: input.label }));
      rows.append(h("label", { class: "mt-plot__input" }, h("span", { class: "mt-plot__top" }, name, value), range));
    }
    card.append(rows);
  }
  const kept = remember(`${key}#view`, () => ({ view: null }));
  const button = (label, path, on) => {
    const b = h("button", { type: "button", class: "mt-plot__tool", title: label, "aria-label": label });
    const icon2 = el("svg", { viewBox: "0 0 24 24", width: 14, height: 14, "aria-hidden": "true" });
    icon2.append(el("path", { d: path }));
    b.append(icon2);
    b.addEventListener("click", (e) => {
      e.stopPropagation();
      on();
    });
    return b;
  };
  const reset = button("Back to the start", "M4 12a8 8 0 1 0 2.4-5.7M4 4v4.5h4.5", () => setView(null));
  const tools = h(
    "div",
    { class: "mt-plot__tools" },
    reset,
    button("Zoom in", "M12 5v14M5 12h14", () => zoomAt(1 / 1.5)),
    button("Zoom out", "M5 12h14", () => zoomAt(1.5))
  );
  const hint = h("div", { class: "mt-plot__hint", text: "Ctrl + scroll to zoom \xB7 drag to move" });
  hint.hidden = true;
  box.append(tools, hint);
  let width = 0;
  let points = [];
  let geo = { W: 0, H: 0, pw: 0, ph: 0, xs: 1, ys: 1, view: { x: plot.x, y: plot.y } };
  const base = (pw, ph) => plot.equal ? equalView({ x: plot.x, y: plot.y }, pw, ph) : { x: plot.x, y: plot.y };
  const X = (x) => PAD.left + (x - geo.view.x[0]) / (geo.view.x[1] - geo.view.x[0]) * geo.pw;
  const Y = (y) => PAD.top + geo.ph - (y - geo.view.y[0]) / (geo.view.y[1] - geo.view.y[0]) * geo.ph;
  const draw3 = () => {
    if (width <= 0) return;
    const W = width, H = heightFor(width);
    const pw = W - PAD.left - PAD.right, ph = H - PAD.top - PAD.bottom;
    const view = kept.view ?? base(pw, ph);
    const [x0, x1] = view.x, [y0, y1] = view.y;
    const xs = roundStep((x1 - x0) / Math.max(1, pw / 72)), ys = roundStep((y1 - y0) / Math.max(1, ph / 56));
    geo = { W, H, pw, ph, xs, ys, view };
    reset.hidden = kept.view === null;
    svg2.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg2.setAttribute("width", String(W));
    svg2.setAttribute("height", String(H));
    const parts = [];
    const grid = el("g", { class: "mt-plot__grid" });
    for (const t2 of ticks2(y0, y1, ys)) {
      grid.append(el("line", { x1: PAD.left, x2: W - PAD.right, y1: Y(t2), y2: Y(t2), class: Math.abs(t2) < ys / 2 ? "is-axis" : "" }));
      const label = el("text", { x: PAD.left - 10, y: Y(t2), class: "mt-plot__ny" });
      label.textContent = num(t2, ys);
      grid.append(label);
    }
    for (const t2 of ticks2(x0, x1, xs)) {
      grid.append(el("line", { x1: X(t2), x2: X(t2), y1: PAD.top, y2: PAD.top + ph, class: Math.abs(t2) < xs / 2 ? "is-axis" : "" }));
      const label = el("text", { x: X(t2), y: H - 7, class: "mt-plot__nx" });
      label.textContent = num(t2, xs);
      grid.append(label);
    }
    parts.push(grid);
    const clip = `mt-clip-${Math.random().toString(36).slice(2, 8)}`;
    const defs = el("defs");
    const cp = el("clipPath", { id: clip });
    cp.append(el("rect", { x: PAD.left, y: PAD.top - 2, width: pw, height: ph + 4 }));
    defs.append(cp);
    parts.push(defs);
    const plane = el("g", { "clip-path": `url(#${clip})` });
    plot.regions.forEach((region, r) => {
      const shape = regionShape(region, { ...values }, view, pw, ph);
      const at2 = (x, y) => `${(PAD.left + x).toFixed(1)},${(PAD.top + y).toFixed(1)}`;
      const fill = shape.fill.map((poly) => {
        let d = `M${at2(poly[0], poly[1])}`;
        for (let k = 2; k < poly.length; k += 2) d += `L${at2(poly[k], poly[k + 1])}`;
        return `${d}Z`;
      }).join("");
      const edge = shape.edge.map(([a, b, c, e]) => `M${at2(a, b)}L${at2(c, e)}`).join("");
      const cls = `mt-plot__c${(plot.curves.length + r) % COLOURS}`;
      if (fill) plane.append(el("path", { d: fill, class: `mt-plot__region ${cls}` }));
      if (edge) plane.append(el("path", { d: edge, class: `mt-plot__edge ${cls}` }));
    });
    tracePlot(plot, values, pw, ph, view).forEach((pieces, c) => {
      for (const piece of pieces) {
        if (piece.length < 2) continue;
        const d = piece.map(([px, py], i) => `${i ? "L" : "M"}${(PAD.left + px).toFixed(1)},${(PAD.top + py).toFixed(1)}`).join("");
        plane.append(el("path", { d, class: `mt-plot__line mt-plot__c${c % COLOURS}` }));
      }
    });
    parts.push(plane);
    points = notablePoints(plot, values, view);
    const dots = el("g", { class: "mt-plot__dots" });
    for (const p of points) {
      if (p.y < y0 || p.y > y1) continue;
      dots.append(el("circle", { cx: X(p.x), cy: Y(p.y), r: 3.5, class: `mt-plot__dot mt-plot__c${p.curve % COLOURS}` }));
    }
    parts.push(dots);
    parts.push(el("g", { class: "mt-plot__cursor", visibility: "hidden" }));
    svg2.replaceChildren(...parts);
  };
  let queued = 0;
  const redraw = () => {
    if (queued) return;
    queued = requestAnimationFrame(() => {
      queued = 0;
      draw3();
    });
  };
  draws.push(redraw);
  const setView = (v) => {
    kept.view = v;
    hide();
    redraw();
  };
  const local = (e) => {
    const r = svg2.getBoundingClientRect();
    return { r, px: (e.clientX - r.left) / r.width * geo.W, py: (e.clientY - r.top) / r.height * geo.H };
  };
  const zoomAt = (f, fx = 0.5, fy = 0.5) => {
    const v = geo.view;
    const ax = v.x[0] + fx * (v.x[1] - v.x[0]), ay = v.y[1] - fy * (v.y[1] - v.y[0]);
    const span = Math.max(1e-9, (v.x[1] - v.x[0]) * f), spanY = Math.max(1e-9, (v.y[1] - v.y[0]) * f);
    if (span > 1e7 || spanY > 1e7) return;
    setView({ x: [ax - fx * span, ax + (1 - fx) * span], y: [ay - (1 - fy) * spanY, ay + fy * spanY] });
  };
  const inPlane = (px, py) => px >= PAD.left && px <= geo.W - PAD.right && py >= PAD.top && py <= PAD.top + geo.ph;
  let drag = null;
  svg2.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    const { px, py } = local(e);
    if (!inPlane(px, py)) return;
    drag = { x: px, y: py, view: geo.view, id: e.pointerId };
    svg2.setPointerCapture?.(e.pointerId);
    box.classList.add("is-dragging");
    hide();
  });
  const end = () => {
    drag = null;
    box.classList.remove("is-dragging");
  };
  svg2.addEventListener("pointerup", end);
  svg2.addEventListener("pointercancel", end);
  svg2.addEventListener("pointermove", (e) => {
    const { r, px, py } = local(e);
    if (drag) {
      const v = drag.view;
      const dx = (px - drag.x) / geo.pw * (v.x[1] - v.x[0]), dy = (py - drag.y) / geo.ph * (v.y[1] - v.y[0]);
      setView({ x: [v.x[0] - dx, v.x[1] - dx], y: [v.y[0] + dy, v.y[1] + dy] });
      return;
    }
    if (!inPlane(px, py)) return hide();
    reading(r, px, py);
  });
  svg2.addEventListener("pointerleave", () => {
    if (!drag) hide();
  });
  svg2.addEventListener("dblclick", (e) => {
    const { px, py } = local(e);
    if (inPlane(px, py)) zoomAt(1 / 2, (px - PAD.left) / geo.pw, (py - PAD.top) / geo.ph);
  });
  let hintTimer;
  svg2.addEventListener("wheel", (e) => {
    const { px, py } = local(e);
    if (!inPlane(px, py)) return;
    if (!(e.ctrlKey || e.metaKey)) {
      hint.hidden = false;
      clearTimeout(hintTimer);
      hintTimer = setTimeout(() => hint.hidden = true, 1400);
      return;
    }
    e.preventDefault();
    hint.hidden = true;
    zoomAt(Math.exp(Math.max(-1, Math.min(1, e.deltaY * (e.deltaMode ? 0.05 : 2e-3)))), (px - PAD.left) / geo.pw, (py - PAD.top) / geo.ph);
  }, { passive: false });
  svg2.setAttribute("tabindex", "0");
  svg2.addEventListener("keydown", (e) => {
    const v = geo.view, sx = (v.x[1] - v.x[0]) / 10, sy = (v.y[1] - v.y[0]) / 10;
    const move = { ArrowLeft: [-sx, 0], ArrowRight: [sx, 0], ArrowUp: [0, sy], ArrowDown: [0, -sy] };
    if (move[e.key]) setView({ x: [v.x[0] + move[e.key][0], v.x[1] + move[e.key][0]], y: [v.y[0] + move[e.key][1], v.y[1] + move[e.key][1]] });
    else if (e.key === "+" || e.key === "=") zoomAt(1 / 1.5);
    else if (e.key === "-") zoomAt(1.5);
    else if (e.key === "0") setView(null);
    else return;
    e.preventDefault();
  });
  const reading = (r, px, py) => {
    const cursor = svg2.querySelector(".mt-plot__cursor");
    if (!cursor) return;
    const { view, ph, xs, ys } = geo;
    const x = view.x[0] + (px - PAD.left) / geo.pw * (view.x[1] - view.x[0]);
    const near = points.find((p) => Math.hypot(X(p.x) - px, Y(p.y) - py) < 10);
    cursor.replaceChildren(el("line", { x1: near ? X(near.x) : px, x2: near ? X(near.x) : px, y1: PAD.top, y2: PAD.top + ph, class: "mt-plot__hair" }));
    const rows = [];
    let at2 = py;
    if (near) {
      at2 = Y(near.y);
      cursor.append(el("circle", { cx: X(near.x), cy: Y(near.y), r: 5, class: `mt-plot__on mt-plot__c${near.curve % COLOURS}` }));
      rows.push(`<b>${KIND[near.kind]}</b> ${num(near.x, xs / 100)}, ${num(near.y, ys / 100)}`);
    } else {
      rows.push(`<b>x</b> ${num(x, xs / 100)}`);
      const scope = { ...values, x };
      plot.curves.forEach((c, i) => {
        let y2 = NaN;
        try {
          y2 = c.expr.evaluate(scope);
        } catch {
        }
        if (!Number.isFinite(y2)) return;
        if (y2 >= view.y[0] && y2 <= view.y[1]) {
          cursor.append(el("circle", { cx: px, cy: Y(y2), r: 4.5, class: `mt-plot__on mt-plot__c${i % COLOURS}` }));
          if (rows.length === 1) at2 = Y(y2);
        }
        rows.push(`<i class="mt-plot__c${i % COLOURS}"></i>${plot.curves.length > 1 ? "" : "<b>y</b> "}${num(y2, ys / 100)}`);
      });
    }
    cursor.setAttribute("visibility", "visible");
    pill.innerHTML = rows.join('<span class="mt-plot__sep"></span>');
    pill.hidden = false;
    const left = (near ? X(near.x) : px) / geo.W * r.width;
    pill.style.left = `${Math.max(4, Math.min(r.width - pill.offsetWidth - 4, left - pill.offsetWidth / 2))}px`;
    const y = at2 / geo.H * r.height, tall = pill.offsetHeight;
    pill.style.top = `${y - tall - 14 >= 0 ? y - tall - 14 : Math.min(r.height - tall, y + 14)}px`;
  };
  const hide = () => {
    pill.hidden = true;
    const c = svg2.querySelector(".mt-plot__cursor");
    if (c) c.setAttribute("visibility", "hidden");
  };
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver((entries) => {
      const w = Math.floor(entries[0].contentRect.width);
      if (w > 0 && w !== width) {
        width = w;
        draw3();
      }
    }).observe(box);
  }
  return card;
}

// serve/text/shims/rich-index.ts
var CALLOUT_TYPES2 = CALLOUT_TYPES;
var RICH_KINDS2 = RICH_KINDS;
function renderDiffCard2(_code, _file, _ctx) {
  return null;
}
var LIMIT = 400;
var cards = /* @__PURE__ */ new Map();
function nameOf(text) {
  let x = 2166136261;
  for (let i = 0; i < text.length; i++) x = Math.imul(x ^ text.charCodeAt(i), 16777619) >>> 0;
  return `${x.toString(36)}${text.length.toString(36)}`;
}
function slot(key, draw3) {
  const name = nameOf(key);
  cards.delete(name);
  cards.set(name, draw3);
  if (cards.size > LIMIT) cards.delete(cards.keys().next().value);
  return h("div", { class: "rc-slot", "data-rich": name });
}
function readable(b) {
  try {
    switch (b.type) {
      case "steps":
        return !!parseSteps(b.title, b.body);
      case "cards":
        return !!parseCards(b.title, b.body);
      case "calc":
        return !!parseCalc(b.title, b.body);
      case "plot":
        return !!parsePlot(b.title, b.body);
      case "quiz":
        return !!parseQuiz(b.title, b.body);
      case "chart":
        return !!parseChart(b.title, b.body);
      case "timeline":
        return !!parseTimeline(b.title, b.body);
      case "checklist":
        return !!parseChecklist(b.title, b.body);
    }
  } catch {
  }
  return false;
}
function texTitle(title) {
  return title && !title.includes("$") && /\\[A-Za-z]+/.test(title) ? `$${title}$` : title;
}
function renderRich2(given, ctx) {
  if (!RICH_KINDS2.includes(given.type)) return null;
  const block = { ...given, title: texTitle(given.title) };
  if (block.open) return renderRich(block, ctx);
  if (!readable(block)) return null;
  const key = keyOf(block, ctx);
  return slot(key, () => draw2(block, ctx, key));
}
function draw2(block, ctx, key) {
  if (block.type === "plot") {
    const plot = parsePlot(block.title, block.body);
    if (plot) return renderMantissaPlot(plot, ctx, key);
  }
  return renderRich(block, ctx);
}
function renderChecklist2(list, ctx) {
  const body = list.items.map((i) => `${"  ".repeat(i.indent || 0)}- [${i.done ? "x" : " "}] ${i.text}`).join("\n");
  return slot(keyOf({ type: "tasks", title: list.title, body }, ctx), () => renderChecklist(list, ctx));
}
function hydrate(root) {
  for (const el2 of Array.from(root.querySelectorAll(".rc-slot[data-rich]"))) {
    const name = el2.dataset.rich;
    const draw3 = cards.get(name);
    let card = null;
    try {
      card = draw3 ? draw3() : null;
    } catch {
      card = null;
    }
    if (!card) continue;
    card.dataset.rich = name;
    el2.replaceWith(card);
  }
}

// serve/text/vendor/views/markdown.ts
var STRINGS = {
  copy: N_("Copy"),
  copied: N_("Copied")
};
var isRule = (s) => s === "---" || s === "***" || s === "___";
var isBullet = (s) => /^[-*+] /.test(s);
var ordered = (s) => /^(\d+)\.\s+/.exec(s);
var isQuote = (s) => s.startsWith("> ") || s === ">";
var isTableRow = (s) => s.startsWith("|") && s.length > 1;
var LOOSE_CALLOUT = new RegExp(`^(?:\\*\\*)?\\[!(${CALLOUT_TYPES2.join("|")})\\](?:\\*\\*)?[ \\t]*(.*)$`, "i");
var LOOSE_CALLOUT_END = /^\s*(?:[-*+•]\s|\d+[.)]\s|#|>|\||```|~~~)/;
var CALLOUT = new RegExp(`^>\\s*\\[!(${CALLOUT_TYPES2.join("|")})\\][ \\t]*(.*)$`, "i");
var RICH_MARK = new RegExp(`^(>\\s*)?(?:\\*\\*)?\\[!(?:mantissa|lumo)-(${RICH_KINDS2.join("|")})\\](?:\\*\\*)?[ \\t]*(.*)$`, "i");
var RICH_FENCE = new RegExp(`^(\`{3,})[ \\t]*(?:mantissa|lumo)-(${RICH_KINDS2.join("|")})\\b[ \\t]*(.*)$`);
var FENCE_LINE = /^[ \t]*(`{3,}|~{3,})(.*)$/;
var closes = (open, close) => close[0] === open[0] && close.length >= open.length;
var LOOSE_CARDS = /^[ \t]*(?:\*\*|`)?(?:mantissa|lumo)-cards(?:\*\*|`)?(?:[ \t]+(.*?))?[ \t]*$/;
var LOOSE_PLOT_LINE = /^[ \t]*(formula|tex|equation|y|x|xrange|domain|yrange|region|input|slider|param|parameter|scale)[ \t]*:/i;
var LOOSE_PLOT_LANGS = /* @__PURE__ */ new Set(["", "plot", "graph", "lumo-graph", "mantissa-graph", "text", "txt", "plaintext"]);
function plotLines(code) {
  const keys = code.filter((l) => l.trim()).map((l) => LOOSE_PLOT_LINE.exec(l)?.[1].toLowerCase());
  return keys.length > 0 && keys.every(Boolean) && keys.includes("y") && keys.some((k) => k === "x" || k === "xrange" || k === "domain");
}
var loosePlot = (lang, code) => LOOSE_PLOT_LANGS.has(lang.toLowerCase()) && plotLines(code);
var LIST_LINE = /^(?:[ \t]*$|[ \t]|[-*+•][ \t])/;
var IMAGE_LINE = /^!\[([^\]\n]*)\]\(\s*(?:<([^>\s]+)>|((?:[^()\s]|\([^()\s]*\))+|[^)\s>]+))(?:\s+"[^"]*")?\s*\)$/;
var isTableRule = (s) => s != null && /^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?$/.test(s.trim()) && s.includes("-");
var tableAt = (lines2, i) => isTableRow(lines2[i].trim()) && isTableRule(lines2[i + 1]);
function tableCells(line) {
  const source = line.trim();
  const { masked: s, spans } = protect(source, scan(source, false));
  const cells = [];
  let cell = "";
  for (let i = 0; i < s.length; i++) {
    if (s[i] === "\\" && s[i + 1] === "|") {
      cell += "|";
      i++;
    } else if (s[i] === "|") {
      cells.push(cell);
      cell = "";
    } else cell += s[i];
  }
  cells.push(cell);
  if (s.startsWith("|")) cells.shift();
  if (cells.length > 1 && s.endsWith("|") && !s.endsWith("\\|")) cells.pop();
  const restore = (c) => [...c].map((ch) => {
    const span = isMark(ch) ? spanOf(ch, spans) : void 0;
    if (!span) return ch;
    const raw = source.slice(span.from, span.to);
    return span.kind === "code" ? raw.replace(/\\\|/g, "|") : raw;
  }).join("");
  return cells.map((c) => restore(c).trim());
}
var isItem = (line) => isBullet(line.trim()) || ordered(line.trim()) != null;
var depth = (line) => line.length - line.trimStart().length;
function listAt(lines2, i) {
  const tasks = [];
  const numbered = ordered(lines2[i].trim()) != null;
  const otherList = (line) => isItem(line) && depth(line) === depth(lines2[i]) && ordered(line.trim()) != null !== numbered;
  let mixed = false;
  let j = i;
  while (j < lines2.length) {
    const line = lines2[j];
    if (!line.trim()) {
      let k = j;
      while (k < lines2.length && !lines2[k].trim()) k++;
      if (k >= lines2.length || !isItem(lines2[k])) break;
      j = k;
      continue;
    }
    if (otherList(line)) break;
    const task = taskItem(line);
    if (task) tasks.push(task);
    else if (isItem(line)) mixed = true;
    else if (/^[ \t]/.test(line) && tasks.length && !mixed && !FENCE_LINE.test(line)) tasks[tasks.length - 1].text += ` ${line.trim()}`;
    else break;
    j++;
  }
  return { end: j, tasks: mixed || !tasks.length ? null : tasks };
}
function imageAt(line) {
  const image = IMAGE_LINE.exec(line);
  const url = image ? safeWebUrl(image[2] ?? image[3]) : null;
  return image && url?.startsWith("https:") ? { kind: "image", alt: image[1].trim(), url } : null;
}
var endsDisplay = (line) => !line.trim() || /^#+(?:\s|$)/.test(line) || FENCE_LINE.test(line);
function openDisplay(text) {
  const opener = /\$\$|\\\[/.exec(protect(text).masked)?.[0];
  return opener ? opener === "$$" ? "$$" : "\\]" : null;
}
function displayCloser(text, lines2, from) {
  const closer = openDisplay(text);
  if (!closer) return -1;
  for (let k = from; k < lines2.length; k++) {
    const line = lines2[k];
    if (line.includes(closer)) return k;
    if (endsDisplay(line)) return -1;
  }
  return -1;
}
function parseMarkdown(input, partial = false) {
  const blocks = [];
  const lines2 = input.replace(/\r\n?/g, "\n").split("\n");
  let plainList = -1;
  let i = 0;
  while (i < lines2.length) {
    const line = lines2[i];
    const rich = RICH_FENCE.exec(line);
    if (rich) {
      const fence2 = rich[1];
      const body = [];
      let inner = "";
      let closed = false;
      for (i++; i < lines2.length; i++) {
        const m2 = FENCE_LINE.exec(lines2[i]);
        if (m2) {
          const bare3 = m2[2].trim() === "";
          if (!inner && bare3 && closes(fence2, m2[1])) {
            closed = true;
            break;
          }
          if (!inner) inner = m2[1];
          else if (bare3 && closes(inner, m2[1])) inner = "";
        }
        body.push(lines2[i]);
      }
      const type = rich[2] === "chart" && plotLines(body) ? "plot" : rich[2];
      blocks.push({ kind: "rich", type, title: rich[3].trim(), body: body.join("\n"), open: !closed });
      i++;
      continue;
    }
    const loose = LOOSE_CARDS.exec(line);
    if (loose) {
      let end = i + 1;
      while (end < lines2.length && LIST_LINE.test(lines2[end])) end++;
      let last = end;
      while (last > i + 1 && lines2[last - 1].trim() === "") last--;
      const title = (loose[1] ?? "").trim();
      const body = lines2.slice(i + 1, last).join("\n");
      if (parseCards(title, body)) {
        blocks.push({ kind: "rich", type: "cards", title, body, open: partial && end >= lines2.length });
        i = end;
        continue;
      }
    }
    const fence = FENCE_LINE.exec(line);
    if (fence) {
      const lang = fence[2].trim();
      const indent2 = line.length - line.trimStart().length;
      const code = [];
      for (i++; i < lines2.length; i++) {
        const close = FENCE_LINE.exec(lines2[i]);
        if (close && closes(fence[1], close[1]) && !close[2].trim()) break;
        code.push(lines2[i].replace(new RegExp(`^[ \\t]{0,${indent2}}`), ""));
      }
      if (loosePlot(lang, code)) blocks.push({ kind: "rich", type: "plot", title: "", body: code.join("\n"), open: i >= lines2.length });
      else if (i < lines2.length && !code.some((l) => l.trim()) && /\s/.test(lang) && !/^diff\s/i.test(lang)) {
        blocks.push({ kind: "code", lang: "", code: lang });
      } else blocks.push({ kind: "code", lang, code: code.join("\n"), ...i >= lines2.length ? { open: true } : {} });
      i++;
      continue;
    }
    let opener = line.trim().startsWith("$$") ? "$$" : line.trim().startsWith("\\[") ? "\\[" : null;
    const closer = opener === "$$" ? "$$" : "\\]";
    const first = line.trim().slice(2);
    if (opener && first.includes(closer)) {
      const done = first.indexOf(closer);
      blocks.push({ kind: "math", tex: first.slice(0, done) });
      const rest = first.slice(done + 2).trim();
      if (rest) blocks.push({ kind: "paragraph", text: rest });
      i++;
      continue;
    }
    if (opener) {
      let end = i + 1;
      while (end < lines2.length && !lines2[end].includes(closer) && !endsDisplay(lines2[end])) end++;
      if (end < lines2.length && !lines2[end].includes(closer)) opener = null;
    }
    if (opener) {
      const tex = [first];
      for (i++; i < lines2.length && !lines2[i].includes(closer); i++) tex.push(lines2[i]);
      let after = "";
      if (i < lines2.length) {
        const end = lines2[i].indexOf(closer);
        tex.push(lines2[i].slice(0, end));
        after = lines2[i].slice(end + 2).trim();
      }
      blocks.push({ kind: "math", tex: tex.join("\n") });
      if (after) blocks.push({ kind: "paragraph", text: after });
      i++;
      continue;
    }
    const hashes = /^#+/.exec(line)?.[0].length ?? 0;
    if (hashes && (line.length === hashes || line[hashes] === " ")) {
      const text = line.slice(hashes).trim();
      if (text) blocks.push({ kind: "heading", level: Math.min(hashes, 6), text });
      i++;
      continue;
    }
    if (tableAt(lines2, i)) {
      const head2 = tableCells(line), align = tableAlign(lines2[i + 1]);
      const rows = [];
      for (i += 2; i < lines2.length && isTableRow(lines2[i].trim()); i++) rows.push(tableCells(lines2[i]));
      blocks.push({ kind: "table", head: head2, rows, ...align ? { align } : {} });
      continue;
    }
    const stripped = line.trim();
    const mark = RICH_MARK.exec(stripped);
    if (mark && (mark[1] || !mark[3].trim())) {
      const body = [];
      if (mark[1]) for (i++; i < lines2.length && lines2[i].trim().startsWith(">"); i++) body.push(lines2[i].trim().replace(/^> ?/, ""));
      else i++;
      const title = mark[3].trim();
      if (body.some((l) => l.trim())) {
        while (!body[body.length - 1].trim()) body.pop();
        blocks.push({ kind: "rich", type: mark[2].toLowerCase(), title, body: body.join("\n"), open: partial && i >= lines2.length });
      } else if (title) {
        blocks.push({ kind: "paragraph", text: title });
      }
      continue;
    }
    const alert = CALLOUT.exec(stripped);
    if (alert) {
      const body = [];
      for (i++; i < lines2.length && lines2[i].trim().startsWith(">"); i++) body.push(lines2[i].trim().replace(/^> ?/, ""));
      blocks.push({ kind: "callout", type: alert[1].toLowerCase(), title: alert[2].trim(), body: body.join("\n") });
      continue;
    }
    const bare2 = LOOSE_CALLOUT.exec(stripped);
    if (bare2 && (bare2[2].replace(/\*\*$/, "").trim() || lines2[i + 1]?.trim() && !LOOSE_CALLOUT_END.test(lines2[i + 1]))) {
      const first2 = /^\*\*/.test(stripped) ? bare2[2].trim().replace(/\*\*$/, "").trim() : bare2[2].trim();
      const body = first2 ? [first2] : [];
      for (i++; i < lines2.length && lines2[i].trim() && !LOOSE_CALLOUT_END.test(lines2[i]); i++) body.push(lines2[i].trim());
      blocks.push({ kind: "callout", type: bare2[1].toLowerCase(), title: "", body: body.join("\n") });
      continue;
    }
    const image = partial && i === lines2.length - 1 ? null : imageAt(stripped);
    if (image) {
      blocks.push(image);
      i++;
      continue;
    }
    if (isRule(stripped)) {
      blocks.push({ kind: "rule" });
      i++;
      continue;
    }
    if (isQuote(stripped)) {
      blocks.push({ kind: "quote", text: stripped.startsWith("> ") ? stripped.slice(2) : "" });
      i++;
      continue;
    }
    if (i > plainList && isItem(line)) {
      const list = listAt(lines2, i);
      if (list.tasks) {
        blocks.push({ kind: "checklist", items: list.tasks });
        i = list.end;
        continue;
      }
      plainList = list.end - 1;
    }
    const indent = Math.floor((line.length - line.trimStart().length) / 2);
    if (isBullet(stripped)) {
      blocks.push({ kind: "item", prefix: "\u2022", text: stripped.slice(2), indent });
      i++;
      continue;
    }
    const number = ordered(stripped);
    if (number) {
      blocks.push({ kind: "item", prefix: `${number[1]}.`, text: stripped.slice(number[0].length), indent });
      i++;
      continue;
    }
    if (!stripped) {
      i++;
      continue;
    }
    const para = [line];
    for (i++; i < lines2.length; i++) {
      const next = lines2[i];
      const s = next.trim();
      if (!s || next.startsWith("#") || FENCE_LINE.test(next) || isQuote(s) || CALLOUT.test(s) || isBullet(s) || isRule(s) || ordered(s)) break;
      if (s.startsWith("$$") || s.startsWith("\\[") || tableAt(lines2, i) || imageAt(s)) break;
      para.push(next);
    }
    for (let close = displayCloser(para.join("\n"), lines2, i); close >= 0; close = displayCloser(para.join("\n"), lines2, i)) {
      for (; i <= close; i++) para.push(lines2[i]);
    }
    blocks.push({ kind: "paragraph", text: para.join("\n") });
  }
  return blocks;
}
var INLINE = /`([^`\n]+)`|\*\*((?:[^*\s]|\*[^*\s][^*]*?\*)(?:(?:[^*]|\*[^*\s][^*]*?\*)*?(?:[^*\s]|\*[^*\s][^*]*?\*))?)\*\*|__([^_\s](?:[^_]*?[^_\s])?)__(?!\w)|\*((?:[^*\s]|\*\*[^*\s](?:[^*]*?[^*\s])?\*\*)(?:(?:[^*]|\*\*[^*\s](?:[^*]*?[^*\s])?\*\*)*?(?:[^*\s]|\*\*[^*\s](?:[^*]*?[^*\s])?\*\*))?)\*|_([^_\s](?:[^_]*?[^_\s])?)_(?!\w)|\[([^\]\n]+)\]\(([A-Za-z]:[\\/][^()\n]+|(?:[^()\s]|\([^()\s]*\))+|[^)\s]+)\)/g;
var isWordChar = (c) => c != null && /\w/.test(c);
function safeWebUrl(raw) {
  try {
    const url = new URL(raw.trim());
    return url.protocol === "http:" || url.protocol === "https:" ? url.href : null;
  } catch {
    return null;
  }
}
function localTarget(raw) {
  let target = raw.trim();
  if (/^file:\/\/\/[A-Za-z]:[\\/]/i.test(target)) {
    try {
      target = decodeURIComponent(target.slice(8));
    } catch {
      return null;
    }
  }
  if (/^[\\/]{2}/.test(target) || target.startsWith("#")) return null;
  if (/^[A-Za-z]:[\\/]/.test(target)) return target;
  if (/^[A-Za-z][\w+.-]*:/.test(target) || /^[\\/]/.test(target)) return null;
  return /[^\s]/.test(target) ? target : null;
}
var EMPHASIS = new RegExp(INLINE.source.slice(INLINE.source.indexOf("|") + 1), "g");
var TIMES = "\uFDD0";
var BEFORE_FACTOR = /[A-Za-z0-9)\]]/;
var FACTOR = /[A-Za-z0-9([]/;
function maskProducts(text) {
  if (!text.includes("*")) return text;
  const open = [-1, -1, -1];
  return text.replace(/\*+/g, (run, at2) => {
    const before = text[at2 - 1] ?? "";
    const after = text[at2 + run.length] ?? "";
    if (before === "\n") open.fill(-1);
    const short = /[\d)\]]/.test(before) || /[A-Za-z]/.test(before) && !/[A-Za-z]/.test(text[at2 - 2] ?? "");
    const inside = run.length === 1 ? short && /[A-Za-z0-9]/.test(after) : /\d/.test(before) && /\d/.test(after);
    const from = run.length <= 2 ? open[run.length] : -1;
    if (from >= 0 && /\S/.test(before) && (!inside || !/\s/.test(text.slice(from, at2)))) {
      open[run.length] = -1;
      return run;
    }
    if (!BEFORE_FACTOR.test(before)) {
      if (run.length <= 2 && /\S/.test(after)) open[run.length] = at2 + run.length;
      return run;
    }
    const product = run.length === 1 ? FACTOR.test(after) || /[\d)]/.test(before) && /[-+]/.test(after) && /\d/.test(text[at2 + 2] ?? "") : run.length === 2 && /[\d)]/.test(before) && /[\d(]/.test(after);
    return product ? TIMES.repeat(run.length) : run;
  });
}
var unmask = (t2) => t2.includes(TIMES) ? t2.split(TIMES).join("*") : t2;
function parseInline(text) {
  const { masked, spans } = protect(text, scan(text));
  return parseMasked(maskProducts(masked), spans, text);
}
function parseMasked(text, spans, source) {
  const out = [];
  const pushText = (raw) => {
    const t2 = unmask(raw);
    if (!t2) return;
    let from = 0;
    const plain3 = (s) => {
      if (!s) return;
      const last = out[out.length - 1];
      if (last?.kind === "text") last.text += s;
      else out.push({ kind: "text", text: s });
    };
    for (let k = 0; k < t2.length; k++) {
      if (!isMark(t2[k]) || !spans.length) continue;
      plain3(t2.slice(from, k));
      from = k + 1;
      const span = spanOf(t2[k], spans);
      if (span.kind === "code") out.push({ kind: "code", text: span.text });
      else if (span.kind === "math") out.push({ kind: "math", tex: span.tex, display: span.display });
      else plain3(span.text);
    }
    plain3(t2.slice(from));
  };
  const re = new RegExp(EMPHASIS.source, "g");
  let at2 = 0;
  let m2;
  while (m2 = re.exec(text)) {
    if ((m2[4] != null || m2[2] != null) && isWordChar(text[m2.index - 1])) {
      re.lastIndex = m2.index + 1;
      continue;
    }
    const starred = m2[3] ?? m2[1];
    if (starred != null && (/[^\w\s]/.test(starred[starred.length - 1]) && isWordChar(text[m2.index + m2[0].length]) || /[^\w\s]/.test(starred[0]) && isWordChar(text[m2.index - 1]))) {
      re.lastIndex = m2.index + 1;
      continue;
    }
    pushText(text.slice(at2, m2.index));
    at2 = m2.index + m2[0].length;
    if (m2[5] != null) {
      const target = unprotect(unmask(m2[6]), spans, source);
      const url = safeWebUrl(target);
      const file = url ? null : localTarget(target);
      out.push({ kind: "link", url, ...file ? { file } : {}, children: parseMasked(m2[5], spans, source) });
    } else if (m2[1] != null || m2[2] != null) out.push({ kind: "strong", children: parseMasked(m2[1] ?? m2[2], spans, source) });
    else out.push({ kind: "em", children: parseMasked(m2[3] ?? m2[4], spans, source) });
  }
  pushText(text.slice(at2));
  return out;
}
function appendInline(into, nodes) {
  for (const node2 of nodes) {
    switch (node2.kind) {
      case "text":
        into.append(document.createTextNode(node2.text));
        break;
      case "code":
        into.append(h("code", { class: "md-code", text: node2.text }));
        break;
      case "math":
        into.append(node2.display ? mathBlock(node2.tex) : renderMath(node2.tex, false, true));
        break;
      case "strong":
      case "em": {
        const el2 = h(node2.kind === "strong" ? "strong" : "em");
        appendInline(el2, node2.children);
        into.append(el2);
        break;
      }
      case "link": {
        if (!node2.url && node2.file) {
          const span = h("span", { class: "md-file", "data-file": node2.file });
          appendInline(span, node2.children);
          into.append(span);
          break;
        }
        if (!node2.url) {
          appendInline(into, node2.children);
          break;
        }
        const url = node2.url;
        const a = h("a", { class: "md-link", href: url, title: url, target: "_blank", rel: "noopener noreferrer" });
        a.addEventListener("click", (e) => {
          e.preventDefault();
          void Bridge.openUrl(url);
        });
        appendInline(a, node2.children);
        into.append(a);
        break;
      }
    }
  }
}
function inline(text, into) {
  appendInline(into, parseInline(text));
}
async function writeClipboard(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const area = h("textarea", { style: "position:fixed;opacity:0" });
    area.value = text;
    document.body.append(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
}
function copyButton(text, cls = "md-copy", size = 11) {
  const btn = h("button", { class: cls, "data-copy": text, type: "button", title: t(STRINGS.copy), "aria-label": t(STRINGS.copy) }, svg(ICONS.copy, size));
  btn.addEventListener("click", async (e) => {
    e.stopPropagation();
    await writeClipboard(text);
    btn.replaceChildren(svg(ICONS.check, size, { stroke: 2.2 }));
    btn.classList.add("done");
    btn.title = t(STRINGS.copied);
    window.setTimeout(() => {
      btn.replaceChildren(svg(ICONS.copy, size));
      btn.classList.remove("done");
      btn.title = t(STRINGS.copy);
    }, 1500);
  });
  return btn;
}
var WIDE_TABLE = 3;
function render(block, pass) {
  switch (block.kind) {
    case "heading": {
      const el2 = h("div", { class: block.level <= 2 ? "md-h md-h1" : "md-h" });
      inline(block.text, el2);
      return el2;
    }
    case "paragraph": {
      const el2 = h("div", { class: "md-p" });
      inline(block.text, el2);
      return el2;
    }
    case "code": {
      const diff = /^diff(?:\s|$)/.test(block.lang) ? renderDiffCard2(block.code, block.lang.slice(4).trim(), richContext(pass)) : null;
      return diff ?? codeBlockOf(block.lang, block.code, !block.open) ?? h("div", { class: "md-pre" }, h("pre", { text: block.code }), copyButton(block.code));
    }
    case "item": {
      const text = h("span", { class: "md-p" });
      inline(block.text, text);
      const item = h("div", { class: "md-item" }, h("span", { class: "md-bullet", text: block.prefix }), text);
      if (block.indent) item.style.paddingLeft = `${block.indent * 12}px`;
      return item;
    }
    case "quote":
      return quoteRun([block.text]);
    case "table": {
      const cell = (tag, text) => {
        const el2 = h(tag);
        inline(text, el2);
        return el2;
      };
      const width = Math.max(block.head.length, ...block.rows.map((r) => r.length));
      if (width > WIDE_TABLE && narrowTables()) {
        return h(
          "div",
          { class: "md-rows" },
          ...block.rows.map((r) => {
            const fields = block.head.slice(1).map((name, n) => [name, r[n + 1] ?? ""]).filter(([, v]) => v);
            return h(
              "div",
              { class: "md-row" },
              cell("div", r[0] ?? ""),
              ...fields.map(([name, value]) => {
                const field2 = cell("div", value);
                field2.className = "md-field";
                field2.prepend(h("span", { class: "md-field-name", text: name }));
                return field2;
              })
            );
          })
        );
      }
      const row = (tag, cells) => h("tr", {}, ...Array.from({ length: width }, (_, n) => alignCell(cell(tag, cells[n] ?? ""), block.align?.[n])));
      return h(
        "div",
        { class: "md-table" },
        h("table", {}, h("thead", {}, row("th", block.head)), h("tbody", {}, ...block.rows.map((r) => row("td", r))))
      );
    }
    case "rule":
      return h("hr", { class: "md-rule" });
    case "math":
      return mathBlock(block.tex);
    case "callout": {
      const body = h("div", { class: "rc-callout-body" });
      renderMarkdown(body, block.body, { streaming: pass.streaming, scope: `${pass.scope}>${pass.n}`, partial: pass.tail, imagesBefore: pass.images });
      return renderCallout(block.type, block.title, body, (into, text) => inline(text, into));
    }
    case "rich": {
      const done = block.open && !pass.streaming ? { ...block, open: false } : block;
      return renderRich2(done, richContext(pass)) ?? render({ kind: "code", lang: `mantissa-${block.type}`, code: block.body }, pass);
    }
    case "checklist":
      return renderChecklist2({ title: "", items: block.items }, richContext(pass));
    case "image":
      return renderImage(block.alt, block.url, pass.images);
  }
}
function richContext(pass) {
  return {
    markdown: (into, text) => renderMarkdown(into, text, { scope: `${pass.scope}>${pass.n}`, send: pass.send, imagesBefore: pass.images }),
    inline: (into, text) => inline(text, into),
    math: (tex, display) => renderMath(tex, display),
    copyButton: (text) => copyButton(text),
    scope: `${pass.scope}\0${pass.n}`,
    message: pass.scope,
    list: pass.list,
    send: pass.send
  };
}
function checklistOf(block, streaming) {
  if (block.kind === "checklist") return { title: "", items: block.items };
  if (block.kind !== "rich" || block.type !== "checklist" || block.open && streaming) return null;
  return parseChecklist(block.title, block.body);
}
function checklistsIn(markdown, streaming = false) {
  if (!/\[[ xX]\]|(?:mantissa|lumo)-checklist/.test(markdown)) return [];
  return parseMarkdown(markdown).map((b) => checklistOf(b, streaming)).filter((c) => c != null);
}
function mathBlock(tex) {
  return h(
    "div",
    { class: "md-math" },
    h("div", { class: "md-math-scroll" }, renderMath(tex, true)),
    copyButton(`$$${tex.trim()}$$`)
  );
}
function quoteRun(lines2) {
  const body = h("div", { class: "md-quote-body" });
  for (const line of lines2) {
    const text = h("span", { class: "md-p" });
    inline(line, text);
    body.append(text);
  }
  return h("div", { class: "md-quote" }, h("i"), body);
}
function imagesOf(block) {
  if (block.kind === "image") return 1;
  if (block.kind === "callout" || block.kind === "rich") return block.body.split("\n").filter((l) => imageAt(l.trim())).length;
  return 0;
}
var shown = /* @__PURE__ */ new WeakMap();
function identity(block, n, streaming, tail, images) {
  switch (block.kind) {
    case "rich": {
      if (block.open && streaming) return `pending\0${n}\0${block.type}\0${block.title}`;
      const lists = block.type === "checklist" ? checklistsEpoch() : "";
      return `rich\0${n}\0${lists}\0${block.type}\0${block.title}\0${block.body}\0${block.open}`;
    }
    case "image":
      return `image\0${n}\0${images >= MAX_PER_ANSWER}\0${block.url}\0${block.alt}`;
    case "callout":
      return `callout\0${n}\0${tail}\0${block.type}\0${block.title}\0${block.body}`;
    case "checklist":
      return `checklist\0${n}\0${checklistsEpoch()}\0${block.items.map((i) => `${i.done ? "x" : " "}${i.indent}${i.text}`).join("\n")}`;
    case "code":
      return /^diff(?:\s|$)/.test(block.lang) ? `diff\0${n}\0${block.lang}\0${block.code}` : null;
    default:
      return null;
  }
}
function place(into, nodes) {
  const wanted = new Set(nodes);
  for (const child of Array.from(into.childNodes)) if (!wanted.has(child)) child.remove();
  nodes.forEach((node2, i) => {
    const at2 = into.childNodes[i] ?? null;
    if (at2 !== node2) into.insertBefore(node2, at2);
  });
}
function renderMarkdown(into, markdown, opts = {}) {
  const streaming = opts.streaming === true;
  const partial = opts.partial ?? (streaming && !markdown.endsWith("\n"));
  const blocks = parseMarkdown(markdown, partial);
  const before = shown.get(into);
  const kept = /* @__PURE__ */ new Map();
  let n = 0;
  let list = 0;
  let images = opts.imagesBefore ?? 0;
  const out = [];
  for (let i = 0; i < blocks.length; i++) {
    const block = blocks[i];
    if (block.kind !== "quote") {
      const tail = partial && i === blocks.length - 1;
      const found = identity(block, n, streaming, tail, images);
      const placed = found != null && opts.send && block.kind === "rich" ? `${found}\0send` : found;
      const counted = placed != null || block.kind === "rich";
      const pass = { streaming, scope: opts.scope ?? "", n, list, send: opts.send, tail, images };
      images += imagesOf(block);
      if (checklistOf(block, streaming)) list++;
      if (counted) n++;
      const el2 = (placed != null ? before?.get(placed) : void 0) ?? render(block, pass);
      if (placed != null) kept.set(placed, el2);
      out.push(el2);
      continue;
    }
    const texts = [];
    for (; i < blocks.length && blocks[i].kind === "quote"; i++) texts.push(blocks[i].text);
    i--;
    const lines2 = [];
    for (let k = 0; k < texts.length; k++) {
      if (!texts[k]) continue;
      let line = texts[k];
      const close = displayCloser(line, texts, k + 1);
      if (close >= 0) {
        line = texts.slice(k, close + 1).join("\n");
        k = close;
      }
      lines2.push(line);
    }
    if (lines2.length) out.push(quoteRun(lines2));
  }
  if (opts.after) out.push(opts.after);
  place(into, out);
  if (kept.size) shown.set(into, kept);
  else shown.delete(into);
}

// serve/text/entry.ts
function markdownHtml(text, streaming = false, scope = "") {
  const box = document.createElement("div");
  renderMarkdown(box, text, { streaming, scope });
  return box.innerHTML;
}
export {
  MARKS,
  checklistsIn,
  hydrate as hydrateCards,
  markdownHtml,
  parseInline,
  parseMarkdown,
  protect,
  renderMarkdown,
  renderMath,
  safeWebUrl,
  scan,
  setCodeBlock
};
