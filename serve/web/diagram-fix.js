// serve/web/diagram-fix.js - a model's Mermaid as Mermaid reads it (diagram-worker.js draws it).  Small models know the
// language but trip on the same few things: brackets or quotes in a label with no quotes around it, `end` as a node's
// name, a block left open, a name with a space.  tidy() goes over every diagram first: what Mermaid would draw wrong
// without a word, and the colours, which are the app's.  repair() rewrites one that Mermaid refused.  No DOM here: the
// tests run it in Node (serve/test_diagrams.py).

const KINDS = ["flowchart", "graph", "sequenceDiagram", "classDiagram", "stateDiagram-v2", "stateDiagram", "erDiagram", "gantt",
  "pie", "mindmap", "timeline", "journey", "gitGraph", "quadrantChart", "xychart-beta", "xychart", "requirementDiagram",
  "sankey-beta", "sankey", "block-beta", "block", "packet-beta", "packet", "kanban", "architecture-beta", "architecture",
  "radar-beta", "treemap-beta", "treemap", "C4Context", "C4Container", "C4Component", "C4Dynamic", "C4Deployment"];
const LOWER = new Map(KINDS.map((k) => [k.toLowerCase(), k]));
const quoted = (s) => `"${s.trim().replace(/^"([^"]*)"$/, "$1").replace(/"/g, "#quot;")}"`;
const slug = (s) => s.trim().replace(/[^\p{L}\p{N}_]+/gu, "_").replace(/^_+|_+$/g, "") || "n";

// the diagram's kind, from its first line that says something (a title's front matter and comments go before it)
export function kindOf(code) {
  const body = code.replace(/^\s*---\n[\s\S]*?\n---[ \t]*(?:\n|$)/, "");
  const first = body.split("\n").find((l) => l.trim() && !/^\s*%%/.test(l)) || "";
  return LOWER.get((/^\s*([\w-]+)/.exec(first) || ["", ""])[1].toLowerCase()) || "";
}

// ------------------------------------------------------------------ every diagram
export function tidy(code) {
  let s = code.replace(/\r\n?/g, "\n").replace(/\t/g, "    ").replace(/^\s*```[^\n]*\n/, "").replace(/\n\s*```\s*$/, "")
    .replace(/^\s*mermaid[ \t]*\n/i, "");
  // the app's colours, not a theme of the diagram's own
  s = s.replace(/%%\{[\s\S]*?\}%%[ \t]*\n?/g, "").replace(/^\s*---\n([\s\S]*?)\n---[ \t]*(?=\n|$)/, (all, front) => {
    const title = /^title:.*$/m.exec(front);
    return title ? `---\n${title[0]}\n---` : "";
  }).replace(/^\s*\n/, "");
  if (!kindOf(s)) {                                     // (its first line left out)
    s = (/^[^\n]*(?:->>|-->>)/m.test(s) ? "sequenceDiagram\n" : /[|}][|o]--[|o][|{]/.test(s) ? "erDiagram\n"
      : /--[->]|->|→/.test(s) ? "flowchart TD\n" : "") + s;
  }
  const kind = kindOf(s);
  let head = true;
  const lines = s.split("\n").map((l) => {
    if (/^\s*(?:%%|\/\/)/.test(l)) return null;
    if (head && LOWER.has((/^\s*([\w-]+)/.exec(l) || ["", ""])[1].toLowerCase())) {
      head = false;
      return l.replace(/^\s*[\w-]+/, (w) => LOWER.get(w.trim().toLowerCase()));
    }
    return l;
  }).filter((l) => l !== null);
  const own = {flowchart: tidyFlow, graph: tidyFlow, stateDiagram: tidyState, "stateDiagram-v2": tidyState, erDiagram: tidyEr,
               sequenceDiagram: tidySequence, mindmap: tidyMind, classDiagram: tidyClass, gantt: tidyGantt}[kind];
  return (own ? own(lines) : lines).join("\n").trimEnd();
}
// a colour the model chose stays, with a text that reads on it: Mermaid would leave the theme's own, white on yellow
const LIGHT = /^(?:light|pale|white|yellow|pink|gold|orange|beige|ivory|lavender|aqua|cyan|lime|khaki|wheat|azure|mint|snow|linen|honeydew|silver|plum|salmon|coral|sky)/i;
function inkOn(fill) {
  const h = /^#([\da-f]{3}|[\da-f]{6})$/i.exec(fill);
  if (!h) return LIGHT.test(fill) ? "#141414" : "#ffffff";
  const v = h[1].length === 3 ? [...h[1]].map((c) => c + c).join("") : h[1];
  const [r, g, b] = [0, 2, 4].map((i) => parseInt(v.slice(i, i + 2), 16));
  return 0.299 * r + 0.587 * g + 0.114 * b > 140 ? "#141414" : "#ffffff";
}
const styled = (l) => {
  const fill = /\bfill\s*:\s*([^,;\s]+)/.exec(l);
  return fill && fill[1] !== "none" && !/(?:^|[\s,])color\s*:/.test(l) ? `${l.replace(/[;\s]+$/, "")},color:${inkOn(fill[1])}` : l;
};
function tidyFlow(lines) {
  return lines.map((l) => /^\s*(?:style|classDef)\s/.test(l) ? styled(l)
    : l.replace(/\s%%.*$/, "").replace(/(\|[^|\n]*\|)>/g, "$1").replace(/\s*(?:→|⟶|—>|–>)\s*/g, " --> "));
}
// names of several words, which Mermaid takes apart: each gets a short one, said once at the top
function tidyState(lines) {
  const names = new Map(), out = [];
  const name = (raw) => {
    const n = raw.trim();
    if (!/\s/.test(n) || /^\[\*\]|<</.test(n) || n.includes('"')) return raw;
    if (!names.has(n)) names.set(n, slug(n));
    return names.get(n);
  };
  for (const l of lines) {
    const m = /^(\s*)(.+?)\s*-->\s*([^:]+?)\s*(:.*)?$/.exec(l), box = /^(\s*state\s+)([^"<]+?)\s*\{\s*$/.exec(l);
    if (box) { out.push(`${box[1]}${name(box[2])} {`); continue; }
    out.push(m ? `${m[1]}${name(m[2])} --> ${name(m[3])}${m[4] ? ` ${m[4]}` : ""}` : /^\s*classDef\s/.test(l) ? styled(l) : l);
  }
  if (names.size) out.splice(out.findIndex((l) => /^\s*stateDiagram/.test(l)) + 1, 0, ...[...names].map(([n, id]) => `    state "${n}" as ${id}`));
  return out;
}
// a relation's names and label with a space in quotes; what follows a column's name and keys is its note
function tidyEr(lines) {
  const q = (s) => /^[\p{L}\p{N}_-]+$/u.test(s) || /^".*"$/.test(s) ? s : quoted(s);
  let table = false;
  return lines.map((l) => {
    if (/\{\s*$/.test(l)) table = true;
    else if (/^\s*\}/.test(l)) table = false;
    else if (table) l = column(l);
    const r = /^(\s*)(.+?)\s+([|}][|o](?:--|\.\.)[|o][|{])\s+([^:]+?)\s*(?::\s*(.*?))?\s*$/.exec(l);
    if (r) return `${r[1]}${q(r[2])} ${r[3]} ${q(r[4])} : ${r[5] ? q(r[5]) : '""'}`;
    const c = /^(\s*)([^\s{}"]+)\s+([^\s{}"]+)((?:[\s,]+(?:PK|FK|UK)\b)*)\s+(?!(?:PK|FK|UK)\b)([^"{}]+?)\s*$/.exec(l);
    return c ? `${c[1]}${c[2]} ${c[3]}${c[4]} ${quoted(c[5])}` : l;
  });
}
// a column is its type, its name, its keys: `intAmount` lost the space between them, a name alone gets a dash for a type
function column(l) {
  return l.replace(/\([^()"]*\)/, (e) => e.replace(/\s+/g, "")).replace(/\b(PK|FK|UK)\s+(?=(?:PK|FK|UK)\b)/g, "$1, ")
    .replace(/^(\s*)([^\s"{}]+)(?=\s*(?:".*")?\s*$)/, (all, pad, word) => {
      const glued = /^(big|small)?(int|integer|string|varchar|char|text|date|datetime|timestamp|time|decimal|numeric|float|double|bool|boolean|uuid)(?=[\p{Lu}_])_?/u.exec(word);
      return glued ? `${pad}${glued[0].replace(/_$/, "")} ${word.slice(glued[0].length)}` : `${pad}_ ${word}`;
    });
}
function tidySequence(lines) {
  return lines.map((l) => {
    const p = /^(\s*(?:create\s+)?(?:participant|actor)\s+)"([^"]+)"\s+as\s+(\S+)\s*$/.exec(l);
    if (p) return `${p[1]}${p[3]} as ${p[2]}`;
    const at = l.indexOf(":");                          // (a ; ends the line for Mermaid, also inside a message)
    return at < 0 ? l : l.slice(0, at + 1) + l.slice(at + 1).replace(/#(?:\w+);|;(?=.*\S)/g, (e) => e === ";" ? "#59;" : e).replace(/;\s*$/, "");
  });
}
// (add(x): int is written add(x) int)
const tidyClass = (lines) => lines.map((l) => /^\s*(?:classDef|style)\s/.test(l) ? styled(l) : l.replace(/\)\s*:\s*(?=[\w<~\[])/, ") "));
// `after Phase one` wants the task's short name: it gets one
function tidyGantt(lines) {
  const TASK = /^(\s*)([^:]+?)\s*:\s*(.*)$/, after = new Set();
  for (const l of lines) for (const m of l.matchAll(/\bafter\s+([^,]+?)\s*(?=,|$)/g)) after.add(m[1]);
  lines = spaced(lines);
  const names = new Set(lines.map((l) => (TASK.exec(l) || [])[2]).filter((n) => after.has(n)));
  if (!names.size) return lines;
  return lines.map((l) => {
    const m = TASK.exec(l);
    if (!m) return l;
    const marks = /^((?:(?:done|active|crit|milestone)\s*,\s*)*)(.*)$/.exec(m[3]);
    const rest = marks[2].replace(/\bafter\s+([^,]+?)\s*(?=,|$)/, (all, n) => names.has(n) ? `after ${slug(n)}` : all);
    return `${m[1]}${m[2]} :${marks[1]}${names.has(m[2]) ? `${slug(m[2])}, ` : ""}${rest}`;
  });
}
// a date under every tick, and no more than fit: left alone Mermaid writes them one over the other
function spaced(lines) {
  if (lines.some((l) => /^\s*(?:tickInterval|axisFormat|dateFormat\s+(?!YYYY-MM-DD\s*$))/.test(l))) return lines;
  const DAY = 864e5, len = {d: 1, w: 7, M: 30, y: 365};
  let from = Infinity, to = -Infinity, at = 0;
  for (const l of lines) {
    const dates = [...l.matchAll(/\b(\d{4}-\d\d-\d\d)\b/g)].map((m) => Date.parse(m[1]) / DAY).filter((n) => n === n);
    const long = /\b(\d+(?:\.\d+)?)\s*([dwMy])\s*$/.exec(l);
    if (!/:/.test(l) || (!dates.length && !long)) continue;
    if (dates.length) at = dates[0];
    at = dates.length > 1 ? dates[dates.length - 1] : at + (long ? long[1] * len[long[2]] : 1);
    from = Math.min(from, dates.length ? dates[0] : from);
    to = Math.max(to, at);
  }
  const days = to - from, k = lines.findIndex((l) => /^\s*gantt\b/.test(l));
  if (!(days > 1) || k < 0) return lines;
  const every = days <= 16 ? `${Math.ceil(days / 8)}day` : days <= 49 ? "1week" : days <= 240 ? `${Math.ceil(days / 56)}week` : `${Math.ceil(days / 240)}month`;
  return [...lines.slice(0, k + 1), `    tickInterval ${every}`, ...lines.slice(k + 1)];
}
// `Energy (fusion)` is one text, not a node named Energy that says fusion
function tidyMind(lines) {
  let root = -1;
  return lines.map((l, i) => {
    const m = /^(\s*)(.*\S)\s*$/.exec(l);
    if (!m || /^\s*(?:mindmap\b|::|---|title:)/.test(l)) return l;
    let pad = m[1];
    if (root < 0) root = pad.length;
    else if (pad.length <= root) pad = " ".repeat(root + 1);      // (one root only: the others go under it)
    else pad += " ";
    const t = m[2], shape = /^([\p{L}\p{N}_-]*)(\(\(|\(|\[|\{\{|\)\)|\))(.*?)(\)\)|\)|\]|\}\}|\(\(|\()$/u.exec(t);
    if (shape) return `${pad}${shape[1]}${shape[2]}${/[()[\]{}"]/.test(shape[3]) ? quoted(shape[3]) : shape[3]}${shape[4]}`;
    return pad + (/[()[\]{}"]/.test(t) ? `n${i}[${quoted(t)}]` : t);
  });
}

// ------------------------------------------------------------------ a diagram Mermaid refused
// `err`: its {line, message}.  The code to try next, or null when there is nothing left to try
export function repair(code, err = {}, round = 0) {
  const kind = kindOf(code), lines = code.split("\n");
  if (round === 0) {
    const own = {flowchart: fixFlow, graph: fixFlow, sequenceDiagram: fixSequence, pie: fixPie, quadrantChart: fixQuadrant}[kind];
    const next = close(own ? own(lines) : lines, kind).join("\n");
    if (next !== code) return next;
  }
  // a line that only decorates is worth less than the drawing
  const at = (err.line || 0) - 1;
  if (lines[at] !== undefined && /^\s*(?:style|classDef|class|linkStyle|click|note|activate|deactivate|direction|accTitle|accDescr)\b/i.test(lines[at])) {
    return lines.filter((_, i) => i !== at).join("\n");
  }
  return null;
}
// the blocks left open, closed
function close(lines, kind) {
  const opens = {flowchart: /^\s*subgraph\b/, graph: /^\s*subgraph\b/,
                 sequenceDiagram: /^\s*(?:alt|loop|opt|par|critical|break|rect|box)\b/}[kind];
  if (!opens) return lines;
  let open = 0;
  const out = lines.filter((l) => {
    if (opens.test(l)) open++;
    else if (/^\s*end\s*;?\s*$/.test(l)) { if (!open) return false; open--; }
    return true;
  });
  return out.concat(Array(open).fill("end"));
}
function fixSequence(lines) {
  let act = /^\s*(?:de)?activate\b/, end = false;
  if (!lines.some((l) => act.test(l) || /(?:>>|>|x|\))[+-]/.test(l))) act = null;
  const out = lines.filter((l) => !(act && act.test(l))).map((l) => {
    const at = l.indexOf(":"), who = at < 0 ? l : l.slice(0, at);
    if (!/-/.test(who)) return l;
    const names = who.replace(/((?:>>|>|x|\)))[+-]/g, "$1")
      .replace(/(^|\s|>|x|\))end(?=\s*(?:$|-))/gi, (_, b) => { end = true; return `${b}end_`; });
    return names + (at < 0 ? ":  " : l.slice(at));
  });
  if (end) out.splice(out.findIndex((l) => /^\s*sequenceDiagram/.test(l)) + 1, 0, "    participant end_ as End");
  return out;
}
function fixPie(lines) {
  return lines.map((l) => {
    const m = /^(\s*)(.+?)\s*:\s*[^\d]*?([\d.,]+)[^\d]*$/.exec(l);
    if (!m || /^\s*(?:pie|title)\b/i.test(l)) return l;
    const n = /,\d{3}(?:\D|$)/.test(m[3]) ? m[3].replace(/,/g, "") : m[3].replace(",", ".");
    return `${m[1]}${quoted(m[2])} : ${n}`;
  });
}
function fixQuadrant(lines) {
  const q = (s) => /[^\p{L}\p{N}\s_-]/u.test(s) ? quoted(s) : s;
  return lines.map((l) => {
    const axis = /^(\s*[xy]-axis\s+)(.+?)(?:\s*-->\s*(.+?))?\s*$/.exec(l);
    if (axis) return axis[1] + q(axis[2]) + (axis[3] ? ` --> ${q(axis[3])}` : "");
    const quad = /^(\s*quadrant-[1-4]\s+)(.+?)\s*$/.exec(l), dot = /^(\s*)(.+?)\s*:\s*(\[[^\]]*\].*)$/.exec(l);
    return quad ? quad[1] + q(quad[2]) : dot ? `${dot[1]}${q(dot[2])}: ${dot[3]}` : l;
  });
}

// ------------------------------------------------------------------ flowcharts: every label in quotes
const SHAPES = [["(((", ")))"], ["((", "))"], ["([", "])"], ["[[", "]]"], ["[(", ")]"], ["{{", "}}"], ["[/", "/]"], ["[/", "\\]"],
                ["[\\", "\\]"], ["[\\", "/]"], ["[", "]"], ["(", ")"], ["{", "}"], [">", "]"]];
// what may come after a node's last bracket: nothing, a link, an &, a class
const AFTER = /^\s*(?:$|;|&|:::|:(?=\s)|[<xo]?(?:--|==|-\.)|~~~|[-=]>)/;
const LINK = /^(?:[<xo](?=--|==|-\.))?(?:-{2,}[>xo]?(?=$|[^-])|={2,}[>xo]?|-\.+-[>xo]?|~{3,}|[-=]>)/;
const NAMED = /^([<xo]?)(--|==|-\.)(?![->=.]|[xo]\s)\s*([^|]*?[^\s|-])\s*(-{2,}[>xo]?|={2,}[>xo]?|\.+-[>xo]?)(?=[\s|]|$|[\p{L}\p{N}])/u;

function fixFlow(lines) {
  const ids = new Map();
  return lines.map((l) => {
    if (/^\s*(?:$|---|title:|flowchart\b|graph\b|style\s|classDef\s|class\s|linkStyle\s|click\s|direction\s|end\s*;?\s*$)/.test(l)) return l;
    const pad = /^\s*/.exec(l)[0], sub = /^\s*subgraph\s+(.+?)\s*;?\s*$/.exec(l);
    if (sub) {
      const own = /^([\p{L}\p{N}_-]+)\s*\[(.*)\]$/u.exec(sub[1]);
      if (own) return `${pad}subgraph ${own[1]}[${quoted(own[2])}]`;
      return /^[\p{L}\p{N}_-]+$/u.test(sub[1]) ? l : `${pad}subgraph ${slug(sub[1])}[${quoted(sub[1])}]`;
    }
    const f = flowLine(shut(l.trim().replace(/;\s*$/, "")), ids);
    return f === null ? l : pad + f;
  });
}
// a label in quotes closed by the wrong bracket, by one too many or by none: A["text"} is A["text"].  Only on a line whose
// labels are all in quotes: elsewhere a bracket may be the label's own
const CLOSED = {"(((": ")))", "((": "))", "([": "])", "[[": "]]", "[(": ")]", "{{": "}}", "[": "]", "(": ")", "{": "}"};
const LABEL = /(\(\(\(|\(\(|\(\[|\[\[|\[\(|\{\{|[[({])\s*("[^"]*")\s*[\])}]*/g;
const shut = (s) => /[[\](){}]/.test(s.replace(LABEL, "").replace(/"[^"]*"/g, "")) ? s
  : s.replace(LABEL, (all, open, label) => open + label + CLOSED[open]);
// a line of nodes and links, read piece by piece; null when it is not one
function flowLine(s, ids) {
  let rest = s, out = "", links = [];
  for (;;) {
    const node = readNode(rest, ids);
    if (!node) return null;
    out += node.text;
    rest = node.rest.trimStart();
    if (!rest) return out;
    if (rest[0] === "&") { out += " & "; rest = rest.slice(1).trimStart(); continue; }
    const tail = /^:\s*(.+)$/.exec(rest);               // A --> B : label, as in the other diagrams
    if (tail && links.length === 1) return out.replace(links[0], `${links[0]}|${quoted(tail[1])}|`);
    let m = NAMED.exec(rest), link;
    if (m) {
      const start = m[4].startsWith(".") ? `-${m[4]}` : m[4];
      link = m[1] + start;
      out += ` ${link}|${quoted(m[3])}| `;
    } else {
      m = LINK.exec(rest);
      if (!m) return null;
      link = {"->": "-->", "=>": "==>", "--": "---"}[m[0]] || m[0];
      out += ` ${link}`;
      const label = /^\s*\|([^|]*)\|>?/.exec(rest.slice(m[0].length));
      if (label) { out += `|${quoted(label[1])}|`; m = [m[0] + label[0]]; }
      out += " ";
    }
    links.push(link);
    rest = rest.slice(m[0].length).trimStart();
    if (!rest) return null;
  }
}
// a node: its name, then its shape with the label in quotes.  A name Mermaid can't read (a space, `end`) becomes the label
function readNode(s, ids) {
  const id = /^(?:(?!--|-\.|==)[^\s[\](){}<>|&;:"=~@])+/.exec(s);
  let name = id ? id[0] : "", rest = s.slice(name.length);
  if (!shapeAt(rest) || !name) {                        // no shape right after: more words of the name, up to a link
    const more = /^(?:(?!\s*(?:&|:|;|[<xo]?(?:--|==|-\.)|~~~|[-=]>))[^[({>|&])+/.exec(rest);
    if (more && more[0].trim()) { name += more[0]; rest = rest.slice(more[0].length); }
  }
  name = name.trim();
  if (!name && !shapeAt(rest)) return null;
  const odd = name && (!/^[^\s"'`]+$/.test(name) || /^end$/i.test(name));
  const key = odd ? (ids.has(name) ? ids.get(name) : (ids.set(name, `${slug(name)}_${ids.size + 1}`), ids.get(name)))
    : name || `n_${ids.size + 1}`;
  if (!name) ids.set(`${key}`, key);
  const shape = shapeAt(rest);
  let text = key;
  if (shape) { text += `${shape.open}${quoted(shape.label)}${shape.close}`; rest = shape.rest; }
  else if (odd) text += `[${quoted(name)}]`;
  const cls = /^:::[\w-]+/.exec(rest);
  if (cls) { text += cls[0]; rest = rest.slice(cls[0].length); }
  return {text, rest};
}
function shapeAt(s) {
  for (const [open, shut] of SHAPES) {
    if (!s.startsWith(open)) continue;
    // the bracket that ends it: the first one something may follow, so the ones inside the label stay in the label
    for (let i = s.indexOf(shut, open.length); i >= 0; i = s.indexOf(shut, i + 1)) {
      const rest = s.slice(i + shut.length);
      if (i > open.length && AFTER.test(rest) && even(s.slice(open.length, i))) return {open, close: shut, label: s.slice(open.length, i), rest};
    }
  }
  return null;
}
const even = (s) => (s.match(/"/g) || []).length % 2 === 0;
