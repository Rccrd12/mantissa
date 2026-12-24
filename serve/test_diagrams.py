"""serve/test_diagrams.py - the diagrams of the answers: a model's Mermaid mended (serve/web/diagram-fix.js) and drawn by
the library the page carries (serve/web/mermaid-13.0.0.js), in Node as the page's worker does (skipped without Node)."""
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "serve" / "web"

# what small models write that Mermaid refuses, or draws with words missing -> the texts that must be in the drawing
MENDED = {
    "brackets in a label": ("flowchart TD\n  A[Login (email)] --> B(User (admin))", ["Login (email)", "User (admin)"]),
    "quotes in a label": ('flowchart TD\n  A[Say "hi"] --> B[Print("x")]', ["Say &quot;hi&quot;", "Print(&quot;x&quot;)"]),
    "brackets on an arrow": ("flowchart TD\n  A -->|Yes (200)| B\n  A -- No (404) --> C", ["Yes (200)", "No (404)"]),
    "an arrow closed twice": ("flowchart TD\n  A -->|Yes|> B[Ok]", ["Yes", "Ok"]),
    "end as a node": ("flowchart TD\n  A[Start] --> end\n  B --> end", ["Start", "end"]),
    "a path": ("flowchart TD\n  A[/api/login] --> B[(DB (main))]", ["/api/login", "DB (main)"]),
    "a name of two words": ("flowchart TD\n  First step --> B\n  B --> First step", ["First step", "B"]),
    "a thin arrow and a label after it": ("flowchart LR\n  A -> B\n  A --> C : maybe", ["A", "B", "C", "maybe"]),
    "a label closed by the wrong bracket": ('flowchart TD\n  A["One"} --> B["Two (2)"]}\n  B -->|"no"| C{"Three?"]\n  C --> D(["Four"',
                                           ["One", "Two (2)", "Three?", "Four"]),
    "a subgraph with brackets, left open": ("flowchart TD\n  subgraph Server (backend)\n    A --> B", ["Server (backend)", "A"]),
    "no first line": ("A[One] --> B[Two]", ["One", "Two"]),
    "a semicolon in a message": ("sequenceDiagram\n  A->>B: hello; how are you?\n  loop every day\n  B-->>A: fine",
                                 ["hello; how are you?", "fine"]),
    "a participant named the other way": ('sequenceDiagram\n  participant "Web server" as W\n  W->>end: hi', ["Web server", "End", "hi"]),
    "an activation never opened": ("sequenceDiagram\n  A->>B: hi\n  deactivate B", ["hi"]),
    "a pie with % and no quotes": ("pie\n  title Costs\n  Home (rent) : 40,5%\n  Food: 60%", ["Costs", "Home (rent)", "Food"]),
    "states of two words": ("stateDiagram-v2\n  [*] --> Not started\n  Not started --> Done : go", ["Not started", "Done", "go"]),
    "a relation's words": ("erDiagram\n  CUSTOMER ||--o{ ORDER : can place\n  BIG SHOP ||--|{ ORDER",
                           ["can place", "BIG SHOP"]),
    "a table's columns": ('erDiagram\n  ITEM {\n    int id PK FK\n    intAmount "in stock"\n    decimal(10, 2) price\n    colour\n  }',
                          ["id", "Amount", "in stock", "price", "colour"]),
    "brackets in a mind map": ("mindmap\n  root((The sun (a star)))\n    Energy (fusion)\n  Planets", ["The sun (a star)", "Energy (fusion)", "Planets"]),
    "a gantt task after a name": ("gantt\n  dateFormat YYYY-MM-DD\n  section A\n  Phase one: 2026-01-01, 5d\n  Phase two: after Phase one, 5d",
                                  ["Phase one", "Phase two", "2026-01-01"]),
}
# and what must stay as it is: right already
RIGHT = {
    "flowchart": 'flowchart TD\n  A["Login (email)"] --> B{"ok?"}\n  B -->|"yes"| C([Fine])\n  B -.-> D[(DB)]',
    "sequence": "sequenceDiagram\n  participant A as Alice\n  A->>+B: hi\n  B-->>-A: hello",
    "class": "classDiagram\n  Animal <|-- Dog\n  class Dog {\n    +bark() void\n  }",
    "state": "stateDiagram-v2\n  [*] --> Still\n  Still --> [*]",
    "pie": 'pie title Pets\n  "Dogs" : 386\n  "Cats" : 85',
}

RUN = """
import fs from "node:fs"; import vm from "node:vm";
const web = process.argv[2], {asked} = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const {tidy, repair} = await import(web + "/diagram-fix.js");
vm.runInThisContext(fs.readFileSync(new URL(web + "/mermaid-13.0.0.js"), "utf8"));
mermaid.initialize({startOnLoad: false, securityLevel: "strict", htmlLabels: false});
const out = {};
for (const [name, code] of Object.entries(asked)) {
  let text = tidy(code), svg = null, err = null;
  for (let k = 0; k < 6 && !svg; k++) {
    try { svg = (await mermaid.render("d", text)).svg; } catch (e) {
      err = e.message;
      const next = repair(text, e, k);
      if (next === null) break;
      text = next;
    }
  }
  out[name] = {text, svg, err};
}
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class Diagrams(unittest.TestCase):
    def draw(self, asked):
        with tempfile.TemporaryDirectory() as d:
            run, data = Path(d) / "run.mjs", Path(d) / "asked.json"
            run.write_text(RUN, encoding="utf-8")
            data.write_text(json.dumps({"asked": asked}), encoding="utf-8")
            r = subprocess.run(["node", str(run), WEB.resolve().as_uri(), str(data)], capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_the_usual_mistakes_are_mended(self):
        got = self.draw({k: v[0] for k, v in MENDED.items()})
        for name, (_, words) in MENDED.items():
            with self.subTest(name):
                svg = got[name]["svg"]
                self.assertTrue(svg, got[name]["err"])
                # (a long label goes on two lines: the words, whatever is between them)
                said = " ".join(re.sub(r"<[^>]+>", " ", svg).split())
                for w in words:
                    self.assertIn(w, said)

    def test_a_right_diagram_is_not_touched(self):
        got = self.draw(RIGHT)
        for name, code in RIGHT.items():
            with self.subTest(name):
                self.assertEqual(got[name]["text"], code)
                self.assertTrue(got[name]["svg"], got[name]["err"])

    def test_colours_are_the_apps(self):
        """A theme in the diagram goes; a node's own colour stays, with a text that reads on it."""
        got = self.draw({"theme": "%%{init: {'theme':'forest'}}%%\nflowchart TD\n  A-->B",
                         "front": "---\ntitle: Plan\nconfig:\n  theme: forest\n---\nflowchart TD\n  A-->B",
                         "fill": "flowchart TD\n  A-->B\n  style A fill:#ff9,stroke:#333\n  classDef dark fill:#123"})
        self.assertEqual(got["theme"]["text"], "flowchart TD\n  A-->B")
        self.assertEqual(got["front"]["text"], "---\ntitle: Plan\n---\nflowchart TD\n  A-->B")
        self.assertIn("style A fill:#ff9,stroke:#333,color:#141414", got["fill"]["text"])
        self.assertIn("classDef dark fill:#123,color:#ffffff", got["fill"]["text"])

    def test_what_is_no_diagram_stays_code(self):
        got = self.draw({"prose": "Here is the diagram you asked for", "cut": "flowchart TD\n  A[Uno --> B ((\n"})
        for name in got:
            self.assertIsNone(got[name]["svg"], name)

    def test_a_script_in_a_label_is_text(self):
        got = self.draw({"x": 'flowchart TD\n  A["<img src=x onerror=alert(1)>"] --> B[<script>alert(1)</script>]\n  click A "javascript:alert(1)"'})
        svg = got["x"]["svg"] or ""
        self.assertNotRegex(svg, r"<script|<img|javascript:")


class Page(unittest.TestCase):
    def test_the_drawing_runs_off_the_page(self):
        """The library is the page's own copy, read by the worker alone, and its drawing is shown as a picture: nothing a
        model writes in a diagram runs in the chat."""
        worker = (WEB / "diagram-worker.js").read_text(encoding="utf-8")
        page = (WEB / "diagram.js").read_text(encoding="utf-8")
        self.assertIn('import "./mermaid-13.0.0.js"', worker)
        self.assertIn('securityLevel: "strict"', worker)
        self.assertIn("data:image/svg+xml", page)
        for f in WEB.glob("*.js"):
            if f.name not in ("diagram-worker.js", "mermaid-13.0.0.js"):
                self.assertNotRegex(f.read_text(encoding="utf-8"), r'(?:import|src)[^\n]*mermaid-13', f.name)
        head = (WEB / "mermaid-13.0.0.js").read_text(encoding="utf-8")[:2000]
        self.assertIn("The MIT License (MIT)", head)

    def test_the_model_is_told_with_an_example(self):
        self.assertIn("```mermaid", (WEB / "cards-note.js").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
