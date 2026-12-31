"""serve/test_steps.py - what a step of the reasoning is, and the bars that stand for the steps (serve/web/steps.js), in
Node: where one ends, that text arriving a little at a time is cut the same, how many bars (skipped without Node)."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
RUN = """
const s = await import(process.argv[1]);
const A = "The first thing to settle is what counts as an overlap, since the rest follows from it.";
const B = "Sorting by start puts every interval next to the ones it can touch, so one walk is enough.";
const L = `${A} ${B} ${A}`;                 // (past the length a turn needs)
const cut = (r, stops) => { const x = s.cutSteps(r, 0, stops); return [...x.steps.map(([a, b]) => r.slice(a, b)), r.slice(x.from)]; };
// the same text a few characters at a time, carried on from where the last call left
const grown = (r) => {
  const steps = [];
  let from = 0;
  for (let n = 0; n < r.length + 3; n += 3) { const x = s.cutSteps(r.slice(0, n), from); steps.push(...x.steps); from = x.from; }
  return JSON.stringify(steps) === JSON.stringify(s.cutSteps(r).steps);
};
const code = `${A}\\n\\n\\`\\`\\`py\\na = 1\\n\\n\\nWait = 2\\n\\`\\`\\`\\n\\n${B}`, list = `${A}\\n\\n- one\\n\\n- two\\n\\n${B}`;
const wall = `${A} ${B} `.repeat(20).trim(), items = (n) => Array.from({length: n}, (_, i) => ({len: 100 * i}));
console.log(JSON.stringify({
  A, B, L,
  paragraphs: cut(`${A}\\n\\n${B}\\n\\n${A}`),
  short: cut(`${A}\\n\\nOk.\\n\\n${B}`),
  tool: cut(`${A}\\n\\nOk, run it.\\n\\n${B}`, [`${A}\\n\\nOk, run it.`.length]),
  colon: cut(`${A} These are the cases to check, in the order they come up:\\n\\n${B}\\n\\n${A}`),
  list: cut(list), code: cut(code),
  heads: cut(`**Plan**\\n\\n${A}\\n\\n2. **Checks**\\n\\n${B}`),
  turns: cut(`${L} Wait, that is wrong. ${B}`), early: cut(`${A} Wait, that is wrong.`), waiter: cut(`${L} Waiters come next.`),
  italian: cut(`${L} Aspetta, non torna. ${B}`),
  wall: cut(wall).map((x) => x.length), unclosed: cut("```\\n" + `x = 1\\n\\n`.repeat(2000)).map((x) => x.length),
  open: s.cutSteps(`${A}\\n\\n`).steps.length,
  grown: [grown(list), grown(code), grown(wall), grown(`${L} Wait, no. ${L}\\n\\n**B**\\n\\n${L}`)],
  titles: ["## The plan\\nmore", "**Plan the `parser`**", "- Sort them first. Then walk.", "Hmm. Is it sorted? No."].map(s.titleOf),
  bars: [1, 40, 41, 80, 81, 400].map((n) => [s.barsOf(items(n), 40).length, s.barsOf(items(n), 40)[0].n]),
  phone: s.barsOf(items(100), 18).length,
  mean: s.barsOf([{len: 100}, {tool: true}, {len: 300}, {tool: true}], 2),
  alone: s.barsOf([{len: 100}, {tool: true}], 9)[1],
  rise: [0, 300, 1200, 9000].map(s.riseOf),
}));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class Steps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r = subprocess.run(["node", "--input-type=module", "-e", RUN, (WEB / "steps.js").as_uri()],
                           capture_output=True, text=True, encoding="utf-8", timeout=30)
        assert r.returncode == 0, r.stderr
        cls.r = json.loads(r.stdout)
        cls.A, cls.B, cls.L = cls.r["A"], cls.r["B"], cls.r["L"]

    def test_a_blank_line_ends_a_step(self):
        self.assertEqual(self.r["paragraphs"], [self.A, self.B, self.A])
        self.assertEqual(self.r["open"], 0)      # (nothing after it yet: what comes may belong to it)

    def test_a_few_words_open_the_next_one(self):
        self.assertEqual(self.r["short"], [self.A, f"Ok.\n\n{self.B}"])
        self.assertEqual(self.r["tool"], [self.A, "Ok, run it.", self.B])      # (not across a tool call)

    def test_what_belongs_together_stays_together(self):
        self.assertEqual(len(self.r["colon"]), 2)
        self.assertEqual(self.r["list"], [f"{self.A}\n\n- one\n\n- two", self.B])
        self.assertEqual([x.count("```") for x in self.r["code"]], [2, 0])
        self.assertEqual(self.r["heads"], [f"**Plan**\n\n{self.A}", f"2. **Checks**\n\n{self.B}"])

    def test_a_change_of_mind_starts_one(self):
        self.assertEqual(self.r["turns"], [self.L, f"Wait, that is wrong. {self.B}"])
        self.assertEqual(self.r["italian"], [self.L, f"Aspetta, non torna. {self.B}"])
        self.assertEqual([len(self.r[k]) for k in ("early", "waiter")], [1, 1])

    def test_a_wall_of_text_is_cut_at_its_sentences(self):
        self.assertGreater(len(self.r["wall"]), 2)
        self.assertTrue(all(1200 <= n < 1300 for n in self.r["wall"][:-1]), self.r["wall"])
        self.assertTrue(4800 <= max(self.r["unclosed"]) < 4820)      # (14,000 characters of a code block nobody closed)

    def test_the_same_steps_as_it_is_written(self):
        self.assertEqual(self.r["grown"], [True] * 4)

    def test_titles(self):
        self.assertEqual(self.r["titles"], ["The plan", "Plan the parser", "Sort them first.", "Hmm. Is it sorted?"])

    def test_bars_double_what_they_stand_for(self):
        self.assertEqual(self.r["bars"], [[1, 1], [40, 1], [21, 2], [40, 2], [21, 4], [25, 16]])
        self.assertEqual(self.r["phone"], 13)
        self.assertEqual(self.r["mean"], [{"at": 0, "n": 2, "len": 100, "tool": True}, {"at": 2, "n": 2, "len": 300, "tool": True}])
        self.assertEqual(self.r["alone"], {"at": 1, "n": 1, "len": None, "tool": True})
        self.assertEqual(self.r["rise"], [0, .5, 1, 1])


if __name__ == "__main__":
    unittest.main()
