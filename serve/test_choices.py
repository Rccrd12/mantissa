"""serve/test_choices.py - the questions with options an answer ends on (serve/web/choices-core.js), in Node: the block
read, the option chosen by a click or read in the user's words, what the model is sent (skipped without Node)."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
RUN = """
const c = await import(process.argv[1]);
const ask = (body, title = "") => "Before I start.\\n\\n```mantissa-ask" + title + "\\n" + body + "\\n```";
const STYLE = "? Which style?\\n+ Modern: airy\\n- Classic: warm\\n- Rustic", LANGS = "? Which language?\\n- Italian\\n- Both";
const you = (text, more) => ({role: "user", text, ...more}), it = (text, more) => ({role: "assistant", text, ...more});
const state = (...ms) => { const {picks, sent, open} = c.choiceState(ms, ms[1]) || {}; return {picks, sent, open}; };
const one = [you("Make a site"), it(ask(STYLE))], two = [you("Make a site"), it(ask(STYLE + "\\n" + LANGS))];
console.log(JSON.stringify({
  note: c.ASK_NOTE,
  example: c.questionsOf(it(c.ASK_NOTE)),
  plain: c.parseAsk(STYLE),
  loose: c.parseAsk("1. **React** - the most used\\n2) B. Vue (consigliato)\\n  small and quick", "Which `library`?"),
  many: c.parseAsk("? One?\\n+ a\\n+ b\\n- c\\nPick one!"),
  dashed: c.parseAsk("? Which place?\\n+ A trattoria\\n- You choose\\n\\n- What should it have?\\n+ The menu\\n- Bookings"),
  short: c.parseAsk("? One?\\n- only this"),
  begun: c.parseAsk("? One?\\n- a\\n-", "", true),
  four: c.parseAsk([1, 2, 3, 4].map((n) => `? Q${n}\\n- a\\n- b`).join("\\n")).length,
  waiting: state(...one),
  clicked: state(...one, you("Which style?\\nB. Classic", {picks: [1]}), it("[choice: A]\\n\\nClassic it is.")),
  words: state(...one, you("the rustic one"), it("[choice: C]\\n\\nOk.")),
  bold: state(...one, you("b"), it("**[choice: b]**\\n\\nOk.")),
  out: state(...one, you("I don't like B"), it("Then modern or rustic?")),
  none: state(...one, you("blue"), it("[choice: none]\\n\\nBlue it is.")),
  dash: state(...one, you("all black"), it("[choice: -]\\n\\nBlack it is.")),
  inline: state(...one, you("the warm one"), it("[choice: B] Classic it is.")),
  wrong: state(...one, you("F"), it("[choice: F]\\n\\nOk.")),
  later: state(...one, you("no, rustic"), it("[choice: B]"), you("no, C"), it("[choice: C]")),
  asked: state(...one, you("hm"), it(ask(LANGS))),
  mixed: state(...two, you("both languages"), it("[choice: -, B]\\nOk.")),
  numbered: state(...two, you("both languages"), it("[choice: 2B]\\nOk.")),
  single: state({...two[0]}, two[1], you("modern"), it("[choice: A]\\nOk."), you("both"), it("[choice: B]\\nOk.")),
  part: state(two[0], {...two[1], picks: [2, null]}),
  shown: c.shownText("[choice: B]\\n\\nClassic it is, see [1]."),
  cut: ["[choice: -, A] Then modern.", "[choice: B](x) is a link", "[choice of words] matters"].map((t) => c.shownText(t)),
  hidden: ["[", "[cho", "[choice: B", "Ok.\\n[choice"].map((t) => c.shownText(t, true)),
  kept: ["[link", "[1] a", "[choice words](x)"].map((t) => c.shownText(t, true)),
  sentText: c.picksText(c.parseAsk(STYLE + "\\n" + LANGS), [0, 1]),
  about: c.typedAnswer([two[0], {...two[1], picks: [2, null]}]),
  answered: c.typedAnswer([...one, you("Which style?\\nB. Classic", {picks: [1]}), it("Ok.")]),
  old: c.typedAnswer([...one, you("x"), it("y"), you("x"), it("y")]),
  quiet: [c.isQuiet([...one, you("B", {picks: [1]})], 2), c.isQuiet([...one, you("B")], 2),
          c.isQuiet([...one, you("x"), it("y"), you("B", {picks: [1]})], 4), c.isQuiet([...one, you("x", {picks: [1], about: "(…)"})], 2)],
}));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class Choices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r = subprocess.run(["node", "--input-type=module", "-e", RUN, (WEB / "choices-core.js").as_uri()],
                           capture_output=True, text=True, encoding="utf-8", timeout=60)
        if r.returncode:
            raise AssertionError(r.stderr)
        cls.out = json.loads(r.stdout)

    def picks(self, name):
        return self.out[name]["picks"]

    def test_the_note_shows_a_block_the_page_reads(self):
        q, = self.out["example"]
        self.assertEqual([o["best"] for o in q["options"]], [True, False, False])
        self.assertIn("[choice: B]", self.out["note"])

    def test_the_block(self):
        self.assertEqual(self.out["plain"], [{"q": "Which style?", "options": [
            {"label": "Modern", "note": "airy", "best": True}, {"label": "Classic", "note": "warm", "best": False},
            {"label": "Rustic", "note": "", "best": False}]}])
        self.assertEqual(self.out["loose"], [{"q": "Which `library`?", "options": [
            {"label": "React", "note": "the most used", "best": False},
            {"label": "Vue", "note": "small and quick", "best": True}]}])   # (a letter of the model's own goes)
        many, = self.out["many"]
        self.assertFalse(any(o["best"] for o in many["options"]), "all recommended is none")
        self.assertEqual([(q["q"], len(q["options"])) for q in self.out["dashed"]], [("Which place?", 2), ("What should it have?", 2)])
        self.assertEqual(self.out["short"], [], "one option is no question")
        self.assertEqual([o["label"] for o in self.out["begun"][0]["options"]], ["a"])
        self.assertEqual(self.out["four"], 3)

    def test_a_click(self):
        self.assertEqual(self.out["waiting"], {"picks": [None], "sent": [False], "open": True})
        self.assertEqual(self.out["clicked"], {"picks": [1], "sent": [True], "open": False})    # (the model's line changes nothing)
        self.assertEqual(self.out["part"], {"picks": [2, None], "sent": [False, False], "open": True})
        self.assertEqual(self.out["sentText"], "Which style?\nA. Modern\n\nWhich language?\nB. Both")
        self.assertEqual(self.out["quiet"], [True, False, False, False])

    def test_an_answer_in_words(self):
        self.assertEqual([self.picks(n) for n in ("words", "bold", "later", "inline")], [[2], [1], [2], [1]])
        for name in ("out", "none", "dash", "wrong"):
            self.assertEqual(self.out[name], {"picks": [None], "sent": [False], "open": True}, name)
        self.assertFalse(self.out["asked"]["open"], "another question took its place")
        self.assertEqual((self.picks("mixed"), self.picks("numbered"), self.picks("single")), ([None, 1], [None, 1], [0, 1]))

    def test_the_line_is_never_shown(self):
        self.assertEqual(self.out["shown"].strip(), "Classic it is, see [1].")
        self.assertEqual(self.out["hidden"], ["", "", "", "Ok.\n"])
        self.assertEqual(self.out["cut"], ["Then modern.", "[choice: B](x) is a link", "[choice of words] matters"])
        self.assertEqual(self.out["kept"], ["[link", "[1] a", "[choice words](x)"])

    def test_what_the_model_reads_with_a_typed_message(self):
        about = self.out["about"]
        self.assertEqual(about["picks"], [2, None])
        for words in ("1. Which style? (chosen: C = Rustic)", "2. Which language? A = Italian, B = Both", "or - when it picks none"):
            self.assertIn(words, about["about"])
        self.assertIsNone(self.out["answered"])
        self.assertIsNone(self.out["old"], "a question left behind is not brought up for ever")


if __name__ == "__main__":
    unittest.main()
