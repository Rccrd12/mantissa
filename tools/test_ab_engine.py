"""tools/ab_engine.py's comparison of A/B runs (no engine, no GPU): identical tokens, a difference, and A's own runs."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_engine as AB  # noqa: E402


def run(tps, tokens):
    return {"answers": [{"prompt": q, "tokens": list(tokens[i]), "decode_tps": tps} for i, q in enumerate(AB.PROMPTS)]}


class CompareTest(unittest.TestCase):
    def compare(self, *runs):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, r in enumerate(runs):
                p = Path(d) / f"r{i}.json"
                p.write_text(json.dumps(r))
                paths.append(p)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = AB.compare(paths)
        return rc, out.getvalue()

    def test_first_diff(self):
        self.assertEqual(AB.first_diff([1, 2, 3], [1, 2, 3]), -1)
        self.assertEqual(AB.first_diff([1, 2, 3], [1, 5, 3]), 1)
        self.assertEqual(AB.first_diff([1, 2], [1, 2, 3]), 2)

    def test_identical(self):
        t = [[1, 2, 3]] * len(AB.PROMPTS)
        rc, out = self.compare(run(80.0, t), run(82.0, t), run(80.0, t), run(82.0, t))
        self.assertEqual(rc, 0)
        self.assertIn("identical", out)
        self.assertIn("+2.5%", out)

    def test_different(self):
        a = [[1, 2, 3]] * len(AB.PROMPTS)
        b = [[1, 2, 3]] * (len(AB.PROMPTS) - 1) + [[1, 9, 3]]
        rc, out = self.compare(run(80.0, a), run(80.0, b), run(80.0, a), run(80.0, b))
        self.assertEqual(rc, 1)
        self.assertIn(f"answer {len(AB.PROMPTS)} differs at token 1", out)

    def test_a_disagrees_with_itself(self):
        a = [[1, 2, 3]] * len(AB.PROMPTS)
        a2 = [[1, 2, 4]] * len(AB.PROMPTS)
        rc, out = self.compare(run(80.0, a), run(80.0, a2), run(80.0, a2), run(80.0, a2))
        self.assertEqual(rc, 0)    # (the engine is not deterministic here: a difference says nothing about B)
        self.assertIn("DISAGREE", out)


def long_run(ptps, toks):
    return [{"length": n, "tokens": list(toks), "prompt_tps": t} for n, t in zip((2535, 6668), ptps)]


class LongTest(CompareTest):
    def test_long_prompts(self):
        t = [[1, 2, 3]] * len(AB.PROMPTS)
        runs = []
        for k in range(2):
            a, b = run(80.0, t), run(80.0, t)
            a["long"], b["long"] = long_run((1000.0, 2000.0), [7, 8]), long_run((1100.0, 2100.0), [7, 8])
            runs += [a, b]
        rc, out = self.compare(*runs)
        self.assertEqual(rc, 0)
        self.assertIn("long prompts' answers: A and B identical", out)
        self.assertIn("prompt 2535 tokens: A 1000.0 tok/s", out)
        self.assertIn("+10.0%", out)
        self.assertIn("+5.0%", out)

    def test_long_prompts_differ(self):
        t = [[1, 2, 3]] * len(AB.PROMPTS)
        runs = []
        for k in range(2):
            a, b = run(80.0, t), run(80.0, t)
            a["long"], b["long"] = long_run((1000.0, 2000.0), [7, 8]), long_run((1000.0, 2000.0), [7, 9])
            runs += [a, b]
        rc, out = self.compare(*runs)
        self.assertEqual(rc, 1)
        self.assertIn("answers differ at token 1", out)

    def test_cut(self):
        class Tok:
            def encode(self, s, parse_special=False):
                return [ord(c) for c in s]
        ps = AB.long_prompts(Tok(), "x" * 5000, [300, 1000], "t")
        self.assertEqual([len(ids) for _, ids in ps], [300, 1000])
        self.assertNotEqual(ps[0][1][:40], ps[1][1][:40])   # each opens with a line of its own


if __name__ == "__main__":
    unittest.main()
