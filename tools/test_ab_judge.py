"""bench/ab_judge.py: when a speed change is a gain, on made-up runs and on pairs measured on an RTX 5070 Laptop (no engine)."""
import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import ab_judge as J  # noqa: E402


def rounds(pairs, base=100.0, measure="gen_tps", lower=False):
    """{text: [change of each pair, %]} as the rounds of the arms a and b, the first arm changing at every round."""
    out = {}
    for text, v in pairs.items():
        for i, c in enumerate(v):
            r = out.setdefault(i + 1, {"a": {}, "b": {}})
            r["a"][text] = {measure: base, "at": 2 * i + i % 2}
            r["b"][text] = {measure: base * (1 + (-c if lower else c) / 100), "at": 2 * i + 1 - i % 2}
    return out


def verdict(pairs, goal=(), **k):
    return J.judge(rounds(pairs), "a", "b", list(goal), **k)["verdict"]


class RuleTest(unittest.TestCase):
    def test_allowed(self):
        # the published one-sided 5% critical values of Wilcoxon's signed ranks
        self.assertEqual([J.allowed(n) for n in (4, 5, 6, 7, 8, 10, 12, 20)], [-1, 0, 2, 3, 5, 10, 17, 60])

    def test_five_pairs_all_must_gain(self):
        self.assertEqual(verdict({"x": [3, 5, 2, 4, 6]}), "gain")
        self.assertEqual(verdict({"x": [3, 5, -0.1, 4, 6]}), "can't tell")
        self.assertEqual(verdict({"x": [3, 5, 2, 4]}), "can't tell")          # (four are too few)

    def test_more_pairs_forgive_a_small_loss(self):
        self.assertEqual(verdict({"x": [6, 5, -1, 4, 6, 7, 3, 5]}), "gain")
        self.assertEqual(verdict({"x": [6, 5, -9, 4, -8, 7, 3, -5]}), "can't tell")

    def test_no_gain_and_worse(self):
        self.assertEqual(verdict({"x": [0.2, -0.3, 0.1, 0.4, -0.2, 0.3]}), "no gain")
        self.assertEqual(verdict({"x": [-3, -5, -2, -4, -6]}), "worse")

    def test_the_rest_is_protected(self):
        goal = [9, 8, 10, 9, 11]
        self.assertEqual(verdict({"x": goal, "y": [0.5, -0.4, 0.2, -0.3, 0.1]}, ["x"]), "gain")
        self.assertEqual(verdict({"x": goal, "y": [-4, -3, -5, -2, -6]}, ["x"]), "worse")
        noisy = J.judge(rounds({"x": goal, "y": [6, -7, 3, -4, 1]}), "a", "b", ["x"])
        self.assertEqual(noisy["verdict"], "gain")
        self.assertIn("Not ruled out by these pairs: y, gen_tps, down to -7.0%", J.show(noisy))

    def test_lower_is_better(self):
        r = rounds({"x": [3, 5, 2, 4, 6]}, measure="ms_round", lower=True)
        self.assertEqual(J.judge(r, "a", "b", [], "ms_round")["verdict"], "gain")
        self.assertEqual([J.lower_is_better(m) for m in ("ms_round", "prompt_ms", "load_s", "gen_tps", "ram_low_gb")],
                         [True, True, True, False, False])

    def test_a_version_that_stops_is_never_a_gain(self):
        r = rounds({"x": [9, 8, 10, 9, 11, 10]})
        del r[3]["b"]
        j = J.judge(r, "a", "b", [])
        self.assertEqual(j["verdict"], "can't tell")
        self.assertIn("round 3", J.show(j))

    def test_always_first(self):
        r = rounds({"x": [9, 8, 10, 9, 11, 10]})
        for x in r.values():
            x["a"]["x"]["at"], x["b"]["x"]["at"] = 0, 1
        self.assertIn("a went first in 6 rounds of 6", J.show(J.judge(r, "a", "b", [])))
        self.assertNotIn("went first", J.show(J.judge(rounds({"x": [9, 8, 10, 9, 11, 10]}), "a", "b", [])))

    def test_noise_alone(self):
        """Two equal versions, at the laptop's noise: taken for a gain about as often as RISK says."""
        rng = random.Random(3)
        for n in (5, 12):
            won = sum(verdict({"x": [rng.gauss(0, 8.7) for _ in range(n)]}, min_gain=0) == "gain" for _ in range(1500))
            self.assertLess(won / 1500, 0.07)


class LaptopTest(unittest.TestCase):
    """Pairs measured on 26-29 December 2026, Qwen4-35B-A3B GSQ-RCO IQ3_XXS and Gyro-M-fast."""

    def test_pr239(self):                            # (closed: no gain; one of its texts alone looked 2% faster)
        self.assertEqual(verdict({"prose": [12.4, 0.9, -5.3], "code": [3.0, -22.3, -2.9], "json": [5.5, -15.1, -9.8],
                                  "chat": [-3.4, -1.3, 1.3]}), "can't tell")

    def test_engine_of_2_2_0(self):                  # (ms a round, five pairs)
        r = rounds({"prose": [11.5, 16.7, 15.1, 14.1, 14.3], "code": [12.1, 11.5, 11.0, 7.4, 7.7]}, measure="ms_round", lower=True)
        j = J.judge(r, "a", "b", [], "ms_round")
        self.assertEqual(j["verdict"], "gain")
        self.assertGreater(j["goal"]["low"], 10)

    def test_another_drafter(self):                  # (rewrites, four pairs: one of +24% carries the average)
        self.assertEqual(verdict({"file": [-12.4, -6.9, -2.2, -9.8], "document": [-12.4, 1.5, 24.0, 4.4]}), "can't tell")


class FilesTest(unittest.TestCase):
    def run_main(self, *args):
        out, sys.argv = io.StringIO(), ["ab_judge.py", *map(str, args)]
        with contextlib.redirect_stdout(out):
            rc = J.main()
        return rc, out.getvalue()

    def test_jsonl_and_history(self):
        with tempfile.TemporaryDirectory() as d:
            f, h = Path(d) / "runs.jsonl", Path(d) / "gains.jsonl"
            rows = [{"round": 0, "arm": "main", "prompt": "code", "gen_tps": 1.0}, {"round": 2, "arm": "main", "error": "stopped"},
                    {"round": 1, "arm": "third", "prompt": "code", "gen_tps": 5.0}]
            for i in range(1, 7):
                for arm in ("main", "pr") if i % 2 else ("pr", "main"):
                    for text, gain in (("rewrite", 0.08), ("prose", 0.0)):
                        rows.append({"round": i, "arm": arm, "prompt": text, "gen_tps": (100 + i) * (1 + gain * (arm == "pr")),
                                     "prompt_ms": 200.0, "ram_low_gb": 5.0})
            f.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            args = (f, "--base", "main", "--new", "pr", "--goal", "rewrite", "--history", h, "--name", "PR 272", "--note", "IQ3_XXS")
            rc, out = self.run_main(*args)
            self.assertEqual(rc, 0)
            self.assertIn("GAIN: +8.0%, at least +8.0%", out)
            self.assertIn("| all texts | prompt_ms | +0.0%", out)
            self.assertIn("gain number 1", out)
            self.assertIn("nothing added", self.run_main(*args)[1])
            self.assertEqual(len(h.read_text(encoding="utf-8").splitlines()), 1)
            self.assertIn("| PR 272 | rewrite, gen_tps | +8.0% |", self.run_main("--history", h)[1])
            rc, out = self.run_main(f, "--base", "pr", "--new", "main", "--goal", "rewrite", "--history", h, "--name", "back")
            self.assertEqual(rc, 1)
            self.assertIn("WORSE", out)
            self.assertEqual(len(h.read_text(encoding="utf-8").splitlines()), 1)

    def test_ab_engine_files(self):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i in range(10):
                p = Path(d) / f"r{i}.json"
                v = 80.0 + i // 2 + 4 * (i % 2)
                p.write_text(json.dumps({"answers": [{"prompt": "q", "tokens": [1], "decode_tps": v}] * 2,
                                         "long": [{"length": 2535, "tokens": [1], "decode_tps": v, "prompt_tps": 1000.0}]}))
                paths.append(p)
            rc, out = self.run_main(*paths)
        self.assertEqual(rc, 0)
        self.assertIn("B against A, 5 pairs", out)

    def test_plan(self):
        self.assertIn("about 32 pairs", self.run_main("--plan", "4")[1])
        self.assertIn("about 21 pairs", self.run_main("--plan", "4", "--noise", "7")[1])


if __name__ == "__main__":
    unittest.main()
