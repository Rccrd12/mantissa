"""tools/card_arms.py on a pretend engine: the arms' changes, who is faster, and a setting that breaks the answers."""
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import card_arms as CA  # noqa: E402

# 30 tok/s, 60 with FAST=1; WRONG=1 scores a text badly; CRASH=1 stops at its third request
FAKE = """
import os, sys
on = lambda k: os.environ.get(k) == "1"
print("INFO engine_kind=nemochonk cpu_threads=8", flush=True)
print("READY 1", flush=True)
n = 0
for line in sys.stdin:
    f = line.split()
    if f[0] == "QUIT":
        break
    if f[0] == "PPL":
        print("PPL", 5.0 if on("WRONG") else 1.5, 1, 2, flush=True)
        continue
    n += 1
    if on("CRASH") and n == 3:
        print("out of memory", file=sys.stderr)
        sys.exit(3)
    k = int(f[1])
    for i in range(k):
        print("T", 7 if on("WRONG") and i > 4 else i)
    print("DONE", k, 9, 10.0, k / (60 if on("FAST") else 30) * 1000, "length", 0, 0, 0, flush=True)
"""


class Arms(unittest.TestCase):
    def test_an_arm_is_read(self):
        arm = CA.parse_arm("link draft=dflash2 MANTISSA_LINK=1 --cpu-threads 0")
        self.assertEqual(arm, {"name": "link", "env": {"MANTISSA_LINK": "1"}, "draft": "dflash2", "flags": [("--cpu-threads", "0")]})
        for bad in ("", "A=1", "--x 1", "x --cpu-threads", "x word"):
            with self.assertRaises(ValueError):
                CA.parse_arm(bad)

    def test_the_config_changes_for_the_arm_alone(self):
        cfg = {"exe": "/b/mantissa-nemochonk", "args": ["--model", "m.gguf", "--mtp", "mtp.gguf"], "env": {"NEMO_BATCH": "8192"},
               "installer": {"family": "mistral5"}}
        out = CA.arm_config(cfg, CA.parse_arm("x NEMO_STEP=1 --cpu-threads 4"))
        self.assertEqual(out["args"], ["--model", "m.gguf", "--mtp", "mtp.gguf", "--cpu-threads", "4"])
        self.assertEqual(out["env"], {"NEMO_BATCH": "8192", "NEMO_STEP": "1"})
        self.assertEqual(cfg["env"], {"NEMO_BATCH": "8192"})

    def test_a_perplexity_is_off_past_the_first_arms_own_runs(self):
        run = lambda v: {"answers": [{"tokens": [1], "tok_s": 10.0}], "ppl": v}   # noqa: E731
        arms = [{"name": "today"}, {"name": "same"}, {"name": "worse"}]
        rows = CA.judge(arms, {"today": [run(10.0), run(11.0)], "same": [run(10.9), run(11.6)], "worse": [run(11.7), run(11.8)]})
        self.assertEqual([r["says"].split(":")[0] for r in rows], ["the reference", "no clear difference", "WRONG ANSWERS"])

    def test_a_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "engine.py").write_text(FAKE)
            (d / "c.json").write_text(json.dumps({"exe": sys.executable, "args": [str(d / "engine.py")], "tokenizer": str(d),
                                                  "installer": {"family": "mistral5"}}))
            tok = types.SimpleNamespace(encode=lambda s, parse_special=False: list(range(5000)), decode=lambda ids: str(len(ids)))
            st = types.SimpleNamespace(Tokenizer=types.SimpleNamespace(from_dir=lambda p: tok))
            import mantissa
            import serve.server as SV
            popen = CA.subprocess.Popen
            with patch.dict(sys.modules, {"strata_tokenizer": st}), patch.object(mantissa, "bench_chat", return_value=str), \
                    patch.object(SV, "engine_args", lambda c: []), patch.object(SV, "child_env", lambda c: {**os.environ, **c["env"]}), \
                    patch.object(CA.subprocess, "Popen", lambda cmd, **kw: popen([cmd[0], str(d / "engine.py")], **kw)), \
                    patch("builtins.print"):
                rc = CA.main([str(d / "c.json"), "--out", str(d / "out"), "--rounds", "2", "--max-new", "20", "--arm", "today",
                              "--arm", "quick FAST=1", "--arm", "wrong FAST=1 WRONG=1", "--arm", "stops CRASH=1"])
            self.assertEqual(rc, 1)
            rows = {x.split(" | ")[0][2:]: x for x in (d / "out" / "summary.md").read_text().splitlines() if x.startswith("| ")}
            self.assertIn("the reference", rows["today"])
            self.assertIn("x2.00 (2.00-2.00)", rows["quick"])
            self.assertIn("faster in every round", rows["quick"])
            self.assertIn("WRONG ANSWERS", rows["wrong"])
            self.assertIn("did not run", rows["stops"])
            self.assertIn("out of memory", (d / "out" / "summary.md").read_text())
            self.assertAlmostEqual(json.loads((d / "out" / "runs.json").read_text())["runs"]["quick"][0]["answers"][0]["tok_s"], 60.0)


if __name__ == "__main__":
    unittest.main()
