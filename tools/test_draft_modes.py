"""The drafting-modes chart's inputs (no GPU, no model): the bench takes a setup config's args without their drafting,
and the chart takes each mode's median.  Run: python -m unittest discover -s tools -p test_draft_modes.py"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from the repo root too

import dflash2_bench as DB
import draft_modes_chart as DC


class ConfigArgs(unittest.TestCase):
    def test_drafting_left_out(self):
        args = ["--pack", "P", "--native", "G", "--spec", "8", "--prefill", "2048", "--kv", "q4_0", "--mtp", "M",
                "--spec-min-p", "0.3", "--dflash2", "D", "--draft-switch", "--mtp-max-t", "3", "--vision",
                "--max-context", "65536", "--expert-profile", "E"]
        self.assertEqual(DB.config_args(args), ["--pack", "P", "--native", "G", "--prefill", "2048", "--kv", "q4_0",
                                                "--max-context", "65536", "--expert-profile", "E"])


class Chart(unittest.TestCase):
    def test_medians_and_svg(self):
        res = {"auto|code": [{"tps": 80.0}, {"tps": 90.0}, {"tps": 85.0}], "off|code": [{"tps": 40.0}, {"rc": 1}],
               "df|bstruct": [{"tps": 170.0}]}
        med = DC.medians(res)
        self.assertEqual(med, {("auto", "code"): 85.0, ("off", "code"): 40.0, ("df", "bstruct"): 170.0})
        s = DC.svg(med, "footer", "title")
        self.assertTrue(s.startswith("<svg") and s.rstrip().endswith("</svg>"))
        self.assertIn("Auto 85.0", s)        # (the description names every figure)
        self.assertIn("not measured", s)     # (a mode a prompt lacks says so instead of a bar)
        with tempfile.TemporaryDirectory() as d:
            import json
            p = Path(d) / "results.json"
            p.write_text(json.dumps(res))
            DC.main([str(p), "--svg", str(Path(d) / "c.svg"), "--engine", "x", "--date", "y"])
            out = (Path(d) / "c.svg").read_text(encoding="utf-8")
            self.assertIn("measured y", out)
            self.assertIn("Qwen4-35B-A3B GSQ-RCO IQ3_XXS on an 8 GB", out)   # (the quant is in the title)
            with self.assertRaises(SystemExit):                               # (never a tok/s chart without its quant)
                DC.main([str(p), "--svg", str(Path(d) / "c.svg"), "--engine", "x", "--date", "y", "--title", "Qwen4"])


if __name__ == "__main__":
    unittest.main()
