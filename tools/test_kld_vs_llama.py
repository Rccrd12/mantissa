"""kld_vs_llama tests (no GPU, no model): the kept positions are the engine's, the scores against a direct computation,
a dump's header is checked, and the engine's command drops the server's and the drafters' flags.
Run: python -m unittest discover -s tools -p test_kld_vs_llama.py"""
import contextlib
import io
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from the repo root too

import numpy as np

import kld_vs_llama as K


def row_count(total, stride):   # strata/program/logits_selection.hpp
    return (total - 1) // stride + 1 + ((total - 1) % stride != 0) if total > 0 and stride > 0 else 0


class Positions(unittest.TestCase):
    def test_as_the_engine(self):
        for n in (1, 2, 5, 8, 9, 4096, 8192, 32768):
            for every in (1, 3, 4, 16):
                p = K.kept_positions(n, every)
                self.assertEqual(len(p), row_count(n, every), (n, every))
                self.assertEqual(p[0], 0)
                self.assertEqual(p[-1], n - 1)


class Scores(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(1)
        self.pos = K.kept_positions(160, 4)            # 41 rows: 0, 4, ..., 156 and 159
        self.a = r.standard_normal((41, 50)).astype(np.float32) * 3
        self.b = (self.a + r.standard_normal((41, 50)).astype(np.float32) * 0.3).astype(np.float32)
        self.ids = list(r.integers(0, 50, 160))

    def test_same_is_zero(self):
        s = K.score_pair(self.a, self.a, self.pos, self.ids, chunk=7)
        self.assertLess(s["kld"].max(), 1e-12)
        self.assertTrue(s["top1"].all() and s["top5"].all())
        m = K.summarize(s)
        self.assertAlmostEqual(m["ln_ppl_ratio"], 0.0, places=12)

    def test_against_direct(self):
        s = K.score_pair(self.a, self.b, self.pos, self.ids, chunk=7)
        for r in (0, 13, 39, 40):
            pa = np.exp(self.a[r].astype(np.float64)); pa /= pa.sum()
            pb = np.exp(self.b[r].astype(np.float64)); pb /= pb.sum()
            self.assertAlmostEqual(s["kld"][r], float((pa * np.log(pa / pb)).sum()), places=10)
            self.assertEqual(bool(s["top1"][r]), int(pa.argmax()) == int(pb.argmax()))
            if self.pos[r] + 1 >= 160:
                continue
            t = self.ids[self.pos[r] + 1]
            self.assertAlmostEqual(s["lpb"][r], math.log(pb[t]), places=10)
        self.assertTrue(math.isnan(s["lpa"][-1]))      # (the last position has no next token in the text)
        m = K.summarize(s)
        self.assertEqual(m["n"], 41)
        ppl = lambda lp: math.exp(-np.nanmean(lp))
        self.assertAlmostEqual(m["ppl_b"] / m["ppl_a"], math.exp(m["ln_ppl_ratio"]), places=9)
        self.assertAlmostEqual(m["ppl_a"], ppl(s["lpa"]), places=6)

    def test_padded_vocabulary(self):
        wide = np.concatenate([self.b, np.full((41, 6), -1e30, np.float32)], axis=1)
        s = K.score_pair(self.a, wide, self.pos, self.ids)
        t = K.score_pair(self.a, self.b, self.pos, self.ids)
        np.testing.assert_allclose(s["kld"], t["kld"], atol=1e-12)
        self.assertLess(s["extra"].max(), 1e-12)


class Dumps(unittest.TestCase):
    def test_header_checked(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.bin"
            p.write_bytes(struct.pack("<ii", 5, 3) + np.arange(15, dtype=np.float32).tobytes())
            nv, rows = K.read_dump(p)
            self.assertEqual((nv, rows.shape, float(rows[2, 4])), (5, (3, 5), 14.0))
            del rows
            p.write_bytes(struct.pack("<ii", 5, 3) + np.arange(14, dtype=np.float32).tobytes())   # cut short
            with self.assertRaises(ValueError):
                K.read_dump(p)


class Commands(unittest.TestCase):
    def test_mantissa(self):
        cfg = {"exe": "mantissa.exe", "args": ["--pack", "P", "--native", "G", "--spec", "8", "--prefill", "2048",
                                               "--kv", "int8", "--kv-resident", "20480", "--mtp", "M", "--spec-min-p",
                                               "0.3", "--dflash2", "D", "--draft-switch", "--vision", "--max-context",
                                               "65536", "--expert-cache", "auto"]}
        c = K.mantissa_cmd(cfg, Path("ids.txt"), Path("out.bin"), 32768, 16, 30720)
        for gone in ("--mtp", "M", "--dflash2", "D", "--draft-switch", "--vision", "--kv-resident", "int8", "65536"):
            self.assertNotIn(gone, c)
        flag = lambda f: c[c.index(f) + 1]
        self.assertEqual((flag("--kv"), flag("--kv-streaming"), flag("--max-new"), flag("--logits-stride"),
                          flag("--prefill-until"), flag("--spec"), flag("--prefill")),
                         ("q4_0", "off", "1", "16", "30720", "8", "2048"))
        self.assertGreaterEqual(int(flag("--max-context")), 32768 + 1)
        self.assertEqual(c.count("--kv"), 1)

    def test_f16_engines(self):
        cfg = {"exe": r"C:\M\build\mantissa-nemochonk.exe", "args": ["--model", "G", "--max-context", "65536", "--mtp", "M", "--vision"]}
        self.assertTrue(K.f16_engine(cfg))
        self.assertFalse(K.f16_engine({"exe": r"C:\mantissa-gemma4\mantissa.exe"}))
        self.assertEqual(K.mantissa_cmd(cfg, Path("i.txt"), Path("o.bin"), 8192, 4, 4096)[1:],
                         ["--model", "G", "--max-context", "9216", "--tokens", "@i.txt", "--dump-logits", "o.bin",
                          "--logits-stride", "4", "--prefill-until", "4096"])
        c = K.llama_cmd(Path("d"), Path("m"), Path("i"), Path("o"), 8192, 4, "f16", gpu=True, cache=(2048, 0.95))
        self.assertEqual(c[c.index("--moe-cache-mib") + 1:c.index("--moe-cache-mib") + 4], ["2048", "--moe-cache-cpu-share", "0.95"])

    def test_also(self):
        with tempfile.TemporaryDirectory() as d:
            c = Path(d) / "gyro.json"
            c.write_text('{"exe": "mantissa.exe", "args": ["--native", "G"]}', encoding="utf-8")
            base = ["--gguf", "g", "--dump", "d", "--out", d, "--config", str(c), "--also", f"gyro:{c}"]
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                K.main(base)                         # (needs a better quant to compare with)
            (Path(d) / "stats").mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(K.main(base + ["--hq-gguf", "h", "--report-only"]), 0)
            self.assertEqual(list(K.ALSO), ["gyro"])

    def test_llama(self):
        c = K.llama_cmd(Path("d"), Path("m.gguf"), Path("ids.txt"), Path("o.bin"), 8192, 4, "q4_0", gpu=True)
        flag = lambda f: c[c.index(f) + 1]
        self.assertEqual((flag("--ctk"), flag("--ctv"), flag("--fa"), flag("--keep-every")), ("q4_0", "q4_0", "on", "4"))
        self.assertIn("--header", c)
        self.assertEqual(c[-1], "@ids.txt")


if __name__ == "__main__":
    unittest.main()


class Arms(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(K.parse_arm("tail:MANTISSA_FAST_ROUTING=tail"), ("tail", {"MANTISSA_FAST_ROUTING": "tail"}))
        self.assertEqual(K.parse_arm("t3:MANTISSA_FAST_ROUTING=tail,w=0.03,renorm=0,MANTISSA_LAYER_STATS=1"),
                         ("t3", {"MANTISSA_FAST_ROUTING": "tail,w=0.03,renorm=0", "MANTISSA_LAYER_STATS": "1"}))
        name, env = K.parse_arm("cross:MANTISSA_ADAPT_CROSS=1,MANTISSA_LAYER_STATS=1")
        self.assertEqual((name, env), ("cross", {"MANTISSA_ADAPT_CROSS": "1", "MANTISSA_LAYER_STATS": "1"}))
        for bad in ("tail", "mantissa:X=1", "ref:X=1", "a b:X=1", "x:Y", "x:=1", "x:w=1"):
            with self.assertRaises(ValueError, msg=bad):
                K.parse_arm(bad)
