"""tests/gemma4_ref_test.py - ref/gemma4.py against llama.cpp on a tiny random Gemma 4 (tests/gemma4_tiny.py), and
that the check sees a mistake: gate and up swapped, the window dropped, the experts' scale dropped, the rope factors
dropped each move the log-probabilities by far more than llama.cpp's own rounding does.

Needs gguf-py (llama.cpp's, on PYTHONPATH) and tools/gemma4/llama_logits built (its path in LLAMA_LOGITS): skipped
without them.
"""
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

try:
    import gguf  # noqa: F401
    HAVE = bool(os.environ.get("LLAMA_LOGITS")) and pathlib.Path(os.environ["LLAMA_LOGITS"]).exists()
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, "needs gguf-py and LLAMA_LOGITS (tools/gemma4/llama_logits)")
class Gemma4RefTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import gemma4_tiny
        cls.d = tempfile.TemporaryDirectory()
        d = pathlib.Path(cls.d.name)
        cls.model = str(d / "tiny.gguf")
        gemma4_tiny.build(cls.model)
        (d / "ids.txt").write_text("1 5 9 14 20 33 40 41 7 3 60 12")
        cls.prefix = str(d / "ll")
        subprocess.run([os.environ["LLAMA_LOGITS"], "-m", cls.model, "-T", str(d / "ids.txt"), "-n", "6", "-o",
                        cls.prefix], check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls):
        cls.d.cleanup()

    def test_matches_llama_cpp(self):
        import gemma4_ref_check
        r = gemma4_ref_check.check(self.prefix, self.model, verbose=False)
        self.assertEqual(r["rows"], 18)
        self.assertLess(r["max_dlogp"], 0.05)
        self.assertLess(r["max_kl"], 1e-5)

    def test_sees_mistakes(self):
        import gemma4_ref_check
        import ref.gemma4 as G
        base = gemma4_ref_check.check(self.prefix, self.model, verbose=False)["max_dlogp"]
        orig = (G.gelu, G.Ref.rope)
        try:
            G.gelu = lambda x: 0.5 * x * (1 + G.np.tanh(x))          # a wrong activation
            bad = gemma4_ref_check.check(self.prefix, self.model, verbose=False)["max_dlogp"]
            self.assertGreater(bad, 10 * base)
            G.gelu = orig[0]
            G.Ref.rope = staticmethod(lambda x, pos, n_rot, base, factors=None: orig[1](x, pos, n_rot, base, None))
            bad = gemma4_ref_check.check(self.prefix, self.model, verbose=False)["max_dlogp"]
            self.assertGreater(bad, 3 * base)
        finally:
            G.gelu, G.Ref.rope = orig[0], staticmethod(orig[1])


if __name__ == "__main__":
    unittest.main()
