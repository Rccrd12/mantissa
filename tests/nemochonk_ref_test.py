"""tests/nemochonk_ref_test.py - ref/nemochonk.py against llama.cpp on a tiny random Mistral 5 Nano
(tests/nemochonk_tiny.py), and that the check sees a mistake: the activation's clamp dropped and the shortcut router fed from
the mixer's output each move the log-probabilities by far more
than llama.cpp's own rounding does.

Needs gguf-py (llama.cpp's, from a tree with PR 35028: it writes the `nemochonk` architecture) and tools/gemma4/llama_logits
built against that tree (its path in LLAMA_LOGITS): skipped without them.  The indexer case keeps top_k at 4: with a
larger top_k on 12 tokens, two keys whose scores are both exactly 0 (relu) can tie for the last place, and llama.cpp's
top-k breaks the tie differently from numpy's stable sort.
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
    import gguf
    HAVE = (hasattr(gguf.MODEL_ARCH, "NEMOCHONK") and bool(os.environ.get("LLAMA_LOGITS")) and
            pathlib.Path(os.environ["LLAMA_LOGITS"]).exists())
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, "needs gguf-py with nemochonk and LLAMA_LOGITS (tools/gemma4/llama_logits)")
class NemoChonkRefTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import nemochonk_tiny
        cls.d = tempfile.TemporaryDirectory()
        d = pathlib.Path(cls.d.name)
        (d / "ids.txt").write_text("1 5 9 14 20 33 40 41 7 3 60 12")
        cls.cases = {}
        for name, kw in (("full", {}), ("indexer", {"top_k": 4}),
                         ("score", {"seed": 3, "decay_min": 0.0, "bias_space": "score", "w_norm": False})):
            model = str(d / f"{name}.gguf")
            nemochonk_tiny.build(model, **kw)
            prefix = str(d / name)
            subprocess.run([os.environ["LLAMA_LOGITS"], "-m", model, "-T", str(d / "ids.txt"), "-n", "6", "-o", prefix],
                           check=True, capture_output=True)
            cls.cases[name] = (prefix, model)

    @classmethod
    def tearDownClass(cls):
        cls.d.cleanup()

    def test_matches_llama_cpp(self):
        import nemochonk_ref_check
        for name, (prefix, model) in self.cases.items():
            with self.subTest(name):
                r = nemochonk_ref_check.check(prefix, model, verbose=False)
                self.assertEqual(r["rows"], 18)
                self.assertLess(r["max_dlogp"], 0.01)
                self.assertLess(r["max_kl"], 1e-6)
                self.assertEqual(r["top1"], 1.0)

    def test_sees_mistakes(self):
        import nemochonk_ref_check
        import ref.nemochonk as N
        prefix, model = self.cases["full"]
        base = nemochonk_ref_check.check(prefix, model, verbose=False)["max_dlogp"]
        orig_relu2, orig_layer = N.relu2, N.Ref.layer
        try:
            N.relu2 = lambda x: N.np.maximum(x, 0.0) ** 2                          # the clamp dropped
            self.assertGreater(nemochonk_ref_check.check(prefix, model, verbose=False)["max_dlogp"], 10 * base)
            N.relu2 = orig_relu2

            def no_shortcut(self, L, streams, pos):                                # the router reads the mixer's output
                p = f"blk.{L}."
                if self.has(p + "ffn_up_exps.weight"):
                    real = self.read
                    self.read = lambda s, w, n: real(s, self.w(p + "hc_ffn_read.weight"), n) \
                        if n is self.w(p + "ffn_pre_exp_norm.weight") else real(s, w, n)
                    try:
                        return orig_layer(self, L, streams, pos)
                    finally:
                        del self.read
                return orig_layer(self, L, streams, pos)
            N.Ref.layer = no_shortcut
            self.assertGreater(nemochonk_ref_check.check(prefix, model, verbose=False)["max_dlogp"], 10 * base)
        finally:
            N.relu2, N.Ref.layer = orig_relu2, orig_layer


if __name__ == "__main__":
    unittest.main()
