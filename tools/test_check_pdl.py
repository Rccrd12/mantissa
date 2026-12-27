"""tools/test_check_pdl.py - the PDL launch contract (tools/check_pdl.py) on the tree and on made-up sources.
No GPU.

    python -m unittest tools.test_check_pdl -v
"""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_pdl  # noqa: E402


class PdlContract(unittest.TestCase):
    def test_tree(self):
        self.assertEqual(check_pdl.check(check_pdl.sources()), [])

    def test_tree_uses_it(self):
        n = sum(Path(f).read_text(encoding="utf-8", errors="replace").count("pdl::launch(") for f in check_pdl.sources())
        self.assertGreater(n, 100)

    def _check(self, src):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "k.cu"
            f.write_text(src, encoding="utf-8")
            return check_pdl.check([f])

    def test_good(self):
        self.assertEqual(self._check(
            "template <int N> __global__ void __launch_bounds__(256) k(float* x) {\n    STRATA_PDL_ENTRY();\n"
            "    x[0] = 1;\n}\nvoid f(float* x, cudaStream_t s) { strata::kernels::pdl::launch(k<4>, 1, 256, 0, s, x); }\n"),
            [])

    def test_missing_entry(self):
        errs = self._check("__global__ void k(float* x) {\n    x[0] = 1;\n    STRATA_PDL_ENTRY();\n}\n"
                           "void f(float* x, cudaStream_t s) { strata::kernels::pdl::launch(k, 1, 32, 0, s, x); }\n")
        self.assertEqual(len(errs), 1)
        self.assertIn("does not start with STRATA_PDL_ENTRY", errs[0])

    def test_other_file(self):
        errs = self._check("void f(float* x, cudaStream_t s) { strata::kernels::pdl::launch(k, 1, 32, 0, s, x); }\n")
        self.assertEqual(len(errs), 1)

    def test_nemo_tree(self):
        files = check_pdl.nemo_sources()
        self.assertEqual(check_pdl.check_nemo(files), [])
        self.assertGreater(sum(len(check_pdl.NEMO.findall(f.read_text(encoding="utf-8"))) for f in files), 25)

    def test_nemo(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.cuh", Path(d) / "b.inc"
            a.write_text("__global__ void k_one(float* x) {\n    pdl_enter();\n    x[0] = 1;\n}\n"
                         "__global__ void __launch_bounds__(256) k_two(float* x) {\n    x[0] = 1;\n}\n", encoding="utf-8")
            b.write_text("nemo::pdl_go(nemo::k_one, 1, 32, 0, s, x);\nnemo::pdl_go(k_two<4>, 1, 256, 0, s, x);\n", encoding="utf-8")
            errs = check_pdl.check_nemo([a, b])
            a.write_text("__global__ void k_one(float* x) {\n    pdl_trigger();\n    pdl_wait();\n}\n", encoding="utf-8")
            early = check_pdl.check_nemo([a])
        self.assertEqual(len(errs), 1)
        self.assertIn("k_two", errs[0])
        self.assertEqual(len(early), 1)


if __name__ == "__main__":
    unittest.main()
