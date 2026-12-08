"""tools/test_predict_bench.py - predict_bench reads a state dump and a GGUF's routers, and scores a guess that is
right by construction as right."""
from __future__ import annotations

import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gguf_writer import GGUFWriter, _Tensor  # noqa: E402

N_EMBD, N_EXP, K, LAYERS = 64, 32, 4, 4


class PredictBench(unittest.TestCase):
    def test_exact_pregate_is_full_recall(self):
        rng = np.random.default_rng(0)
        routers = [rng.standard_normal((N_EXP, N_EMBD)).astype(np.float32) for _ in range(LAYERS)]
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            w = GGUFWriter()
            w.add("general.architecture", "test")
            for l, r in enumerate(routers):
                # GGUF shape is ne0 first: [n_embd, n_expert], the rows contiguous
                w.tensors.append(_Tensor(f"blk.{l}.ffn_gate_inp.weight", [N_EMBD, N_EXP], "F32", r.tobytes()))
            gguf = w.write(d / "m.gguf")
            dump = d / "s.bin"
            with open(dump, "wb") as fh:
                for _ in range(3):            # windows
                    T = 3
                    xs = [rng.standard_normal((T, N_EMBD)).astype(np.float32) for _ in range(LAYERS)]
                    for l in range(LAYERS):
                        # layer l's ids are what layer l's router gives on layer l-1's rows (so pregate is exact)
                        src = xs[l - 1] if l > 0 else xs[0]
                        logits = src @ routers[l].T
                        ids = np.argsort(-logits, axis=1)[:, :K].astype("<i4")
                        res = (ids % 2).astype(np.int8)
                        fh.write(struct.pack("<5i", 0x3154534D, l, T, K, N_EMBD))
                        fh.write(ids.tobytes()); fh.write(res.tobytes()); fh.write(xs[l].tobytes())
            out = subprocess.run([sys.executable, str(HERE / "predict_bench.py"), "--dump", str(dump), "--gguf", str(gguf)],
                                 capture_output=True, text=True, check=True).stdout
        self.assertIn("3 windows, 4 layers", out)
        line = next(x for x in out.splitlines() if x.startswith("pregate k ") and " 1     all" in x)
        self.assertIn("100.0%", line)


if __name__ == "__main__":
    unittest.main()
