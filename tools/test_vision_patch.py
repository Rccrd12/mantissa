"""tools/vision/mtmd_patch.py's FP16 range (Mistral 5 Nano's pictures): the edit, and the numbers it gives.  No GPU, no model.

    python3 -m unittest tools.test_vision_patch -v
"""
from __future__ import annotations

import ctypes
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "vision"))
import mtmd_patch as P  # noqa: E402

FROM_FLOAT = "    ggml_from_float_t        const from_float           = type_traits_cpu[vec_dot_type].from_float;\n"
# the two places of ggml-cpu.c it edits, and mul_mat_id's line, which stays (its spacing is another)
GGML_CPU = ("void ggml_compute_forward_mul_mat(\n        struct ggml_tensor * dst) {\n" + FROM_FLOAT + "}\n"
            "static void ggml_compute_forward_mul_mat_id(\n        struct ggml_tensor * dst) {\n"
            "    ggml_from_float_t const from_float      = type_traits_cpu[vec_dot_type].from_float;\n}\n")


class F16Range(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.c = self.root / "ggml" / "src" / "ggml-cpu" / "ggml-cpu.c"
        self.c.parent.mkdir(parents=True)
        self.c.write_text(GGML_CPU, encoding="utf-8")

    def test_the_engines_keep_their_code(self):
        P.f16_range(self.root)
        s = self.c.read_text(encoding="utf-8")
        # without the define (the engines' builds) the preprocessor leaves the pinned source
        plain = re.sub(r"#ifdef MANTISSA_VISION_F16_RANGE\n(?:(?!#endif|#else).*\n)*(?:#else\n((?:(?!#endif).*\n)*))?"
                       r"#endif // MANTISSA_VISION_F16_RANGE\n\n?", lambda m: m.group(1) or "", s)
        self.assertEqual(plain, GGML_CPU)
        self.assertIn("target_compile_definitions(ggml-cpu PRIVATE MANTISSA_VISION_F16_RANGE)",
                      (ROOT / "tools" / "vision" / "CMakeLists.txt").read_text(encoding="utf-8"))

    def test_twice_is_once_and_another_llama_cpp_stops(self):
        P.f16_range(self.root)
        once = self.c.read_text(encoding="utf-8")
        P.f16_range(self.root)
        self.assertEqual(self.c.read_text(encoding="utf-8"), once)
        self.c.write_text(GGML_CPU.replace(FROM_FLOAT, ""), encoding="utf-8")
        with self.assertRaises(SystemExit):
            P.f16_range(self.root)

    @unittest.skipUnless(shutil.which("cc") and sys.platform != "win32", "needs a C compiler")
    def test_the_values(self):
        P.f16_range(self.root)
        body = re.search(r"static void mantissa_fp32_to_fp16_in_range.*?\n}\n", self.c.read_text(encoding="utf-8"), re.S)
        src, lib = self.root / "t.c", self.root / "t.so"
        # (ggml's conversion left out: what reaches it is what is checked)
        src.write_text("#include <stdint.h>\n#include <string.h>\ntypedef float ggml_fp16_t;\n"
                       "static void ggml_cpu_fp32_to_fp16(const float * x, ggml_fp16_t * y, int64_t n) "
                       "{ memcpy(y, x, n * sizeof(float)); }\n" + body.group(0) +
                       "void run(const float * x, float * y, int64_t n) { mantissa_fp32_to_fp16_in_range(x, y, n); }\n",
                       encoding="utf-8")
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(lib), str(src)], check=True)
        x = [float(i % 97) - 48.5 for i in range(600)]       # (more than two of its blocks of 256)
        want = list(x)
        for i, v, w in ((0, 66421.1, 65504.0), (255, -70000.0, -65504.0), (256, 65504.0, 65504.0), (511, 61476.0, 61476.0),
                        (599, 1e30, 65504.0)):
            x[i], want[i] = v, w
        x[300] = float("nan")                                # (a NaN stays one: mantissa-vision refuses the picture)
        a, b = (ctypes.c_float * 600)(*x), (ctypes.c_float * 600)()
        ctypes.CDLL(str(lib)).run(a, b, ctypes.c_int64(600))
        self.assertTrue(math.isnan(b[300]))
        self.assertEqual([v for i, v in enumerate(b) if i != 300], [w for i, w in enumerate(want) if i != 300])


if __name__ == "__main__":
    unittest.main()
