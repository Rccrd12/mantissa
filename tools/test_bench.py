"""tools/test_bench.py - --bench's requests and its mean (mantissa.py). No GPU, no network, no engine process.

    python -m unittest tools.test_bench -v
"""
from pathlib import Path
import sys
import shutil
import tempfile
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import mantissa  # noqa: E402


class BenchRequests(unittest.TestCase):
    """#549: Qwen's chat format and short answers out of the mean; #420 / #509: a --parallel engine's GEN
    carries rid=0 and its DONE line its id."""

    def test_chat_format(self):
        self.assertEqual(mantissa.bench_chat("qwen", Path("/none"))("hi"),
                         "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def test_chat_format_of_gemma4(self):
        """Another family: its own template (Gemma 4's, thinking off: the empty thought channel)."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        shutil.copy(Path(mantissa.ROOT) / "tools" / "gemma4" / "chat_template.jinja", d / "chat_template.jinja")
        self.assertEqual(mantissa.bench_chat("gemma4", d)("hi"),
                         "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")

    def test_gen_line(self):
        self.assertEqual(mantissa.bench_gen_line(256, [1, 2], False), "GEN 256 temperature=0 1,2\n")
        self.assertEqual(mantissa.bench_gen_line(256, [1, 2], True), "GEN 256 temperature=0 rid=0 1,2\n")

    def test_reply(self):
        self.assertEqual(mantissa.bench_reply("DONE 256 9 1.0 2.0 length\n", False)[:2], ["DONE", "256"])
        self.assertEqual(mantissa.bench_reply("DONE 0 256 9 1.0 2.0 length\n", True)[:2], ["DONE", "256"])
        self.assertIsNone(mantissa.bench_reply("DONE 3 256 9 1.0 2.0 length\n", True))   # (another request's)
        self.assertEqual(mantissa.bench_reply("ERR this engine runs several conversations: GEN needs rid=<id>", True)[0],
                         "ERR")
        self.assertIsNone(mantissa.bench_reply("PP 64 128 1.0 2.0 0", False))

    def test_short_answer_not_in_the_mean(self):
        r = [("decode", "a", 20.0, 256), ("decode", "b", 40.0, 11), ("decode", "c", 22.0, 256), ("prefill", "x", 900.0)]
        self.assertEqual(mantissa.bench_decode_mean(r), (21.0, 2))
        self.assertEqual(mantissa.bench_decode_mean([("decode", "b", 40.0, 11)]), (40.0, 1))   # (all short: all of them)


if __name__ == "__main__":
    unittest.main()
