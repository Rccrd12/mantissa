"""The setup's percentages: every long part draws a bar with its share - the pack's tensors and the MTP drafter's
experts as "[done/total] " lines (the window's and the terminal's NINJA), a file checked or copied by its bytes, the
search on the drives by the longest it may take, the drafter's measuring by its parts."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import mantissa  # noqa: E402
import mantissa_import as MI  # noqa: E402
import setup_web  # noqa: E402

try:
    import setup_tui  # noqa: E402
except ImportError:                                    # (rich: the terminal's dashboard)
    setup_tui = None

try:
    import iq_pack  # noqa: E402
except ImportError:                                    # (numpy)
    iq_pack = None


class Progress:
    """S.progress, recorded: (msg, frac) per call, None for the end."""

    def __init__(self):
        self.calls = []

    def __call__(self, msg=None, frac=None):
        self.calls.append(None if msg is None else (msg, frac))


class Lines(unittest.TestCase):
    @unittest.skipIf(iq_pack is None, "numpy")
    def test_the_pack_says_its_share_as_the_window_reads_it(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            tick = iq_pack.ticker(733, "tensors of the pack", every=0)
            for i in (1, 312, 733):
                tick(i)
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[-1], "[733/733] tensors of the pack")
        for ninja in (setup_web.NINJA, *((setup_tui.NINJA,) if setup_tui else ())):
            m = ninja.match(lines[1])
            self.assertEqual((m.group(1), m.group(2)), ("312", "733"))

    @unittest.skipIf(iq_pack is None, "numpy")
    def test_now_and_then_and_the_last(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            tick = iq_pack.ticker(500, "tensors", every=3600)
            for i in range(1, 501):
                tick(i)
        self.assertEqual(out.getvalue().splitlines(), ["[1/500] tensors", "[500/500] tensors"])

    def test_the_drafters_experts_line_is_one_the_window_reads(self):
        src = (ROOT / "tools" / "mtp_from_gguf.py").read_text(encoding="utf-8")
        line = 'print(f"[{e + 1}/{ne_}] the MTP drafter'
        self.assertIn(line, src)
        self.assertTrue(setup_web.NINJA.match("[128/256] the MTP drafter's experts (40 s)"))


class Bars(unittest.TestCase):
    def test_a_file_checked_by_its_bytes(self):
        rec = Progress()
        with patch.object(mantissa.S, "progress", rec), patch.object(mantissa, "in_window", lambda: True), \
                tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.gguf"
            p.write_bytes(b"x" * 1000)
            import hashlib
            self.assertTrue(mantissa.sha256_checked(p, hashlib.sha256(b"x" * 1000).hexdigest()))
        self.assertEqual(rec.calls[-1], None)
        msg, frac = rec.calls[-2]
        self.assertEqual(frac, 1.0)
        self.assertIn("checking m.gguf", msg)

    def test_a_copy_by_its_bytes(self):
        seen = []
        with tempfile.TemporaryDirectory() as d:
            src, dest = Path(d) / "a.gguf", Path(d) / "b" / "a.gguf"
            src.write_bytes(b"y" * ((64 << 20) + 5))
            with patch.object(MI.os, "link", side_effect=OSError), patch.object(MI.os, "symlink", side_effect=OSError):
                self.assertEqual(MI.link_or_copy(src, dest, src.stat().st_size, True, seen.append), "copied")
            self.assertEqual(dest.read_bytes(), src.read_bytes())
        self.assertEqual(seen, [64 << 20, 5])

    def test_the_drive_search_by_the_folders_read(self):
        """The share of the drives' folders read: it grows as the search goes, and is 100% once every folder was read
        (Riccardo saw 10% - the time's share of the 5 minutes at most - then "not found")."""
        seen = []
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for a in "abcd":
                for b in range(5):
                    (d / a / str(b) / "x").mkdir(parents=True)
            (d / "b" / "3" / "x" / "m.gguf").write_bytes(b"z")
            ticks = iter(range(0, 10_000, 2))          # (2 s a folder: a progress call at each)
            with patch("time.monotonic", lambda: float(next(ticks))):
                hits = MI.scan([d], lambda name, size: name == "m.gguf", budget=10_000,
                               progress=lambda folders, where, done: seen.append(done))
        self.assertEqual([p.name for p, _ in hits], ["m.gguf"])
        self.assertEqual(seen, sorted(seen))              # (it only grows)
        self.assertEqual(seen[-1], 1.0)
        self.assertGreater(len({round(x, 2) for x in seen}), 8)
        self.assertTrue(all(x < 1.0 for x in seen[:-1]))
        rec = Progress()
        with patch.object(mantissa.S, "progress", rec):
            mantissa.drive_search()(1200, Path("C:/Users"), 0.4)
        self.assertEqual(rec.calls, [("looking on the drives: 1,200 folders (C:/Users)", 0.4)])

    def test_a_search_cut_by_its_time_says_the_time_gone(self):
        seen = []
        with tempfile.TemporaryDirectory() as d:
            for a in range(30):
                (Path(d) / str(a)).mkdir()
            ticks = iter(range(0, 10_000, 3))
            with patch("time.monotonic", lambda: float(next(ticks))):
                MI.scan([Path(d)], lambda name, size: False, budget=30, progress=lambda f, w, done: seen.append(done))
        self.assertLess(seen[-1], 1.0)                    # (not every folder read: never 100%)
        self.assertGreaterEqual(seen[-1], 0.9)


class Measuring(unittest.TestCase):
    def test_the_drafters_measuring_by_its_parts(self):
        rec = Progress()
        tok = type("T", (), dict(encode=lambda self, t, parse_special=False: [1, 2, 3]))()
        st = type(sys)("strata_tokenizer")
        st.Tokenizer = type("Tok", (), dict(from_dir=staticmethod(lambda d: tok)))

        def decode(cfg, ids, extra, log, more=(), n_new=192, warm=32, now=None):
            for what in ("loading the model", "a warm-up answer", *(f"answer {i + 1}" for i in range(1 + len(more)))):
                now(what)
            return 60.0
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            p = d / "mantissa-qwen4-35b.json"
            p.write_text(json.dumps({"args": ["--spec", "8", "--dflash2", str(d / "df")], "tokenizer": str(d)}))
            with patch.object(mantissa, "ROOT", d), patch.dict(sys.modules, {"strata_tokenizer": st}), \
                    patch.object(mantissa, "qwen_decode_rate", decode), patch.object(mantissa.S, "progress", rec), \
                    patch.object(mantissa, "ok"), patch.object(mantissa, "say"):
                self.assertTrue(mantissa.qwen_dflash2_calibration(p))
        self.assertEqual(rec.calls[-1], None)
        parts = rec.calls[:-1]
        self.assertEqual(len(parts), 10)                  # (each drafter: the load, the warm-up, three answers)
        self.assertEqual([f for _, f in parts], [i / 10 for i in range(10)])
        self.assertEqual(parts[0][0], "with DFlash 2: loading the model")
        self.assertEqual(parts[5][0], "with the MTP drafter: loading the model")


if __name__ == "__main__":
    unittest.main()
