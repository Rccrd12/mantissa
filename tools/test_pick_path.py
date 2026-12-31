"""tools/pick_path.py: what the Open dialog's answer means - a file, or the folder it was open in - and where it opens.
The dialog itself needs Windows and a person.

    python -m unittest tools.test_pick_path
"""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pick_path as P  # noqa: E402


class Pick(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name).resolve()
        (self.d / "m.gguf").write_bytes(b"x")

    def test_a_file_or_the_folder_open(self):
        self.assertEqual(P.chosen(str(self.d / "m.gguf")), str(self.d / "m.gguf"))
        self.assertEqual(P.chosen(str(self.d / P.HERE)), str(self.d))              # (Open with nothing picked)
        self.assertEqual(P.chosen(f" {self.d / P.HERE}.gguf\n"), str(self.d))
        self.assertEqual((P.chosen(""), P.chosen(str(self.d / "gone" / "x.gguf"))), ("", ""))

    def test_where_it_opens(self):
        self.assertEqual(P.start_folder(str(self.d / "m.gguf")), str(self.d))
        self.assertEqual(P.start_folder(f'"{self.d / "no" / "where"}"'), str(self.d))
        self.assertEqual((P.start_folder(""), P.start_folder("org/name")), ("", ""))

    def test_closed_or_broken_is_nothing(self):
        with patch.object(P.shutil, "which", lambda n: "/usr/bin/zenity" if n == "zenity" else None), \
                patch.object(P.os, "name", "posix"):
            with patch.object(P.subprocess, "run", return_value=types.SimpleNamespace(stdout=b"")):
                self.assertEqual(P.model(), "")
            with patch.object(P.subprocess, "run", side_effect=OSError):
                self.assertEqual(P.model(), "")
            with patch.object(P.subprocess, "run", return_value=types.SimpleNamespace(stdout=str(self.d).encode())):
                self.assertEqual(P.model(), str(self.d))


if __name__ == "__main__":
    unittest.main()
