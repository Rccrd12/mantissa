"""The picture folders in the temp directory (mantissa-vision-*): removed when the server ends, and at start the ones
of earlier runs that ended without removing theirs - only ours, only a day old, only where their server is gone
(Project Maya #1180: they were never removed)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.server import PICTURE_DIR_PID, clean_stale_picture_dirs  # noqa: E402


class StalePictureDirs(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def folder(self, name: str, age: float, pid: int | None = None) -> Path:
        d = self.tmp / name
        d.mkdir()
        (d / "x.img").write_bytes(b"x")
        if pid is not None:
            (d / PICTURE_DIR_PID).write_text(str(pid))
        t = time.time() - age
        os.utime(d, (t, t))
        return d

    def test_only_ours_old_and_ownerless(self):
        day = 86400
        gone = self.folder("mantissa-vision-gone", 2 * day, pid=2 ** 22 + 12345)      # (no such process)
        unmarked = self.folder("mantissa-vision-old", 2 * day)
        fresh = self.folder("mantissa-vision-new", 60)
        mine = self.folder("mantissa-vision-mine", 2 * day, pid=os.getpid())
        other = self.folder("someone-elses", 2 * day)
        try:
            import psutil  # noqa: F401
            running = self.folder("mantissa-vision-running", 2 * day, pid=os.getppid())
        except ImportError:
            running = None
        n = clean_stale_picture_dirs(temp=str(self.tmp))
        self.assertFalse(gone.exists())
        self.assertFalse(unmarked.exists())
        self.assertFalse(mine.exists())     # (this process's own marker on a stale folder: a pid used again)
        self.assertTrue(fresh.exists())
        self.assertTrue(other.exists())
        if running is not None:
            self.assertTrue(running.exists())
        self.assertEqual(n, 3)

    def test_a_server_removes_its_own_at_exit(self):
        code = ("import sys; sys.path.insert(0, %r); from serve.server import picture_dir; d = picture_dir(); "
                "(d / 'a.img').write_bytes(b'x'); print(d)") % str(ROOT)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        d = Path(out.stdout.strip().splitlines()[-1])
        self.assertTrue(d.name.startswith("mantissa-vision-"))
        self.assertFalse(d.exists())


if __name__ == "__main__":
    unittest.main()
