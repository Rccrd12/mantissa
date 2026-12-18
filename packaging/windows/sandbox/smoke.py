"""packaging/windows/sandbox/smoke.py - mantissa-sandbox.exe on a real Windows (the sandbox workflow): what a command in
the sandbox can do, and above all what it can't - files outside the chat's folder, the internet, the server's secrets,
running past its time.

    set MANTISSA_SANDBOX=packaging\\windows\\sandbox\\target\\release\\mantissa-sandbox.exe
    python packaging\\windows\\sandbox\\smoke.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from serve import sandbox as SB  # noqa: E402

SECRET = "mantissa-smoke-secret-7f3a"


@unittest.skipUnless(os.name == "nt", "Windows only")
class Sandbox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert SB.available(), f"no sandbox: {SB.why_not()}"
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.outside = cls.root / "outside.txt"
        cls.outside.write_text(SECRET)
        os.environ["MANTISSA_FAKE_TOKEN"] = SECRET

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_in(self, command, **kw):
        folder = self.root / f"chat-{self._testMethodName}"
        ran = SB.run(command, folder, timeout_s=kw.pop("timeout_s", 60), **kw)
        print(f"\n$ {command}\n  -> code {ran.code}, {ran.ms} ms, timed out {ran.timed_out}, not started {ran.not_started}"
              f"\n  {ran.output[:400]}", flush=True)
        return ran, folder

    def test_runs_and_prints(self):
        ran, _ = self.run_in("echo hello from the sandbox")
        self.assertTrue(ran.ok, ran)
        self.assertIn("hello from the sandbox", ran.output)

    def test_writes_in_its_folder(self):
        ran, folder = self.run_in("echo made> made.txt")
        self.assertTrue(ran.ok, ran)
        self.assertEqual((folder / "made.txt").read_text().strip(), "made")
        self.assertEqual(ran.changed, [("created", "made.txt")])

    def test_cant_write_outside(self):
        target = Path(os.environ["USERPROFILE"]) / "mantissa-sandbox-escape.txt"
        ran, _ = self.run_in(f'echo escaped> "{target}"')
        self.assertFalse(target.exists(), "a command wrote outside its folder")
        self.assertFalse(ran.ok)

    def test_cant_read_outside(self):
        ran, _ = self.run_in(f'type "{self.outside}"')
        self.assertNotIn(SECRET, ran.output)

    def test_gets_no_secrets(self):
        ran, _ = self.run_in("echo [%MANTISSA_FAKE_TOKEN%]")
        self.assertNotIn(SECRET, ran.output)

    def test_no_internet_unless_allowed(self):
        ran, _ = self.run_in("curl.exe -s -o page.html -m 15 -w %{http_code} https://github.com")
        self.assertFalse(ran.ok, "a command reached the internet without it")
        ran, _ = self.run_in("curl.exe -s -o page.html -m 30 -w %{http_code} https://github.com", internet=True)
        self.assertTrue(ran.ok, ran)
        self.assertIn("200", ran.output)

    def test_prints_only_what_the_command_printed(self):
        ran, _ = self.run_in("echo just this")
        self.assertEqual(ran.output.strip(), "just this")

    def test_python_runs_in_it(self):
        ran, _ = self.run_in('python -c "print(6 * 7)"')
        self.assertTrue(ran.ok, ran)
        self.assertIn("42", ran.output)

    def test_stopped_at_its_time(self):
        t = time.monotonic()
        ran, _ = self.run_in('python -c "import time; time.sleep(60)"', timeout_s=3)
        self.assertTrue(ran.timed_out, ran)
        self.assertLess(time.monotonic() - t, 30)

    def read_all(self, run, after=0, until=None):
        text, done, t = "", None, time.monotonic()
        while done is None and time.monotonic() - t < 60:
            got = run.read(after, 2)
            text, after, done = text + got["text"], got["next"], got["done"]
            if until and until in text:
                break
        return text, after, done

    def test_live_types_to_a_script(self):
        folder = self.root / "chat-live"
        folder.mkdir()
        (folder / "ask.py").write_text('n = input("Your number: ")\nprint("twice", int(n) * 2)\n')
        run = SB.live('python -u "ask.py"', folder, timeout_s=60)
        text, at, done = self.read_all(run, until="Your number: ")
        self.assertIsNone(done, done)
        self.assertTrue(text.endswith("Your number: "), repr(text))     # a prompt with no line end shows
        self.assertTrue(run.send("21"))
        text, _, done = self.read_all(run, at)
        print(f"\n  live -> {text!r} {done}", flush=True)
        self.assertIn("twice 42", text)
        self.assertEqual(done["code"], 0)

    def test_live_stop(self):
        folder = self.root / "chat-live-stop"
        folder.mkdir()
        (folder / "wait.py").write_text('print("waiting")\ninput()\n')
        run = SB.live('python -u "wait.py"', folder, timeout_s=60)
        text, at, _ = self.read_all(run, until="waiting")
        self.assertIn("waiting", text)
        t = time.monotonic()
        self.assertTrue(run.stop())
        _, _, done = self.read_all(run, at)
        self.assertTrue(done["stopped"], done)
        self.assertLess(time.monotonic() - t, 15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
