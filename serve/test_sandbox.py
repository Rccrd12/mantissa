"""serve/test_sandbox.py - the commands a model runs (serve/sandbox.py): when the user is asked, what a command may be,
what changed in the folder, what the model reads - and the request the helper gets, through a stand-in that answers as
mantissa-sandbox.exe does.  The sandbox itself is tested on Windows by packaging/windows/sandbox/smoke.py (CI).

    python -m unittest serve.test_sandbox -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import sandbox as SB  # noqa: E402

# a stand-in for mantissa-sandbox.exe: keeps the request beside the folder, makes a file in it, answers as the helper
FAKE = textwrap.dedent("""
    import json, sys
    from pathlib import Path
    req = json.loads(sys.stdin.read())
    folder = Path(req["folder"])
    (folder.parent / "request.json").write_text(json.dumps(req))
    if req["command"] == "make":
        (folder / "made.txt").write_text("new")
    if req["command"] == "sleep":
        import time
        time.sleep(30)
    if req["command"] == "garbage":
        print("not json")
        sys.exit(0)
    print(json.dumps({"code": 0, "output": "hi\\n", "ms": 7, "timed_out": False, "not_started": None}))
""")


class Cards(unittest.TestCase):
    def test_who_is_asked(self):
        self.assertTrue(SB.needs_card("ask", False, False))         # Ask for approval: every command
        self.assertFalse(SB.needs_card("auto", False, False))       # Approve for me: none, it runs in the sandbox
        self.assertFalse(SB.needs_card("run", False, False))
        self.assertFalse(SB.needs_card("ask", False, True))         # Allow for this chat
        for mode in SB.MODES:                                       # the internet always asks
            self.assertTrue(SB.needs_card(mode, True, True))

    def test_memory_follows_the_free_ram(self):
        self.assertEqual(SB.memory_for(10_000), 10_000 - SB.KEEP_FREE_MB)
        self.assertEqual(SB.memory_for(1_500), SB.MIN_MEMORY_MB)
        self.assertGreaterEqual(SB.memory_for(), SB.MIN_MEMORY_MB)

    def test_what_needs_the_internet(self):
        for c in ("pip install --target .libs pygame > log.txt 2>&1", "python -m pip install requests", "npm i", "curl https://x",
                  "git clone https://example.com/r"):
            self.assertTrue(SB.needs_internet(c), c)
        for c in ("python test.py", "pip install --no-index x", "git status", "echo pip"):
            self.assertFalse(SB.needs_internet(c), c)

    def test_timeouts(self):
        self.assertEqual(SB.timeout_of(30), 30)
        self.assertEqual(SB.timeout_of(45), SB.DEFAULT_TIMEOUT)


class Commands(unittest.TestCase):
    def test_one_short_line(self):
        self.assertEqual(SB.checked_command("  npm test "), "npm test")
        for bad in ("", "   ", None, 12, "echo a\necho b", "x" * (SB.MAX_COMMAND + 1)):
            with self.assertRaises(ValueError):
                SB.checked_command(bad)

    def test_the_drive_listers(self):
        for c in ("dir", "@dir /b", "cd x && dir", "vol", "where /r . *.py", "dir/s"):
            self.assertTrue(SB.lists_the_drive(c), c)
        for c in ("echo dir", "python dirs.py", "where python", "type direction.txt"):
            self.assertFalse(SB.lists_the_drive(c), c)


class Changes(unittest.TestCase):
    def test_created_and_edited_not_caches(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "a.txt").write_text("a")
            (d / "node_modules").mkdir()
            before = SB.snapshot(d)
            time.sleep(0.02)
            (d / "a.txt").write_text("a longer")
            (d / "b.txt").write_text("b")
            (d / "node_modules" / "pkg.js").write_text("x")
            self.assertEqual(SB.changes(before, SB.snapshot(d)), [("edited", "a.txt"), ("created", "b.txt")])


class ForModel(unittest.TestCase):
    def test_what_it_reads(self):
        self.assertEqual(SB.for_model(SB.Ran(not_started="Give the command to run.")), "Give the command to run.")
        self.assertEqual(SB.for_model(SB.Ran(code=0)), "Exit code 0. It printed nothing.")
        self.assertIn("Stopped after 30 s", SB.for_model(SB.Ran(timed_out=True), 30))
        t = SB.for_model(SB.Ran(command="type C:\\Users\\me\\x", code=1, output="Access is denied."))
        self.assertIn("only your folder", t)
        t = SB.for_model(SB.Ran(command="dir", code=1, output="Access is denied."))
        self.assertIn("for %f in (*)", t)
        t = SB.for_model(SB.Ran(code=0, output="ok", changed=[("created", "out.csv")]))
        self.assertTrue(t.endswith("Changed in your folder: out.csv (created)."))
        long = SB.for_model(SB.Ran(code=0, output="é" * SB.MAX_OUTPUT))
        self.assertLess(len(long.encode("utf-8")), SB.MAX_OUTPUT + 100)

    def test_the_tool(self):
        spec = SB.tool_spec(30)["function"]
        self.assertEqual(spec["name"], "run_command")
        self.assertIn("internet", spec["parameters"]["properties"])
        self.assertIn("30 s", spec["description"])
        self.assertNotIn("internet", SB.tool_spec(30, internet_allowed=False)["function"]["parameters"]["properties"])


class Helper(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        fake = self.root / "fake_helper.py"
        fake.write_text(FAKE)
        self.helper = [sys.executable, str(fake)]
        self.folder = self.root / "chat"

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_request(self):
        ran = SB.run("echo hi", self.folder, timeout_s=30, helper=self.helper)
        self.assertTrue(ran.ok, ran)
        self.assertEqual(ran.output, "hi\n")
        req = json.loads((self.root / "request.json").read_text())
        self.assertEqual(req["command"], "echo hi")
        self.assertEqual(Path(req["folder"]), self.folder.resolve())
        self.assertEqual(Path(req["temp"]).name, "chat.tmp")              # beside the folder, not in it
        self.assertFalse(req["internet"])
        self.assertEqual((req["timeout_s"], req["processes"]), (30, SB.PROCESSES))
        self.assertGreaterEqual(req["memory_mb"], SB.MIN_MEMORY_MB)              # from the RAM free now
        shim, libs = req["env"]["PYTHONPATH"].split(os.pathsep)
        self.assertEqual(Path(libs).name, ".libs")
        # first, Python's private temporary folders made open to the sandbox (pip's), and readable there
        self.assertEqual(Path(shim), SB.PYTHON_SHIM)
        self.assertTrue((SB.PYTHON_SHIM / "sitecustomize.py").is_file())
        self.assertIn(str(SB.PYTHON_SHIM), req["read"])
        # a bare pip install lands in .libs too, not in Python's read-only folders
        self.assertEqual(req["env"]["PIP_TARGET"], libs)
        self.assertFalse(SB.temp_for(self.folder).exists())                # emptied after

    def test_python_folders_stay_open_to_the_sandbox(self):
        """Python 3.12.4+ makes mkdtemp's folders private to the user on Windows, which an AppContainer isn't: pip
        failed with Errno 13.  In the sandbox, sitecustomize asks for the folder's own access list instead, and the
        user's own sitecustomize still runs."""
        import subprocess
        from unittest import mock
        import importlib.util
        spec = importlib.util.spec_from_file_location("shim_try", SB.PYTHON_SHIM / "sitecustomize.py")
        asked = []
        with mock.patch.object(os, "name", "nt"), mock.patch.object(os, "mkdir", lambda p, m=0o777, *, dir_fd=None:
                                                                    asked.append(m)):
            shim = importlib.util.module_from_spec(spec)
            with mock.patch.object(shim, "_the_users_own", lambda: None, create=True):
                spec.loader.exec_module(shim)
            os.mkdir("x", 0o700)
            os.mkdir("y", 0o755)
            os.mkdir("z")
        self.assertEqual(asked, [0o777, 0o755, 0o777])
        own = self.root / "own"
        own.mkdir()
        (own / "sitecustomize.py").write_text("import builtins; builtins.USERS_OWN = 1\n")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(SB.PYTHON_SHIM), str(own))))
        r = subprocess.run([sys.executable, "-c", "import builtins, os, tempfile; print(builtins.USERS_OWN, "
                            "os.path.isdir(tempfile.mkdtemp(dir=%r)))" % str(self.root)],
                           env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.stdout.split(), ["1", "True"], r.stderr)

    def test_the_user_stops_it(self):
        import threading
        import time
        stop = threading.Event()
        threading.Timer(0.5, stop.set).start()
        t0 = time.monotonic()
        ran = SB.run("sleep", self.folder, helper=self.helper, cancel=stop)
        self.assertLess(time.monotonic() - t0, 10)
        self.assertTrue(ran.stopped)
        self.assertFalse(ran.ok)
        self.assertIn("stopped", SB.for_model(ran))
        self.assertIn("the user can stop it", SB.tool_spec()["function"]["description"])

    def test_what_it_changed(self):
        ran = SB.run("make", self.folder, helper=self.helper)
        self.assertEqual(ran.changed, [("created", "made.txt")])

    def test_a_helper_that_says_nothing_useful(self):
        ran = SB.run("garbage", self.folder, helper=self.helper)
        self.assertFalse(ran.ok)
        self.assertIn("didn't answer", ran.not_started)

    def test_a_bad_command_never_reaches_it(self):
        ran = SB.run("a\nb", self.folder, helper=self.helper)
        self.assertIn("one line", ran.not_started)
        self.assertFalse((self.root / "request.json").exists())


@unittest.skipIf(os.name == "nt", "off Windows only")
class OffWindows(unittest.TestCase):
    def test_no_sandbox(self):
        self.assertFalse(SB.available())
        self.assertIn("only on Windows", SB.why_not())
        with tempfile.TemporaryDirectory() as d:
            self.assertIn("can't run here", SB.run("echo hi", Path(d) / "chat").not_started)


if __name__ == "__main__":
    unittest.main()
