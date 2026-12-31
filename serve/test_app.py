"""serve/test_app.py - Mantissa for Windows as an app: Mantissa.exe, its window (packaging/windows/app, Tauri), runs
START-MANTISSA.bat with MANTISSA_APP_READY and MANTISSA_APP_TOKEN - the server writes its address to that note once it
listens and "restarting" while it starts again, and stops on POST /api/app/quit with that secret only; mantissa_app.py
answers the window (78: another Mantissa runs, 75: the update installs, the setup's note); the server starts with no
model loaded (--start-unloaded) and loads the one chosen on the Models page.  No window is shown here (the release
workflow runs Mantissa.exe on Windows: --self-test, and the app end to end).

    python -m unittest serve.test_app -v
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import serve.server as SRV  # noqa: E402

PKG = ROOT / "packaging" / "windows"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, PKG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


APP = load("mantissa_app")


class AppNote(unittest.TestCase):
    """serve/server.py app_note: what Mantissa.exe's window reads."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.note = self.tmp / ".mantissa-app-ready.json"
        self.addCleanup(SRV.APP_NOTE_PID.__setitem__, 0, None)

    def read(self):
        return json.loads(self.note.read_text(encoding="utf-8"))

    def test_nothing_without_the_window(self):
        env = {k: v for k, v in os.environ.items() if k != "MANTISSA_APP_READY"}
        with mock.patch.dict(os.environ, env, clear=True):
            SRV.app_note(url="http://127.0.0.1:8080/", pid=1)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_the_address_then_restarting_then_gone(self):
        with mock.patch.dict(os.environ, {"MANTISSA_APP_READY": str(self.note)}):
            SRV.app_note(url="http://127.0.0.1:8080/#models", pid=os.getpid())
            self.assertEqual(self.read(), {"url": "http://127.0.0.1:8080/#models", "pid": os.getpid()})
            SRV.app_note()                                     # (the server's end: its address goes)
            self.assertFalse(self.note.exists())
            SRV.app_note(url="http://127.0.0.1:8080/", pid=os.getpid())
            svc = SRV.Service.__new__(SRV.Service)
            svc.response_jobs = svc.read_ahead = svc.engine = svc.vision = svc.mcp = None
            svc.close_for_restart()                            # (a switch, new settings, an update)
            self.assertEqual(self.read(), {"state": "restarting"})
            SRV.app_note()                                     # (not its address any more: left for the next server)
            self.assertEqual(self.read(), {"state": "restarting"})
        self.assertEqual([p.name for p in self.tmp.iterdir()], [self.note.name])   # (no temporary file left)


    def test_a_model_that_does_not_start_is_said_plainly(self):
        log = self.tmp / "engine.log"
        log.write_text("loading\nmantissa: not enough VRAM\n\n", encoding="utf-8")
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"MANTISSA_APP_READY": str(self.note)}), contextlib.redirect_stdout(out):
            self.assertEqual(SRV.not_started(RuntimeError("the engine exited before it was ready"), str(log)), 1)
        note = self.read()
        self.assertEqual((note["state"], note["why"]), ("failed", "The model didn't start"))
        self.assertIn("try again", note["hint"])
        self.assertIn("The model didn't start: mantissa: not enough VRAM", out.getvalue())
        self.assertIn(str(log), out.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as out:        # (llama.cpp's reason, picked from its log; no log)
            SRV.not_started(RuntimeError("llama.cpp could not load the model: out of memory"), None)
        self.assertIn("could not load the model: out of memory", out.getvalue())


class Quit(unittest.TestCase):
    """The real server (the mock engine) started as Mantissa.exe starts it: its note, and POST /api/app/quit."""

    def setUp(self):
        from serve import test_stop as T
        self.T = T
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.note = self.tmp / ".mantissa-app-ready.json"
        self.token = "0123456789abcdef0123456789abcdef"
        self.port = T.free_port()
        env = dict(os.environ, MANTISSA_APP_READY=str(self.note), MANTISSA_APP_TOKEN=self.token)
        self.p = T.Proc([sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "mock", "--port", str(self.port)],
                        env=env)
        self.addCleanup(self.p.close)
        self.assertTrue(self.p.until("ready: http", 60), self.p.seen)

    def post(self, token):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/app/quit", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json", **({"X-Mantissa-App": token}
                                                                                     if token is not None else {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    def test_the_note_says_where_and_only_the_secret_stops_it(self):
        note = json.loads(self.note.read_text(encoding="utf-8"))
        self.assertEqual(note, {"url": f"http://127.0.0.1:{self.port}/", "pid": self.p.p.pid})
        self.assertEqual(self.post(None), 403)
        self.assertEqual(self.post("0123456789abcdef0123456789abcdee"), 403)
        self.assertIsNone(self.p.p.poll())
        self.assertEqual(self.post(self.token), 200)
        self.assertTrue(self.p.until("Mantissa's window was closed", 10), self.p.seen)
        self.assertEqual(self.p.p.wait(timeout=60), 0)
        self.assertFalse(self.note.exists())                   # (the window knows it has ended)


class ThisPC(unittest.TestCase):
    """Settings > About's This PC in Mantissa's window (the Start menu has only Mantissa): GET /api/app, and POST
    /api/app/setup - the server ends with RESTART_EXIT leaving mantissa.py its note to run the setup - from the page only."""

    def start(self, app: bool):
        from serve import test_stop as T
        if not T.FAKE_ENGINE:
            self.skipTest("the pack tokenizer needs the regex package")
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        cfg = T.fake_config(self.tmp)                          # (its folder is where the note goes, not this checkout)
        self.port = T.free_port()
        env = dict(os.environ, MANTISSA_RESTART_ON_UPDATE="1")
        for k in ("MANTISSA_APP", "MANTISSA_APP_READY"):
            env.pop(k, None)
        if app:
            env.update(MANTISSA_APP="1", MANTISSA_APP_READY=str(self.tmp / ".mantissa-app-ready.json"))
        self.p = T.Proc(T.server_cmd(cfg, self.port) + ["--start-unloaded"], env=env)
        self.addCleanup(self.p.close)
        self.assertTrue(self.p.until("ready: http", 60), self.p.seen)

    def call(self, path, body=None, headers=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method="GET" if body is None else "POST",
                                     data=None if body is None else body,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, None

    def test_in_the_window_set_up_again_ends_the_server_for_the_setup(self):
        self.start(app=True)
        code, info = self.call("/api/app")
        self.assertEqual((code, info["window"], info["setup"], info["folder"]), (200, True, True, os.name == "nt"))
        self.assertEqual(self.call("/api/app/setup", b"{}", {"Origin": "http://example.com"})[0], 403)
        self.assertEqual(self.call("/api/app/setup", b"{}", {"Content-Type": "text/plain"})[0], 415)
        self.assertIsNone(self.p.p.poll())
        self.assertEqual(self.call("/api/app/setup", b"{}"), (200, {"restarts": True}))
        self.assertEqual(self.p.p.wait(timeout=60), 76)        # (RESTART_EXIT: mantissa.py reads the note)
        note = json.loads((self.tmp / ".mantissa-switch.json").read_text(encoding="utf-8"))
        self.assertEqual((note["why"], note["port"]), ("setup", self.port))

    def test_keep_running_in_the_background_writes_the_windows_note(self):
        self.start(app=True)
        code, info = self.call("/api/app")
        self.assertEqual((code, info["background"], info["background_ok"]), (200, False, False))
        self.assertEqual(self.call("/api/app/background", b'{"on": true}', {"Origin": "http://example.com"})[0], 403)
        self.assertEqual(self.call("/api/app/background", b'{"on": "yes"}')[0], 400)
        code, info = self.call("/api/app/background", b'{"on": true}')
        self.assertEqual((code, info["background"]), (200, True))
        note = json.loads((self.tmp / ".mantissa-app-options.json").read_text(encoding="utf-8"))
        self.assertEqual(note, {"background": True})           # (what Mantissa.exe reads when its window closes)
        code, info = self.call("/api/app/background", b'{"on": false}')
        self.assertEqual((code, info["background"]), (200, False))
        if os.name != "nt":                                    # (no Mantissa.exe: no Start with Windows)
            self.assertIsNone(info["autostart"])
            self.assertEqual(self.call("/api/app/autostart", b'{"on": true}')[0], 400)

    def test_without_the_window_nothing_to_show_and_no_setup(self):
        self.start(app=False)
        code, info = self.call("/api/app")
        self.assertEqual((code, info["window"], info["setup"]), (200, False, False))
        self.assertEqual(self.call("/api/app/setup", b"{}")[0], 409)
        self.assertIsNone(info["background"])
        self.assertIs(info["notifications_off"], False)
        self.assertEqual(self.call("/api/app/background", b'{"on": true}')[0], 400)
        self.assertIsNone(self.p.p.poll())
        self.assertFalse((self.tmp / ".mantissa-switch.json").exists())


class WindowsNotifications(unittest.TestCase):
    """Windows' own switches (Settings > System > Notifications), read from a registry made up here."""

    def off(self, values):
        class Key(str):
            __enter__ = lambda k: k  # noqa: E731
            __exit__ = lambda k, *a: None  # noqa: E731

        def value(key, name):
            if (str(key), name) not in values:
                raise FileNotFoundError(name)
            return values[str(key), name], 4
        reg = mock.Mock(HKEY_CURRENT_USER=1, OpenKey=lambda root, key: Key(key), QueryValueEx=value)
        with mock.patch.dict(sys.modules, {"winreg": reg}):
            return SRV.Service.notifications_off()

    def test_off_for_every_app_or_for_mantissa(self):
        every, own = SRV.NOTIFICATIONS_KEYS
        self.assertFalse(self.off({}))                         # (never changed: Windows writes neither)
        self.assertFalse(self.off({every: 1, own: 1}))
        self.assertTrue(self.off({every: 0}))
        self.assertTrue(self.off({every: 1, own: 0}))

    def test_not_windows(self):
        with mock.patch.dict(sys.modules, {"winreg": None}):   # (its import fails)
            self.assertFalse(SRV.Service.notifications_off())


class StartUnloaded(unittest.TestCase):
    """--start-unloaded (Mantissa for Windows): the server answers at once with no engine running, the page opens on the
    Models page, and the model loads when /models/load (the Models page's Load) or a request asks - with the real
    server and serve/fake_multi_engine.py as the engine."""

    def setUp(self):
        from serve import test_stop as T
        if not T.FAKE_ENGINE:
            self.skipTest("the pack tokenizer needs the regex package")
        self.T = T
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        cfg = T.fake_config(self.tmp)
        c = __import__("json").loads(cfg.read_text())
        c["args"] = ["--max-context", "4096", "1"]
        cfg.write_text(__import__("json").dumps(c))
        self.port = T.free_port()
        self.p = T.Proc(T.server_cmd(cfg, self.port) + ["--start-unloaded"])
        self.addCleanup(self.p.close)
        self.assertTrue(self.p.until("ready: http", 60), self.p.seen)
        self.base = f"http://127.0.0.1:{self.port}"

    def call(self, path, body=None):
        import json
        import urllib.request
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def engines(self) -> int:
        return sum("fake_multi_engine" in " ".join(c.cmdline()) for c in __import__("psutil").Process(
            self.p.p.pid).children(recursive=True))

    def test_it_answers_with_no_model_then_loads_it_when_asked(self):
        self.assertIn("the model is not loaded", "\n".join(self.p.seen))
        h = self.call("/health")
        self.assertTrue(h["unloaded"])
        self.assertEqual(h["max_context"], 4096)                  # (the config's, until the engine says it)
        m = self.call("/api/models")
        self.assertFalse(m["loaded"])
        self.assertTrue(m["can_unload"])
        try:
            self.assertEqual(self.engines(), 0)                   # nothing started: no GPU memory taken
        except ImportError:
            pass
        self.assertEqual(self.call("/models/load", {})["status"]["value"], "loaded")
        self.assertTrue(self.p.until("loading the model now", 10))
        self.assertTrue(self.call("/api/models")["loaded"])
        self.assertFalse(self.call("/health")["unloaded"])
        self.assertEqual(self.call("/models/load", {})["status"]["value"], "loaded")   # (once)
        self.assertEqual("\n".join(self.p.seen).count("loading the model now"), 1)

    def test_a_request_loads_it(self):
        import urllib.error
        try:   # (the fake engine answers ids the byte tokenizer has no text for: an error, after the load)
            self.call("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})
        except urllib.error.HTTPError as e:
            self.assertIn("outside the vocabulary", e.read().decode())
        self.assertTrue(self.p.until("loading the model now", 10))
        self.assertTrue(self.call("/api/models")["loaded"])

    def test_the_context_changes_without_a_load(self):
        out = self.call("/api/context", {"max_context": 8192})
        self.assertEqual(out["reload"]["state"], "done")
        self.assertEqual(self.call("/health")["max_context"], 8192)
        self.assertFalse(self.call("/api/models")["loaded"])
        self.assertTrue(self.p.until("will load with a 8192-token context", 10))


class NotStarted(unittest.TestCase):
    """StrataEngine.not_started: an engine that never ran is ended and closes quietly; restart() starts it."""

    def test_an_engine_not_started_yet(self):
        e = SRV.StrataEngine.not_started("/nonexistent/strata", ["--pack", "p", "--max-context", "8192"])
        self.assertFalse(e.alive())
        self.assertEqual((e.max_context, e.model_path, e.multi), (8192, "p", 0))
        e.close()                                                  # (the server's end with no model loaded)
        self.assertEqual(SRV.StrataEngine.not_started("x", []).max_context, 0)


class App(unittest.TestCase):
    """mantissa_app.py, started by Mantissa.exe (MANTISSA_APP=1) or by hand."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def env(self, **kw):
        base = {k: v for k, v in os.environ.items() if not k.startswith("MANTISSA_")}
        return mock.patch.dict(os.environ, {**base, **kw}, clear=True)

    def test_another_mantissa_running(self):
        with self.env(MANTISSA_APP="1"), mock.patch.object(APP, "take_lock", return_value=None), \
                mock.patch("builtins.print"):
            self.assertEqual(APP.main([]), APP.BUSY_EXIT)          # (Mantissa.exe starts it once that one ends)
        with self.env(), mock.patch.object(APP, "take_lock", return_value=None), \
                mock.patch.object(APP, "answers", return_value=True), mock.patch("webbrowser.open") as browser, \
                mock.patch("builtins.print"):
            self.assertEqual(APP.main([]), 0)                       # (by hand: its page in the browser)
        browser.assert_called_once()

    def test_the_lock_names_who_holds_it(self):
        """The lock's holder writes its pid beside it: Mantissa.exe's "Close the other Mantissa" ends that process (one
        left running by a Mantissa.exe ended from Task Manager); a second one does not get the lock."""
        with mock.patch.object(APP, "LOCK", self.tmp / "mantissa-app.lock"), \
                mock.patch.object(APP, "HOLDER", self.tmp / ".mantissa-app.pid"):
            lock = APP.take_lock()
            self.assertIsNotNone(lock)
            self.addCleanup(lock.close)
            self.assertEqual((self.tmp / ".mantissa-app.pid").read_text(), str(os.getpid()))
            if os.name != "nt":                 # (msvcrt's lock is the process's own: a second take in it succeeds)
                self.assertIsNone(APP.take_lock())

    def test_after_an_update(self):
        with self.env(), mock.patch.object(APP, "take_lock", return_value=None), \
                mock.patch.object(APP, "already_running", return_value=0):
            self.assertEqual(APP.main(["--after-update"]), 0)
            self.assertEqual(os.environ.get("MANTISSA_OPEN"), "0")   # (the page that asked reloads by itself)
            self.assertEqual(os.environ.get("MANTISSA_START_UNLOADED"), "1")

    def test_the_update_ends_the_window_too(self):
        class Lock:
            def close(self):
                pass
        for env, rc in (({"MANTISSA_APP": "1"}, APP.UPDATE_EXIT), ({}, 0)):
            with self.env(**env), mock.patch.object(APP, "take_lock", return_value=Lock()), \
                    mock.patch.object(APP.runpy, "run_path", side_effect=SystemExit(APP.UPDATE_EXIT)), \
                    mock.patch.object(APP, "install_update", return_value=True):
                self.assertEqual(APP.main([]), rc, env)

    def test_the_setup_tells_the_window(self):
        note = self.tmp / "ready.json"
        with self.env(MANTISSA_APP="1", MANTISSA_APP_READY=str(note)), mock.patch.object(APP, "HERE", self.tmp):
            APP.tell_window([])                                     # (no model set up here: the setup runs)
            self.assertEqual(json.loads(note.read_text()), {"state": "setup"})
            note.unlink()
            (self.tmp / "mantissa-qwen.json").write_text("{}")
            APP.tell_window(["--port", "9000"])
            self.assertFalse(note.exists())                         # (a model set up: the server straight away)
            APP.tell_window(["--setup"])
            self.assertTrue(note.exists())
        with self.env(MANTISSA_APP_READY=str(note)):                # (by hand: no window to tell)
            note.unlink()
            APP.tell_window(["--setup"])
            self.assertFalse(note.exists())

    def test_the_installer_opens_the_app_again(self):
        self.assertIn("Mantissa.exe", APP.INSTALL_PS)
        self.assertIn("--after-update", APP.INSTALL_PS)
        self.assertIn("$env:MANTISSA_APP -eq '1'", APP.INSTALL_PS)


class SwitchToInkling(unittest.TestCase):
    """The Models page's switch to Inkling 2 Mini starts mantissa.py with mantissa-ik2.json: its engine reads the GGUF
    (--model), there is no pack - the start checked for one and stopped ("the pack is missing (None)")."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
        import mantissa as M
        self.M = M
        for f in ("mantissa-ik2.exe", "model.gguf", "tok/vocab.json"):
            (self.tmp / f).parent.mkdir(parents=True, exist_ok=True)
            (self.tmp / f).write_text("x")

    def config(self, **kw):
        c = {"exe": str(self.tmp / "mantissa-ik2.exe"), "tokenizer": str(self.tmp / "tok"), "model_name": "inkling-2-mini",
             "args": ["--model", str(self.tmp / "model.gguf"), "--max-context", "131072"], "port": 8095, **kw}
        p = self.tmp / "mantissa-ik2.json"
        p.write_text(json.dumps(c))
        return p

    def command(self, cfg):
        from types import SimpleNamespace
        a = SimpleNamespace(port=None, host=None, api_key=None, gpus=None, gpu=None)
        with mock.patch("builtins.print"), mock.patch.object(self.M.S, "UI", None), \
                mock.patch.dict(os.environ, {"MANTISSA_OPEN": "0", "MANTISSA_START_UNLOADED": "0"}):
            return self.M.server_command(cfg, a)[0]

    def test_inkling_starts_without_a_pack(self):
        cmd = self.command(self.config())
        self.assertEqual(cmd[cmd.index("--config") + 1], str(self.tmp / "mantissa-ik2.json"))
        self.assertEqual(cmd[cmd.index("--port") + 1], "8095")

    def test_the_server_zip_opens_no_browser(self):
        cfg = self.config()
        for package, asked, opens in (("server", None, False), ("server", "1", True), (None, None, True),
                                      (None, "0", False)):
            env = {k: v for k, v in os.environ.items() if k != "MANTISSA_OPEN"}
            env.update({"DISPLAY": ":0"}, **({"MANTISSA_OPEN": asked} if asked else {}))
            stamp = self.tmp / "MANTISSA-BUILD.json"
            stamp.write_text(json.dumps({"prebuilt": "v1", **({"package": package} if package else {})}))
            from types import SimpleNamespace
            a = SimpleNamespace(port=None, host=None, api_key=None, gpus=None, gpu=None)
            with self.subTest(package=package, asked=asked), mock.patch("builtins.print"), \
                    mock.patch.object(self.M.S, "UI", None), mock.patch.object(self.M, "STAMP", stamp), \
                    mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual("--open" in self.M.server_command(cfg, a)[0], opens)

    def test_its_model_file_missing_still_stops_it(self):
        (self.tmp / "model.gguf").unlink()
        with self.assertRaises(SystemExit), mock.patch("builtins.print"):
            self.command(self.config())

    def test_a_failed_start_tells_the_window(self):
        note = self.tmp / "ready.json"
        with mock.patch.dict(os.environ, {"MANTISSA_APP_READY": str(note)}), mock.patch("builtins.print"), \
                mock.patch.object(self.M.S, "UI", None), self.assertRaises(SystemExit):
            self.M.S.fail("mantissa-ik2.json: the model file is missing", "run it with --setup")
        self.assertEqual(json.loads(note.read_text()), {"state": "failed", "why": "mantissa-ik2.json: the model file "
                                                        "is missing", "hint": "run it with --setup"})


class Package(unittest.TestCase):
    """What Mantissa.exe (packaging/windows/app) and the rest of the folder must agree on."""

    def test_the_bat_hands_75_and_76_to_the_window_without_waiting(self):
        bat = (PKG / "START-MANTISSA-APP.bat").read_text(encoding="utf-8")
        for code in ("75", "78"):
            self.assertIn(f'if "%rc%"=="{code}" exit /b {code}', bat)
        self.assertLess(bat.index("exit /b 78"), bat.rindex("pause"))
        main = (PKG / "app" / "src" / "main.rs").read_text(encoding="utf-8")
        self.assertIn(f"const UPDATE_EXIT: i64 = {APP.UPDATE_EXIT};", main)
        self.assertIn(f"const BUSY_EXIT: i64 = {APP.BUSY_EXIT};", main)
        self.assertIn('"START-MANTISSA.bat"', main)

    def test_the_server_zips_bat_only_runs_mantissa_py(self):
        """START-MANTISSA.bat of Mantissa-Server-Windows.zip: another program may run it - no key waited for, no window's
        starter, mantissa.py's exit code."""
        bat = (PKG / "START-MANTISSA-SERVER.bat").read_text(encoding="utf-8")
        lines = [ln.strip() for ln in bat.splitlines() if ln.strip() and not ln.startswith("rem")]
        self.assertEqual(lines[-2:], ['"python\\python.exe" mantissa.py %*', "exit /b %errorlevel%"])
        self.assertFalse([ln for ln in lines if "pause" in ln or "mantissa_app" in ln])

    def test_the_server_zip_is_the_apps_folder_without_its_window(self):
        import zipfile
        with mock.patch.object(sys, "path", [str(PKG), *sys.path]):
            import package_app as P
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        dist = tmp / P.NAME
        for f in (*P.APP_ONLY, "START-MANTISSA.bat", "README-WINDOWS.txt", "THIRD-PARTY.txt", "mantissa.py",
                  "serve/server.py", "build/mantissa.exe"):
            (dist / f).parent.mkdir(parents=True, exist_ok=True)
            (dist / f).write_text("the app's")
        (dist / "build" / "MANTISSA-BUILD.json").write_text('{"prebuilt": "v9.9.9", "archs": [75]}')
        with mock.patch("builtins.print"):
            P.server_zip(dist, tmp, "v9.9.9", "abc1234", "13.5.0")
        with zipfile.ZipFile(tmp / "Mantissa-Server-Windows.zip") as z:
            got = {n.removeprefix("Mantissa-Server/"): z.read(n).decode() for n in z.namelist()}
        self.assertEqual(sorted(got), sorted(["START-MANTISSA.bat", "README-WINDOWS.txt", "THIRD-PARTY.txt", "mantissa.py",
                                              "serve/server.py", "build/mantissa.exe", "build/MANTISSA-BUILD.json"]))
        self.assertEqual(got["mantissa.py"], "the app's")
        self.assertIn("mantissa.py %*\r\n", got["START-MANTISSA.bat"])
        self.assertIn("python\\python.exe mantissa.py --config", got["README-WINDOWS.txt"])
        self.assertNotIn("Mantissa.exe", got["THIRD-PARTY.txt"] + got["README-WINDOWS.txt"])
        self.assertEqual(json.loads(got["build/MANTISSA-BUILD.json"]),
                         {"prebuilt": "v9.9.9", "archs": [75], "package": "server"})
        self.assertEqual((tmp / "Mantissa-Server-Windows.zip.sha256").read_text().split(),
                         [P.sha256_file(tmp / "Mantissa-Server-Windows.zip"), "Mantissa-Server-Windows.zip"])

    def test_no_console_window(self):
        """Mantissa.exe runs START-MANTISSA.bat with no window (its output in a file), the bat waits for no key then,
        and the setup's Try again (tools/setup_web.py) is the exit code the window starts it again on."""
        main = (PKG / "app" / "src" / "main.rs").read_text(encoding="utf-8")
        self.assertIn("CREATE_NO_WINDOW", main)
        self.assertNotIn("CREATE_NEW_CONSOLE", main)
        self.assertIn('const OUTPUT: &str = "mantissa-output.log";', main)
        sys.path.insert(0, str(ROOT / "tools"))
        import setup_web
        self.assertIn(f"const RETRY_EXIT: i64 = {setup_web.RETRY_EXIT};", main)
        self.assertNotIn(setup_web.RETRY_EXIT, (APP.UPDATE_EXIT, APP.BUSY_EXIT, 76))   # (76: mantissa.py RESTART_EXIT)
        bat = (PKG / "START-MANTISSA-APP.bat").read_text(encoding="utf-8")
        self.assertLess(bat.index('if "%MANTISSA_APP%"=="1" exit /b %rc%'), bat.rindex("pause"))
        for f in ("index.html", "setup.css", "setup.js"):
            self.assertTrue((ROOT / "tools" / "setup_page" / f).is_file(), f)
        self.assertTrue((ROOT / "serve" / "web" / "fonts" / "manrope-latin-wght.woff2").is_file())

    def test_the_names_they_share(self):
        main = (PKG / "app" / "src" / "main.rs").read_text(encoding="utf-8")
        conf = json.loads((PKG / "app" / "tauri.conf.json").read_text(encoding="utf-8"))
        iss = (PKG / "mantissa.iss").read_text(encoding="utf-8")
        self.assertIn('"/api/app/quit"', main)
        self.assertIn("X-Mantissa-App", main)
        self.assertIn('const READY: &str = ".mantissa-app-ready.json";', main)
        self.assertIn("{localappdata}\\" + conf["identifier"], iss)    # (the window's storage goes on uninstall)
        self.assertIn('AppUserModelID: "Rccrd12.Mantissa"', iss)
        self.assertIn('"Rccrd12.Mantissa"', main)
        self.assertTrue(SRV.NOTIFICATIONS_KEYS[1][0].endswith("\\Rccrd12.Mantissa"))
        self.assertIn('Filename: "{app}\\Mantissa.exe"', iss)
        self.assertIn("window.mantissaStatus", (PKG / "app" / "splash" / "splash.js").read_text(encoding="utf-8"))
        self.assertIn("window.mantissaStatus", main)
        version = (ROOT / "VERSION").read_text().strip()
        self.assertEqual(conf["version"], version)
        self.assertIn(f'version = "{version}"', (PKG / "app" / "Cargo.toml").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
