"""serve/test_app_window.py - Mantissa's own window in Mantissa for Windows (packaging/windows/mantissa_window.py): the
server's --open hands the page to it (open_page, MANTISSA_WINDOW), closing it stops the server, a window that can't
start falls back to the browser, its place comes back, mantissa_app.py asks for it or for the browser.  No window is
shown here (the release workflow's mantissa_window.py --self-test shows one on Windows).

    python -m unittest serve.test_app_window -v
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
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


W = load("mantissa_window")
APP = load("mantissa_app")


class OpenPage(unittest.TestCase):
    """serve/server.py open_page: the window when MANTISSA_WINDOW names one that shows, else the browser."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.stops = []

    def fake_window(self, body: str) -> Path:
        p = self.tmp / "mantissa_window.py"
        p.write_text("calls = []\ndef show(url, on_closed):\n" + body, encoding="utf-8")
        return p

    def open(self, env: dict):
        with mock.patch.dict(os.environ, env), mock.patch("webbrowser.open") as browser, \
                mock.patch("builtins.print"):
            how = SRV.open_page("http://127.0.0.1:8080/", self.stops.append)
        return how, browser

    def test_without_a_window_the_browser(self):
        env = {k: v for k, v in os.environ.items() if k != "MANTISSA_WINDOW"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch("webbrowser.open") as browser:
            self.assertEqual(SRV.open_page("http://127.0.0.1:8080/", self.stops.append), "browser")
        browser.assert_called_once_with("http://127.0.0.1:8080/")

    def test_the_window_and_closing_it_stops_the_server(self):
        p = self.fake_window("    import builtins\n    builtins._mw_closed = on_closed\n"
                             "    return url.endswith(':8080/')\n")
        how, browser = self.open({"MANTISSA_WINDOW": str(p)})
        self.assertEqual(how, "window")
        browser.assert_not_called()
        self.assertEqual(self.stops, [])
        import builtins
        builtins._mw_closed()                           # the person closes the window
        del builtins._mw_closed
        self.assertEqual(self.stops, ["Mantissa's window was closed"])

    def test_a_window_that_does_not_show_or_breaks_the_browser(self):
        for body in ("    return False\n", "    raise OSError('no pythonw')\n"):
            how, browser = self.open({"MANTISSA_WINDOW": str(self.fake_window(body))})
            self.assertEqual(how, "browser", body)
            browser.assert_called_once_with("http://127.0.0.1:8080/")
        how, browser = self.open({"MANTISSA_WINDOW": str(self.tmp / "gone.py")})
        self.assertEqual(how, "browser")


class Window(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_the_state_file_merges_and_forgets(self):
        self.assertEqual(W.read_state(self.tmp), {})
        W.write_state(self.tmp, pid=12, server=34)
        W.write_state(self.tmp, bounds=[1, 2, 900, 700], pid=None)
        self.assertEqual(W.read_state(self.tmp), {"server": 34, "bounds": [1, 2, 900, 700]})
        (self.tmp / W.STATE).write_text("[not a dict]")
        self.assertEqual(W.read_state(self.tmp), {})
        self.assertEqual([p.name for p in self.tmp.iterdir()], [W.STATE])     # (no temporary file left)

    def test_its_place_comes_back_on_a_screen_that_is_there(self):
        screens = [SimpleNamespace(x=0, y=0, width=1920, height=1080)]
        self.assertEqual(W.geometry({}, screens), {"width": W.SIZE[0], "height": W.SIZE[1], "maximized": False})
        g = W.geometry({"bounds": [100, 50, 1000, 700], "maximized": True}, screens)
        self.assertEqual(g, {"width": 1000, "height": 700, "x": 100, "y": 50, "maximized": True})
        # a monitor unplugged since: the size stays, the place does not (it would open out of sight)
        g = W.geometry({"bounds": [2500, 50, 1000, 700]}, screens)
        self.assertNotIn("x", g)
        self.assertEqual((g["width"], g["height"]), (1000, 700))
        # never smaller than the page needs
        g = W.geometry({"bounds": [0, 0, 10, 10]}, screens)
        self.assertEqual((g["width"], g["height"]), W.MIN_SIZE)
        self.assertEqual(W.geometry({"bounds": ["a", 0, 1, 1]}, screens)["width"], W.SIZE[0])

    def test_closed_by_the_person_stops_mantissa(self):
        closed = []
        with mock.patch.object(W.webbrowser, "open") as browser:
            W.watch(lambda: W.CLOSED, "http://x/", lambda: closed.append(1), time.monotonic())
        self.assertEqual(closed, [1])
        browser.assert_not_called()

    def test_a_window_that_could_not_start_leaves_the_page_to_the_browser(self):
        closed = []
        with mock.patch.object(W.webbrowser, "open") as browser, mock.patch("builtins.print"):
            W.watch(lambda: 1, "http://x/", lambda: closed.append(1), time.monotonic())      # crashed at once
            browser.assert_called_once_with("http://x/")
            browser.reset_mock()
            W.watch(lambda: W.FALLBACK, "http://x/", lambda: closed.append(1), time.monotonic())  # opened it itself
            W.watch(lambda: 1, "http://x/", lambda: closed.append(1), time.monotonic() - 3600)  # ended with Mantissa
            W.watch(lambda: None, "http://x/", lambda: closed.append(1), None)                # watched, not started
            browser.assert_not_called()
        self.assertEqual(closed, [])

    def test_show_starts_the_window_without_a_console_and_watches_it(self):
        started = []

        class Proc:
            def __init__(self, cmd, **kw):
                started.append((cmd, kw))

            def wait(self):
                return W.CLOSED
        closed = []
        with mock.patch.object(W, "running", return_value=0), mock.patch.object(W, "console_window", return_value=77), \
                mock.patch.object(W, "show_console") as console:
            self.assertTrue(W.show("http://127.0.0.1:8080/", lambda: closed.append(1), root=self.tmp, popen=Proc))
            for _ in range(100):
                if closed:
                    break
                time.sleep(0.02)
        cmd, kw = started[0]
        self.assertEqual(cmd[1:], [str(PKG / "mantissa_window.py"), "http://127.0.0.1:8080/", "--console", "77"])
        self.assertEqual(kw["stdin"], subprocess.DEVNULL)
        self.assertEqual(kw["cwd"], str(self.tmp))
        self.assertEqual(closed, [1])
        console.assert_called_once_with(77, 7)                             # minimized, the focus left to the window
        self.assertEqual(W.read_state(self.tmp)["server"], os.getpid())    # (the window watches this server)

    def test_a_server_started_again_takes_the_window_that_is_open(self):
        closed = []
        with mock.patch.object(W, "running", return_value=4242), \
                mock.patch.object(W, "console_window", return_value=0), \
                mock.patch.object(W, "wait_pid", return_value=W.CLOSED) as wait:
            self.assertTrue(W.show("http://127.0.0.1:8080/", lambda: closed.append(1), root=self.tmp,
                                   popen=lambda *a, **k: self.fail("a second window")))
            for _ in range(100):
                if closed:
                    break
                time.sleep(0.02)
        wait.assert_called_with(4242)
        self.assertEqual(closed, [1])

    def test_show_is_for_windows(self):
        if os.name != "nt":
            self.assertFalse(W.show("http://x/", lambda: None, root=self.tmp))
            self.assertFalse(W.alive(os.getpid()))
            self.assertEqual(W.running(self.tmp), 0)

    def test_the_right_click_menu_keeps_the_editing_commands(self):
        class Items(list):
            Count = property(len)

            def RemoveAt(self, i):
                del self[i]
        item = lambda name, kind="Command": SimpleNamespace(Name=name, Kind=kind)   # noqa: E731
        items = Items([item("back"), item("reload"), item("other", "Separator"), item("cut"), item("copy"),
                       item("paste"), item("other", "Separator"), item("other", "Separator"), item("selectAll"),
                       item("other", "Separator"), item("inspectElement")])
        args = SimpleNamespace(MenuItems=items, Handled=False)
        W.trim_menu(None, args)
        self.assertEqual([(i.Name, i.Kind) for i in items],
                         [("cut", "Command"), ("copy", "Command"), ("paste", "Command"), ("other", "Separator"),
                          ("selectAll", "Command")])
        self.assertFalse(args.Handled)
        nothing = SimpleNamespace(MenuItems=Items([item("back"), item("other", "Separator"), item("print")]),
                                  Handled=False)
        W.trim_menu(None, nothing)
        self.assertTrue(nothing.Handled)                                   # (no empty menu)

    def test_without_pywebview_the_browser(self):
        with mock.patch.dict(sys.modules, {"webview": None}), mock.patch.object(W.webbrowser, "open") as browser, \
                mock.patch("builtins.print"):
            self.assertEqual(W.run("http://127.0.0.1:8080/", data=self.tmp), W.FALLBACK)
        browser.assert_called_once_with("http://127.0.0.1:8080/")

    def test_its_command_line(self):
        with mock.patch("builtins.print"):
            self.assertEqual(W.main([]), 2)
        with mock.patch.object(W, "run", return_value=W.CLOSED) as run:
            self.assertEqual(W.main(["http://127.0.0.1:8080/", "--console", "99"]), W.CLOSED)
        run.assert_called_once_with("http://127.0.0.1:8080/", console=99)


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
    """mantissa_app.py: MANTISSA_WINDOW for the server, --browser for the browser; after an update the window opens
    again (MANTISSA_OPEN=0 only for the browser's page, which reloads by itself)."""

    def env(self, **kw):
        base = {k: v for k, v in os.environ.items() if k not in ("MANTISSA_WINDOW", "MANTISSA_OPEN")}
        return mock.patch.dict(os.environ, {**base, **kw}, clear=True)

    def test_the_window_unless_the_browser_is_asked_for(self):
        with self.env():
            self.assertEqual(APP.use_window(["--setup"]), ["--setup"])
            self.assertEqual(os.environ["MANTISSA_WINDOW"], str(PKG / "mantissa_window.py"))
        with self.env():
            self.assertEqual(APP.use_window(["--browser", "--port", "9000"]), ["--port", "9000"])
            self.assertNotIn("MANTISSA_WINDOW", os.environ)
        with self.env(MANTISSA_WINDOW="0"):
            APP.use_window([])
            self.assertNotIn("MANTISSA_WINDOW", os.environ)
        with self.env(), mock.patch.object(APP, "WINDOW", PKG / "gone.py"):
            APP.use_window([])
            self.assertNotIn("MANTISSA_WINDOW", os.environ)

    def test_after_an_update(self):
        for argv, opens in ((["--after-update"], None), (["--after-update", "--browser"], "0")):
            with self.env(), mock.patch.object(APP, "take_lock", return_value=None), \
                    mock.patch.object(APP, "already_running", return_value=0):
                self.assertEqual(APP.main(argv), 0)
                self.assertEqual(os.environ.get("MANTISSA_OPEN"), opens, argv)


if __name__ == "__main__":
    unittest.main()
