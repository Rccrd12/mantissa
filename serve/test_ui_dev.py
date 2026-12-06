"""serve/test_ui_dev.py - serve/ui_dev.py: the mock engine with the demo answers on 8090, no GPU, in a window of its own
(a stand-in pywebview here) that stops the server when it closes; started by Mantissa's app, it only serves.

    python -m unittest serve.test_ui_dev
"""
from __future__ import annotations

import os
import socket
import sys
import tempfile
import types
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server, ui_dev  # noqa: E402

DEV_ENV = ("MANTISSA_MOCK_TOK_S", "MANTISSA_TRANSCRIPT", "MANTISSA_SERVER_LOG", "MANTISSA_ENGINE_WRAP_S",
           "CUDA_VISIBLE_DEVICES", "MANTISSA_APP")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class UiDev(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ)               # (restored after each test: main() and serve() set them)
        env.start()
        self.addCleanup(env.stop)
        for k in DEV_ENV:
            os.environ.pop(k, None)

    def test_demo_answers_each_end_their_reasoning(self):
        texts = sorted(ui_dev.DEMO.glob("*.md"))
        self.assertTrue(texts)
        for f in texts:
            self.assertIn("</think>", f.read_text(encoding="utf-8"), f.name)   # (the template opens the reasoning)

    def test_port(self):
        self.assertEqual(ui_dev.with_port([]), (["--port", "8090"], 8090))
        self.assertEqual(ui_dev.with_port(["--port", "8091"]), (["--port", "8091"], 8091))
        self.assertEqual(ui_dev.with_port(["--port=8092"])[1], 8092)

    def test_serve_argv(self):
        seen = {}
        with mock.patch.object(server, "main", lambda: seen.setdefault("argv", list(sys.argv)) and 0), \
                mock.patch.object(sys, "argv", list(sys.argv)):
            ui_dev.main(["--serve", "--port", "8090"])
        a = seen["argv"]
        self.assertEqual(a[1:3], ["--engine", "mock"])
        self.assertEqual(a[-2:], ["--port", "8090"])
        self.assertNotIn("--open", a)
        self.assertGreaterEqual(a.count("--script"), len(list(ui_dev.DEMO.glob("*.md"))) * 2)
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(os.environ["MANTISSA_TRANSCRIPT"], "0")
        self.assertEqual(os.environ["MANTISSA_MOCK_TOK_S"], "120")

    def test_window_then_closed_stops_the_server(self):
        port, seen = free_port(), {}
        fake = types.ModuleType("webview")

        def create_window(title, url, **kw):
            seen["url"] = url
            with urllib.request.urlopen(url, timeout=5) as r:      # (the page is served while the window is open)
                seen["page"] = r.status

        def start(**kw):
            seen["start"] = kw                          # (returns: the window was closed)
        fake.create_window, fake.start = create_window, start
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"webview": fake}), \
                mock.patch.object(ui_dev, "STORAGE", Path(tmp) / "wv"), \
                mock.patch.object(ui_dev.webbrowser, "open", lambda url: seen.setdefault("browser", url)):
            self.assertEqual(ui_dev.main(["--port", str(port)]), 0)
            self.assertEqual(seen["start"]["storage_path"], str(Path(tmp) / "wv"))
        self.assertEqual(seen["url"], f"http://127.0.0.1:{port}/")
        self.assertEqual(seen["page"], 200)
        self.assertNotIn("browser", seen)
        self.assertIs(seen["start"]["private_mode"], False)
        with self.assertRaises(OSError):                # (the server stopped with the window: nothing answers)
            urllib.request.urlopen(seen["url"] + "health", timeout=2)

    def test_no_pywebview_the_browser(self):
        with mock.patch.dict(sys.modules, {"webview": None}):     # (import webview: ImportError)
            self.assertIs(ui_dev.window("http://127.0.0.1:1/"), False)

    def test_started_by_the_app_it_only_serves(self):
        seen = {}
        os.environ["MANTISSA_APP"] = "1"
        with mock.patch.object(ui_dev, "serve", lambda args: seen.setdefault("args", args) and 0), \
                mock.patch.object(ui_dev, "window", lambda url: seen.setdefault("window", url)), \
                mock.patch.object(ui_dev.webbrowser, "open", lambda url: seen.setdefault("browser", url)):
            ui_dev.main(["--browser"])
        self.assertEqual(seen, {"args": ["--port", "8090"]})


if __name__ == "__main__":
    unittest.main()
