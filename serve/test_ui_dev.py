"""serve/test_ui_dev.py - serve/ui_dev.py: the mock engine with the demo answers on 8090, no GPU, in a window of its own
(a stand-in pywebview here) that stops the server when it closes.

    python -m pytest serve/test_ui_dev.py
"""
from __future__ import annotations

import os
import socket
import sys
import types
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server, ui_dev  # noqa: E402

DEV_ENV = ("MANTISSA_MOCK_TOK_S", "MANTISSA_TRANSCRIPT", "MANTISSA_SERVER_LOG", "MANTISSA_ENGINE_WRAP_S",
           "CUDA_VISIBLE_DEVICES")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_demo_answers_each_end_their_reasoning():
    texts = sorted(ui_dev.DEMO.glob("*.md"))
    assert texts
    for f in texts:
        assert "</think>" in f.read_text(encoding="utf-8"), f.name   # (the chat template opens the reasoning)


def test_port():
    assert ui_dev.with_port([]) == (["--port", "8090"], 8090)
    assert ui_dev.with_port(["--port", "8091"]) == (["--port", "8091"], 8091)
    assert ui_dev.with_port(["--port=8092"])[1] == 8092


def test_serve_argv(monkeypatch):
    seen = {}
    monkeypatch.setattr(server, "main", lambda: seen.setdefault("argv", list(sys.argv)) and 0)
    for k in DEV_ENV:
        monkeypatch.setenv(k, "x")                      # (restored after the test: serve() sets them)
    monkeypatch.delenv("MANTISSA_MOCK_TOK_S")
    ui_dev.main(["--serve", "--port", "8090"])
    a = seen["argv"]
    assert a[1:3] == ["--engine", "mock"] and a[-2:] == ["--port", "8090"] and "--open" not in a
    assert a.count("--script") >= len(list(ui_dev.DEMO.glob("*.md"))) * 2
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["MANTISSA_TRANSCRIPT"] == "0"
    assert os.environ["MANTISSA_MOCK_TOK_S"] == "120"


def test_window_then_closed_stops_the_server(monkeypatch, tmp_path):
    port, seen = free_port(), {}
    fake = types.ModuleType("webview")

    def create_window(title, url, **kw):
        seen["title"], seen["url"] = title, url
        with urllib.request.urlopen(url, timeout=5) as r:          # (the page is served while the window is open)
            seen["page"] = r.status

    def start(**kw):
        seen["start"] = kw                              # (returns: the window was closed)
    fake.create_window, fake.start = create_window, start
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr(ui_dev, "STORAGE", tmp_path / "wv")
    monkeypatch.setattr(ui_dev.webbrowser, "open", lambda url: seen.setdefault("browser", url))
    assert ui_dev.main(["--port", str(port)]) == 0
    assert seen["url"] == f"http://127.0.0.1:{port}/" and seen["page"] == 200 and "browser" not in seen
    assert seen["start"]["storage_path"] == str(tmp_path / "wv") and seen["start"]["private_mode"] is False
    try:                                                # (the server stopped with the window: nothing answers)
        urllib.request.urlopen(seen["url"] + "health", timeout=2)
        raise AssertionError("the server still answers")
    except OSError:
        pass


def test_no_pywebview_the_browser(monkeypatch):
    monkeypatch.setitem(sys.modules, "webview", None)   # (import webview: ImportError)
    assert ui_dev.window("http://127.0.0.1:1/") is False


def test_started_by_the_app_it_only_serves(monkeypatch):
    seen = {}
    monkeypatch.setenv("MANTISSA_APP", "1")
    for k in DEV_ENV:
        monkeypatch.setenv(k, "x")
    monkeypatch.setattr(ui_dev, "serve", lambda args: seen.setdefault("args", args) and 0)
    monkeypatch.setattr(ui_dev, "window", lambda url: seen.setdefault("window", url))
    monkeypatch.setattr(ui_dev.webbrowser, "open", lambda url: seen.setdefault("browser", url))
    ui_dev.main(["--browser"])
    assert seen == {"args": ["--port", "8090"]}
