#!/usr/bin/env python3
"""serve/ui_dev.py - Mantissa's app with the mock engine, to work on how it looks and behaves: no model, no GPU.

    python serve/ui_dev.py                  (START-UI-DEV.bat on Windows, ./ui-dev.sh elsewhere)
    python serve/ui_dev.py --browser        (the page in the browser instead of a window of its own)
    python serve/ui_dev.py --port 8091      (any other server.py option goes through as it is)

The app opens in a window of its own, as Mantissa for Windows does (Microsoft Edge WebView2 through pywebview, which
START-UI-DEV.bat installs in .venv-ui); without pywebview or WebView2 the page opens in the browser.  Closing the window
stops the server.  The page is http://127.0.0.1:8090/ (not 8095, Mantissa's own port, so both can run at once).
The window keeps its settings and chats in .ui-dev-webview here, apart from Mantissa's.
Started by Mantissa's own app (`Mantissa.exe --start START-UI-DEV.bat`, MANTISSA_APP=1) it only serves: the app's window
shows the page, and closing it stops the server.  `Mantissa.exe --start START-UI-DEV.bat --setup` first shows the setup's
page in the window (tools/setup_web.py) with a made-up setup: its steps, its questions, a download (nothing is checked
or installed; MANTISSA_DEMO_FAIL=1 ends it with a failure).
The answers are the files in serve/fixtures/ui_demo/, one a message in turn, round and round: headings, lists, code, a
table, a formula, a long reasoning, none at all.  Edit them, or add one, and start this again.
The files in serve/web are read at every request: change one and reload the page (F5, or right-click > Reload).
MANTISSA_MOCK_TOK_S sets the writing speed (default 120 characters a second; the mock writes a byte a token).
Nothing is written outside this folder: no config, no transcript, no server log, no models.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEMO = HERE / "fixtures" / "ui_demo"
STORAGE = ROOT / ".ui-dev-webview"                      # the window's settings and chats (WebView2's profile)
PORT = 8090
TITLE = "Mantissa (UI dev)"
BACKGROUND = "#17181b"                                  # the page's dark background: no white flash as it loads
SIZE, MIN_SIZE = (1280, 860), (420, 560)
READY_S = 60


def scripts() -> list[str]:
    files = sorted(DEMO.glob("*.md"))
    texts = [f.read_text(encoding="utf-8").strip() for f in files] or ["Ciao dal motore di prova."]
    return texts * 200                                  # (the mock repeats its last one: a long round instead)


def dev_env(env) -> None:
    env.setdefault("MANTISSA_MOCK_TOK_S", "120")
    env["MANTISSA_TRANSCRIPT"] = "0"
    env["MANTISSA_SERVER_LOG"] = "0"
    env["MANTISSA_ENGINE_WRAP_S"] = "0"                 # (closing the window stops at once, mid-answer too)
    env["CUDA_VISIBLE_DEVICES"] = ""                    # (the mock touches no GPU; this keeps anything it starts off one)
    env.pop("MANTISSA_RESTART_ON_UPDATE", None)


def with_port(args: list) -> tuple[list, int]:
    for i, x in enumerate(args):
        if x == "--port" and i + 1 < len(args):
            return args, int(args[i + 1])
        if x.startswith("--port="):
            return args, int(x.split("=", 1)[1])
    return ["--port", str(PORT)] + args, PORT


def serve(args: list) -> int:
    """The server itself, in this process: the mock engine with the demo answers (in memory: Windows' command line
    could not hold them)."""
    dev_env(os.environ)
    argv = [str(HERE / "server.py"), "--engine", "mock"]
    for s in scripts():
        argv += ["--script", s]
    sys.argv = argv + args
    sys.path.insert(0, str(ROOT))
    from serve import server
    return server.main()


def ready(url: str, proc) -> bool:
    end = time.time() + READY_S
    while time.time() < end and proc.poll() is None:
        try:
            with urllib.request.urlopen(url + "health", timeout=2) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(0.3)
    return False


def window(url: str) -> bool:
    """The page in a window of its own until it is closed; False when no window could open (no pywebview or
    WebView2)."""
    try:
        import webview
    except ImportError:
        print("[ui-dev] pywebview is not installed here: the page opens in the browser", flush=True)
        return False
    try:
        webview.create_window(TITLE, url, width=SIZE[0], height=SIZE[1], min_size=MIN_SIZE,
                              background_color=BACKGROUND, text_select=True)
        STORAGE.mkdir(exist_ok=True)
        webview.start(gui="edgechromium" if os.name == "nt" else None, private_mode=False, storage_path=str(STORAGE))
        return True
    except Exception as e:                              # (no WebView2 Runtime, no GUI toolkit ...)
        print(f"[ui-dev] the window did not open ({e}): the page opens in the browser", flush=True)
        return False


def demo_setup() -> bool:
    """`Mantissa.exe --start START-UI-DEV.bat --setup`: the setup's page (tools/setup_web.py) in the app's window with a
    made-up setup - its steps, its questions, a download - before the mock engine's page; nothing is checked or
    installed.  False: it was stopped, or nothing was "downloaded"."""
    sys.path.insert(0, str(ROOT / "tools"))
    import setup_web
    done = setup_web.run(lambda: setup_web.demo_body(float(os.environ.get("MANTISSA_DEMO_PACE", "1"))), "dev", None,
                         "START-UI-DEV.bat", os.environ.get("MANTISSA_APP_READY"),
                         os.environ.get("MANTISSA_APP_TOKEN", ""))
    return done is not None


def main(argv: list | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--serve"]:
        return serve(args[1:])
    if os.environ.get("MANTISSA_APP") == "1":           # (Mantissa.exe --start START-UI-DEV.bat: its window shows the
        args = [x for x in args if x != "--browser"]    # page and stops the server when closed; no window here)
        if "--setup" in args:                           # (... --setup: first a made-up setup in the window)
            args = [x for x in args if x != "--setup"]
            if not demo_setup():
                return 0
        return serve(with_port(args)[0])
    browser = "--browser" in args
    args = [x for x in args if x != "--browser"]
    args, port = with_port(args)
    env = dict(os.environ)
    dev_env(env)
    print("[ui-dev] the mock engine: no model, no GPU. Change serve/web and reload the page.", flush=True)
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--serve", "--parent-pipe", *args],
                            stdin=subprocess.PIPE, env=env)
    try:
        url = f"http://127.0.0.1:{port}/"
        if not ready(url, proc):
            if proc.poll() is None:
                print("[ui-dev] the server did not answer", flush=True)
            return proc.poll() or 1
        if browser or not window(url):
            webbrowser.open(url)
            print("[ui-dev] Ctrl+C or closing this window stops it.", flush=True)
            proc.wait()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            proc.stdin.close()                          # (--parent-pipe: the server stops when it closes)
        except OSError:
            pass
        try:
            proc.wait(timeout=15)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
