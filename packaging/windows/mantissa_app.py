"""mantissa_app.py - what the Start menu's "Mantissa" runs in Mantissa for Windows (START-MANTISSA.bat in the installed
folder; packaging/windows/package_app.py puts both there).

* Mantissa is already running (its window holds mantissa-app.lock): the page opens in the browser, and that's all -
  a second engine would not fit beside the first.
* Otherwise mantissa.py runs in this window, with the arguments given: the first time the setup on its own screen
  (the PC check, the context, the model found on the PC or downloaded after asking, its pack), then the model; every
  later time the model straight away.  The page opens in the browser when the model is ready; closing the window
  stops Mantissa.
"""
from __future__ import annotations

import json
import os
import runpy
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = HERE / "mantissa-app.lock"
DEFAULT_PORT = 8080


def port() -> int:
    """The port of the most recently used model's config (mantissa-*.json beside this file), else 8080."""
    sys.path.insert(0, str(HERE / "tools"))
    try:
        import mantissa_names as N
        cfgs = sorted(N.config_files(HERE), key=lambda p: p.stat().st_mtime, reverse=True)
    except Exception:  # noqa: BLE001 - a broken install: mantissa.py says what is wrong
        cfgs = []
    for c in cfgs:
        try:
            return int(json.loads(c.read_text(encoding="utf-8-sig")).get("port") or DEFAULT_PORT)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return DEFAULT_PORT


def answers(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


def take_lock():
    """mantissa-app.lock held for as long as this window runs Mantissa (the OS lets it go when the process ends, even
    killed); None when another window holds it."""
    f = open(LOCK, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def already_running() -> int:
    url = f"http://127.0.0.1:{port()}/"
    if answers(url + "manifest.webmanifest"):
        print(f"Mantissa is already running: opening {url}", flush=True)
        webbrowser.open(url)
        return 0
    print("Mantissa is already starting in its other window: the page opens there when the model is ready.", flush=True)
    time.sleep(6)
    return 0


def main(argv: list) -> int:
    lock = take_lock()
    if lock is None:
        return already_running()
    # (in this process, not a child: Ctrl+C and closing the window reach mantissa.py as they do from a terminal, and
    #  the lock lives exactly as long as it does)
    sys.argv = [str(HERE / "mantissa.py"), *argv]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    finally:
        lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
