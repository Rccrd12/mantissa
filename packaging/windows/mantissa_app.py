"""mantissa_app.py - what the Start menu's "Mantissa" runs in Mantissa for Windows (START-MANTISSA.bat in the installed
folder; packaging/windows/package_app.py puts both there).

* Mantissa is already running (its console holds mantissa-app.lock): its window comes to the front (or the page opens
  in the browser), and that's all - a second engine would not fit beside the first.
* Otherwise mantissa.py runs in this console, with the arguments given: the first time the setup on its own screen
  (the PC check, the context, the model found on the PC or downloaded after asking, its pack), then the model; every
  later time the server straight away, with no model loaded (MANTISSA_START_UNLOADED: --start-unloaded): the page
  opens at once on its Models page, where the model and its engine settings are chosen and Load loads it (a request
  loads it too).  The page is in Mantissa's own window (mantissa_window.py: MANTISSA_WINDOW tells the server to use
  it; --browser: the browser instead) and the console is minimized; closing the window, or the console, stops
  Mantissa.
* The dashboard downloaded an update (serve/update.py: the release's Mantissa-Setup.exe, checked against its sha256,
  noted in .mantissa-update.json) and Mantissa ended for it: the installer runs silently once every program of this
  folder has ended - no installer window, no admin, the models and the settings kept - and then this folder's
  START-MANTISSA.bat starts the new version (--after-update: Mantissa's window opens again; in the browser, the page
  that asked reloads by itself, no new tab).
"""
from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = HERE / "mantissa-app.lock"
WINDOW = HERE / "mantissa_window.py"   # Mantissa's own window (the server opens it when the model is ready)
DEFAULT_PORT = 8080
UPDATE_EXIT = 75                    # mantissa.py's exit after the dashboard's update (serve/update.py)
APP_UPDATE = HERE / ".mantissa-update.json"
# what runs the installer once Mantissa has ended: PowerShell with no window (CREATE_NO_WINDOW), as it is on every
# Windows 10/11.  It waits for every program started from this folder (python.exe, the engine) to end, runs the
# installer silently into this folder, and starts Mantissa again whatever the installer answered (its log says why).
INSTALL_PS = r"""
$ErrorActionPreference = 'SilentlyContinue'
$root = $env:MANTISSA_ROOT
Wait-Process -Id ([int]$env:MANTISSA_PID) -Timeout 120
for ($i = 0; $i -lt 60; $i++) {
  $busy = Get-Process | Where-Object { $_.Path -and $_.Path.StartsWith($root + '\', 'OrdinalIgnoreCase') }
  if (-not $busy) { break }
  Start-Sleep -Seconds 1
}
$p = Start-Process -FilePath $env:MANTISSA_INSTALLER -Wait -PassThru -ArgumentList @(
  '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/NOCANCEL', ('/DIR="' + $root + '"'), ('/LOG="' + $env:MANTISSA_LOG + '"'))
Set-Content -Path ($env:MANTISSA_LOG + '.exit') -Value $p.ExitCode
Start-Process -FilePath (Join-Path $root 'START-MANTISSA.bat') -ArgumentList '--after-update' -WorkingDirectory $root
"""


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


def focus_window() -> bool:
    """Mantissa's window, when one is open, brought to the front."""
    if os.name != "nt" or not WINDOW.is_file():
        return False
    try:
        sys.path.insert(0, str(HERE))
        import mantissa_window
        return mantissa_window.focus()
    except Exception:  # noqa: BLE001 - the browser then
        return False


def already_running() -> int:
    url = f"http://127.0.0.1:{port()}/"
    if focus_window():
        print("Mantissa is already running: its window is in front.", flush=True)
        return 0
    if answers(url + "manifest.webmanifest"):
        print(f"Mantissa is already running: opening {url}", flush=True)
        webbrowser.open(url)
        return 0
    print("Mantissa is already starting in its other window: the page opens there when the model is ready.", flush=True)
    time.sleep(6)
    return 0


def install_update() -> bool:
    """The update the dashboard downloaded: its installer started (it waits for this process to end), True; False when
    there is none or it is gone (Mantissa then simply ends)."""
    try:
        note = json.loads(APP_UPDATE.read_text(encoding="utf-8"))
        APP_UPDATE.unlink()
    except (OSError, ValueError):
        return False
    installer = Path(str(note.get("installer") or ""))
    if os.name != "nt" or not installer.is_file():
        print(f"The update's installer is missing ({installer}): Mantissa did not update.", flush=True)
        return False
    print(f"Installing Mantissa {note.get('tag', '')}: this window closes, and Mantissa opens again in a minute or two.",
          flush=True)
    env = dict(os.environ, MANTISSA_ROOT=str(HERE), MANTISSA_PID=str(os.getpid()), MANTISSA_INSTALLER=str(installer),
               MANTISSA_LOG=str(installer.with_suffix(".log")))
    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    import base64
    cmd = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand",
           base64.b64encode(INSTALL_PS.encode("utf-16-le")).decode("ascii")]
    kw = dict(env=env, close_fds=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        subprocess.Popen(cmd, creationflags=flags | 0x01000000, **kw)   # (CREATE_BREAKAWAY_FROM_JOB: it outlives us)
    except OSError:                                                    # (a job that forbids breaking away)
        subprocess.Popen(cmd, creationflags=flags, **kw)
    return True


def use_window(argv: list) -> list:
    """MANTISSA_WINDOW for the server (serve/server.py, open_page): the page in Mantissa's window - unless --browser
    (taken out of the arguments, which go to mantissa.py) or MANTISSA_WINDOW=0 asks for the browser."""
    browser = "--browser" in argv or os.environ.get("MANTISSA_WINDOW") == "0"
    if browser or not WINDOW.is_file():
        os.environ.pop("MANTISSA_WINDOW", None)
    else:
        os.environ["MANTISSA_WINDOW"] = str(WINDOW)
    return [x for x in argv if x != "--browser"]


def main(argv: list) -> int:
    argv = use_window(argv)
    os.environ.setdefault("MANTISSA_START_UNLOADED", "1")   # (an app: it opens, then the model is chosen; 0: loaded)
    if "--after-update" in argv:
        argv = [x for x in argv if x != "--after-update"]
        if not os.environ.get("MANTISSA_WINDOW"):  # (the browser's page that asked for it reloads by itself; the
            os.environ["MANTISSA_OPEN"] = "0"      #  window closed with the version before: it opens again)
    lock = take_lock()
    if lock is None:
        return already_running()
    # (in this process, not a child: Ctrl+C and closing the window reach mantissa.py as they do from a terminal, and
    #  the lock lives exactly as long as it does)
    sys.argv = [str(HERE / "mantissa.py"), *argv]
    rc = 0
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    finally:
        lock.close()
    if rc == UPDATE_EXIT:
        return 0 if install_update() else 1
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
