"""mantissa_app.py - what START-MANTISSA.bat runs in Mantissa for Windows (packaging/windows/package_app.py puts both in
the installed folder).  The Start menu's "Mantissa" is Mantissa.exe, the app's window (packaging/windows/app): it runs
START-MANTISSA.bat with no window (MANTISSA_APP=1; its output in mantissa-output.log), and shows the setup's page
(tools/setup_web.py) the first time, the server's page after.

* Mantissa is already running (its console holds mantissa-app.lock): for Mantissa.exe, exit 78 (it starts this one
  once that one has ended); started by hand, the page opens in the browser - a second engine would not fit beside the
  first.
* Otherwise mantissa.py runs in this process, with the arguments given: the first time the setup - in the app's window
  (tools/setup_web.py: the PC check, the quant and the context as buttons, the model found on the PC or downloaded
  after asking with its progress, its pack), on its own screen in a console when run by hand - then the model; every
  later time the server straight away, with no model loaded
  (MANTISSA_START_UNLOADED: --start-unloaded): the window shows the page at once, on its Models page, where the model
  and its engine settings are chosen and Load loads it (a request loads it too).  Started by hand, the page opens in
  the browser instead.  Closing the window, or the console, stops Mantissa.
* The dashboard downloaded an update (serve/update.py: the release's Mantissa-Setup.exe, checked against its sha256,
  noted in .mantissa-update.json) and Mantissa ended for it: the installer runs silently once every program of this
  folder has ended - Mantissa.exe too (exit 75 tells it) - with no installer window, no admin, the models and the
  settings kept, and then Mantissa.exe opens the new version (started by hand: START-MANTISSA.bat --after-update; the
  browser's page that asked reloads by itself, no new tab).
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
HOLDER = HERE / ".mantissa-app.pid"    # (who holds it: Mantissa.exe offers to end it - "Close the other Mantissa")
DEFAULT_PORT = 8080
UPDATE_EXIT = 75                    # mantissa.py's exit after the dashboard's update (serve/update.py); Mantissa.exe's too
BUSY_EXIT = 78                      # (for Mantissa.exe) another Mantissa holds this folder (not 76: RESTART_EXIT)
APP_UPDATE = HERE / ".mantissa-update.json"
# what runs the installer once Mantissa has ended: PowerShell with no window (CREATE_NO_WINDOW), as it is on every
# Windows 10/11.  It waits for every program started from this folder (python.exe, the engine) to end, runs the
# installer silently into this folder, and starts Mantissa again whatever the installer answered (its log says why):
# Mantissa.exe when it was the app that updated, else START-MANTISSA.bat.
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
$app = Join-Path $root 'Mantissa.exe'
$wasApp = $env:MANTISSA_APP -eq '1'
Get-ChildItem Env: | Where-Object { $_.Name -like 'MANTISSA_*' } | ForEach-Object { Remove-Item ("Env:" + $_.Name) }
if ($wasApp -and (Test-Path $app)) {
  Start-Process -FilePath $app -WorkingDirectory $root
} else {
  Start-Process -FilePath (Join-Path $root 'START-MANTISSA.bat') -ArgumentList '--after-update' -WorkingDirectory $root
}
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
    try:
        HOLDER.write_text(str(os.getpid()), encoding="ascii")
    except OSError:
        pass
    return f


def app() -> bool:
    """Started by Mantissa.exe, the app's window (MANTISSA_APP=1)."""
    return os.environ.get("MANTISSA_APP") == "1"


def already_running() -> int:
    if app():
        print("Mantissa is already running in another window: this one starts once that one has ended.", flush=True)
        return BUSY_EXIT
    url = f"http://127.0.0.1:{port()}/"
    if answers(url + "web/manifest.webmanifest"):   # (the page's own file: /web/, not the root)
        print(f"Mantissa is already running: opening {url}", flush=True)
        webbrowser.open(url)
        return 0
    print("Mantissa is already starting in its other window: the page opens there when the model is ready.", flush=True)
    time.sleep(6)
    return 0


def setting_up(argv: list) -> bool:
    """Whether mantissa.py starts with the setup: asked for, or no model set up in this folder yet."""
    if "--setup" in argv:
        return True
    sys.path.insert(0, str(HERE / "tools"))
    try:
        import mantissa_names as N
        return not list(N.config_files(HERE))
    except Exception:  # noqa: BLE001 - mantissa.py decides
        return False


def tell_window(argv: list) -> None:
    """(Mantissa.exe) the setup starts: the window says so until the setup's page (tools/setup_web.py) replaces it."""
    note = os.environ.get("MANTISSA_APP_READY")
    if app() and note and setting_up(argv):
        try:
            Path(note).write_text(json.dumps({"state": "setup"}), encoding="utf-8")
        except OSError:
            pass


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


def main(argv: list) -> int:
    os.environ.setdefault("MANTISSA_START_UNLOADED", "1")   # (an app: it opens, then the model is chosen; 0: loaded)
    if "--after-update" in argv:
        argv = [x for x in argv if x != "--after-update"]
        os.environ["MANTISSA_OPEN"] = "0"      # (the browser's page that asked for it reloads by itself)
    lock = take_lock()
    if lock is None:
        return already_running()
    tell_window(argv)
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
        if not install_update():
            return 1
        return UPDATE_EXIT if app() else 0     # (Mantissa.exe ends too: the installer waits for it)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
