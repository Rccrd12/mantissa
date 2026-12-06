"""mantissa_window.py - Mantissa's own window in Mantissa for Windows: the page in a window of its own (Microsoft Edge
WebView2, through pywebview), with Mantissa's name and icon in the taskbar, instead of a tab in the browser.
packaging/windows/package_app.py puts it beside mantissa_app.py.

* The server opens it when the model is ready (serve/server.py, open_page: MANTISSA_WINDOW, which mantissa_app.py sets,
  names this file): show() starts it with pythonw.exe - no console of its own - and watches it.  Closing the window
  stops Mantissa, as closing its console did (the window's exit code CLOSED says the person closed it).
* Mantissa's console (the setup's screen, then the model's dashboard and log) is minimized while the window shows the
  page, and comes back when the server ends - the window closed (Mantissa stopping), the server stopped by itself, or
  started again (a model switch, new engine settings: the console shows it loading; the window stays, and the new
  server minimizes the console again and watches the same window: its pid in .mantissa-window.json).
* Without the WebView2 Runtime (or pywebview) the page opens in the browser, as before (exit FALLBACK);
  START-MANTISSA.bat --browser asks for the browser.
* What the page keeps - its settings and the chats (localStorage, IndexedDB) - is in the folder "webview" here (an
  update keeps it).  A browser keeps its own: chats written in a browser before stay in that browser.
* Links to other sites open in the browser; a download asks where to save it; right-click offers the editing commands
  (cut, copy, paste ...), not the browser's navigation.  The size and place of the window, and whether it was
  maximized, come back at the next start.

    pythonw.exe mantissa_window.py http://127.0.0.1:8080/ [--console HWND]
    python.exe mantissa_window.py --self-test     (the release workflow: a window on a page of its own, then closed)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE = ".mantissa-window.json"     # {"pid": the window, "server": the server it serves, "bounds", "maximized"}
DATA = "webview"                    # WebView2's profile: the page's storage, its cache
APP_ID = "Rccrd12.Mantissa"         # the Start menu's "Mantissa" has it too (mantissa.iss): one taskbar button, pinned
TITLE = "Mantissa"
CLOSED, FALLBACK = 0, 3             # the window's exit codes: the person closed it / the page went to the browser
BACKGROUND = "#17181b"              # the page's dark background (index.html's theme-color): no white flash as it loads
SIZE, MIN_SIZE = (1280, 860), (420, 560)
QUICK_S = 20                        # a window that ended sooner, not closed by the person, did not start: the browser
LOAD_S = 45                         # the page not loaded by then (WebView2 did not start): the browser
# the browser's own entries in WebView2's right-click menu, left out: the page is the app, not a site in a browser
NOT_IN_MENU = {"back", "forward", "reload", "saveAs", "print", "createQrCode", "inspectElement", "share", "webCapture",
               "openLinkInNewWindow", "saveLinkAs", "sendTabToSelf", "readAloud", "translate", "addToCollections"}
WIN = os.name == "nt"


# ------------------------------------------------------------------------------------------------ the state file
def read_state(root: Path = HERE) -> dict:
    try:
        s = json.loads((Path(root) / STATE).read_text(encoding="utf-8"))
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def write_state(root: Path = HERE, **changes) -> None:
    """Merged into .mantissa-window.json (a value None: taken out), written whole or not at all."""
    s = read_state(root)
    for k, v in changes.items():
        if v is None:
            s.pop(k, None)
        else:
            s[k] = v
    path = Path(root) / STATE
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(s), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass


# ------------------------------------------------------------------------------------------------ processes (Windows)
STILL_ACTIVE = 259
SYNCHRONIZE, QUERY_LIMITED = 0x00100000, 0x1000


def _k32():
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                             ctypes.POINTER(wintypes.DWORD)]
    k.GetConsoleWindow.restype = wintypes.HWND
    return k


def alive(pid, inside: Path | None = None) -> bool:
    """Process `pid` runs (and its program is in the folder `inside`: not another program that got the same pid)."""
    if not WIN or not isinstance(pid, int) or pid <= 0:
        return False
    import ctypes
    from ctypes import wintypes
    k = _k32()
    h = k.OpenProcess(QUERY_LIMITED, False, pid)
    if not h:
        return False
    try:
        code = wintypes.DWORD()
        if not k.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != STILL_ACTIVE:
            return False
        if inside is None:
            return True
        buf, n = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
        if not k.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
            return False
        return buf.value.lower().startswith(str(Path(inside).resolve()).lower() + "\\")
    finally:
        k.CloseHandle(h)


def wait_pid(pid: int):
    """Waits for process `pid` (not a child) to end: its exit code (None: it could not be waited for)."""
    if not WIN:
        return None
    import ctypes
    from ctypes import wintypes
    k = _k32()
    h = k.OpenProcess(SYNCHRONIZE | QUERY_LIMITED, False, pid)
    if not h:
        return None
    try:
        k.WaitForSingleObject(h, 0xFFFFFFFF)
        code = wintypes.DWORD()
        return code.value if k.GetExitCodeProcess(h, ctypes.byref(code)) else None
    finally:
        k.CloseHandle(h)


def console_window() -> int:
    """This process's console window (Mantissa's: the server runs in it), 0: none."""
    if not WIN:
        return 0
    try:
        return int(_k32().GetConsoleWindow() or 0)
    except (AttributeError, OSError):
        return 0


def show_console(hwnd: int, how: int) -> None:
    """ShowWindow on the console: 7 minimized without taking the focus, 9 restored (and brought to the front)."""
    if not WIN or not hwnd:
        return
    try:
        import ctypes
        u = ctypes.WinDLL("user32")
        u.ShowWindow(ctypes.c_void_p(hwnd), how)
        if how == 9:
            u.SetForegroundWindow(ctypes.c_void_p(hwnd))
    except (AttributeError, OSError):
        pass


def running(root: Path = HERE) -> int:
    """The pid of Mantissa's window when one is open (0: none)."""
    pid = read_state(root).get("pid")
    return pid if isinstance(pid, int) and alive(pid, HERE) else 0


def focus(root: Path = HERE) -> bool:
    """Mantissa's window brought to the front (restored when minimized); False when none is open."""
    pid = running(root)
    if not pid:
        return False
    import ctypes
    from ctypes import wintypes
    u = ctypes.WinDLL("user32")
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        owner, h = wintypes.DWORD(), ctypes.c_void_p(hwnd)
        u.GetWindowThreadProcessId(h, ctypes.byref(owner))
        if owner.value == pid and u.IsWindowVisible(h) and u.GetWindowTextLengthW(h):
            found.append(hwnd)
            return False
        return True
    u.EnumWindows(each, 0)
    if not found:
        return False
    hwnd = ctypes.c_void_p(found[0])
    if u.IsIconic(hwnd):
        u.ShowWindow(hwnd, 9)
    u.keybd_event(0x12, 0, 0, 0)                     # (an Alt press: Windows lets the next SetForegroundWindow through)
    u.keybd_event(0x12, 0, 2, 0)
    u.SetForegroundWindow(hwnd)
    return True


# ------------------------------------------------------------------------------------------------ the server's side
def pythonw() -> str:
    exe = Path(sys.executable)
    w = exe.with_name("pythonw.exe")
    return str(w) if w.is_file() else str(exe)


def show(url: str, on_closed, root: Path = HERE, popen=subprocess.Popen) -> bool:
    """Called by the server when the model is ready: the page in Mantissa's window - the one already open (the server
    started again), else a new one - and on_closed() when the person closes it.  The console is minimized.  False when
    there is no window to show (the server opens the browser)."""
    if not WIN and popen is subprocess.Popen:
        return False
    console = console_window()
    write_state(root, server=os.getpid())               # (the window watches it: the console comes back when it ends)
    pid = running(root)
    if pid:
        threading.Thread(target=watch, args=(lambda: wait_pid(pid), url, on_closed, None), daemon=True,
                         name="mantissa-window").start()
    else:
        cmd = [pythonw(), str(Path(__file__).resolve()), url]
        if console:
            cmd += ["--console", str(console)]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        p = popen(cmd, cwd=str(root), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                  close_fds=True, creationflags=flags)
        threading.Thread(target=watch, args=(p.wait, url, on_closed, time.monotonic()), daemon=True,
                         name="mantissa-window").start()
    show_console(console, 7)
    return True


def watch(wait, url: str, on_closed, started) -> None:
    """The window ended: closed by the person - on_closed(); ended by itself right after it started (it could not
    start) - the page in the browser.  FALLBACK: it opened the browser itself."""
    code = wait()
    if code == CLOSED:
        on_closed()
    elif code != FALLBACK and started is not None and time.monotonic() - started < QUICK_S:
        print(f"[mantissa] Mantissa's window did not start (exit {code}): opening the page in the browser", flush=True)
        webbrowser.open(url)


# ------------------------------------------------------------------------------------------------ the window
def fallback(url: str, why: str) -> int:
    print(f"mantissa_window: {why} - the page opens in the browser", file=sys.stderr, flush=True)
    webbrowser.open(url)
    return FALLBACK


def on_screen(bounds, screens) -> bool:
    """Whether a window at `bounds` (x, y, width, height) shows its title bar on one of the screens (a monitor
    unplugged since: it would open out of sight)."""
    try:
        x, y, w, _ = (int(v) for v in bounds)
    except (TypeError, ValueError):
        return False
    for s in screens or []:
        if s.x <= x + w // 2 < s.x + s.width and s.y <= y + 10 < s.y + s.height:
            return True
    return False


def geometry(state: dict, screens) -> dict:
    """create_window's size and place from the last window's."""
    out = {"width": SIZE[0], "height": SIZE[1]}
    try:
        x, y, w, h = (int(v) for v in state.get("bounds"))
    except (TypeError, ValueError):
        x = None                                     # (none saved, or not four numbers: the default size, centred)
    if x is not None:
        out.update(width=max(MIN_SIZE[0], w), height=max(MIN_SIZE[1], h))
        if on_screen((x, y, w, h), screens):
            out.update(x=x, y=y)
    out["maximized"] = bool(state.get("maximized"))
    return out


def trim_menu(_sender, args) -> None:
    """WebView2's right-click menu without the browser's entries (and without separators left at its ends or twice)."""
    items = args.MenuItems
    for i in range(items.Count - 1, -1, -1):
        if str(items[i].Name) in NOT_IN_MENU:
            items.RemoveAt(i)
    prev_sep = True
    for i in range(items.Count - 1, -1, -1):
        sep = str(items[i].Kind) == "Separator"
        if sep and (prev_sep or i == 0):
            items.RemoveAt(i)
        prev_sep = sep
    while items.Count and str(items[0].Kind) == "Separator":
        items.RemoveAt(0)
    if not items.Count:
        args.Handled = True


def run(url: str, data: Path = HERE, console: int = 0, check=None) -> int:
    """The window, until it closes: CLOSED, or FALLBACK when it could not show the page (which then opens in the
    browser).  `data`: where its profile and state go; `check(window)`: the self-test's, once the page has loaded."""
    try:
        import webview
        from webview.platforms import winforms       # (pythonnet and .NET; it also looks for WebView2)
    except Exception as e:                           # noqa: BLE001 - whatever stops it, the browser still works
        return fallback(url, f"pywebview did not load ({type(e).__name__}: {e})")
    if not getattr(winforms, "is_chromium", False):
        # (pywebview would use Internet Explorer's engine instead, which can't run the page)
        return fallback(url, "the Microsoft Edge WebView2 Runtime is not installed")
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    except (AttributeError, OSError):
        pass
    data = Path(data)
    write_state(data, pid=os.getpid())
    try:
        screens = webview.screens
        screens = screens() if callable(screens) else screens
    except Exception:                                # noqa: BLE001
        screens = []
    g = geometry(read_state(data), screens)
    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    window = webview.create_window(TITLE, url, min_size=MIN_SIZE, background_color=BACKGROUND, text_select=True,
                                   zoomable=True, **g)
    state = {"loaded": False, "result": CLOSED}

    def loaded():
        if state["loaded"]:
            return
        state["loaded"] = True
        try:
            from System import Action

            def setup():
                core = window.native.browser.webview.CoreWebView2
                core.Settings.AreDefaultContextMenusEnabled = True
                core.ContextMenuRequested += trim_menu
            window.native.Invoke(Action(setup))
        except Exception as e:                       # noqa: BLE001 - no right-click menu, as pywebview has it
            state["menu_error"] = f"{type(e).__name__}: {e}"
        if check is not None:
            threading.Thread(target=check, args=(window, state), daemon=True).start()

    def closing():
        """The place and size to come back to (WinForms' own: RestoreBounds when maximized), in logical pixels."""
        try:
            f = window.native
            how = str(f.WindowState)
            r = f.Bounds if how == "Normal" else f.RestoreBounds
            s = f._scale or 1.0
            write_state(data, bounds=[round(r.X / s), round(r.Y / s), round(r.Width / s), round(r.Height / s)],
                        maximized=how == "Maximized")
        except Exception:                            # noqa: BLE001
            pass

    def too_slow():
        if not state["loaded"] and not state.get("closed"):
            state["result"] = fallback(url, f"the page did not load in {LOAD_S} s")
            window.destroy()

    def watch_server():
        """The console back when the server ends (the window's close stops it; a crash; a restart, which minimizes it
        again when the new server is ready)."""
        seen = None
        while not state.get("closed"):
            pid = read_state(data).get("server")
            if isinstance(pid, int) and pid != seen and alive(pid):
                seen = pid
                wait_pid(pid)
                if not state.get("closed"):
                    show_console(console, 9)
            time.sleep(1.0)

    window.events.loaded += loaded
    window.events.closing += closing
    timer = threading.Timer(LOAD_S, too_slow)
    timer.daemon = True
    timer.start()
    if console:
        threading.Thread(target=watch_server, daemon=True).start()
    icon = HERE / "mantissa.ico"
    try:
        webview.start(gui="edgechromium", private_mode=False, storage_path=str(data / DATA),
                      icon=str(icon) if icon.is_file() else None)
    except Exception as e:                           # noqa: BLE001
        state["closed"] = True
        write_state(data, pid=None)
        return fallback(url, f"the window failed ({type(e).__name__}: {e})")
    state["closed"] = True
    timer.cancel()
    write_state(data, pid=None)
    if state["result"] == CLOSED:
        show_console(console, 9)                     # (Mantissa stops: what it says while it does)
    return state["result"]


# ------------------------------------------------------------------------------------------------ the self-test
TEST_PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>Mantissa self-test</title></head>
<body style="background:#17181b;color:#eee"><p id="p">Mantissa's window</p>
<script>localStorage.setItem("mantissa.selftest", "1");</script></body></html>"""


def self_test() -> int:
    """The window on a page served here, in a profile of its own (a temporary folder): WebView2 shows it, the page's
    storage works, the right-click menu is set up; then the window closes and saves its place.  Exit 0 when all held."""
    import http.server
    import shutil
    import tempfile

    class Page(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(TEST_PAGE)))
            self.end_headers()
            self.wfile.write(TEST_PAGE)

        def log_message(self, *a):
            pass
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    data = Path(tempfile.mkdtemp(prefix="mantissa-window-"))
    seen: dict = {}
    problems: list = []

    def check(window, state):
        try:
            time.sleep(1.0)
            seen["agent"] = window.evaluate_js("navigator.userAgent")
            seen["storage"] = window.evaluate_js('localStorage.getItem("mantissa.selftest")')
            seen["idb"] = window.evaluate_js('typeof indexedDB === "object"')
            seen["title"] = window.title
            seen["pid"] = read_state(data).get("pid")
            seen["menu_error"] = state.get("menu_error")
        except Exception as e:                       # noqa: BLE001
            problems.append(f"the page could not be read: {type(e).__name__}: {e}")
        finally:
            window.destroy()

    watchdog = threading.Timer(120, lambda: (print("self-test: no answer in 120 s", flush=True), os._exit(1)))
    watchdog.daemon = True
    watchdog.start()
    rc = run(url, data=data, check=check)
    watchdog.cancel()
    httpd.shutdown()
    print(f"self-test: exit {rc}, {json.dumps(seen)}", flush=True)
    if rc != CLOSED:
        problems.append(f"the window ended with {rc} (FALLBACK {FALLBACK}: no WebView2, or the page did not load)")
    if "Edg/" not in str(seen.get("agent")):
        problems.append(f"not WebView2: {seen.get('agent')}")
    if seen.get("storage") != "1" or seen.get("idb") is not True:
        problems.append("the page's storage does not work")
    if seen.get("title") != TITLE:
        problems.append(f"the window's title is {seen.get('title')!r}")
    if seen.get("pid") != os.getpid():
        problems.append("the window did not note its pid")
    if seen.get("menu_error"):
        problems.append(f"the right-click menu: {seen['menu_error']}")
    after = read_state(data)
    if "pid" in after or not isinstance(after.get("bounds"), list):
        problems.append(f"the window did not save its place when it closed: {after}")
    if not (data / DATA).is_dir():
        problems.append("no WebView2 profile in the data folder")
    shutil.rmtree(data, ignore_errors=True)
    for p in problems:
        print("self-test: " + p, flush=True)
    print("self-test: " + ("ok" if not problems else "FAILED"), flush=True)
    return 0 if not problems else 1


def main(argv: list) -> int:
    if argv[:1] == ["--self-test"]:
        return self_test()
    if not argv or argv[0].startswith("-"):
        print(__doc__)
        return 2
    console = 0
    if "--console" in argv[:-1]:
        try:
            console = int(argv[argv.index("--console") + 1])
        except ValueError:
            pass
    return run(argv[0], console=console)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
