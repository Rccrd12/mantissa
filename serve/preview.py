"""serve/preview.py - the Preview beside the chat: what the model made in the chat's folder, seen and run.

A page or a game (HTML, CSS, JavaScript) opens live in the panel; a picture, an SVG, Markdown and code are shown; a
Python script runs in the Windows sandbox (sandbox.py) on a click, and its output and the pictures it made are shown.

The page is served at /preview/<key>/<path>, where <key> is a random key the app asks for (`Previews.key_for`), one a
chat: the address of the chat's folder, never its name.  Every answer carries a Content-Security-Policy that

  * sandboxes it: an origin of its own, so it can't read Mantissa's pages, its cookies or its API (the API wants JSON
    from Mantissa's own Origin, which a sandboxed page never has), nor open windows or leave the panel;
  * lets it load only from its own chat's folder (and data:/blob:), unless the user turned Internet on in the panel,
    when https:// libraries and pictures load too (a CDN's three.js, a web font);
  * lets only Mantissa's page put it in a frame.

Nothing runs by itself on the computer: a script runs only from the panel's Run, in the sandbox, in the chat's folder.

    Previews.key_for(chat, web) -> str         the chat's key (the same until the server stops)
    Previews.chat_of(key) -> (chat, web)|None  whose key it is
    file_for(ws, rel) -> (Path, type)          a file of the folder to serve (index.html for a folder)
    csp(host, key, web) -> str                 the page's policy
    stamp(ws, rel) -> str                      changes when a file beside `rel` changes: the panel reloads
    previewable(ws) -> list[dict]              the files the panel offers, newest first
"""
from __future__ import annotations

import hashlib
import os
import re
import secrets
import threading
from pathlib import Path

from serve import workspace

TYPES = {
    "html": "text/html; charset=utf-8", "htm": "text/html; charset=utf-8", "css": "text/css; charset=utf-8",
    "js": "text/javascript; charset=utf-8", "mjs": "text/javascript; charset=utf-8",
    "json": "application/json; charset=utf-8", "map": "application/json; charset=utf-8",
    "txt": "text/plain; charset=utf-8", "md": "text/plain; charset=utf-8", "csv": "text/plain; charset=utf-8",
    "xml": "text/xml; charset=utf-8", "svg": "image/svg+xml", "png": "image/png", "jpg": "image/jpeg",
    "jpeg": "image/jpeg", "gif": "image/gif", "webp": "image/webp", "bmp": "image/bmp", "ico": "image/x-icon",
    "avif": "image/avif", "wav": "audio/wav", "mp3": "audio/mpeg", "ogg": "audio/ogg", "oga": "audio/ogg",
    "m4a": "audio/mp4", "flac": "audio/flac", "mp4": "video/mp4", "webm": "video/webm", "ogv": "video/ogg",
    "woff": "font/woff", "woff2": "font/woff2", "ttf": "font/ttf", "otf": "font/otf", "wasm": "application/wasm",
    "glb": "model/gltf-binary", "gltf": "model/gltf+json", "obj": "text/plain; charset=utf-8",
}
PAGES = {"html", "htm"}
PICTURES = {"png", "jpg", "jpeg", "gif", "webp", "bmp", "ico", "avif", "svg"}
SCRIPTS = {"py"}
# what the panel offers in its list: pages, pictures, Markdown, scripts and the code beside them
OFFERED = PAGES | PICTURES | SCRIPTS | {"md", "js", "mjs", "css", "json", "txt", "csv"}
MAX_SERVE = workspace.MAX_FILE               # the biggest file served
MAX_STAMP = 400                              # the most files looked at for a change
MAX_OFFERED = 200
RUN_TIMEOUT_S = 3600                         # a script runs this long at most (Stop ends it before)
SANDBOX = "allow-scripts allow-modals allow-pointer-lock allow-forms allow-downloads"
_HOST = re.compile(r"^[A-Za-z0-9.\-]+(:\d{1,5})?$|^\[[0-9A-Fa-f:.]+\](:\d{1,5})?$")


class Previews:
    """The chats' keys: random, in memory only (a server started again gives new ones; the panel asks again)."""

    def __init__(self):
        self._keys: dict[str, tuple[str, bool]] = {}
        self._of: dict[tuple[str, bool], str] = {}
        self._lock = threading.Lock()
        self.runs: dict = {}                            # a chat's last script run (sandbox.Live)

    def key_for(self, chat: str, web: bool = False) -> str:
        with self._lock:
            k = self._of.get((chat, bool(web)))
            if k is None:
                k = secrets.token_urlsafe(18)
                self._keys[k] = (chat, bool(web))
                self._of[(chat, bool(web))] = k
            return k

    def chat_of(self, key: str):
        with self._lock:
            return self._keys.get(key)

    def forget(self, chat: str):
        with self._lock:
            for web in (False, True):
                k = self._of.pop((chat, web), None)
                if k:
                    self._keys.pop(k, None)
            run = self.runs.pop(chat, None)
        if run is not None:
            run.stop()


def ext_of(name: str) -> str:
    base = name.rsplit("/", 1)[-1]
    return base.rsplit(".", 1)[-1].lower() if "." in base[1:] else ""


def file_for(ws: workspace.Workspace, rel: str) -> tuple[Path, str]:
    """The file the address names, inside the chat's folder (workspace.inside's checks: no "..", no link); a folder
    serves its index.html."""
    full, _ = ws.inside(rel)
    if full.is_dir():
        full = full / "index.html"
        if workspace._is_link(full):
            raise workspace.WorkspaceError(f"{rel}: not served.")
    if not full.is_file():
        raise workspace.WorkspaceError(f"{rel}: no such file in the chat's folder.")
    if full.stat().st_size > MAX_SERVE:
        raise workspace.WorkspaceError(f"{rel}: too big to show.")
    return full, TYPES.get(ext_of(full.name), "application/octet-stream")


def csp(host: str, key: str, web: bool = False) -> str:
    """The page's policy: its own origin (the sandbox), its chat's folder only - and https:// with Internet on."""
    own = f"{host}/preview/{key}/" if host and _HOST.match(host) else "'none'"
    net = " https:" if web else ""
    src = f"{own} data: blob:{net}"
    return "; ".join((
        f"sandbox {SANDBOX}",
        "default-src 'none'",
        f"script-src {own} 'unsafe-inline' 'unsafe-eval' blob:{net}",
        f"style-src {own} 'unsafe-inline'{net}",
        f"img-src {src}", f"media-src {src}", f"font-src {src}",
        f"connect-src {own} data: blob:{net}",
        f"worker-src {own} blob:", f"frame-src {own} blob: data:",
        f"form-action {own}", "base-uri 'none'", "frame-ancestors 'self'",
    ))


def _beside(ws: workspace.Workspace, rel: str) -> Path:
    try:
        full, _ = ws.inside(rel)
    except workspace.WorkspaceError:
        return ws.dir
    return full if full.is_dir() else full.parent


def stamp(ws: workspace.Workspace, rel: str) -> str:
    """A fingerprint of the files in `rel`'s folder and under it (the first MAX_STAMP): a page reloads when one of its
    scripts, styles or pictures changes, not only the page."""
    top = _beside(ws, rel)
    h = hashlib.sha1()
    n = 0
    for at, dirs, names in os.walk(top, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in workspace.SKIP_DIRS)
        for name in sorted(names):
            try:
                st = os.stat(os.path.join(at, name), follow_symlinks=False)
            except OSError:
                continue
            h.update(f"{at}/{name}:{st.st_mtime_ns}:{st.st_size}\n".encode("utf-8", "replace"))
            n += 1
            if n >= MAX_STAMP:
                return h.hexdigest()[:16]
    return h.hexdigest()[:16]


def previewable(ws: workspace.Workspace) -> list[dict]:
    """The files the panel lists for the chat, pages first, then newest first: {path, bytes, t}."""
    out = []
    if not ws.dir.is_dir():
        return out
    for at, dirs, names in os.walk(ws.dir, followlinks=False):
        dirs[:] = [d for d in dirs if d not in workspace.SKIP_DIRS and d not in (".libs", ".tmp")]
        base = Path(at).relative_to(ws.dir).parts
        for name in names:
            if ext_of(name) not in OFFERED:
                continue
            try:
                st = os.stat(os.path.join(at, name), follow_symlinks=False)
            except OSError:
                continue
            out.append({"path": "/".join(base + (name,)), "bytes": st.st_size, "t": st.st_mtime})
            if len(out) >= MAX_OFFERED * 5:
                break
    out.sort(key=lambda f: (ext_of(f["path"]) not in PAGES, -f["t"]))   # (pages first: what the panel is for)
    return out[:MAX_OFFERED]


def run_script(previews: Previews, ws: workspace.Workspace, chat: str, rel: str, helper=None) -> dict:
    """The user's Run: the script started in the sandbox, in the chat's folder, with no internet.  It runs on by itself:
    read_script gives what it prints, type_script sends it what the user types, stop_script ends it."""
    from serve import sandbox
    full, parts = ws.inside(rel)
    if not full.is_file() or ext_of(full.name) not in SCRIPTS:
        raise workspace.WorkspaceError(f"{rel}: not a Python script in the chat's folder.")
    with previews._lock:
        was = previews.runs.get(chat)
        if was is not None and was.done is None:
            raise workspace.WorkspaceError("A script of this chat is already running.")
        where = "\\".join(parts[:-1])
        command = (f'cd /d "{where}" && ' if where else "") + f'python -u "{parts[-1]}"'
        run = sandbox.live(command, ws.dir, timeout_s=RUN_TIMEOUT_S, helper=helper)
        previews.runs[chat] = run
    return {"ok": True, "done": _done(run.done)}


def _done(done):
    if done is None:
        return None
    return {**done, "changed": [{"kind": k, "path": p} for k, p in done["changed"]]}


def read_script(previews: Previews, chat: str, after: int, wait: float = 10.0) -> dict:
    """What the chat's script printed since `after`, waiting a little for more: {text, next, done}."""
    run = previews.runs.get(chat)
    if run is None:
        return {"text": "", "next": 0, "done": None, "gone": True}
    got = run.read(after, wait)
    return {**got, "done": _done(got["done"])}


def type_script(previews: Previews, chat: str, text: str) -> bool:
    run = previews.runs.get(chat)
    return run is not None and run.send(text)


def stop_script(previews: Previews, chat: str) -> bool:
    run = previews.runs.get(chat)
    return run is not None and run.stop()
