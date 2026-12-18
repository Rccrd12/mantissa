"""serve/chat_sync.py - Settings > Use on other devices's Same chats everywhere: the chats each browser keeps (IndexedDB,
serve/web/chats.js) copied to this PC too, so the phone shows the chats of the PC's window and the other way round.

Off by default, turned on and off only on this PC (server.py: /api/sync/setting).  On, every browser that opens
Mantissa and may use it - this PC, a device signed in with the PIN, the password or the API key, never one let in by
"no protection" - sends each chat it saves and the chats it deletes, and takes the newer ones (serve/web/sync.js).

On disk, beside the configs (one folder for every model): chats-sync/settings.json ({"on"}), chats-sync/index.json
({"chats": {id: {"updated", "deleted"}}, "folders": [...], "folders_at"}) and chats-sync/<id>.json, each chat as the page saved it.
A deleted chat leaves its time in the index, so a browser that still has it deletes it too.  Turning it off deletes the
folder's chats: every browser keeps its own.  Incognito chats are never sent (the page never saves them).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

DIR = "chats-sync"
ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
MAX_FOLDERS = 500


def _write(path: Path, data) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def _read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


class ChatSync:
    def __init__(self, root):
        self.root = Path(root)
        self.lock = threading.Lock()

    @property
    def dir(self) -> Path:
        return self.root / DIR

    def on(self) -> bool:
        return bool(_read(self.dir / "settings.json", {}).get("on"))

    def set_on(self, on: bool) -> dict:
        with self.lock:
            if on:
                self.dir.mkdir(parents=True, exist_ok=True)
                _write(self.dir / "settings.json", {"on": True, "since": time.time()})
            elif self.dir.exists():
                shutil.rmtree(self.dir, ignore_errors=True)   # (every browser keeps its own chats)
        return {"on": self.on()}

    def rev(self) -> int:
        """When the shared chats last changed (index.json's time, 0 when off): the page's metrics poll carries it, so a
        browser pulls as soon as another one saved, instead of on its own timer."""
        try:
            return (self.dir / "index.json").stat().st_mtime_ns   # (off: the folder is gone)
        except OSError:
            return 0

    def _index(self) -> dict:
        ix = _read(self.dir / "index.json", {})
        if not isinstance(ix, dict):
            ix = {}
        if not isinstance(ix.get("chats"), dict):
            ix["chats"] = {}
        if not isinstance(ix.get("folders"), list):
            ix["folders"] = []
        return ix

    def index(self) -> dict:
        if not self.on():
            return {"on": False}
        with self.lock:
            ix = self._index()
        return {"on": True, "chats": ix["chats"], "folders": ix["folders"], "folders_at": ix.get("folders_at") or 0}

    def _need_on(self):
        if not self.on():
            raise PermissionError("chats aren't shared: turn on Same chats everywhere on the PC")

    @staticmethod
    def _id(cid) -> str:
        if not isinstance(cid, str) or not ID.match(cid):
            raise ValueError("a chat's id is letters, digits, - and _")
        return cid

    def get(self, cid) -> dict | None:
        self._need_on()
        cid = self._id(cid)
        with self.lock:
            if self._index()["chats"].get(cid, {}).get("deleted"):
                return None
            c = _read(self.dir / f"{cid}.json", None)
        return c if isinstance(c, dict) else None

    def put(self, chat, force: bool = False) -> dict:
        """A chat a browser saved: kept when it is newer than this PC's copy (or force: Undo after a delete)."""
        self._need_on()
        if not isinstance(chat, dict) or not isinstance(chat.get("messages"), list):
            raise ValueError("send {\"chat\": {...}} as the page saves it")
        if chat.get("incognito"):
            raise ValueError("incognito chats are never shared")
        cid = self._id(chat.get("id"))
        upd = chat.get("edited") or chat.get("updated")   # (edited: any change the page saved - a pin, a folder)
        if not isinstance(upd, (int, float)) or upd <= 0:
            raise ValueError("a chat needs its time (edited or updated)")
        with self.lock:
            ix = self._index()
            have = ix["chats"].get(cid) or {}
            last = max(have.get("updated") or 0, have.get("deleted") or 0)
            if not force and upd <= last:
                return {"kept": False, "updated": have.get("updated"), "deleted": have.get("deleted")}
            _write(self.dir / f"{cid}.json", chat)
            ix["chats"][cid] = {"updated": upd}
            _write(self.dir / "index.json", ix)
        return {"kept": True, "updated": upd}

    def delete(self, cid, at=None) -> dict:
        self._need_on()
        cid = self._id(cid)
        at = at if isinstance(at, (int, float)) and at > 0 else time.time() * 1000
        with self.lock:
            ix = self._index()
            ix["chats"][cid] = {"deleted": at}
            try:
                (self.dir / f"{cid}.json").unlink()
            except OSError:
                pass
            _write(self.dir / "index.json", ix)
        return {"deleted": at}

    def set_folders(self, folders, at=None) -> dict:
        """The folders ([{id, name}]) as a browser last changed them: the latest list wins (at: when it changed)."""
        self._need_on()
        if not isinstance(folders, list):
            raise ValueError("send {\"folders\": [...], \"at\": ms}")
        at = at if isinstance(at, (int, float)) and at > 0 else time.time() * 1000
        keep = [{"id": f["id"], "name": str(f.get("name") or "")[:200]} for f in folders[:MAX_FOLDERS]
                if isinstance(f, dict) and isinstance(f.get("id"), str) and ID.match(f["id"])]
        with self.lock:
            ix = self._index()
            if at > (ix.get("folders_at") or 0):
                ix["folders"], ix["folders_at"] = keep, at
                _write(self.dir / "index.json", ix)
        return {"folders": ix["folders"], "folders_at": ix.get("folders_at")}
