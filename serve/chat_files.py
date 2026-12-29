"""Long chats kept on the SSD: what the engine remembers of a chat (its KV cache and running state) in a file, so the
chat goes on without being read again after a restart, an unload or another model.

The engine writes and reads the files (include/strata/platform/chat_file.hpp); here is what the server decides: which
chats may have one, when it is saved, and how much disk they all take.  A chat's file is named after a hash of its id, in
a folder of its model's run config (a file is no use to another model): chat-memory/<config>/<name>.chat beside the
configs, or under MANTISSA_CHAT_DIR.

  * Only the web app's saved chats have one, never an incognito one, and only from LEAST tokens on: a shorter one is read
    again in a few seconds.
  * All of them together stay under the user's limit (Settings > Chat defaults > Disk space for chats): the chat unused
    for longest loses its file first.  The chat itself stays, it is only read again.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import struct
import threading
import time
from pathlib import Path

LEAST = 4096                 # tokens: a shorter chat is read again in 3-4 s
DEFAULT_GB, MAX_GB = 8, 64
DISK_LEFT = 5 * 2**30        # bytes of the disk the files never take
IDLE_S = 30.0                # a chat is saved this long after its last answer
HEADER = struct.Struct("<8sIIQ")   # chat_file.cpp's Header: magic, version, whole, the format's hash


def name_of(chat) -> str | None:
    """A chat's name for the engine and the file; None for what is not a chat's id."""
    if not isinstance(chat, str) or not 0 < len(chat) <= 200:
        return None
    return hashlib.sha256(chat.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def limit_of(value) -> int:
    """The app's option as whole GB (0: off), DEFAULT_GB when it was never set."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return DEFAULT_GB
    return int(max(0, min(MAX_GB, value)))


class ChatFiles:
    def __init__(self, root: Path, model: str, gb: int = DEFAULT_GB):
        self.root, self.folder = Path(root), Path(root) / model
        self.gb = gb
        self.lock = threading.RLock()
        self.dirty: dict[str, float] = {}     # name -> when its last answer ended: not saved since
        self.gone: set[str] = set()           # deleted chats: an answer that ends after that saves nothing
        self.format = None                    # the running engine's (INFO chat_files): its files' hash

    # ---- what the engine is told

    def ready(self, info) -> bool:
        """Whether this engine keeps chats and the user lets it.  A file of another engine version or model file under
        this config's name is of no use any more: removed, once per format."""
        said = str((info or {}).get("chat_files") or "")
        if self.gb <= 0 or not said.startswith("v"):
            return False
        try:
            fmt = int(said[1:], 16)
        except ValueError:
            return False
        with self.lock:
            if fmt != self.format:
                self.format = fmt
                for f in self._files(self.folder):
                    if self._format(f) != fmt:
                        self._remove(f)
        return True

    def asked(self, name: str) -> None:
        """A request of that chat starts: the chat is there (again), and its file the last to go."""
        with self.lock:
            self.gone.discard(name)
            with contextlib.suppress(OSError):
                os.utime(self.folder / f"{name}.chat")

    def answered(self, name: str, tokens: int) -> None:
        """A request of that chat ended with `tokens` in the engine: to save."""
        with self.lock:
            if name in self.gone:            # deleted meanwhile: Windows keeps a file that was being read then
                self._remove_all(name)
            if name in self.gone or tokens < LEAST:
                self.dirty.pop(name, None)
                return
            self.dirty[name] = time.monotonic()

    def due(self, idle_s: float = IDLE_S) -> list[str]:
        """The chats to save now, the longest waiting first."""
        now = time.monotonic()
        with self.lock:
            return sorted((n for n, t in self.dirty.items() if now - t >= idle_s), key=self.dirty.get)

    # ---- the files

    @staticmethod
    def _files(folder: Path) -> list[Path]:
        try:
            return [f for f in folder.glob("*.chat") if f.is_file()]
        except OSError:
            return []

    @staticmethod
    def _format(f: Path):
        try:
            with open(f, "rb") as h:
                return HEADER.unpack(h.read(HEADER.size))[3]
        except (OSError, struct.error):
            return None

    @staticmethod
    def _remove(f: Path) -> bool:
        with contextlib.suppress(OSError):
            f.unlink()
        return not f.exists()

    def _remove_all(self, name: str) -> None:
        for d in self._folders():
            f = d / f"{name}.chat"
            if f.is_file():
                self._remove(f)

    def _all(self) -> list[tuple[float, int, Path]]:
        """Every model's files: (last used, bytes, path), the longest unused first."""
        out = []
        for f in (f for d in self._folders() for f in self._files(d)):
            with contextlib.suppress(OSError):
                st = f.stat()
                out.append((st.st_mtime, st.st_size, f))
        return sorted(out, key=lambda x: (x[0], str(x[2])))

    def _folders(self) -> list[Path]:
        try:
            return [d for d in self.root.iterdir() if d.is_dir()]
        except OSError:
            return []

    def used(self) -> int:
        return sum(b for _, b, _ in self._all())

    def _free(self) -> int:
        """The disk's free bytes over DISK_LEFT (can be negative)."""
        try:
            return shutil.disk_usage(self.folder).free - DISK_LEFT
        except OSError:
            return 0

    def _make_room(self, need: int, name: str) -> int:
        """The bytes the file `name` may have now, after the longest unused chats' files went to make `need` of them."""
        mine = self.folder / f"{name}.chat"
        others = [x for x in self._all() if x[2] != mine]
        try:
            own = mine.stat().st_size
        except OSError:
            own = 0
        taken = sum(b for _, b, _ in others)

        def room() -> int:
            return max(0, min(self.gb * 2**30 - taken, self._free() + own))
        for _, b, f in others:
            if room() >= need:
                break
            if self._remove(f):
                taken -= b
        return room()

    def save(self, name: str, ask) -> str:
        """The engine's conversation `name` into its file.  ask(name, max_bytes) -> (tokens, bytes, reason): the engine's
        SAVED line.  "saved", or why not; a save that was stopped stays to do."""
        with self.lock:
            self.dirty.pop(name, None)
            if self.gb <= 0 or name in self.gone:
                return "off"
            self.folder.mkdir(parents=True, exist_ok=True)
            most = self._make_room(1, name)
            for _ in range(2):
                tokens, size, why = ask(name, max(1, most))
                if tokens > 0:
                    return "saved"
                if why != "too large" or size <= most or size > self.gb * 2**30:
                    break
                most = self._make_room(size, name)   # (the engine said what it takes: the others make room, once)
                if most < size:
                    break
            if why == "stopped":
                self.dirty.setdefault(name, time.monotonic())
            return why

    def forget(self, chat) -> None:
        """The chat was deleted: its files (every model's) go."""
        name = name_of(chat)
        if name is None:
            return
        with self.lock:
            self.gone.add(name)
            self.dirty.pop(name, None)
            self._remove_all(name)

    def set_gb(self, gb: int) -> None:
        """The user's limit: what is over it goes now, the longest unused first; 0 removes them all."""
        with self.lock:
            self.gb = gb
            if gb <= 0:
                self.dirty.clear()
            files = self._all()
            total = sum(b for _, b, _ in files)
            for _, b, f in files:
                if total <= gb * 2**30:
                    break
                if self._remove(f):
                    total -= b

    def about(self) -> dict:
        return {"gb": self.gb, "max_gb": MAX_GB, "used_gb": round(self.used() / 2**30, 1)}
