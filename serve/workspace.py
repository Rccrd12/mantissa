"""serve/workspace.py - a folder of its own for each web app chat, where the model works on copies.

Lumo's way with local models (its workspace.rs), carried over: the model copies a file or a folder of the computer in
(the original is only read), then reads, searches, writes, edits and deletes what is in there, and nothing outside it.
Every path a model names is checked to stay inside: no "..", no drive or root, no link or junction on the way, no
Windows name that means something else (a stream, a device, a short 8.3 name).

The user sees what changed under the answer, and writes a copy over its original with a click (`put_back`), its
differences seen first (`diff`).  Nothing else ever writes outside the folder.

    <root>/<chat>              the chat's folder (root: `workspaces` beside the run configs)
    <root>/<chat>.copies.json  what was copied from where: beside the folder, where no tool reaches, so a model can't
                               change where "Write it over the original" writes

Keys, passwords, recovery codes, browser profiles and Mantissa's own data are never copied (`is_sensitive`), and
network paths are never opened: that would hand the server the user's Windows login.

Who may copy from the computer is the server's choice (Settings > Use on other devices > Files on this PC): a chat on this
PC always, one on another device only with that switch on and a PIN, a password or the API key protecting the server.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import time
from pathlib import Path, PurePath, PureWindowsPath

from serve import worknote

COPY, LIST, READ, SEARCH, WRITE, EDIT, DELETE = (
    "workspace_copy", "workspace_list", "workspace_read", "workspace_search", "workspace_write", "workspace_edit",
    "workspace_delete")
LOOK = "computer_list"                       # what a folder of the computer holds, by name: nothing is copied
NAMES = (LOOK, COPY, LIST, READ, SEARCH, WRITE, EDIT, DELETE)
FROM_PC = (LOOK, COPY)                       # the tools that reach the computer's own files
CHANGES = (WRITE, EDIT, DELETE)

MAX_FILE = 50 * 1024 * 1024                  # the biggest file copied in
MAX_FILES = 2_000                            # the most a folder copies
MAX_BYTES = 300 * 1024 * 1024
TURNS_SUFFIX = ".turns"                     # beside the folder: what each answer changed, to undo it (Journal)
MAX_TURNS = 60                              # the answers a chat remembers that for
KEEP_BEFORE_COMMAND = 64 * 1024 * 1024      # before a command: its files kept up to this much, so it can be undone
KEEP_FILE_BEFORE_COMMAND = 4 * 1024 * 1024
SKIP_DIRS = (".git", "node_modules", "target", "__pycache__", ".venv", "venv", "dist", "build", ".next")
MAX_READ = 20_000                            # the most a read gives back
MAX_LIST = 300                               # the most a listing names
MAX_HITS = 60                                # the most a search finds
MAX_SHOW = 2 * 1024 * 1024                   # the most of a file the page shows
MANIFEST_SUFFIX = ".copies.json"
DIFF_MAX = 3_000                             # the most lines compared line by line
DIFF_TEXT = 20_000                           # the most characters of each side sent with the differences

ABOUT = "Your own folder for this chat: you can't read or change the user's files, only copies of them here."

NOTE = (" To see what a folder of the user's computer holds, list it with computer_list (its full path): names, sizes "
        "and dates, nothing is copied. You can't open or change the user's files yourself: to read or change one, copy "
        "that file (or a small folder) into your own folder with workspace_copy, then read and change the copy with the "
        "other workspace tools. Copy only what you need to read or change, never a whole folder just to see its names. "
        "The original never changes, so say that the copy changed, never their file; the user can write it over the "
        "original with a click.")


def _path(what: str) -> dict:
    return {"type": "string", "description": what}


def tools() -> list[dict]:
    """The tools in the chat template's form ({name, description, parameters}), in Lumo's own words."""
    return [
        {"name": LOOK, "description": "Lists a folder of the user's computer, by its full path (C:\\Users\\…): its "
         "files and folders with sizes and dates. Only names are read and nothing is copied: use it to see what a "
         "folder holds or to find a file, then copy just the files you need to read.",
         "parameters": {"type": "object", "properties": {"path": _path("The full path of the folder on the computer.")},
                        "required": ["path"]}},
        {"name": COPY, "description": f"{ABOUT} Copies a file or a folder of the user's computer into it, by its full "
         "path (C:\\Users\\…), and says where the copy is. The original is only read. A folder leaves out .git, "
         "node_modules and build output. Copy before you read or change anything, and only what you need to read or "
         "change: to see what a folder holds, use computer_list. A file already copied is not copied again.",
         "parameters": {"type": "object", "properties": {"path": _path("The full path of the file or folder on the "
                                                                        "computer.")}, "required": ["path"]}},
        {"name": LIST, "description": f"{ABOUT} Lists what is in it (or in one of its folders), with sizes, and which "
         "copies you changed.",
         "parameters": {"type": "object", "properties": {"path": _path("A folder in it; empty for all of it.")}}},
        {"name": READ, "description": f"{ABOUT} Reads a file in it, with line numbers. A long file is read in parts: "
         "give the line to start from.",
         "parameters": {"type": "object", "properties": {
             "path": _path("The file, as workspace_copy or workspace_list name it."),
             "from_line": {"type": "integer", "description": "The first line to read (1 is the first)."},
             "lines": {"type": "integer", "description": "How many lines."}}, "required": ["path"]}},
        {"name": SEARCH, "description": f"{ABOUT} Finds the lines of its text files that hold some words (any case).",
         "parameters": {"type": "object", "properties": {
             "text": {"type": "string", "description": "The words to find."},
             "path": _path("Only in this file or folder of it.")}, "required": ["text"]}},
        {"name": WRITE, "description": f"{ABOUT} Writes a whole file in it, new or over a copy. After changing a copy, "
         "tell the user that the copy changed, not their file, and that the answer shows it with a button to put it "
         "back.",
         "parameters": {"type": "object", "properties": {
             "path": _path("The file, in the folder."),
             "content": {"type": "string", "description": "All of the file's text."}}, "required": ["path", "content"]}},
        {"name": EDIT, "description": f"{ABOUT} Replaces a piece of a file in it: `old` must be found once, exactly as "
         "written (read the file first). Tell the user afterwards that the copy changed, not their file.",
         "parameters": {"type": "object", "properties": {
             "path": _path("The file, in the folder."),
             "old": {"type": "string", "description": "The text there now."},
             "new": {"type": "string", "description": "What it becomes."},
             "all": {"type": "boolean", "description": "Every time it is found, not once."}},
             "required": ["path", "old", "new"]}},
        {"name": DELETE, "description": f"{ABOUT} Deletes a file or a folder in it (never the user's own).",
         "parameters": {"type": "object", "properties": {"path": _path("The file or folder, in the folder.")},
                        "required": ["path"]}},
    ]


def folders_note(home: Path | None = None) -> str:
    """The user's own folders as they are on this computer (OneDrive's when it holds them), for the model's
    instructions: a model that guesses C:\\Users\\<name> from the user's name gets it wrong."""
    home = Path(home or Path.home())
    found = [f"home {home}"]
    for name in ("Desktop", "Documents", "Downloads", "Pictures"):
        at = next((p for p in (home / "OneDrive" / name, home / name) if p.is_dir()), None)
        if at is not None:
            found.append(f"{name} {at}")
    return (f" The user's folders on this computer: {', '.join(found)}. Use these paths as they are; never guess one "
            "from the user's name.")


# the Preview beside the chat (serve/preview.py) shows an HTML page live, and a Python window only opens on the PC itself
PREVIEW_NOTE = (" A game, an app with a window or anything interactive: unless the user asks for another language, write "
                "it as a web page, an index.html in a folder of its own with its JavaScript and CSS beside it or inside "
                "it, not Python with pygame or tkinter. The user sees and plays a page at once in the Preview beside the "
                "chat, on any device; a Python window opens only on the computer itself. Python is for scripts that "
                "print or save files: a chart saved as a PNG shows in the Preview too.")


def system_note(home: Path | None = None) -> str:
    return NOTE + PREVIEW_NOTE + folders_note(home)


# ------------------------------------------------------------------------------------------------ what is never copied
_DIRS = {".ssh", ".aws", ".azure", ".gnupg", ".claude", ".kube", ".docker", ".password-store", ".codex", ".gemini",
         ".copilot", ".cursor", "gcloud", "usersecrets", ".terraform.d"}
_NAMES = {"credentials", "credentials.json", ".credentials.json", ".netrc", "_netrc", ".git-credentials", "id_rsa",
          "id_ed25519", "id_ecdsa", "auth.json", "oauth_creds.json", ".npmrc", ".pypirc", ".yarnrc.yml", ".pgpass",
          ".vault-token"}
_ENDINGS = (".pem", ".key", ".pfx", ".p12", ".kdbx", ".ppk", ".gpg", ".asc")
_WORDS = ("recovery-code", "recovery_code", "recovery code", "recoverycode", "backup-code", "backup_code",
          "backup code", "backupcode", "codici di recupero", "codici-di-recupero", "codici_di_recupero", "seed-phrase",
          "seed_phrase", "seed phrase", "mnemonic", "password", "passwd")
_PLACES = ("\\appdata\\roaming\\microsoft\\credentials", "\\appdata\\local\\microsoft\\credentials",
           "\\appdata\\roaming\\microsoft\\protect", "\\appdata\\local\\google\\chrome\\user data",
           "\\appdata\\local\\microsoft\\edge\\user data", "\\appdata\\local\\bravesoftware\\brave-browser\\user data",
           "\\appdata\\roaming\\mozilla\\firefox\\profiles", "\\appdata\\roaming\\opera software",
           "\\appdata\\roaming\\github cli", "\\appdata\\local\\vivaldi\\user data",
           "\\appdata\\local\\packages\\thebrowsercompany.arc", "\\appdata\\roaming\\thunderbird\\profiles",
           "\\appdata\\roaming\\code\\user\\globalstorage", "\\appdata\\roaming\\code - insiders\\user\\globalstorage",
           "\\appdata\\local\\com.rccrd12.lumo", "\\appdata\\roaming\\com.rccrd12.lumo",
           # Linux and macOS: the same profiles and sign-ins
           "\\.mozilla\\firefox", "\\.config\\google-chrome", "\\.config\\chromium", "\\.config\\microsoft-edge",
           "\\.config\\bravesoftware", "\\.config\\gh", "\\library\\keychains",
           "\\library\\application support\\google\\chrome", "\\library\\application support\\firefox")


def _plain(path) -> str:
    """`path` lowercased with backslashes, each part as Windows takes it: the dots and spaces a name ends with dropped
    (`.ssh.` is .ssh), what follows a colon in a name left out (`id_rsa:x` is id_rsa's stream)."""
    whole = str(path).replace("/", "\\").lower()
    parts = whole.split("\\")
    return "\\".join(p if i == 0 else p.split(":")[0].rstrip(". ") for i, p in enumerate(parts))


def is_sensitive(path, private=()) -> bool:
    """Keys, credentials, recovery codes, browser profiles, and `private` (Mantissa's own data: its configs hold its API
    key, remote-access.json its sessions): never copied, never listed."""
    whole = _plain(path)
    parts = [p for p in whole.split("\\") if p]
    name = parts[-1] if parts else ""
    if any(p in _DIRS for p in parts) or name in _NAMES or name.endswith(_ENDINGS):
        return True
    if any(w in name for w in _WORDS) or name == ".env" or name.startswith(".env."):
        return True
    if any(p in whole for p in _PLACES):
        return True
    for root in private:
        r = _plain(root).rstrip("\\")
        if r and (whole == r or whole.startswith(r + "\\")):
            return True
    return False


# ------------------------------------------------------------------------------------------------ names
_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$"}
_SUPERSCRIPT = set("0123456789¹²³")


def plain_name(s: str) -> bool:
    """A name Windows takes as it is: not a stream ("a.txt:x"), a device ("con", "nul.txt", "com1"), a name with trailing
    dots or spaces ("notes.txt."), a short 8.3 name ("NOTES~1.TXT"), nor characters a file name can't have."""
    stem = s.split(".")[0].rstrip().lower()

    def numbered(p):
        return stem.startswith(p) and len(stem) == len(p) + 1 and stem[-1] in _SUPERSCRIPT
    short = re.search(r"~\d", s) is not None
    return (bool(s) and not s.endswith((".", " "))
            and not any(ord(c) < 32 or c in ':<>"|?*' for c in s)
            and stem not in _DEVICES and not numbered("com") and not numbered("lpt") and not short)


def reachable_name(name: str) -> str:
    """`name` as a copy is given it in the folder, one `inside` accepts: `Report~2023.docx` is `Report-2023.docx`,
    `proj.` is `proj`."""
    if plain_name(name):
        return name
    name = name.replace("~", "-").rstrip(". ")
    return name if plain_name(name) else f"_{name}"


def safe_id(chat: str) -> str:
    out = "".join(c if (c.isascii() and c.isalnum()) or c in "-_" else "_" for c in str(chat)[:80])
    return out or "chat"


def fnv(data: bytes) -> int:
    h = 0xcbf29ce484222325
    for b in data:
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def _hash_of(path: Path):
    try:
        return fnv(path.read_bytes())
    except OSError:
        return None


def _is_link(path: Path) -> bool:
    """A symbolic link, or a junction (Windows' own kind of link to a folder)."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    return bool(getattr(st, "st_file_attributes", 0) & 0x400)      # FILE_ATTRIBUTE_REPARSE_POINT


def _rel(parts) -> str:
    return "/".join(parts)


def _numbered_lines(content: str):
    """The text without the `N| ` of workspace_read at the start of every line (numbered one after the other), if each
    has one; None for any other."""
    lines = content.splitlines()
    if not lines:
        return None
    plain, want = [], None
    for line in lines:
        line = line.lstrip()
        bar = line.find("|")
        if bar < 0 or not line[:bar].isdigit():
            return None
        n = int(line[:bar])
        if want is not None and n != want:
            return None
        want = n + 1
        rest = line[bar + 1:]
        if rest and not rest.startswith(" "):       # data separated by `|` (`7|Anna|30`) keeps its first column
            return None
        plain.append(rest[1:] if rest.startswith(" ") else rest)
    text = "\n".join(plain)
    return text + "\n" if content.endswith("\n") else text


def _without_line_numbers(content: str):
    """Text a model copied from workspace_read with its line numbers on every line: the text without them."""
    return _numbered_lines(content) if len(content.splitlines()) >= 2 else None


def _absolute(source: str) -> bool:
    return PureWindowsPath(source).is_absolute() if os.name == "nt" else Path(source).is_absolute()


def _size(n: int) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n} {unit}" if unit == "bytes" else f"{n:.1f} {unit}".replace(".0 ", " ")
        n /= 1024


def _network(source: str) -> bool:
    """\\\\server\\share, \\\\?\\UNC\\…, \\\\.\\device, //server: opening one hands the server the user's Windows
    login."""
    return sum(1 for c in source[:2] if c in "\\/") == 2


class WorkspaceError(Exception):
    """What goes back to the model when a tool can't do what it asked."""


class Workspace:
    def __init__(self, folder: Path, private=(), turn: str | None = None):
        self.dir = Path(folder)
        self.manifest_path = self.dir.with_name(self.dir.name + MANIFEST_SUFFIX)
        self.private = tuple(private)
        self.journal = Journal(self, turn) if turn else None

    def _keep(self, *rels):
        """Before a change: the answer's journal remembers how these files were, so writing it again undoes it."""
        if self.journal is not None:
            self.journal.keep(rels)

    # the manifest
    def manifest(self) -> list[dict]:
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return [e for e in data if isinstance(e, dict) and isinstance(e.get("copy"), str)]
        except (OSError, ValueError, TypeError):
            return []

    def save_manifest(self, entries):
        tmp = self.manifest_path.with_name(self.manifest_path.name + ".tmp")
        tmp.write_text(json.dumps(entries, indent=1), encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    # paths
    def inside(self, path: str) -> tuple[Path, tuple[str, ...]]:
        """`path`, as a model names it, inside the folder: relative, or the folder's own full path before it."""
        path = str(path or "").strip().strip('"')
        win = PureWindowsPath(path)
        if win.anchor or path.startswith("/"):
            own = None
            base = str(self.dir).replace("/", "\\").rstrip("\\").lower()
            low = path.replace("/", "\\").lower()
            if low == base or low.startswith(base + "\\"):
                own = path[len(base):]
            if own is None:
                raise WorkspaceError(f"{path} is outside your folder: copy it in first with {COPY}.")
            rel_text = own
        else:
            rel_text = path
        clean = []
        for part in re.split(r"[\\/]+", rel_text):
            if part in ("", "."):
                continue
            if part == "..":
                raise WorkspaceError(f"{path} is outside your folder.")
            if not plain_name(part) or part.lower().endswith(MANIFEST_SUFFIX):
                raise WorkspaceError(f"{path}: not a name in your folder.")
            clean.append(part)
        at = self.dir
        for part in clean:                           # no link or junction on the way, to anywhere
            at = at / part
            if _is_link(at):
                raise WorkspaceError(f"{path} goes through a link: not followed.")
        return self.dir.joinpath(*clean), tuple(clean)

    def _not_found(self, path: Path) -> str:
        """A path that isn't there: what the nearest folder that is there holds, so the model can pick the right name."""
        d = path.parent
        while True:
            if d.is_dir():
                try:
                    names = sorted((e.name + ("\\" if e.is_dir() else "") for e in os.scandir(d)
                                    if not is_sensitive(Path(e.path), self.private)), key=str.lower)
                except OSError:
                    names = []
                more = max(0, len(names) - 80)
                listed = ", ".join(names[:80]) + (f" and {more} more" if more else "")
                return f"{path} doesn't exist. {d} holds: {listed or 'nothing'}."
            if d.parent == d:
                return f"{path} doesn't exist."
            d = d.parent

    # the tools
    def run(self, name: str, args: dict) -> tuple[str, list]:
        """One call: what goes back to the model, and the files it touched ([kind, copy's path in the folder, original
        or None], kind "read", "edited", "created" or "deleted").  WorkspaceError: what the model is told instead."""
        args = args if isinstance(args, dict) else {}

        def text(k):
            v = args.get(k)
            return v if isinstance(v, str) else ("" if v is None else str(v))
        self.dir.mkdir(parents=True, exist_ok=True)
        if name == LOOK:
            return self.look(text("path")), []
        if name == COPY:
            return self.copy_in(text("path"))
        if name == LIST:
            return self.list(text("path")), []
        if name == READ:
            def num(k):
                try:
                    return int(args.get(k))
                except (TypeError, ValueError):
                    return None
            return self.read(text("path"), max(1, num("from_line") or 1), num("lines")), []
        if name == SEARCH:
            return self.search(text("text"), text("path")), []
        if name == WRITE:
            return self.write(text("path"), text("content"))
        if name == EDIT:
            return self.edit(text("path"), text("old"), text("new"), args.get("all") is True)
        if name == DELETE:
            return self.delete(text("path"))
        raise WorkspaceError(f"Unknown tool: {name}")

    def _original(self, source: str, verb: str) -> tuple[str, Path]:
        """A path of the computer as a model names it: full, on this computer, never a place of keys or passwords."""
        source = source.strip().strip('"')
        if _network(source):
            raise WorkspaceError(f"{source}: only files on this computer can be {verb}, not network paths.")
        if source.startswith("~"):
            source = os.path.expanduser(source)
        if not _absolute(source):
            raise WorkspaceError(f"{source}: give the full path of the file or folder on the computer.")
        src = Path(source)
        try:
            real = Path(os.path.realpath(src))
        except (OSError, ValueError):
            real = src
        if is_sensitive(src, self.private) or is_sensitive(real, self.private) or \
                is_sensitive(real, (self.dir.parent,)):
            raise WorkspaceError(f"{source} holds keys or passwords: Mantissa never opens it.")
        return source, src

    def look(self, source: str) -> str:
        """What a folder of the computer holds, one level: names, sizes and dates, never what the files say; places of
        keys and passwords and links left out, as a copy leaves them."""
        import datetime
        source, src = self._original(source, "listed")
        if not src.is_dir():
            if src.is_file():
                raise WorkspaceError(f"{source} is a file: copy it with {COPY} to read it.")
            raise WorkspaceError(self._not_found(src))
        try:
            items = list(os.scandir(src))
        except OSError as e:
            raise WorkspaceError(f"{source}: {e.strerror or e}") from None
        dirs, files = [], []
        for item in items:
            ipath = Path(item.path)
            if _is_link(ipath) or is_sensitive(ipath, self.private):
                continue
            try:
                st = item.stat(follow_symlinks=False)
                is_dir = item.is_dir(follow_symlinks=False)
            except OSError:
                continue
            when = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
            if is_dir:
                dirs.append((item.name.lower(), f"{item.name}\\ (folder, {when})"))
            else:
                files.append((item.name.lower(), f"{item.name} ({_size(st.st_size)}, {when})"))
        rows = [r for _, r in sorted(dirs)] + [r for _, r in sorted(files)]
        if not rows:
            return f"{source} is empty."
        def count(n, what):
            return f"{n} {what}" + ("" if n == 1 else "s")
        head = f"{source}: {count(len(dirs), 'folder')}, {count(len(files), 'file')}."
        more = len(rows) - MAX_LIST
        return "\n".join([head] + rows[:MAX_LIST] + ([f"… and {more} more"] if more > 0 else []))

    def copy_in(self, source: str):
        source, src = self._original(source, "copied")
        try:
            meta = src.stat()
        except OSError:
            raise WorkspaceError(self._not_found(src)) from None
        entries = self.manifest()
        is_dir = src.is_dir()
        for e in entries:                            # copied already: the copy, perhaps changed, stays as it is
            if Path(e["original"]) == src:
                return f"Already copied: {e['copy']} (your changes to it are kept).", []
            if is_dir:
                try:
                    inner = Path(e["original"]).relative_to(src)
                except ValueError:
                    continue
                inner_s = _rel(inner.parts)
                if inner_s and e["copy"].endswith("/" + inner_s):
                    top = e["copy"][:-len(inner_s) - 1]
                    if top:
                        return f"Already copied: {top} (your changes to it are kept).", []
        name = reachable_name(src.name or "copy")
        top = name
        # the same file there, the copy of no one (left by an answer written again before 2.1.0): it is this copy
        there = self.dir / name
        if not is_dir and there.is_file() and not _is_link(there) and not any(e["copy"] == name for e in entries) \
                and meta.st_size <= MAX_FILE and _hash_of(there) == _hash_of(src):
            self._keep()
            entries.append({"copy": name, "original": str(src), "hash": _hash_of(there) or 0})
            self.save_manifest(entries)
            return (f"Copied the file to {name} in your folder. Work on it there: {source} stays as it was. Read it "
                    "(workspace_read) before you answer about it or change it."), [["read", name, str(src)]]
        for n in range(2, 1000):
            if not (self.dir / top).exists():
                break
            p = PurePath(name)
            top = f"{p.stem} ({n}){p.suffix}" if not is_dir and p.suffix else f"{name} ({n})"
        files: list[tuple[Path, tuple[str, ...]]] = []
        if is_dir:
            total = 0
            stack = [(src, (top,))]
            while stack:
                at, rel = stack.pop()
                try:
                    items = list(os.scandir(at))
                except OSError:
                    continue
                for item in items:
                    iname = item.name if item.name in SKIP_DIRS else reachable_name(item.name)
                    target = rel + (iname,)
                    if any(r == target for _, r in files) or any(r == target for _, r in stack):
                        continue
                    ipath = Path(item.path)
                    if _is_link(ipath) or is_sensitive(ipath, self.private):
                        continue
                    try:
                        if item.is_dir(follow_symlinks=False):
                            if iname not in SKIP_DIRS:
                                stack.append((ipath, target))
                            continue
                        size = item.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
                    if size > MAX_FILE:
                        continue
                    total += size
                    if len(files) >= MAX_FILES or total > MAX_BYTES:
                        raise WorkspaceError(f"{source} is too big to copy whole (past {MAX_FILES} files or "
                                             f"{MAX_BYTES // 1024 // 1024} MB): see what it holds with {LOOK}, then "
                                             "copy only the files you need.")
                    files.append((ipath, target))
        else:
            if meta.st_size > MAX_FILE:
                raise WorkspaceError(f"{source} is too big to copy (past {MAX_FILE // 1024 // 1024} MB).")
            files.append((src, (top,)))
        made = self.dir / top
        self._keep()
        try:
            if is_dir:
                made.mkdir(parents=True, exist_ok=True)
            for f, rel in files:
                to = self.dir.joinpath(*rel)
                to.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, to)
                entries.append({"copy": _rel(rel), "original": str(f), "hash": _hash_of(to) or 0})
            self.save_manifest(entries)
        except OSError as e:
            # a copy that stops halfway leaves nothing behind: no copy the manifest doesn't know
            if made.is_dir():
                shutil.rmtree(made, ignore_errors=True)
            elif made.exists():
                made.unlink(missing_ok=True)
            raise WorkspaceError(f"{source}: {e.strerror or e}") from None
        what = f"{len(files)} files" if is_dir else "the file"
        touched = [] if is_dir else [["read", top, str(src)]]
        return (f"Copied {what} to {top} in your folder. Work on it there: {source} stays as it was. Read it "
                "(workspace_read, or workspace_list for a folder) before you answer about it or change it."), touched

    def _changed(self, entries, rel: str, full: Path):
        e = next((x for x in entries if x["copy"] == rel), None)
        return None if e is None else _hash_of(full) != e.get("hash")

    def list(self, path: str) -> str:
        if path.strip():
            start, rel = self.inside(path)
        else:
            start, rel = self.dir, ()
        if not start.is_dir():
            raise WorkspaceError(f"{path}: no such folder in your folder.")
        entries, out = self.manifest(), []
        stack = [(start, rel)]
        while stack:
            at, rel = stack.pop()
            try:
                items = sorted(os.scandir(at), key=lambda e: e.name, reverse=True)
            except OSError:
                continue
            for item in items:
                if _is_link(Path(item.path)):
                    continue
                irel = rel + (item.name,)
                if item.is_dir():
                    out.append(_rel(irel) + "/")
                    stack.append((Path(item.path), irel))
                else:
                    size = item.stat().st_size
                    ch = self._changed(entries, _rel(irel), Path(item.path))
                    note = " (changed)" if ch else "" if ch is False else " (new)"
                    out.append(f"{_rel(irel)} ({size} bytes){note}")
                if len(out) >= MAX_LIST:
                    out.append("…")
                    return "\n".join(out)
        if not out:
            return f"Your folder is empty: copy a file or a folder in with {COPY}."
        return "\n".join(sorted(out))

    def read(self, path: str, start: int = 1, lines=None) -> str:
        full, _ = self.inside(path)
        if full.is_dir():
            return self.list(path)
        if full.suffix.lower() == ".pdf":
            try:
                from serve import pdf
                got = pdf.extract(full.read_bytes(), want_images=False, text_limit=2_000_000, text_only="text")
            except OSError:
                raise WorkspaceError(f"{path}: no such file in your folder.") from None
            except Exception:  # noqa: BLE001 - any failure reading a PDF is said as one
                got = {}
            if got.get("kind") != "text" or not got.get("text"):
                raise WorkspaceError(f"{path}: its text can't be read (a scan, or protected).")
            text = got["text"]
        else:
            try:
                data = full.read_bytes()
            except OSError:
                raise WorkspaceError(f"{path}: no such file in your folder.") from None
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                raise WorkspaceError(f"{path} isn't text: it can't be read here.") from None
        rows = text.splitlines()
        if start > max(len(rows), 1):
            raise WorkspaceError(f"{path} has {len(rows)} lines.")
        out, last = "", start - 1
        end = len(rows) if lines is None or lines <= 0 else min(len(rows), start - 1 + lines)
        for i in range(start - 1, end):
            nxt = f"{i + 1}| {rows[i]}\n"            # unpadded: a model that copies it back drops "7| " and no spaces
            if len(out) + len(nxt) > MAX_READ:
                if not out:                          # a line longer than a whole read: its start
                    out = nxt[:MAX_READ] + f"\n… line {i + 1} is {len(rows[i])} characters long: only its start is " \
                                           "shown.\n"
                    last = i + 1
                break
            out += nxt
            last = i + 1
        if last < len(rows):
            out += f"… {len(rows)} lines in all: read on from line {last + 1}."
        return out

    def search(self, words: str, path: str) -> str:
        needle = words.strip().lower()
        if not needle:
            raise WorkspaceError("Say what to find.")
        if path.strip():
            start, rel = self.inside(path)
        else:
            start, rel = self.dir, ()
        hits, stack = [], [(start, rel)]
        while stack:
            at, rel = stack.pop()
            if at.is_file():
                try:
                    text = at.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                for i, line in enumerate(text.splitlines()):
                    if needle in line.lower():
                        hits.append(f"{_rel(rel)}:{i + 1}: {line.strip()[:200]}")
                        if len(hits) >= MAX_HITS:
                            hits.append("…")
                            return "\n".join(hits)
                continue
            try:
                items = list(os.scandir(at))
            except OSError:
                continue
            for item in items:
                if not _is_link(Path(item.path)):
                    stack.append((Path(item.path), rel + (item.name,)))
        return "\n".join(hits) if hits else f'"{words}" is nowhere in your folder.'

    def _original_of(self, rel: str):
        return next((e["original"] for e in self.manifest() if e["copy"] == rel), None)

    def write(self, path: str, content: str):
        full, rel = self.inside(path)
        if not rel or full.is_dir():
            raise WorkspaceError(f"{path} is a folder: name a file.")
        self._keep(_rel(rel))
        full.parent.mkdir(parents=True, exist_ok=True)
        plain = _without_line_numbers(content)
        if plain is not None:                        # the line numbers of workspace_read copied into the text go
            content = plain
        data = content.encode("utf-8")
        full.write_bytes(data)
        original = self._original_of(_rel(rel))
        note = ", the line numbers of workspace_read left out" if plain is not None else ""
        return (f"Wrote {_rel(rel)} in your folder ({len(data)} bytes{note}).",
                [["edited" if original else "created", _rel(rel), original]])

    def edit(self, path: str, old: str, new: str, every: bool):
        full, rel = self.inside(path)
        try:
            text = full.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            raise WorkspaceError(f"{path}: no such text file in your folder.") from None
        if not old:
            raise WorkspaceError("Say the text to replace.")
        found = text.count(old)
        if found == 0:                               # workspace_read's line numbers copied into the text to replace
            o = _numbered_lines(old)
            if o and o in text:
                old, new = o, _numbered_lines(new) or new
                found = text.count(old)
        if found == 0:
            raise WorkspaceError(f"{path} doesn't hold that text: read it again and copy it exactly, without the line "
                                 "numbers.")
        if found > 1 and not every:
            raise WorkspaceError(f"{path} holds that text {found} times: give more of it around, or all: true.")
        changed = text.replace(old, new) if every else text.replace(old, new, 1)
        self._keep(_rel(rel))
        full.write_bytes(changed.encode("utf-8"))
        n = found if every else 1
        original = self._original_of(_rel(rel))
        return (f"Changed {_rel(rel)} in your folder ({n} {'place' if n == 1 else 'places'}).",
                [["edited" if original else "created", _rel(rel), original]])

    def delete(self, path: str):
        full, rel = self.inside(path)
        if not rel:
            raise WorkspaceError("Name what to delete in your folder.")
        if full.is_dir():
            self._keep(*(_rel(rel + tuple(Path(r).relative_to(full).parts)) for r in _files_under(full)))
            shutil.rmtree(full)
        else:
            if full.is_file():
                self._keep(_rel(rel))
            try:
                full.unlink()
            except OSError:
                raise WorkspaceError(f"{path}: no such file in your folder.") from None
        gone = _rel(rel)
        self.save_manifest([e for e in self.manifest() if e["copy"] != gone and not e["copy"].startswith(gone + "/")])
        return f"Deleted {gone} from your folder (never the user's own).", [["deleted", gone, None]]

    # the user's side: the differences, and the copy over its original
    def _entry(self, copy: str):
        _, rel = self.inside(copy)
        key = _rel(rel)
        e = next((x for x in self.manifest() if x["copy"] == key), None)
        if e is None:
            raise WorkspaceError("This file wasn't copied from the computer: there's nowhere to put it back.")
        return e

    def diff(self, copy: str) -> dict:
        """The copy and its original, line by line: `-` the original's lines, `+` the copy's, three lines around each
        change and "…" for the rest."""
        e = self._entry(copy)
        full, _ = self.inside(copy)
        try:
            before = Path(e["original"]).read_bytes().decode("utf-8")
        except OSError:
            before = ""
        except UnicodeDecodeError:
            raise WorkspaceError("The original isn't text: its changes can't be shown.") from None
        try:
            after = full.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            raise WorkspaceError("This copy isn't text: its changes can't be shown.") from None
        lines, numbers = diff_numbered(before, after)
        return {"original": e["original"], "copy": e["copy"], "lines": lines, "numbers": numbers,
                "before_lines": len(before.splitlines()), "after_lines": len(after.splitlines()),
                "changed": _hash_of(full) != e.get("hash")}

    def content(self, path: str) -> dict:
        """A file of the folder for the page to show: its text (None when it isn't text, or past MAX_SHOW bytes)."""
        full, _ = self.inside(path)
        if not full.is_file():
            raise WorkspaceError(f"{path}: no such file in the chat's folder.")
        size = full.stat().st_size
        text = None
        if size <= MAX_SHOW:
            try:
                text = full.read_bytes().decode("utf-8")
            except UnicodeDecodeError:
                text = None
        return {"name": full.name, "path": _rel(full.relative_to(self.dir).parts), "bytes": size, "text": text,
                "where": str(full)}

    def reveal(self, path: str):
        """The file selected in File Explorer (the folder only elsewhere): it is shown, never opened or run."""
        full, _ = self.inside(path)
        if not full.exists():
            raise WorkspaceError(f"{path}: no such file in the chat's folder.")
        import subprocess
        import sys
        if os.name == "nt":
            # one string, as Explorer reads it: a list quotes the whole "/select,..." when the path has a space, and
            # Explorer, not understanding it, opens Documents instead
            subprocess.Popen(f'explorer /select,"{full}"')
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(full)])
        else:
            subprocess.Popen(["xdg-open", str(full.parent)])

    # what launch() opens: documents, pictures and sound in their program; text and code in its editor, never run.
    # Anything else (a program, a shortcut, an installer...) is only shown in its folder.
    LAUNCH_OPEN = {"txt", "md", "csv", "tsv", "log", "json", "xml", "yaml", "yml", "pdf", "png", "jpg", "jpeg", "gif",
                   "webp", "bmp", "mp3", "wav", "ogg", "flac", "m4a", "mp4", "webm", "mkv", "mov", "docx", "xlsx",
                   "pptx", "odt", "ods", "odp", "rtf", "epub"}
    LAUNCH_EDIT = {"py", "js", "mjs", "ts", "tsx", "jsx", "html", "htm", "css", "svg", "sh", "bat", "cmd", "ps1", "c",
                   "cpp", "h", "hpp", "rs", "go", "java", "kt", "cs", "rb", "php", "lua", "sql", "ini", "toml", "cfg",
                   "conf", "tex"}

    def launch(self, path: str):
        """The file in this PC's program for it, as a double click would open a document: text and code in an editor
        (the "edit" verb, Notepad when there is none), so a script the model wrote is read, never run."""
        full, _ = self.inside(path)
        if not full.is_file():
            raise WorkspaceError(f"{path}: no such file in the chat's folder.")
        ext = full.suffix.lower().lstrip(".")
        edit = ext in self.LAUNCH_EDIT
        if not edit and ext not in self.LAUNCH_OPEN:
            raise WorkspaceError("Mantissa doesn't open this kind of file. Show it in its folder instead.")
        import subprocess
        import sys
        if os.name == "nt":
            if not edit:
                os.startfile(str(full))
                return
            try:
                os.startfile(str(full), "edit")
            except OSError:
                subprocess.Popen(["notepad.exe", str(full)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-t", str(full)] if edit else ["open", str(full)])
        else:
            subprocess.Popen(["xdg-open", str(full)])

    @property
    def backups(self) -> Path:
        """Where the originals go before a copy is written over them: beside the chat's folder, never in it."""
        return self.dir.with_name(self.dir.name + ".backup")

    def put_back(self, copy: str, force: bool = False) -> dict:
        """The copy over its original, after the user's click.  The original is saved first, with the date
        (`backups`); one changed since the copy was made is left alone unless `force` (the user saw it and said yes):
        {"conflict": True} then, and nothing is written."""
        import time
        e = self._entry(copy)
        full, _ = self.inside(copy)
        original = Path(e["original"])
        if is_sensitive(original, self.private):
            raise WorkspaceError("Mantissa never writes there.")
        data = full.read_bytes()
        backup = None
        if original.is_file():
            now = _hash_of(original)
            if not force and e.get("hash") and now is not None and now != e["hash"] and now != fnv(data):
                return {"conflict": True, "original": str(original)}
            stamp, n = time.strftime("%Y-%m-%d %H.%M.%S"), 1
            backup = self.backups / stamp / PurePath(e["copy"])
            while backup.exists():                     # (two in the same second: neither lost)
                n += 1
                backup = self.backups / f"{stamp} ({n})" / PurePath(e["copy"])
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, backup)
        elif not original.exists():
            original.parent.mkdir(parents=True, exist_ok=True)
        original.write_bytes(data)
        h = fnv(data)
        self.save_manifest([dict(x, hash=h) if x["copy"] == e["copy"] else x for x in self.manifest()])
        return {"original": str(original), "bytes": len(data), **({"backup": str(backup)} if backup else {})}


def diff_numbered(before: str, after: str):
    a, b = before.splitlines(), after.splitlines()
    if len(a) > DIFF_MAX or len(b) > DIFF_MAX:
        lines = ([f"-{x}" for x in a] + [f"+{x}" for x in b])[:2 * DIFF_MAX]
        numbers = (list(range(1, len(a) + 1)) + list(range(1, len(b) + 1)))[:2 * DIFF_MAX]
        return lines, numbers
    lcs = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            lcs[i][j] = lcs[i + 1][j + 1] + 1 if a[i] == b[j] else max(lcs[i + 1][j], lcs[i][j + 1])
    script, nums, i, j = [], [], 0, 0
    while i < len(a) or j < len(b):
        if i < len(a) and j < len(b) and a[i] == b[j]:
            script.append(" " + a[i])
            i += 1
            j += 1
            nums.append(j)
        elif i < len(a) and (j == len(b) or lcs[i + 1][j] >= lcs[i][j + 1]):
            script.append("-" + a[i])            # what goes, before what comes in its place
            i += 1
            nums.append(i)
        else:
            script.append("+" + b[j])
            j += 1
            nums.append(j)
    near = [any(not s.startswith(" ") for s in script[max(0, k - 3):k + 4]) for k in range(len(script))]
    out, onums = [], []
    for k, line in enumerate(script):
        if near[k]:
            out.append(line)
            onums.append(nums[k])
        elif not out or out[-1] != "…":
            out.append("…")
            onums.append(0)
    return out, onums


# ------------------------------------------------------------------------------------------------ undoing an answer
def walk(top, skip=()):
    """os.walk, top down, never into a link or a junction: os.walk's followlinks=False leaves out symbolic links but
    goes into junctions (to Python a junction is a folder, not a link), and a command in the sandbox can make one to
    any folder of the PC - the server, outside the sandbox, would then read, delete or write there.  A link stays in
    `dirs` / `names` as a name (`links`: the set of those that are links); `skip`: folder names not gone into."""
    for at, dirs, names in os.walk(top, topdown=True, followlinks=False):
        links = {d for d in dirs if _is_link(Path(at) / d)}
        yield at, dirs, names, links
        dirs[:] = [d for d in dirs if d not in links and d not in skip]


def _files_under(top: Path):
    """Every file under a folder, links not followed (a junction neither)."""
    out = []
    for at, dirs, names, _ in walk(top):
        out += [os.path.join(at, n) for n in names]
    return out


def _everything(top: Path) -> list[str]:
    """Every file and folder in the chat's folder, as paths in it ("a/b.txt"); a link is named, never gone into."""
    out = []
    for at, dirs, names, _ in walk(top):
        base = Path(at).relative_to(top).parts
        out += [_rel(base + (n,)) for n in dirs + names]
    return out


def _via_link(top: Path, rel: str) -> bool:
    """Whether a path in the folder ("a/b.txt") passes a link or a junction - or is one."""
    at = top
    for part in rel.split("/"):
        at = at / part
        if _is_link(at):
            return True
    return False


def _remove_link(p: Path):
    """A link or a junction removed - the link alone, never what it points to."""
    try:
        os.unlink(p)
    except OSError:
        os.rmdir(p)                                 # (a junction, or a link to a folder, on Windows)


class Journal:
    """One answer's changes to the chat's folder, kept so that writing the answer again (or a fork from before it)
    finds the folder as it was: the files and folders there when it began, a copy of each file before it changed,
    and the manifest.  `<folder>.turns/<answer>/`: meta.json and the copies, k0, k1...

    An answer written again is set aside, not lost (the page's ‹ 2/3 ›): undone with keep, what it had made is kept
    too, a0, a1..., and redo() puts it back when the user returns to it."""

    def __init__(self, ws: "Workspace", turn: str):
        self.ws = ws
        self.home = ws.dir.with_name(ws.dir.name + TURNS_SUFFIX) / safe_id(turn)
        self.meta = None

    def _load(self):
        if self.meta is None:
            try:
                self.meta = json.loads((self.home / "meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.meta = None
        return self.meta

    def _save(self):
        tmp = self.home / "meta.json.tmp"
        tmp.write_text(json.dumps(self.meta), encoding="utf-8")
        os.replace(tmp, self.home / "meta.json")

    def begin(self):
        if self._load() is not None:
            return
        self.home.mkdir(parents=True, exist_ok=True)
        try:
            manifest = self.ws.manifest_path.read_text(encoding="utf-8")
        except OSError:
            manifest = None
        self.meta = {"t": time.time(), "existed": _everything(self.ws.dir) if self.ws.dir.is_dir() else [],
                     "kept": {}, "manifest": manifest}
        self._save()
        _prune(self.home.parent)

    def keep(self, rels, budget=None):
        """Remembers these files as they are now, the first time this answer touches each; a file that wasn't there
        needs nothing (it goes when the answer is undone).  budget: the most bytes kept, for a command's files."""
        self.begin()
        kept, n = self.meta["kept"], 0
        existed = set(self.meta.get("existed") or [])
        for rel in rels:
            # (a file this answer made, a copy it took in, needs nothing either: kept, an undo would bring it back)
            if rel in kept or rel not in existed:
                continue
            full = self.ws.dir.joinpath(*rel.split("/"))
            if not full.is_file() or _via_link(self.ws.dir, rel):
                continue
            if budget is not None:
                size = full.stat().st_size
                if size > KEEP_FILE_BEFORE_COMMAND or n + size > budget:
                    continue
                n += size
            name = f"k{len(kept)}"
            shutil.copyfile(full, self.home / name)
            kept[rel] = name
        self._save()

    @property
    def aside(self) -> bool:
        """Undone and kept: its changes are not in the folder now."""
        return self._load() is not None and self.meta.get("after") is not None

    def _keep_after(self):
        """The folder as this answer left it, against how it began: its new files and folders, the changed and the
        deleted ones, the manifest - what redo() puts back."""
        top, existed = self.ws.dir, set(self.meta.get("existed") or [])
        kept = {rel: name for rel, name in (self.meta.get("kept") or {}).items() if rel in existed}
        files, dirs, gone = {}, [], []
        if top.is_dir():
            for rel in _everything(top):
                full = top.joinpath(*rel.split("/"))
                if rel in existed or _via_link(top, rel):
                    continue
                if full.is_dir():
                    dirs.append(rel)
                elif full.is_file():
                    files[rel] = None
        for rel, name in kept.items():
            full = top.joinpath(*rel.split("/"))
            if _via_link(top, rel):
                continue
            if not full.is_file():
                gone.append(rel)
            elif (self.home / name).is_file() and _hash_of(full) != _hash_of(self.home / name):
                files[rel] = None
        for k, rel in enumerate(files):
            files[rel] = f"a{k}"
            shutil.copyfile(top.joinpath(*rel.split("/")), self.home / files[rel])
        try:
            manifest = self.ws.manifest_path.read_text(encoding="utf-8")
        except OSError:
            manifest = None
        self.meta["after"] = {"files": files, "dirs": dirs, "gone": gone, "manifest": manifest}
        self._save()

    def redo(self):
        """An answer set aside comes back: the folder as it had left it (the folder is as it was before it now)."""
        if not self.aside:
            return
        top, after = self.ws.dir, self.meta["after"]
        for rel in after["dirs"]:
            if not _via_link(top, rel):
                top.joinpath(*rel.split("/")).mkdir(parents=True, exist_ok=True)
        for rel, name in after["files"].items():
            src, to = self.home / name, top.joinpath(*rel.split("/"))
            if src.is_file() and not _via_link(top, rel):
                to.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, to)
        for rel in after["gone"]:
            if not _via_link(top, rel):
                top.joinpath(*rel.split("/")).unlink(missing_ok=True)
        self._manifest(after["manifest"])
        del self.meta["after"]
        self._save()
        for name in after["files"].values():
            (self.home / name).unlink(missing_ok=True)

    def _manifest(self, text):
        if text is None:
            self.ws.manifest_path.unlink(missing_ok=True)
        else:
            self.ws.manifest_path.write_text(text, encoding="utf-8")

    def undo(self, keep: bool = False):
        """The folder as it was before the answer: its new files and folders gone, the changed ones back.
        keep: what it had made stays aside, for redo()."""
        if self._load() is None:
            return
        if self.aside:                               # (already out of the folder)
            if not keep:
                self.drop()
            return
        if keep:
            try:
                self._keep_after()
            except OSError:                          # (no room for the copies: undone all the same, not kept)
                keep = False
        top = self.ws.dir
        existed = set(self.meta.get("existed") or [])
        if top.is_dir():
            for at, dirs, names, links in walk(top):
                base = Path(at).relative_to(top).parts
                for d in list(dirs):
                    if _rel(base + (d,)) not in existed:
                        p = Path(at) / d
                        try:
                            _remove_link(p) if d in links else shutil.rmtree(p, ignore_errors=True)
                        except OSError:
                            pass
                        dirs.remove(d)
                for n in names:
                    if _rel(base + (n,)) not in existed:
                        (Path(at) / n).unlink(missing_ok=True)
        for rel, name in (self.meta.get("kept") or {}).items():
            if rel not in existed:                   # (made by the answer, then changed: it goes, as it came)
                continue
            src = self.home / name
            to = top.joinpath(*rel.split("/"))
            if _via_link(top, rel):                  # (a link made since: what it points to is not the folder)
                continue
            if src.is_file():
                to.parent.mkdir(parents=True, exist_ok=True)
                if not to.is_file() or _hash_of(to) != _hash_of(src):
                    shutil.copyfile(src, to)
        self._manifest(self.meta.get("manifest"))
        if not keep:
            self.drop()

    def drop(self):
        shutil.rmtree(self.home, ignore_errors=True)
        self.meta = None


def _prune(turns: Path):
    """The oldest answers' journals go past MAX_TURNS."""
    try:
        homes = [p for p in turns.iterdir() if p.is_dir()]
    except OSError:
        return
    if len(homes) <= MAX_TURNS:
        return
    def when(p):
        try:
            return json.loads((p / "meta.json").read_text(encoding="utf-8")).get("t", 0)
        except (OSError, ValueError):
            return 0
    for p in sorted(homes, key=when)[:len(homes) - MAX_TURNS]:
        shutil.rmtree(p, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ the server's side
class Workspaces:
    """Every chat's folder, under `root`; `private`: folders never copied from (Mantissa's own data)."""

    def __init__(self, root, private=()):
        self.root = Path(root)
        self.private = tuple(private) + (self.root,)

    def of(self, chat: str, turn: str | None = None) -> Workspace:
        return Workspace(self.root / safe_id(chat), self.private, turn)

    def _turns(self, chat: str) -> Path:
        return self.root / (safe_id(chat) + TURNS_SUFFIX)

    def _journals(self, chat: str, turns) -> list[Journal]:
        """These answers' journals, the latest first (the order they are undone in)."""
        ws = self.of(chat)
        js = [j for j in (Journal(ws, t) for t in dict.fromkeys(turns) if isinstance(t, str) and t) if j._load()]
        return sorted(js, key=lambda j: j.meta.get("t", 0), reverse=True)

    def rewind(self, chat: str, turns, orphans=(), keep: bool = False) -> int:
        """Answers removed from the chat (written again, or an earlier message edited): their changes undone.
        orphans: answers deleted on their own earlier, undone too when they came after the first of these.
        keep: the answers are set aside, to come back (restore)."""
        js = self._journals(chat, turns)
        here = [j for j in js if not j.aside]
        if here:
            t0 = min(j.meta.get("t", 0) for j in here)
            have = {j.home for j in js}
            js += [j for j in self._journals(chat, orphans or []) if j.meta.get("t", 0) >= t0 and j.home not in have and not j.aside]
            js.sort(key=lambda j: j.meta.get("t", 0), reverse=True)
        for j in js:
            j.undo(keep)
        return len(js)

    def restore(self, chat: str, turns) -> int:
        """Answers set aside that the user returned to: their changes back in the folder, the earliest first."""
        js = [j for j in reversed(self._journals(chat, turns)) if j.aside]
        for j in js:
            j.redo()
        return len(js)

    def fork(self, chat: str, to: str, keep: dict) -> dict:
        """A fork's folder: a copy of the chat's, as it was after the last answer the fork keeps.  keep: the kept
        answers' ids in the chat -> theirs in the fork (their journals go along, so writing one again still undoes)."""
        src, dst = self.of(chat), self.of(to)
        if dst.dir.exists() or not src.dir.is_dir():
            return {"files": 0}
        # (links and junctions left out: copytree goes into a junction - a folder of the PC copied in, for the model
        #  to read)
        shutil.copytree(src.dir, dst.dir, symlinks=True,
                        ignore=lambda at, names: [n for n in names if _is_link(Path(at) / n)])
        if src.manifest_path.is_file():
            shutil.copyfile(src.manifest_path, dst.manifest_path)
        if self._turns(chat).is_dir():
            shutil.copytree(self._turns(chat), self._turns(to))
            homes = [p.name for p in self._turns(to).iterdir() if p.is_dir()]
            kept = {safe_id(k): v for k, v in keep.items() if isinstance(k, str) and isinstance(v, str)}
            # the answers after the fork undone; an answer deleted before it (no longer in the chat) only forgotten
            last = max((j.meta.get("t", 0) for j in self._journals(to, [h for h in homes if h in kept])), default=None)
            for j in self._journals(to, [h for h in homes if h not in kept]):
                if not j.aside and (last is None or j.meta.get("t", 0) > last):
                    j.undo()
                else:
                    j.drop()
            for old, new in kept.items():
                p = self._turns(to) / old
                if p.is_dir() and old != safe_id(new):
                    p.rename(self._turns(to) / safe_id(new))
        return {"files": len(_files_under(dst.dir))}

    def call(self, chat: str, name: str, args: dict, may_copy: bool = True, turn: str | None = None) -> dict:
        """One tool call -> {"ok", "text", "files"}: what the model reads, and the files it touched for the answer."""
        if name in FROM_PC and not may_copy:
            return {"ok": False, "text": "error: this device can't reach the files of the computer Mantissa runs on. "
                                         "Say so to the user.", "files": []}
        try:
            text, files = self.of(chat, turn).run(name, args)
            return {"ok": True, "text": text, "files": files}
        except WorkspaceError as e:
            return {"ok": False, "text": f"error: {e}", "files": []}
        except OSError as e:
            return {"ok": False, "text": f"error: {e.strerror or e}", "files": []}

    def forget(self, chat: str):
        """The chat is deleted: its folder and its manifest go with it."""
        w = self.of(chat)
        shutil.rmtree(w.dir, ignore_errors=True)
        shutil.rmtree(w.backups, ignore_errors=True)
        shutil.rmtree(self._turns(chat), ignore_errors=True)
        w.manifest_path.unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------------ commands (sandbox.py)
RUN = "run_command"                          # a command in the chat's folder, in the Windows sandbox
ASK_WAIT_S = 600                             # how long a command waits for the user's click on its card
REFUSED_MAX = 3                              # commands the sandbox refused in a row: the answer runs no more


class _Asks:
    """The commands waiting for the user's click, by chat and call: the page answers them (POST /api/files/answer)."""

    def __init__(self):
        import threading
        self.lock, self.waiting, self.allowed = threading.Lock(), {}, set()   # allowed: chats said Allow for this chat
        self.tools_allowed = set()                 # (chat, MCP tool) said Allow for this chat

    def open(self, chat: str | None, call: str, command: bool = False):
        import threading
        with self.lock:
            self.waiting[(chat, call)] = {"event": threading.Event(), "answer": None, "command": command}
            return self.waiting[(chat, call)]

    def _of(self, chat: str, call: str):
        # (a request with the chat's files off names no chat: its call's own random id is enough)
        return self.waiting.get((chat, call)) or self.waiting.get((None, call))

    def is_command(self, chat: str, call: str) -> bool:
        """Whether that card is a command's: only a device that may reach this PC's files answers it."""
        with self.lock:
            w = self._of(chat, call)
            return w is not None and w["command"]

    def answer(self, chat: str, call: str, answer: str) -> bool:
        with self.lock:
            w = self._of(chat, call)
            if w is None:
                return False
            w["answer"] = answer
            if answer == "chat":
                self.allowed.add(chat)
            w["event"].set()
            return True

    def close(self, chat: str, call: str):
        with self.lock:
            self.waiting.pop((chat, call), None)


ASKS = _Asks()


def command_tool(timeout_s=None) -> dict:
    """run_command in the chat template's form, from sandbox.py's own words."""
    from serve import sandbox
    f = sandbox.tool_spec(timeout_s or sandbox.DEFAULT_TIMEOUT)["function"]
    return {"name": f["name"], "description": f["description"], "parameters": f["parameters"]}


def commands_on() -> bool:
    from serve import sandbox
    return sandbox.available()


class _Files:
    """What the tool loop and the web app see of the folder's tools, as of an MCP server: its name."""
    name = "files"


class ChatTools:
    """One web app request's tools for the server's tool loop (server.py run_with_mcp): the MCP hub's when it offers any,
    and the chat's folder of copies.  It answers as McpHub does: `settings`, `routes()`, `call()`."""

    def __init__(self, hub, workspaces: Workspaces | None, chat: str | None, may_copy: bool, commands: bool = False,
                 mode: str = "ask", agent=None, asks_tools: bool = True, turn: str | None = None, watch=None):
        from serve import agent as A
        self.hub, self.workspaces, self.chat, self.may_copy = hub, workspaces, chat, may_copy
        self.turn = turn if isinstance(turn, str) and turn else None   # the answer: what it changes can be undone
        self.mode = A.mode_of(mode)                # the chat's permissions: chat, ask or run (serve/agent.py)
        self.agent = agent                         # the plan and the guards the tool loop asks (run_with_mcp)
        self.asks_tools = asks_tools               # (an app that sends no permissions: MCP tools run as they always did)
        self.watch = watch                         # what looks for orders in the tools' results (serve/injection.py), or None
        self.commands = commands and self.workspaces is not None and bool(chat) and self.mode != "chat"
        self.call_id, self.asking = None, None   # the call running, and the card it waits on (run_with_mcp shows it)
        self.refused = 0                           # commands in a row the sandbox refused something (REFUSED_MAX)
        self.settings = {"max_rounds": hub.settings.get("max_rounds") if hub is not None else None}   # None: no limit

    @property
    def files_on(self) -> bool:
        return self.workspaces is not None and bool(self.chat)

    def routes(self) -> dict:
        from serve import agent as A
        out = dict(self.hub.routes()) if self.hub is not None else {}
        if self.mode == "chat":                    # Chat reads only: of the MCP tools, those that say they only read
            out = {n: r for n, r in out.items() if self._read_only(n)}
        if self.files_on:
            out.update({n: (_Files, n) for n in NAMES if not (self.mode == "chat" and n in CHANGES)})
        if self.commands:
            out[RUN] = (_Files, RUN)
        if self.agent is not None:
            out[A.PLAN] = (_Files, A.PLAN)
            if self.agent.note is not None:
                out[worknote.TOOL] = (_Files, worknote.TOOL)
        return out

    def _card(self, card: dict, cancel=None) -> str | None:
        """Waits for the user's click on a card (the tool loop shows `asking`): the answer, or None."""
        import time
        call = self.call_id or f"c{int(time.monotonic() * 1000)}"
        w = ASKS.open(self.chat, call, command="command" in card)
        self.asking = {**card, "alert": True} if self.alert else card
        try:
            waited = 0.0
            while not w["event"].wait(0.5):
                waited += 0.5
                if (cancel is not None and cancel.is_set()) or waited >= ASK_WAIT_S:
                    break
        finally:
            self.asking = None
            ASKS.close(self.chat, call)
        return w["answer"]

    def _says(self, what: str, name: str) -> bool:
        f = getattr(self.hub, what, None)
        return bool(f(name)) if callable(f) else False

    def _read_only(self, name: str) -> bool:
        """A tool that only reads (its server says so); a hub that can't tell: none is."""
        return self._says("read_only", name)

    @property
    def alert(self) -> bool:
        """The chat read something that gives the model orders, and the user didn't call it safe (serve/injection.py):
        what may leave the chat waits for a click, in every permission."""
        return self.watch is not None and self.watch.alert

    def begin(self, call_id: str):
        """The tool loop names the call it is about to run (a command's card is answered by it)."""
        self.call_id = call_id

    def run_command(self, arguments: dict, cancel=None) -> dict:
        """A command the model asked for: the user's click first (always for the internet), then the sandbox."""
        import time
        from serve import sandbox
        t0 = time.monotonic()
        command = arguments.get("command") if isinstance(arguments.get("command"), str) else ""
        reason = arguments.get("reason") if isinstance(arguments.get("reason"), str) else ""
        internet = arguments.get("internet") in (True, "true")

        def out(ok, text, files=(), code=None):
            r = {"ok": ok, "text": text, "chars": len(text), "truncated": False,
                 "ms": int((time.monotonic() - t0) * 1000), "files": list(files)}
            if code is not None:
                r["exit"] = code                 # ran, and ended with this code: the card says so, not "Error"
            return r
        try:
            command = sandbox.checked_command(command)
        except ValueError as e:
            return out(False, f"error: {e}")
        internet = internet or sandbox.needs_internet(command)   # (pip install and the like, even when not asked for)
        if self.refused >= REFUSED_MAX:          # (a model tried pip install again and again, each with its card)
            return out(False, f"error: the sandbox refused your last {self.refused} commands, so this one didn't run "
                              "and no more will in this answer. Stop trying other ways: tell the user what failed "
                              "and what they can do.")
        # Ask: a command in the sandbox runs without a card (the copies only, no internet); one that wants the internet
        # asks every time.  Run asks only on alert.  (serve/agent.py)
        if internet and (self.mode != "run" or self.alert):
            answer = self._card({"command": command, "reason": reason[:300], "internet": internet}, cancel)
            if answer not in ("once", "chat"):
                return out(False, "The user didn't allow this command: it didn't run. Don't run it another way; ask "
                                  "the user, or go on without it.")
        ws = self.workspaces.of(self.chat, self.turn)
        ws.dir.mkdir(parents=True, exist_ok=True)
        if ws.journal is not None:               # its files as they are, so writing the answer again undoes it
            try:
                ws.journal.keep(sorted(r for r in _everything(ws.dir) if not set(r.split("/")) & set(SKIP_DIRS)),
                                budget=KEEP_BEFORE_COMMAND)
            except OSError:
                pass
        # running: its card shows Stop (answered "stop" by the page), and the chat's own stop ends it too
        call = self.call_id or f"c{int(t0 * 1000)}"
        w = ASKS.open(self.chat, call, command=True)
        self.asking = {"command": command, "reason": reason[:300], "internet": internet, "running": True}

        class _Stop:
            def is_set(self):
                return w["event"].is_set() or (cancel is not None and cancel.is_set())
        try:
            ran = sandbox.run(command, ws.dir, internet=internet, cancel=_Stop())
        finally:
            self.asking = None
            ASKS.close(self.chat, call)
        files = []
        for kind, rel in ran.changed:
            rel = rel.replace("\\", "/")
            original = ws._original_of(rel)
            files.append([kind if original or kind == "created" else "created", rel, original])
        text = sandbox.for_model(ran)
        self.refused = self.refused + 1 if ran.denied else 0
        print(f"[mantissa] command in the sandbox: {command[:120]}", flush=True)
        ran_out = ran.code not in (None, 0) and not ran.timed_out and not ran.stopped and ran.not_started is None
        return out(ran.ok, text, files, ran.code if ran_out else None)

    def call(self, name: str, arguments, cancel=None) -> dict:
        """One tool call, its result looked at for orders to the model (the plan's and the changes' are Mantissa's words)."""
        from serve import agent as A
        r = self._call(name, arguments, cancel)
        track = self.agent.note if self.agent is not None else None
        if track is not None and name not in (A.PLAN, worknote.TOOL):
            proved = track.ran(name, arguments, r, CHANGES, RUN)   # (a command that ended well: what it proves is done)
            if proved:
                r = {**r, "worknote": proved}
        if self.watch is None or name in (A.PLAN, worknote.TOOL) or name in CHANGES:
            return r
        args = arguments if isinstance(arguments, dict) else {}
        s = self.hub.routes().get(name, (None, name))[0] if self.hub is not None and name not in NAMES else None
        source = (s.name if s else "A command" if name == RUN else
                  next((str(args[k]) for k in ("path", "url") if args.get(k)), name))
        return self.watch.result(r, source)

    def _asks_first(self, name: str, arguments) -> dict | None:
        """The card a call of the hub's waits on, or None.  Ask: an MCP tool that acts, once for the chat if the user says
        so.  On alert, in every permission and every time: the web, and an MCP tool that may reach outside."""
        if self.hub is None or name in NAMES or name == RUN:
            return None
        acts = (self.mode == "ask" and self.asks_tools and not self._read_only(name)
                and (self.chat, name) not in ASKS.tools_allowed)
        if not acts and not (self.alert and not self._says("stays_here", name)):
            return None
        s, tool = self.hub.routes().get(name, (None, name))
        return {"tool": tool, "server": s.name if s else None, "name": name,
                "arguments": arguments if isinstance(arguments, dict) else {}}

    def _call(self, name: str, arguments, cancel=None) -> dict:
        import time
        from serve import agent as A
        t0 = time.monotonic()

        def out(ok, text, **more):
            return {"ok": ok, "text": text, "chars": len(text), "truncated": False,
                    "ms": int((time.monotonic() - t0) * 1000), **more}
        if name == A.PLAN and self.agent is not None:
            steps = A.plan_from_input(arguments)
            if not steps:
                return out(False, "error: give the plan as a list of {step, status}.")
            return out(True, "The plan is shown to the user.", plan=steps)
        if name == worknote.TOOL and self.agent is not None and self.agent.note is not None:
            ok, text, add = self.agent.note.write(arguments)
            return out(ok, text, **({"worknote": add} if add else {}))
        if self.mode == "chat" and (name in CHANGES or name == RUN):
            return out(False, "error: the chat's permissions are Chat: you can't change files or run commands. Make "
                              "the plan with update_plan and tell the user they can start it.")
        card = self._asks_first(name, arguments)
        if card is not None:                           # it acts outside the copies: the user's click first
            alert = self.alert
            answer = self._card(card, cancel)
            if answer not in ("once", "chat"):
                return out(False, "The user didn't allow this tool: it didn't run. Don't try it another way; ask the "
                                  "user, or go on without it.")
            if answer == "chat" and not alert:         # Allow for this chat: this tool, until Mantissa quits
                ASKS.tools_allowed.add((self.chat, name))
        if self.commands and name == RUN:
            return self.run_command(arguments if isinstance(arguments, dict) else {}, cancel)
        if self.files_on and name in NAMES:
            import time
            t0 = time.monotonic()
            r = self.workspaces.call(self.chat, name, arguments if isinstance(arguments, dict) else {}, self.may_copy,
                                     self.turn)
            return {"ok": r["ok"], "text": r["text"], "chars": len(r["text"]), "truncated": False,
                    "ms": int((time.monotonic() - t0) * 1000), "files": r["files"]}
        return self.hub.call(name, arguments, cancel)


def with_note(messages: list, note: str) -> list:
    """`messages` with `note` at the end of their system message (one made when there is none)."""
    out = list(messages)
    if out and out[0].get("role") == "system" and isinstance(out[0].get("content"), str):
        out[0] = {**out[0], "content": out[0]["content"].rstrip() + "\n\n" + note.strip()}
    else:
        out.insert(0, {"role": "system", "content": note.strip()})
    return out


FAR_NOTE = (" You have a folder of your own for this chat (the workspace tools): files you write there are shown to the user. "
            "This device can't reach the files of the computer Mantissa runs on: if asked for one, say so."
            + PREVIEW_NOTE)
