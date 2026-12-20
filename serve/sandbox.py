"""serve/sandbox.py - the commands a model runs, in the Windows sandbox (packaging/windows/sandbox, mantissa-sandbox.exe).

A command runs with cmd.exe in the chat's own folder of copies, inside an AppContainer, as Lumo runs its local models'
terminal (github.com/Rccrd12/Lumo, windows/src-tauri/src/terminal.rs).  There it:
  * reads and writes that folder only, and a temporary folder of its own beside it; Python and Node, when installed,
    are opened to it to read and run; the user's files and the other chats' folders stay closed;
  * has no internet, unless the model asked for it and the user allowed that command on its card;
  * is stopped by the user or after its time, with everything it started, and can't hold more than memory_for()
    nor start more than PROCESSES programs at once;
  * gets none of the server's keys or tokens (the helper passes on only where Windows and the programs are).
Off Windows, or where Windows won't make the sandbox, available() is False and the model isn't offered commands.

    available() -> bool                         the helper is there and Windows lets it make its sandbox (cached)
    run(command, folder, internet=..., timeout_s=...) -> Ran    blocking; what it printed and what it changed
    live(command, folder, timeout_s=...) -> Live    the Preview's Run: output as it comes, the user's typing sent on
    needs_card(mode, internet, chat_allowed) -> bool            whether the user is asked first
    for_model(ran, timeout_s) -> str            what the model reads of it

The chat's permission modes are Lumo's: "ask" asks for every command; "auto" (Approve for me) and "run" (Run
automatically) ask only for one that wants the internet, since a command always runs in the sandbox and reaches nothing
past the chat's folder otherwise; "plan" offers no commands.  "Allow for this chat" lets the chat's next commands run
without a card; one that wants the internet always asks.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = "mantissa-sandbox.exe" if os.name == "nt" else "mantissa-sandbox"
# where the helper is looked for: MANTISSA_SANDBOX, the app's build folder (packaging/windows/package_app.py puts it
# there), then a developer's cargo build
HELPER_PLACES = (ROOT / "build" / HELPER, ROOT / "packaging" / "windows" / "sandbox" / "target" / "release" / HELPER)

MAX_COMMAND = 4000                    # the longest command a model may give
MAX_OUTPUT = 32 * 1024                # what goes back to the model of what the command printed, at most
MEMORY_MB = 4096                      # all the command's programs together, at most, when the free RAM can't be read
KEEP_FREE_MB = 2048                   # RAM a command leaves to Windows and to the model (its experts' cache grows)
MIN_MEMORY_MB = 1024                  # a command gets at least this much, however full the RAM is
PROCESSES = 64                        # programs running at once, at most
TIMEOUTS = (30, 120, 600, 3600)       # the times Settings offers, in seconds; anything else reads as the default
DEFAULT_TIMEOUT = 3600                # no short cap: the user stops a long command from its card (run's cancel)
MODES = ("plan", "ask", "auto", "run")
# folders a command fills by itself (installed packages, caches): what changes in them isn't listed
NOT_LISTED = {".libs", "__pycache__", "node_modules", ".venv", "venv", ".pytest_cache", ".tmp"}
MAX_SEEN = 5000                       # the most files looked at, before and after a command, to tell what it changed
MAX_LISTED = 50                       # the most changed files listed for one command
# first on the command's PYTHONPATH: its sitecustomize lets Python's private temporary folders (tempfile.mkdtemp, all
# of pip's) open to the sandbox, or every pip install fails with "Permission denied"
PYTHON_SHIM = Path(__file__).resolve().parent / "sandbox_python"


@dataclass
class Ran:
    """A command that ran, or didn't."""
    command: str = ""
    code: int | None = None           # its exit code; None when it didn't start, was stopped or Windows gave none
    output: str = ""
    ms: int = 0
    timed_out: bool = False
    not_started: str | None = None    # it never started: why
    internet: bool = False
    changed: list[tuple[str, str]] = field(default_factory=list)   # ("created" | "edited", path in the folder)
    stopped: bool = False             # the user stopped it (run's cancel)

    @property
    def ok(self) -> bool:
        return self.code == 0 and not self.timed_out and not self.stopped and self.not_started is None

    @property
    def denied(self) -> bool:
        """Something it tried was refused by the sandbox (its output says "Access is denied" or so)."""
        o = self.output.lower()
        return any(w in o for w in ("access is denied", "permission denied", "accesso negato", "errno 13", "eacces", "eperm"))


def timeout_of(seconds) -> int:
    """A command's time, as Settings may hold it."""
    return seconds if seconds in TIMEOUTS else DEFAULT_TIMEOUT


def helper_path() -> Path | None:
    env = os.environ.get("MANTISSA_SANDBOX")
    for p in ([Path(env)] if env else []) + list(HELPER_PLACES):
        if p.is_file():
            return p
    return None


_available: dict = {}
_lock = threading.Lock()


def available() -> bool:
    """Whether the helper is there and Windows lets it make its sandbox: asked once, then kept."""
    with _lock:
        if "ok" not in _available:
            _available["ok"], _available["why"] = _check()
        return _available["ok"]


def why_not() -> str:
    """Why commands aren't offered ("" when they are)."""
    available()
    return _available.get("why", "")


def _check() -> tuple[bool, str]:
    if os.name != "nt":
        return False, "The sandbox is only on Windows."
    helper = helper_path()
    if not helper:
        return False, f"{HELPER} isn't there."
    try:
        r = subprocess.run([str(helper), "check"], capture_output=True, text=True, timeout=30,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        answer = json.loads(r.stdout or "{}")
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        return False, f"{HELPER} didn't answer: {e}"
    return bool(answer.get("available")), answer.get("why", "")


def needs_card(mode: str, internet: bool, chat_allowed: bool) -> bool:
    """Whether a command needs a card: one that wants the internet always; else only in "ask", unless the user said
    Allow for this chat."""
    if internet:
        return True
    if chat_allowed:
        return False
    return mode == "ask"


# commands that only work online: a package installed or downloaded, a page or a repository fetched.  The model may
# forget `internet`; these get it anyway, so the user's card says Internet and allowing it lets them work
NEEDS_INTERNET = re.compile(
    r"(?i)(?:\bpip3?(?:\.exe)?\s+(?:install|download)\b(?!.*--no-index)|\bpython3?(?:\.exe)?\s+-m\s+pip\s+(?:install|download)\b(?!.*--no-index)"
    r"|\b(?:npm|pnpm)\s+(?:install|i|ci|add|update)\b|\byarn\s+(?:add|install)\b|\bnpx\s|\buv\s+(?:pip\s+install|add|sync)\b"
    r"|\bconda\s+install\b|\bcurl(?:\.exe)?\s|\bwget\s|\bgit\s+(?:clone|pull|fetch)\b|\binvoke-(?:webrequest|restmethod)\b"
    r"|\biwr\s|\birm\s+https?:|\bcargo\s+(?:install|add|fetch)\b|\bgo\s+(?:get|install)\b)")


def needs_internet(command: str) -> bool:
    """Whether a command only works online (NEEDS_INTERNET): pip install, npm install, curl, git clone..."""
    return bool(NEEDS_INTERNET.search(command or ""))


def checked_command(command) -> str:
    """A command as given: one line, not empty, not too long.  ValueError: what the model is told."""
    command = (command or "").strip() if isinstance(command, str) else ""
    if not command:
        raise ValueError("Give the command to run.")
    if len(command) > MAX_COMMAND:
        raise ValueError(f"The command is too long ({len(command)} characters, {MAX_COMMAND} at most): write a script "
                         "in your folder and run that.")
    if any(c in command for c in "\n\r\0"):
        raise ValueError("Give one line: cmd.exe runs only the first of several. Join commands with &&, or write a "
                         "script in your folder and run that.")
    return command


def lists_the_drive(command: str) -> bool:
    """Whether `command` runs cmd.exe's dir or vol, or where /r, which read the drive's root first: in the sandbox they
    say "Access is denied" even on the folder the command may read."""
    for part in command.replace("|", "&").replace("(", "&").replace(")", "&").split("&"):
        part = part.strip().lstrip("@").strip().lower()
        word = part.split()[0] if part.split() else ""
        if word in ("dir", "vol") or part.startswith("dir/") or (word == "where" and "/r" in part):
            return True
    return False


def snapshot(folder: Path) -> dict[str, tuple[int, float]]:
    """The files in `folder` (not in NOT_LISTED folders, no links), with their size and time."""
    seen: dict[str, tuple[int, float]] = {}
    stack = [folder]
    while stack:
        at = stack.pop()
        try:
            entries = list(os.scandir(at))
        except OSError:
            continue
        for e in entries:
            if len(seen) >= MAX_SEEN:
                return seen
            try:
                if e.is_symlink() or (getattr(e, "is_junction", None) and e.is_junction()):
                    continue                    # (a junction too: to Python it is a folder, not a link)
                if e.is_dir(follow_symlinks=False):
                    if e.name.lower() not in NOT_LISTED:
                        stack.append(Path(e.path))
                elif e.is_file(follow_symlinks=False):
                    st = e.stat(follow_symlinks=False)
                    seen[os.path.relpath(e.path, folder)] = (st.st_size, st.st_mtime)
            except OSError:
                continue
    return seen


def changes(before: dict, after: dict) -> list[tuple[str, str]]:
    """Files made ("created") and changed ("edited") between two snapshots, in name order, MAX_LISTED at most."""
    out = [("created" if p not in before else "edited", p) for p, now in after.items() if before.get(p) != now]
    return sorted(out, key=lambda x: x[1])[:MAX_LISTED]


def runtimes() -> tuple[list[str], list[str]]:
    """Python's and Node's programs for the sandbox, when the user has them: the folders to put first on PATH and those
    to open to read.  The Microsoft Store's Python can't start in a sandbox and is left out."""
    first: list[str] = []
    read: list[str] = []
    store = lambda p: any(part.lower() == "windowsapps" for part in Path(p).parts)
    for names, ask in ((("python", "py", "python3"), "import sys, json; print(json.dumps([sys.executable, "
                        "sys.base_prefix, sys.prefix] + sys.path))"), (("node",), None)):
        exe = next((shutil.which(n) for n in names if shutil.which(n)), None)
        if not exe or store(exe):
            continue
        dirs = [str(Path(exe).parent)]
        if ask:
            try:
                r = subprocess.run([exe, "-I", "-c", ask], capture_output=True, text=True, timeout=20,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                found = [p for p in json.loads(r.stdout or "[]") if isinstance(p, str) and os.path.isabs(p)]
            except (OSError, ValueError, subprocess.TimeoutExpired):
                found = []
            if found and store(found[0]):
                continue
            if found:
                dirs = [str(Path(found[0]).parent)] + [p if os.path.isdir(p) else str(Path(p).parent) for p in found[1:]]
            scripts = Path(dirs[0]) / "Scripts"           # pip's own commands
            first += [dirs[0]] + ([str(scripts)] if scripts.is_dir() else [])
        else:
            first.append(dirs[0])
        for d in dirs:                                      # (twice the same folder: Windows refuses the launch)
            if os.path.isdir(d) and os.path.normcase(os.path.abspath(d)) not in map(os.path.normcase, read):
                read.append(os.path.abspath(d))
    user = Path(os.environ.get("APPDATA", "")) / "Python"
    if os.environ.get("APPDATA") and user.is_dir() and os.path.normcase(str(user)) not in map(os.path.normcase, read):
        read.append(str(user))
    return first, read


def free_mb() -> int | None:
    """The RAM free now, in MB: what Windows calls available (the model's own memory is already taken out)."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = Status()
            st.dwLength = ctypes.sizeof(Status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            return int(st.ullAvailPhys // (1 << 20))
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // (1 << 20))
    except (OSError, ValueError, AttributeError):
        return None


def memory_for(free: int | None = None) -> int:
    """How much RAM a command may hold, from the RAM free when it starts: all but KEEP_FREE_MB, never under
    MIN_MEMORY_MB; MEMORY_MB when the free RAM can't be read."""
    free = free_mb() if free is None else free
    if free is None:
        return MEMORY_MB
    return max(MIN_MEMORY_MB, free - KEEP_FREE_MB)


def temp_for(folder: Path) -> Path:
    """Where a chat's commands keep their temporary files: beside its folder, not in it."""
    return folder.parent / f"{folder.name}.tmp"


def request_for(command: str, folder: Path, *, internet: bool = False, timeout_s: int = DEFAULT_TIMEOUT) -> dict:
    """What mantissa-sandbox.exe is asked to run (its `run` request)."""
    first, read = runtimes() if os.name == "nt" else ([], [])
    libs = str((folder / ".libs").resolve())
    read = read + [str(PYTHON_SHIM)]
    return {"command": command, "folder": str(folder.resolve()), "temp": str(temp_for(folder).resolve()), "read": read,
            # (a bare pip install goes to .libs too: Python's own folders are read-only in the sandbox)
            "path_first": first, "env": {"PYTHONPATH": os.pathsep.join((str(PYTHON_SHIM), libs)), "PIP_TARGET": libs,
                                         "PIP_DISABLE_PIP_VERSION_CHECK": "1"},
            "internet": bool(internet), "timeout_s": int(timeout_s), "memory_mb": memory_for(),
            "processes": PROCESSES, "max_output": MAX_OUTPUT * 2}


def run(command: str, folder: Path, *, internet: bool = False, timeout_s: int = DEFAULT_TIMEOUT,
        helper: list[str] | None = None, cancel=None) -> Ran:
    """Runs `command` in the sandbox, in `folder`, `internet` or not, for `timeout_s` at most.  Blocking.  `helper`: the
    program to ask instead of mantissa-sandbox.exe (the tests' stand-in).  `cancel` (a threading.Event): set, the
    helper is ended, and its job object with it ends everything the command started."""
    started = time.monotonic()
    try:
        command = checked_command(command)
    except ValueError as e:
        return Ran(command=str(command or ""), not_started=str(e), internet=internet)
    folder = Path(folder)
    if helper is None:
        if not available():
            return Ran(command=command, not_started=f"Commands can't run here: {why_not()}", internet=internet)
        helper = [str(helper_path())]
    try:
        folder.mkdir(parents=True, exist_ok=True)
        temp = temp_for(folder)
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return Ran(command=command, not_started=f"The chat's folder couldn't be made: {e}", internet=internet)
    request = request_for(command, folder, internet=internet, timeout_s=timeout_s)
    before = snapshot(folder)
    try:
        p = subprocess.Popen(helper + ["run"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        got = {}

        def talk():
            try:
                got["out"], got["err"] = p.communicate(json.dumps(request))
            except (OSError, ValueError) as e:
                got["error"] = e
        talker = threading.Thread(target=talk, daemon=True)
        talker.start()
        limit = time.monotonic() + int(timeout_s) + 30
        while talker.is_alive():
            talker.join(0.25)
            if talker.is_alive() and ((cancel is not None and cancel.is_set()) or time.monotonic() > limit):
                p.kill()
                talker.join(10)
                if cancel is not None and cancel.is_set():
                    return Ran(command=command, code=None, output="", ms=int((time.monotonic() - started) * 1000),
                               stopped=True, internet=internet, changed=changes(before, snapshot(folder)))
                raise subprocess.TimeoutExpired(helper, timeout_s)
        if "error" in got:
            raise got["error"]
        answer = json.loads(got.get("out") or "null")
        if not isinstance(answer, dict):
            raise ValueError((got.get("err") or "").strip() or f"exit {p.returncode}")
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        return Ran(command=command, not_started=f"The sandbox didn't answer: {e}", internet=internet)
    finally:
        shutil.rmtree(temp_for(folder), ignore_errors=True)
    return Ran(command=command, code=answer.get("code"), output=answer.get("output") or "",
               ms=int(answer.get("ms") or (time.monotonic() - started) * 1000),
               timed_out=bool(answer.get("timed_out")), not_started=answer.get("not_started"), internet=internet,
               changed=changes(before, snapshot(folder)))


class Live:
    """A command running for the Preview's Run (the helper's `live`): what it prints read as it comes (read), what the
    user types sent on to it (send), Stop (stop).  `done` holds how it ended, then: code, ms, timed_out, stopped,
    not_started and the files it changed."""

    IDLE_S = 120                      # nobody reads it this long (the page closed): it is stopped

    def __init__(self, command: str, folder: Path):
        self.command, self.folder = command, folder
        self.chunks: list[str] = []
        self.done: dict | None = None
        self.cond = threading.Condition()
        self.p: subprocess.Popen | None = None
        self.stopped = False
        self.read_at = time.monotonic()
        self.started = time.monotonic()
        self.before: dict = {}

    def _end(self, **how):
        changed = changes(self.before, snapshot(self.folder)) if self.before is not None else []
        shutil.rmtree(temp_for(self.folder), ignore_errors=True)
        with self.cond:
            if self.done is None:
                self.done = {"code": None, "ms": int((time.monotonic() - self.started) * 1000), "timed_out": False,
                             "not_started": None, **how, "stopped": self.stopped,
                             "changed": [(k, p.replace("\\", "/")) for k, p in changed]}
            self.cond.notify_all()

    def _pump(self):
        answer = None
        try:
            for line in self.p.stdout:
                try:
                    said = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(said, dict):
                    continue
                if isinstance(said.get("out"), str):
                    with self.cond:
                        self.chunks.append(said["out"])
                        self.cond.notify_all()
                elif said.get("done"):
                    answer = said
        except (OSError, ValueError):
            pass
        try:
            self.p.wait(10)
        except subprocess.TimeoutExpired:
            self.p.kill()
        if answer is not None:
            self._end(code=answer.get("code"), ms=int(answer.get("ms") or 0),
                      timed_out=bool(answer.get("timed_out")) and not self.stopped,
                      not_started=answer.get("not_started"))
        elif self.stopped:
            self._end()
        else:
            err = (self.p.stderr.read() or "").strip() if self.p.stderr else ""
            self._end(not_started=f"The sandbox didn't answer: {err or f'exit {self.p.returncode}'}")
        for f in (self.p.stdin, self.p.stdout, self.p.stderr):
            try:
                if f:
                    f.close()
            except (OSError, ValueError):
                pass

    def _watch(self, limit: float):
        while self.done is None:
            time.sleep(2)
            if self.done is None and (time.monotonic() - self.read_at > self.IDLE_S or time.monotonic() > limit):
                self.stop()
                return

    def read(self, after: int, wait: float = 10.0) -> dict:
        """What it printed since chunk `after`, waiting up to `wait` s for something new: {text, next, done}."""
        self.read_at = time.monotonic()
        with self.cond:
            if len(self.chunks) <= after and self.done is None:
                self.cond.wait(wait)
            self.read_at = time.monotonic()
            after = max(0, min(after, len(self.chunks)))
            return {"text": "".join(self.chunks[after:]), "next": len(self.chunks), "done": self.done}

    def send(self, text: str) -> bool:
        """A line the user typed, to the command's input."""
        if self.done is not None or self.p is None or self.p.stdin is None:
            return False
        try:
            self.p.stdin.write(text + "\n")
            self.p.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def stop(self) -> bool:
        """Stop: the helper ended, and its job object with it ends everything the command started."""
        if self.done is not None:
            return False
        self.stopped = True
        if self.p is not None:
            try:
                self.p.kill()
            except OSError:
                pass
        return True


def live(command: str, folder: Path, *, timeout_s: int = DEFAULT_TIMEOUT, helper: list[str] | None = None) -> Live:
    """Starts `command` in the sandbox, in `folder`, with no internet, for the Preview's Run: it runs on by itself, read
    with Live.read, typed to with Live.send.  `helper`: as in run()."""
    run_ = Live(str(command or ""), Path(folder))
    try:
        run_.command = command = checked_command(command)
    except ValueError as e:
        run_.before = None
        run_._end(not_started=str(e))
        return run_
    folder = run_.folder
    if helper is None:
        if not available():
            run_.before = None
            run_._end(not_started=f"Commands can't run here: {why_not()}")
            return run_
        helper = [str(helper_path())]
    try:
        folder.mkdir(parents=True, exist_ok=True)
        temp = temp_for(folder)
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        run_.before = None
        run_._end(not_started=f"The chat's folder couldn't be made: {e}")
        return run_
    request = request_for(command, folder, timeout_s=timeout_s)
    request["max_output"] = 4 * 1024 * 1024
    run_.before = snapshot(folder)
    try:
        run_.p = subprocess.Popen(helper + ["live"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        run_.p.stdin.write(json.dumps(request) + "\n")
        run_.p.stdin.flush()
    except (OSError, ValueError) as e:
        if run_.p is not None:
            run_.p.kill()
        run_._end(not_started=f"The sandbox didn't answer: {e}")
        return run_
    threading.Thread(target=run_._pump, daemon=True).start()
    threading.Thread(target=run_._watch, args=(time.monotonic() + int(timeout_s) + 30,), daemon=True).start()
    return run_


def _head(text: str, cap: int) -> str:
    return text if len(text.encode("utf-8")) <= cap else text.encode("utf-8")[:cap].decode("utf-8", "ignore") + "\n…"


def for_model(ran: Ran, timeout_s: int = DEFAULT_TIMEOUT) -> str:
    """What the model reads of a command."""
    if ran.not_started:
        return ran.not_started
    if ran.stopped:
        text = "The user stopped it, with everything it started."
    elif ran.timed_out:
        text = f"Stopped after {timeout_s} s, with everything it started."
    else:
        text = f"Exit code {ran.code}." if ran.code is not None else "It ended without an exit code."
    out = ran.output.strip()
    text += f"\n{_head(out, MAX_OUTPUT)}" if out else " It printed nothing."
    if ran.denied and lists_the_drive(ran.command):
        text += ("\n(dir, vol and where /r can't read the drive in the sandbox, even in your folder: list files with "
                 "for %f in (*) do @echo %f, folders with for /d %f in (*) do @echo %f.)")
    elif ran.denied:
        text += "\n(The sandbox refused something: commands see only your folder, never the user's files.)"
    if ran.changed:
        text += "\nChanged in your folder: " + ", ".join(f"{p} ({k})" for k, p in ran.changed) + "."
    return text


def tool_spec(timeout_s: int = DEFAULT_TIMEOUT, internet_allowed: bool = True) -> dict:
    """The command tool as the model reads it (an OpenAI function tool)."""
    props = {"command": {"type": "string", "description": "The command, as typed in cmd.exe (one line; && and | work)."},
             "reason": {"type": "string", "description": "What it does, in a few words in the user's language: shown "
                                                         "to the user."}}
    if internet_allowed:
        props["internet"] = {"type": "boolean", "description": "true only if the command needs the internet (pip "
                                                              "install, a download): the user is asked first."}
        net = (" It is offline unless you set internet: pip install, npm install or a download fails without it, "
               "so set it for those (the user is asked first).")
    else:
        net = " It has no internet."
    about = ("Runs a command in your own folder, with cmd.exe, in Mantissa's sandbox: it sees and changes only that "
             f"folder.{net} Python and Node work when the user has them; pip install puts Python packages in "
             ".libs, which is on PYTHONPATH. dir, vol, where /r and the NUL device don't work there: list files "
             "with for %f in (*) do @echo %f, and send unwanted output to a file. "
             + (f"It is stopped after {timeout_s} s. " if timeout_s < DEFAULT_TIMEOUT else
                "It may run long; the user can stop it. ") + "You get its exit code and what it printed.")
    return {"type": "function", "function": {"name": "run_command", "description": about,
                                             "parameters": {"type": "object", "properties": props,
                                                            "required": ["command", "reason"]}}}


if __name__ == "__main__":                                # python -m serve.sandbox "echo hi" [folder]
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.cwd() / "sandbox-try"
    print(for_model(run(sys.argv[1] if len(sys.argv) > 1 else "echo hi", folder)))
