"""The dashboard's About > Updates: is a newer Mantissa release out, and updating this folder to it.

The check asks GitHub for the latest release of Mantissa's repository when a git remote of this folder points at it,
else of the one it was cloned from (git's origin; else Rccrd12/mantissa) - only when the dashboard asks, at most every
six hours (MANTISSA_UPDATE_CHECK=0 turns it off).  A repository with no published release is said as such.
Updating fast-forwards the git checkout to that release's tag, then the server ends with UPDATE_EXIT: mantissa.sh /
START-MANTISSA.bat (mantissa.py) start Mantissa again, which compiles what changed in the engine and loads the model.  A folder
that can't do that (no git, local changes, a server started some other way) gets the reason and the steps by hand.
Mantissa for Windows (is_app) updates from the release's Mantissa-Setup.exe instead: _update_app.  Its server zip, which
has no window and no installer (is_server_zip), gets the steps by hand."""
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "Rccrd12/mantissa"
UPDATE_EXIT = 75                    # the server's exit code that tells mantissa.py: updated, start again (EX_TEMPFAIL)
RESTART_EXIT = 76                   # ... the dashboard saved a new port: start again with the saved config
SUPERVISED = "MANTISSA_RESTART_ON_UPDATE"   # set by mantissa.py for the server it starts: it starts it again after an update
CHECK_EVERY = 6 * 3600
RETRY_AFTER = 10 * 60               # GitHub not reached: ask again after this
TAG = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def vtuple(v):
    m = TAG.match(str(v or "").strip())
    return tuple(int(x) for x in m.groups()) if m else None


def git(root, *args, timeout=60):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL)


def last_line(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1] if lines else "no output"


# Mantissa's own repository, under its name and its earlier one (GitHub sends the old name's requests on to the new)
OWN = {REPO.lower(), "rccrd12/maya-inkling-mini"}


def release_remote(root=ROOT) -> tuple:
    """(remote, owner/name): the git remote whose GitHub releases this folder checks and updates from.  Mantissa's own
    when any remote points at it (a clone of the project it came from keeps that one as "origin" and Mantissa's as
    another remote), else the one it was cloned from (a fork checks its own releases); ("origin", REPO) when git can't
    say."""
    try:
        r = git(root, "remote", "-v", timeout=10)
    except (OSError, subprocess.SubprocessError):
        return "origin", REPO
    if r.returncode != 0:
        return "origin", REPO
    found = {}
    for ln in r.stdout.splitlines():
        parts = ln.split()
        m = len(parts) >= 2 and re.search(r"github\.com[:/]([\w.-]+/[\w.-]+?)(?:\.git)?/?$", parts[1])
        if m:
            found.setdefault(parts[0], m.group(1))
    own = [n for n, v in found.items() if v.lower() in OWN]
    if own:
        name = "origin" if "origin" in own else own[0]
        return name, REPO
    return ("origin", found["origin"]) if "origin" in found else ("origin", REPO)


def origin_repo(root=ROOT) -> str:
    """owner/name of the GitHub repository whose releases this folder checks (release_remote)."""
    return release_remote(root)[1]


def summary(notes: str) -> str:
    """A release's first sentence (the notes open with one bold summary sentence)."""
    for ln in (notes or "").splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            return re.sub(r"[*_`]", "", ln)[:300]
    return ""


HIGHLIGHTS = 6                       # the most lines the page's update card lists


def plain(text: str) -> str:
    """Markdown's links, bold, italics and code as their text."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text or "")
    return re.sub(r"[*_`]", "", text).strip()


def highlights(notes: str) -> list:
    """A release's main changes, a short line each, for the update card: the items of a "## Highlights" section when the
    notes have one, else the list in the opening sentence ("Mantissa 2.0.1: anyone's GGUFs, prompts read up to 29%
    faster, a cleaner look and a long list of fixes."), else none (the card shows the summary)."""
    lines = (notes or "").splitlines()
    for i, ln in enumerate(lines):
        if re.match(r"#{1,4}\s*highlights\s*$", ln.strip(), re.I):
            got = []
            for item in lines[i + 1:]:
                item = item.strip()
                if item.startswith("#"):
                    break
                m = re.match(r"[-*+]\s+(.+)", item)
                if m and plain(m.group(1)):
                    got.append(plain(m.group(1)).rstrip(".")[:120])
            return got[:HIGHLIGHTS]
    first = next((ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")), "")
    m = re.match(r"\*\*(.+?)\*\*", first)                  # the bold opening sentence, else up to its first full stop
    sentence = plain(m.group(1) if m else re.split(r"(?<=[.!?])\s", first)[0])
    m = re.match(r"(?:.*\s)?Mantissa\s+v?\d+\.\d+\.\d+\s*:\s*(.+?)\.?$", sentence)
    if not m:
        return []
    items = [x.strip() for x in m.group(1).split(", ") if x.strip()]
    if len(items) >= 2 and " and " in items[-1]:              # "..., a cleaner look and a long list of fixes"
        items[-1:] = [x.strip() for x in items[-1].rsplit(" and ", 1)]
    if len(items) < 3:                                        # one thought with a comma in it, not a list
        return []
    return [(x[:1].upper() + x[1:])[:120] for x in items[:HIGHLIGHTS]]


APP_UPDATE = ".mantissa-update.json"   # the Windows app: the installer downloaded, for mantissa_app.py to run
INSTALLER = "Mantissa-Setup.exe"            # (the release's asset, packaging/windows/mantissa.iss)


SERVER_ZIP = "Mantissa-Server-Windows.zip"   # (the release's asset without the window, packaging/windows/package_app.py)


def package(root=ROOT) -> str | None:
    """How this folder's engine came compiled (build/MANTISSA-BUILD.json says "prebuilt"): "app" (Mantissa-Setup.exe) or
    "server" (SERVER_ZIP); None in a source checkout."""
    try:
        meta = json.loads((Path(root) / "build" / "MANTISSA-BUILD.json").read_text(encoding="utf-8"))
        return (meta.get("package") or "app") if meta.get("prebuilt") else None
    except (OSError, ValueError, AttributeError):
        return None


def is_app(root=ROOT) -> bool:
    """Mantissa for Windows (Mantissa-Setup.exe): it updates from the release's installer."""
    return package(root) == "app"


def is_server_zip(root=ROOT) -> bool:
    """Mantissa for Windows without its window (SERVER_ZIP): the installer would put the app in its place."""
    return package(root) == "server"


def on_windows() -> bool:
    return os.name == "nt"


def utf8_output(root=ROOT) -> None:
    """In SERVER_ZIP, what goes to a file or to the program that started it is UTF-8: Windows gives it the PC's old code
    page otherwise, which other programs read wrong and which has no character for some paths and names (an error, there).
    A terminal shows every character already."""
    if on_windows() and is_server_zip(root):
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure") and not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors="replace")


def archive_steps(root=ROOT) -> str:
    """How a folder that is not a git checkout gets a new release: Mantissa for Windows from the release's installer,
    over this install; else a new folder."""
    if is_app(root):
        return ("close Mantissa, then download Mantissa-Setup.exe from the release and run it: it updates this "
                "install, and your models and settings stay")
    if is_server_zip(root):
        return (f"stop Mantissa, then download {SERVER_ZIP} from the release and extract it over this folder: your models "
                "and settings stay")
    return "download the new release from GitHub into a new folder"


class Updater:
    def __init__(self, current: str | None, root: Path = ROOT):
        self.current = current
        self.root = Path(root)
        self.lock = threading.Lock()       # one check or one update at a time
        self.latest = None                 # {"version", "url", "summary", "published"}
        self.checked = 0.0
        self.next_check = 0.0
        self.error = None
        self.remote = "origin"             # the git remote the update fetches from (release_remote)
        self.none = None                   # the repository (owner/name) when GitHub has no published release of it
        self.state = None                  # {"state": "updating" | "failed", "to", "started", "error"}
        self.thread = None

    # ---------------------------------------------------------------- is there a newer release
    def enabled(self) -> bool:
        return os.environ.get("MANTISSA_UPDATE_CHECK", "1") != "0"

    def check(self, force: bool = False) -> dict:
        if self.enabled() and (force or time.time() >= self.next_check):
            with self.lock:
                if force or time.time() >= self.next_check:
                    self._fetch_latest()
        return self.info()

    def _fetch_latest(self):
        remote, repo = release_remote(self.root) if (self.root / ".git").exists() else ("origin", REPO)
        self.remote = remote
        req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/latest",
                                     headers={"Accept": "application/vnd.github+json",
                                              "User-Agent": f"mantissa/{self.current or '?'}"})
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                rel = json.loads(r.read().decode("utf-8"))
            tag = str(rel.get("tag_name") or "")
            if not vtuple(tag):
                raise ValueError(f"the latest release's tag is not a version ({tag[:40]!r})")
            self.latest = {"version": tag.lstrip("v"), "tag": tag, "url": rel.get("html_url"),
                           "summary": summary(rel.get("body") or ""), "highlights": highlights(rel.get("body") or ""),
                           "published": rel.get("published_at"),
                           "repo": repo}
            self.error, self.none = None, None
            self.checked = time.time()
            self.next_check = self.checked + CHECK_EVERY
        except urllib.error.HTTPError as e:
            if e.code != 404:
                self.error = f"GitHub answered {e.code} ({e.reason})"
                self.next_check = time.time() + RETRY_AFTER
                return
            # GitHub answered, and the repository has no published release (none yet, or drafts only): nothing to
            # compare with - not a failure to reach it
            self.latest, self.error, self.none = None, None, repo
            self.checked = time.time()
            self.next_check = self.checked + CHECK_EVERY
        except (OSError, ValueError) as e:              # offline, GitHub's rate limit, a proxy: say so, ask later
            self.error = f"GitHub could not be reached ({getattr(e, 'reason', None) or e})"
            self.next_check = time.time() + RETRY_AFTER

    def newer(self) -> bool:
        cur, new = vtuple(self.current), vtuple(self.latest and self.latest["version"])
        return bool(cur and new and new > cur)

    # ---------------------------------------------------------------- can this folder update itself
    def blocker(self) -> str | None:
        """Why this install can't update itself from the page (None: it can)."""
        if not os.environ.get(SUPERVISED):
            return "this server was not started by ./setup.sh or START-MANTISSA.bat, which start it again after an update"
        if is_app(self.root):                           # (Mantissa for Windows: from the release's installer)
            return None if on_windows() else "the installer runs on Windows only"
        if is_server_zip(self.root):
            return f"this Mantissa came as a zip ({SERVER_ZIP}), not with the installer"
        if not (self.root / ".git").exists():
            return "this folder is not a git checkout (it was downloaded as an archive)"
        try:
            r = git(self.root, "status", "--porcelain", "--untracked-files=no", timeout=20)
        except (OSError, subprocess.SubprocessError):
            return "git is not installed"
        if r.returncode != 0:
            return f"git can't read this folder ({last_line(r.stderr)})"
        if r.stdout.strip():
            return "files in this folder were changed by hand (git status lists them)"
        return None

    def info(self) -> dict:
        newer = self.newer()
        why = self.blocker() if newer else None
        state = dict(self.state) if self.state else None
        return {"current": self.current, "enabled": self.enabled(), "latest": self.latest, "newer": newer,
                "checked": self.checked or None, "error": self.error, "none_published": self.none, "can_update": newer and why is None,
                "blocker": why, "state": state,
                "by_hand": ("git pull, then start Mantissa again (./setup.sh or START-MANTISSA.bat)" if (self.root / ".git").exists()
                            else archive_steps(self.root)), "app": is_app(self.root)}

    def busy(self) -> bool:
        return bool(self.state) and self.state.get("state") == "updating"

    # ---------------------------------------------------------------- the update itself
    def start(self, svc) -> dict:
        """Update to the latest release on a thread (after the request in flight; new requests get a 503 meanwhile)."""
        with self.lock:                                 # two clicks: one update
            if not self.newer():
                raise ValueError("this is the latest version")
            why = self.blocker()
            if why:
                raise ValueError(f"Mantissa can't update itself here: {why}")
            if self.busy():
                raise ValueError("an update is already running")
            self.state = {"state": "updating", "to": self.latest["version"], "started": time.time(), "error": None}
            self.thread = threading.Thread(target=self._update_app if is_app(self.root) else self._update,
                                           args=(svc, self.latest["tag"]), daemon=True)
            self.thread.start()
            return dict(self.state)

    def _update(self, svc, tag: str):
        with svc.fifo:                                  # the request in flight finishes first
            print(f"[mantissa] updating Mantissa to {tag} ...", flush=True)
            before = None
            try:
                before = git(self.root, "rev-parse", "HEAD", timeout=20).stdout.strip()
                r = git(self.root, "fetch", "--tags", self.remote, timeout=600)
                if r.returncode:
                    raise RuntimeError(f"git fetch failed: {last_line(r.stderr)}")
                r = git(self.root, "merge", "--ff-only", f"refs/tags/{tag}", timeout=120)
                if r.returncode:
                    raise RuntimeError(f"this folder can't move straight to {tag} ({last_line(r.stderr)}); "
                                       "update it by hand: git pull")
            except (OSError, subprocess.SubprocessError, RuntimeError) as e:
                err = str(e)
                print(f"[mantissa] the update did not happen: {err}", flush=True)
                self.state.update(state="failed", error=err, ended=time.time())
                return
            print(f"[mantissa] updated the files {before[:9] if before else ''} -> {tag}; Mantissa starts again (mantissa.py "
                  "compiles what changed in the engine, then loads the model) ...", flush=True)
            svc.close_for_restart()
            os._exit(UPDATE_EXIT)

    # ---------------------------------------------------------------- Mantissa for Windows: from the installer
    def _update_app(self, svc, tag: str):
        """The release's Mantissa-Setup.exe downloaded while Mantissa keeps answering (the state says how far), checked
        against its .sha256, then noted in APP_UPDATE: the server ends with UPDATE_EXIT, and mantissa_app.py - the
        window Mantissa runs in - runs the installer silently once Mantissa has ended, and starts the new version (no
        installer window, no admin: it installs for this user)."""
        repo = self.latest.get("repo") or REPO
        url = f"https://github.com/{repo}/releases/download/{tag}/{INSTALLER}"
        dest = download_dir() / f"Mantissa-Setup-{tag}.exe"
        print(f"[mantissa] downloading the update {tag} ({url}) ...", flush=True)
        try:
            want = (fetch_text(url + ".sha256").split() or [""])[0].lower()   # (an empty file: not a sha256)
            if not re.fullmatch(r"[0-9a-f]{64}", want):
                raise RuntimeError(f"{INSTALLER}.sha256 of {tag} is not a sha256")
            got = download(url, dest, lambda done, total: self.state.update(phase="downloading", got=done, total=total))
            if got != want:
                dest.unlink(missing_ok=True)
                raise RuntimeError(f"the downloaded {INSTALLER} does not match its sha256: try again")
        except urllib.error.HTTPError as e:
            self._fail(f"{tag} has no {INSTALLER} to download (GitHub answered {e.code})" if e.code == 404 else
                       f"the download failed: GitHub answered {e.code}")
            return
        except (OSError, ValueError, RuntimeError) as e:
            self._fail(f"the download failed: {getattr(e, 'reason', None) or e}")
            return
        try:
            (self.root / APP_UPDATE).write_text(json.dumps({"installer": str(dest), "tag": tag, "root": str(self.root),
                                                            "time": time.time()}), encoding="utf-8")
        except OSError as e:                            # (else "updating" for ever: every chat answered 503)
            self._fail(f"the update could not be noted for the installer: {e}")
            return
        self.state.update(phase="installing")
        with svc.fifo:                                  # the request in flight finishes first
            print(f"[mantissa] {tag} downloaded: Mantissa closes, installs it and starts again ...", flush=True)
            svc.close_for_restart()
            os._exit(UPDATE_EXIT)

    def _fail(self, err: str):
        print(f"[mantissa] the update did not happen: {err}", flush=True)
        self.state.update(state="failed", error=err, ended=time.time())


def download_dir() -> Path:
    """Where the app's update is downloaded: the user's temporary folder (Mantissa-update), not the install folder."""
    import tempfile
    d = Path(os.environ.get("MANTISSA_UPDATE_DIR") or Path(tempfile.gettempdir()) / "Mantissa-update")
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "mantissa-updater"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read(4096).decode("utf-8", "replace")


def download(url: str, dest: Path, progress=None) -> str:
    """url into dest (through dest.part, so a cut download is never taken for a whole one); its sha256."""
    import hashlib
    part = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    req = urllib.request.Request(url, headers={"User-Agent": "mantissa-updater"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            h.update(b)
            done += len(b)
            if progress:
                progress(done, total)
    if total and done != total:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"the download was cut short ({done} of {total} bytes)")
    os.replace(part, dest)
    return h.hexdigest()
