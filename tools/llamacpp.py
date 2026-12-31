#!/usr/bin/env python3
"""llama.cpp, Mantissa's second engine: its official release, for the models Mantissa's own engines don't run and for those
switched to it on the Models page (tools/engine_choice.py).

Mantissa's engines run the models they were written for, faster; every other GGUF - the dense ones above all - runs on
llama.cpp's own llama-server, as its project (ggml-org/llama.cpp, MIT) publishes it.  This module says which release,
downloads it into build-llama/ (checked against its sha256), and finds and installs newer ones (Settings > About and updates).
serve/llamacpp.py runs it.

    python tools/llamacpp.py               installs it (or says it is there)
    python tools/llamacpp.py --check       asks GitHub for a newer stable release
    python tools/llamacpp.py --digests     the sha256 of the pinned release's files, as GitHub lists them

llama.cpp publishes many builds a day ("b13368"), and now and then calls one stable ("v1.2.0": a release whose
nightly-tag.txt names the build).  Mantissa takes stable ones only: a new install gets the latest, and the one below, which
it was tested with, when GitHub can't say which that is or the latest does not start on this PC."""
import contextlib
import functools
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "build-llama"                     # (build*/ is git's to ignore, and an app update leaves it alone)
REPO = "ggml-org/llama.cpp"
API = f"https://api.github.com/repos/{REPO}/releases"
FILES = f"https://github.com/{REPO}/releases/download"
LABEL = "llama.cpp"
CUDA = "13.5"                                   # the CUDA build taken: driver 580 or newer, as Mantissa's own engines
MIN_CC = 75                                     # ... which leaves out the GPUs before Turing (compute capability 7.5)

# The release Mantissa was tested with, llama.cpp's stable v1.2.0: the least a new install gets.
VERSION, TAG = "1.2.0", "b13368"
DIGESTS = {
    "cudart-llama-b13368-bin-ubuntu-cuda-13.5-arm64.tar.gz": "256a0f9dd41147b7d6cee13a6f949b3d6a3500123a3b187695cec4566cb3257d",
    "cudart-llama-b13368-bin-ubuntu-cuda-13.5-x64.tar.gz": "23b3f4a151e762dc15690450a4504b6d0e32cce441a6b6fbe9ae9c5cb3cb875d",
    "cudart-llama-bin-win-cuda-13.5-x64.zip": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    "llama-b13368-bin-ubuntu-cuda-13.5-arm64.tar.gz": "0fbf1afb636afa30ec80a8b9c2befd03c2a1e73d4fa9ebd3778fa2d69ff2242e",
    "llama-b13368-bin-ubuntu-cuda-13.5-x64.tar.gz": "5e02a5c20816617e12a1a80bccb28adb796effd60a277280bedece458d7f3ebd",
    "llama-b13368-bin-win-cuda-13.5-x64.zip": "587ec596e095bfdfa796197e47a8cd7116e580bf654d853f46fa5dd6e4efe70e",
}

BUILD_TAG = re.compile(r"^b(\d+)$")
STABLE_TAG = re.compile(r"^v?(\d+\.\d+\.\d+)$")
DIGEST = re.compile(r"^(?:sha256:)?([0-9a-f]{64})$")

# The architectures (a GGUF's general.architecture) llama.cpp v1.2.0 writes text with: its LLM_ARCH_NAMES less the
# encoders, the speech models, the drafters and the image parts.
ARCHS = frozenset("""
llama llama4 deci falcon grok gpt2 gptj gptneox mpt baichuan starcoder refact bloom stablelm qwen qwen2 qwen2moe qwen2vl
qwen3 flint qwen3moe clover_moe qwen3next qwen3vl qwen3vlmoe qwen35 qwen35moe qwen4exp phi2 phi3 phimoe plamo plamo2
plamo3 codeshell orion internlm2 minicpm minicpm3 gemma gemma2 gemma3 gemma3n gemma4 starcoder2 mamba mamba2 maple jamba
falcon-h1 xverse command-r cohere2 cohere2moe dbrx olmo olmo2 olmoe muse-glimmer muse-spark openelm arctic deepseek
deepseek2 deepseek32 deepseek4 deepseek41 xing4_0 chatglm glm4 glm4moe glm-dsa glm5-next bitnet jais jais2 nemotron
nemotron_h nemotron_h_moe exaone exaone4 exaone-moe rwkv6 rwkv6qwen2 rwkv7 arwkv7 granite granitemoe granitehybrid
graniteswitch granite_swa chameleon plm bailingmoe bailingmoe2 bailingmoe3 dots1 arcee afmoe minicpm5_moe laguna
ernie4_5 ernie4_5-moe hunyuan-moe hunyuan-dense hunyuan_vl hy_v3 hy_v4 hy_v4_flash smollm3 gpt-oss lfm2 lfm2moe lfm3
zaya1 smallthinker seed_oss grovemoe apertus minimax-01 minimax-m2 minimax-m3 cogvlm pangu-embedded mistral3 mistral4
mistral-large4 mimo2 step35 spark2_5 maincoder maion-coder kimi-linear kimi-k3 kimi-k31 talkie mellum nanbeige
k2-horizon inkling2 inkling2_loop
""".split())


class Problem(RuntimeError):
    """Something that keeps llama.cpp from being installed, in words for the user."""


# ------------------------------------------------------------------------------------------------ what is installed
def exe_name() -> str:
    return "llama-server.exe" if os.name == "nt" else "llama-server"


def exe(home: Path | None = None) -> Path:
    return (home or HOME) / exe_name()


def is_llama(path) -> bool:
    """Whether an engine's program (a config's "exe") is llama.cpp's."""
    return re.split(r"[\\/]", str(path or ""))[-1].lower() in ("llama-server", "llama-server.exe")


def installed(home: Path | None = None) -> dict | None:
    """{"tag", "version"} of the llama.cpp here, None when there is none (or half of one)."""
    home = home or HOME
    try:
        b = json.loads((home / "BUILD.json").read_text(encoding="utf-8"))
        return b if exe(home).is_file() and BUILD_TAG.match(str(b.get("tag"))) else None
    except (OSError, ValueError, AttributeError):
        return None


def runs(arch, home: Path | None = None) -> bool:
    """Whether llama.cpp runs an architecture: the pinned release's list, and the names in the newer build here, if any."""
    if arch in ARCHS:
        return True
    home = home or HOME
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{2,40}", str(arch or "")) or number((installed(home) or {}).get("tag")) <= number(TAG):
        return False
    name = b"\0" + arch.encode() + b"\0"                # (a string of its own in the program)
    for p in home.iterdir():
        if re.match(r"(lib)?llama[.-]", p.name) and p.is_file() and not p.is_symlink():
            with contextlib.suppress(OSError):
                if name in p.read_bytes():
                    return True
    return False


@functools.lru_cache(maxsize=4)
def _options(program: str, stamp: int) -> frozenset:
    kw = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
    try:
        said = subprocess.run([program, "--help"], capture_output=True, text=True, errors="replace", timeout=30,
                              env=library_env(Path(program).parent), stdin=subprocess.DEVNULL, **kw).stdout
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    heads = (re.split(r"\s{2,}(?![\s-])", ln)[0] for ln in said.splitlines() if re.match(r"--?[A-Za-z]", ln))
    return frozenset(o for h in heads for o in re.findall(r"(?<![\w-])--?[A-Za-z][\w-]*", h))


def options(home: Path | None = None) -> frozenset:
    """The options the llama-server here takes, by its --help; empty when it can't be asked."""
    p = exe(home)
    try:
        return _options(str(p), p.stat().st_mtime_ns)
    except OSError:
        return frozenset()


def number(tag) -> int:
    """A build's number, to tell which is newer: b13368 -> 13368."""
    m = BUILD_TAG.match(str(tag or ""))
    return int(m.group(1)) if m else 0


def shown(b: dict | None) -> str:
    """A build as the page names it: "v1.2.0", or its tag when it is no stable one."""
    b = b or {}
    return f"v{b['version']}" if b.get("version") else str(b.get("tag") or "")


def unsupported(system: str | None = None, machine: str | None = None) -> str | None:
    """Why llama.cpp has no ready-made CUDA build for this computer (None: it has one)."""
    system, machine = system or platform.system(), (machine or platform.machine()).lower()
    if (system, machine) in (("Windows", "amd64"), ("Windows", "x86_64"), ("Linux", "x86_64"), ("Linux", "aarch64"),
                             ("Linux", "arm64")):
        return None
    return f"llama.cpp has no CUDA build for {system} on {machine}"


def assets(tag: str, system: str | None = None, machine: str | None = None) -> list[str]:
    """The release's files this computer needs: llama.cpp with its CUDA backend, and CUDA's runtime."""
    why = unsupported(system, machine)
    if why:
        raise Problem(why)
    if (system or platform.system()) == "Windows":
        return [f"llama-{tag}-bin-win-cuda-{CUDA}-x64.zip", f"cudart-llama-bin-win-cuda-{CUDA}-x64.zip"]
    arch = "arm64" if (machine or platform.machine()).lower() in ("aarch64", "arm64") else "x64"
    return [f"llama-{tag}-bin-ubuntu-cuda-{CUDA}-{arch}.tar.gz", f"cudart-llama-{tag}-bin-ubuntu-cuda-{CUDA}-{arch}.tar.gz"]


# ------------------------------------------------------------------------------------------------ GitHub
def _get(url: str, timeout: float = 15):
    headers = {"User-Agent": "mantissa", "Accept": "application/vnd.github+json" if "api.github" in url else "*/*"}
    token = os.environ.get("GITHUB_TOKEN") if url.startswith("https://api.github.com/") else None   # (CI's rate limit)
    req = urllib.request.Request(url, headers=headers)
    if token:
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(req, timeout=timeout)


def _said(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError):
        return f"GitHub answered {e.code}"
    return f"GitHub could not be reached ({getattr(e, 'reason', None) or e})"


def digests_of(tag: str) -> dict:
    """{file: sha256} of a release's files, as GitHub computed them."""
    if not BUILD_TAG.match(tag):
        raise Problem(f"{tag[:40]!r} is not a llama.cpp build")
    out = {}
    with _get(f"{API}/tags/{tag}") as r:
        for a in json.loads(r.read().decode("utf-8")).get("assets") or []:
            m = DIGEST.match(str(a.get("digest") or ""))
            if m:
                out[str(a.get("name"))] = m.group(1)
    return out


def checks() -> bool:
    """Whether GitHub may be asked for newer versions (MANTISSA_UPDATE_CHECK=0: no)."""
    return os.environ.get("MANTISSA_UPDATE_CHECK", "1") != "0"


def latest() -> dict:
    """llama.cpp's latest stable release: {"version", "tag", "url", "published"}."""
    with _get(f"{API}/latest") as r:
        rel = json.loads(r.read().decode("utf-8"))
    m = STABLE_TAG.match(str(rel.get("tag_name") or ""))
    if not m:
        raise Problem("llama.cpp's latest release is not a stable version")
    with _get(f"{FILES}/{rel['tag_name']}/nightly-tag.txt") as r:
        tag = r.read(200).decode("utf-8", "replace").strip()
    if not BUILD_TAG.match(tag):
        raise Problem(f"llama.cpp {m.group(1)} does not name its build")
    return {"version": m.group(1), "tag": tag, "url": f"https://github.com/{REPO}/releases/tag/{rel['tag_name']}",
            "published": rel.get("published_at")}


# ------------------------------------------------------------------------------------------------ installing
def _fetch(url: str, dst: Path, want: str, progress=None):
    """url into dst, checked against its sha256; a file already there and whole is kept, a cut one goes on."""
    import hashlib

    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while b := f.read(4 << 20):
                h.update(b)
        return h.hexdigest()
    if dst.exists() and sha(dst) == want:
        return
    part = dst.with_name(dst.name + ".part")
    for attempt in range(5):
        have = part.stat().st_size if part.exists() else 0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mantissa", **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:
                    have = 0
                total = have + int(r.headers.get("Content-Length") or 0)
                with open(part, "ab" if have else "wb") as f:
                    while b := r.read(1 << 20):
                        f.write(b)
                        have += len(b)
                        if progress:
                            progress(have, total)
            if not total or have >= total:
                break
        except urllib.error.HTTPError as e:
            if e.code == 416:                           # (whole already: its sha256 says)
                break
            if attempt == 4 or e.code == 404:
                raise Problem(f"{dst.name}: GitHub answered {e.code}") from e
        except OSError as e:
            if attempt == 4:
                raise Problem(f"the download failed: {getattr(e, 'reason', None) or e}") from e
        time.sleep(2 * (attempt + 1))
    if sha(part) != want:
        part.unlink(missing_ok=True)
        raise Problem(f"{dst.name} does not match its sha256: try again")
    os.replace(part, dst)


def _unpack(archive: Path, into: Path):
    """The archive's files into `into`, flat: the Linux ones have a top folder, Windows' none.  Only plain files, and
    links to a file beside them (lib.so -> lib.so.1), are taken; a path is never followed out of the folder."""
    def name_of(path):
        n = re.split(r"[\\/]", path.rstrip("/"))[-1]
        return n if n not in ("", ".", "..") and ":" not in n else None
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for i in z.infolist():
                n = name_of(i.filename)
                if n and not i.is_dir():
                    with z.open(i) as src, open(into / n, "wb") as out:
                        shutil.copyfileobj(src, out, 4 << 20)
        return
    with tarfile.open(archive, "r:gz") as t:
        links = []
        for i in t:
            n = name_of(i.name)
            if n and i.isreg():
                with t.extractfile(i) as src, open(into / n, "wb") as out:
                    shutil.copyfileobj(src, out, 4 << 20)
                os.chmod(into / n, 0o755 if i.mode & 0o100 else 0o644)
            elif n and i.issym() and name_of(i.linkname) == i.linkname:
                links.append((n, i.linkname))
        for n, to in links:
            (into / n).unlink(missing_ok=True)
            os.symlink(to, into / n)


def library_env(home: Path, env: dict | None = None) -> dict:
    """The environment llama-server runs in: its own folder first on the library path (CUDA's runtime is there)."""
    env = dict(os.environ if env is None else env)
    var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    env[var] = os.pathsep.join([str(home), *([env[var]] if env.get(var) else [])])
    return env


def try_out(home: Path) -> str:
    """The new build started once (--list-devices): its output, or a Problem when it does not run here."""
    kw = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
    try:
        r = subprocess.run([str(exe(home)), "--list-devices"], capture_output=True, text=True, errors="replace", timeout=120,
                           cwd=home, env=library_env(home), stdin=subprocess.DEVNULL, **kw)
    except (OSError, subprocess.SubprocessError) as e:
        raise Problem(f"llama.cpp does not start on this PC ({e})") from e
    if r.returncode:
        last = [ln for ln in (r.stderr or r.stdout).splitlines() if ln.strip()][-1:]
        raise Problem(f"llama.cpp does not start on this PC ({last[0].strip() if last else f'exit code {r.returncode}'})")
    return r.stdout + r.stderr


def remove(path: Path):
    """A folder gone, or left for later when a program still holds a file of it (Windows)."""
    for _ in range(5):
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            return
        time.sleep(0.5)


def swap(new: Path, home: Path, old: Path):
    """`new` becomes `home`, and what was there `old`; put back if the second rename fails."""
    def rename(a, b):
        for attempt in range(10):                       # (Windows: an antivirus reading the new files holds them a moment)
            try:
                os.replace(a, b)
                return
            except OSError:
                if attempt == 9:
                    raise
                time.sleep(0.5)
    remove(old)
    if home.exists():
        rename(home, old)
    try:
        rename(new, home)
    except OSError:
        if old.exists():
            rename(old, home)
        raise


def prepare(tag: str = TAG, version: str | None = VERSION, home: Path | None = None, progress=None,
            digests: dict | None = None) -> Path:
    """The build downloaded, checked, unpacked and tried out in a folder beside `home`; the caller swaps it in.
    progress(done, total, i, n): the bytes of file i of n."""
    home = home or HOME
    names = assets(tag)
    if digests is None:
        try:
            digests = DIGESTS if tag == TAG and all(n in DIGESTS for n in names) else digests_of(tag)
        except (OSError, ValueError) as e:
            raise Problem(_said(e)) from e
    missing = [n for n in names if n not in digests]
    if missing:
        raise Problem(f"llama.cpp {tag} has no {missing[0]} to download")
    new, dl = home.with_name(home.name + "-new"), home.with_name(home.name + "-download")
    remove(new)
    new.mkdir(parents=True)
    dl.mkdir(exist_ok=True)
    try:
        for i, n in enumerate(names):
            _fetch(f"{FILES}/{tag}/{n}", dl / n, digests[n],
                   (lambda done, total, i=i: progress(done, total, i, len(names))) if progress else None)
        for n in names:
            _unpack(dl / n, new)
        if not exe(new).is_file():
            raise Problem(f"{names[0]} has no {exe_name()} in it")
        devices = try_out(new)
        (new / "BUILD.json").write_text(json.dumps({"tag": tag, "version": version, "cuda": bool(re.search(r"\bCUDA\d", devices))}),
                                        encoding="utf-8")
    except (OSError, zipfile.BadZipFile, tarfile.TarError) as e:
        remove(new)
        raise Problem(f"llama.cpp could not be installed ({e})") from e
    except Problem:
        remove(new)
        raise
    remove(dl)
    return new


def newest() -> dict:
    """The release a new install gets: {"tag", "version"} of the latest stable one, or of the one pinned here when it is
    no newer, GitHub does not say, or the update check is off."""
    pinned = {"tag": TAG, "version": VERSION}
    if not checks():
        return pinned
    try:
        found = latest()
    except (OSError, ValueError, Problem):
        return pinned
    return found if number(found["tag"]) > number(TAG) else pinned


def install(home: Path | None = None, progress=None) -> dict:
    """llama.cpp in its folder: what is there already, else the latest stable release (newest()); one that can't be
    downloaded or does not start on this PC gives way to the pinned one."""
    home = home or HOME
    have = installed(home)
    if have:
        return have
    want = newest()
    try:
        new = prepare(want["tag"], want["version"], home, progress)
    except Problem:
        if want["tag"] == TAG:
            raise
        new = prepare(home=home, progress=progress)
    old = home.with_name(home.name + "-old")
    try:
        swap(new, home, old)
    except OSError as e:
        raise Problem(f"llama.cpp could not be installed ({e})") from e
    remove(old)
    return installed(home)


# ------------------------------------------------------------------------------------------------ newer versions
class Updates:
    """Settings > About and updates: is a newer stable llama.cpp out, and the update to it.  And the first install, from the Models
    page's Engine."""
    CHECK_EVERY, RETRY_AFTER = 6 * 3600, 10 * 60

    def __init__(self, home: Path | None = None):
        self.home = home or HOME
        self.lock = threading.Lock()
        self.latest = None
        self.checked, self.next_check, self.error = 0.0, 0.0, None
        self.state = None                               # {"state": "updating" | "done" | "failed", "to", "phase", ...}

    def enabled(self) -> bool:
        return checks()

    def check(self, force: bool = False) -> dict:
        """What is installed and what is out: asked of GitHub at most every six hours, or now with force."""
        if self.enabled() and installed(self.home) and (force or time.time() >= self.next_check):
            with self.lock:
                if force or time.time() >= self.next_check:
                    try:
                        self.latest, self.error = latest(), None
                        self.checked = time.time()
                        self.next_check = self.checked + self.CHECK_EVERY
                    except (OSError, ValueError, Problem) as e:
                        self.error = str(e) if isinstance(e, Problem) else _said(e)
                        self.next_check = time.time() + self.RETRY_AFTER
        return self.info()

    def newer(self) -> bool:
        have = installed(self.home)
        return bool(have and self.latest and number(self.latest["tag"]) > number(have["tag"]))

    def busy(self) -> bool:
        return bool(self.state) and self.state["state"] == "updating"

    def info(self) -> dict:
        have = installed(self.home)
        return {"installed": {**have, "shown": shown(have)} if have else None, "enabled": self.enabled(),
                "unsupported": unsupported(), "latest": {**self.latest, "shown": shown(self.latest)} if self.latest else None,
                "newer": self.newer(), "checked": self.checked or None, "error": self.error,
                "state": dict(self.state) if self.state else None}

    def start(self, install) -> dict:
        """The update on a thread: downloaded and tried out while the model keeps answering, then install(new, old) -
        the server's: it swaps the folders with the engine stopped (Service.swap_llama).  With no llama.cpp here, its first
        install instead ("first")."""
        with self.lock:
            if self.busy():
                raise ValueError("llama.cpp is already downloading")
            first = installed(self.home) is None
            if first and unsupported():
                raise ValueError(unsupported())
            if not first and not self.newer():
                raise ValueError("this is the latest version")
            to = None if first else dict(self.latest)
            self.state = {"state": "updating", "to": shown(to), "first": first, "phase": "downloading", "started": time.time(),
                          "error": None}
        threading.Thread(target=self._first if first else self._run, args=() if first else (to, install), daemon=True,
                         name="llama-update").start()
        return dict(self.state)

    def _progress(self, done, total, i, n):
        self.state.update(file=i + 1, files=n, got=done, total=total)

    def _first(self):
        try:
            print("[mantissa] downloading llama.cpp ...", flush=True)
            b = install(self.home, self._progress)
        except Exception as e:  # noqa: BLE001 - whatever stopped it, the page says it
            print(f"[mantissa] llama.cpp was not installed: {e}", flush=True)
            self.state.update(state="failed", error=str(e), ended=time.time())
            return
        print(f"[mantissa] llama.cpp {shown(b)} is here", flush=True)
        self.state.update(state="done", to=shown(b), ended=time.time())

    def _run(self, to: dict, install):
        try:
            print(f"[mantissa] updating llama.cpp to {shown(to)} ({to['tag']}) ...", flush=True)
            new = prepare(to["tag"], to["version"], self.home, self._progress)
            self.state.update(phase="installing")
            install(new, self.home.with_name(self.home.name + "-old"))
        except Exception as e:  # noqa: BLE001 - whatever stopped it, the page says it
            print(f"[mantissa] the llama.cpp update did not happen: {e}", flush=True)
            self.state.update(state="failed", error=str(e), ended=time.time())
            return
        print(f"[mantissa] llama.cpp is {shown(to)} now", flush=True)
        self.state.update(state="done", ended=time.time())


def main() -> int:
    try:
        if "--digests" in sys.argv:
            found = digests_of(TAG)
            for n in sorted(n for n in found if f"cuda-{CUDA}" in n):
                print(f'    "{n}": "{found[n]}",')
            return 0
        if "--check" in sys.argv:
            out = latest()
            print(f"{LABEL} {shown(out)} ({out['tag']}); here: {shown(installed()) or 'not installed'}")
            return 0

        def progress(done, total, i, n):
            print(f"\r  llama.cpp, file {i + 1} of {n}: {done / 1e6:.0f} of {total / 1e6:.0f} MB   ", end="", flush=True)
        b = install(progress=progress)
        print(f"\n{LABEL} {shown(b)} ({b['tag']}) in {HOME}")
        return 0
    except (OSError, Problem) as e:
        print(f"{LABEL}: {e if isinstance(e, Problem) else _said(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
