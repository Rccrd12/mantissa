"""tools/sync_test_branch.py - Mantissa for Windows on the test branch: the app's own files (the page, the server, the
setup, the tools) from the branch `test`, which the test-branch workflow keeps at main with every open pull request
merged in.  The engines (build/), the Python (python/) and Mantissa.exe stay those of the installed release.

    python\\python.exe tools\\sync_test_branch.py            the test branch's files, once
    python\\python.exe tools\\sync_test_branch.py --watch    and again whenever the branch moves
    python\\python.exe tools\\sync_test_branch.py --revert   back to the installed release's own files

Run from the installed folder (%LOCALAPPDATA%\\Programs\\Mantissa) or the portable one; UPDATE-TEST.bat there runs it.
A change to the page shows with F5; a change to the server or the setup after Mantissa starts again.  The first sync
keeps the release's files in test-sync\\original, which --revert puts back.  A pull request that changes the engine
needs a build instead: windows-release with "prs" (it says which).

The first time, before the folder has this file (PowerShell):

    & "$env:LOCALAPPDATA\\Programs\\Mantissa\\python\\python.exe" -c "import urllib.request as u; exec(u.urlopen('https://raw.githubusercontent.com/Rccrd12/mantissa/test/tools/sync_test_branch.py').read())"
"""
from __future__ import annotations

import argparse
import fnmatch
import io
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

REPO = "Rccrd12/mantissa"
BRANCH = "test"
API = f"https://api.github.com/repos/{REPO}"
ZIP = f"https://codeload.github.com/{REPO}/zip/refs/heads/{BRANCH}"

# the repository's paths in the installed folder, as packaging/windows/package_app.py lays it out
TREES = ("serve", "tools", "docs")
FILES = {"mantissa.py": "mantissa.py", "setup.py": "setup.py", "VERSION": "VERSION", "README.md": "README.md",
         "LICENSE": "LICENSE", "packaging/windows/mantissa_app.py": "mantissa_app.py",
         "packaging/windows/START-MANTISSA-APP.bat": "START-MANTISSA.bat"}
SKIP = ("test_*.py", "__pycache__", "*.pyc", "fake_*.py", "*_fake_*.py", "fixtures", "test", "node_modules", "*.mjs")
# what the release's engines and Mantissa.exe are built from: a change here is not in the installed folder's programs
ENGINE = ("src/", "include/", "cmake/", "CMakeLists.txt", "third_party/ggml/", "tools/vision/",
          "packaging/windows/app/")
POLL_S = 120


def app_dir(given: str | None) -> Path:
    if given:
        d = Path(given)
    elif "__file__" in globals():
        d = Path(__file__).resolve().parents[1]
    else:                                       # (run from the URL: python\python.exe is in the folder)
        d = Path(sys.executable).resolve().parents[1]
    if (d / ".git").exists():
        sys.exit(f"{d} is a git checkout: use git there.")
    if not (d / "mantissa.py").exists() or not (d / "python").is_dir():
        sys.exit(f"{d} is not Mantissa for Windows' folder: give it with --dir.")
    return d


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "mantissa-sync-test-branch"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def branch_sha() -> str:
    return json.loads(get(f"{API}/branches/{BRANCH}"))["commit"]["sha"]


def skipped(rel: PurePosixPath) -> bool:
    return any(fnmatch.fnmatch(part, pat) for part in rel.parts for pat in SKIP)


def wanted(zf: zipfile.ZipFile) -> dict[str, bytes]:
    """the installed folder's path -> the branch's bytes"""
    out: dict[str, bytes] = {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        rel = PurePosixPath(*PurePosixPath(info.filename).parts[1:])   # (without the zip's top folder)
        s = str(rel)
        if s in FILES:
            data = zf.read(info)
            if s.endswith(".bat"):
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            out[FILES[s]] = data
        elif rel.parts and rel.parts[0] in TREES and not skipped(rel):
            out[s] = zf.read(info)
    return out


def state_file(d: Path) -> Path:
    return d / "test-sync" / "state.json"


def load_state(d: Path) -> dict:
    try:
        return json.loads(state_file(d).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def keep_original(d: Path) -> None:
    """the release's own files, once: what --revert puts back"""
    orig = d / "test-sync" / "original"
    if orig.exists():
        return
    for rel in [*TREES, *FILES.values(), "RELEASE"]:
        src = d / rel
        if src.is_dir():
            shutil.copytree(src, orig / rel, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif src.is_file():
            (orig / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, orig / rel)


def engine_note(d: Path, sha: str) -> None:
    """the pull requests that change what the installed programs are built from"""
    rel = (d / "test-sync" / "original" / "RELEASE")
    rel = rel if rel.exists() else d / "RELEASE"
    try:
        built = rel.read_text(encoding="utf-8").split("commit ")[1].split(")")[0].strip()
        files = json.loads(get(f"{API}/compare/{built}...{sha}")).get("files", [])
    except Exception:
        return
    hit = sorted({f["filename"] for f in files if f["filename"].startswith(ENGINE)})
    if hit:
        print(f"  The engine or Mantissa.exe changed since this release, in {', '.join(hit[:3])}"
              f"{' and more' if len(hit) > 3 else ''}: those changes need a new build, windows-release with prs.")


def sync(d: Path, quiet_if_same: bool = False) -> bool:
    st = load_state(d)
    sha = branch_sha()
    if quiet_if_same and st.get("sha") == sha:
        return False
    print(f"Test branch at {sha[:7]}: downloading ...", flush=True)
    files = wanted(zipfile.ZipFile(io.BytesIO(get(ZIP))))
    keep_original(d)
    changed = []
    for rel, data in files.items():
        p = d / rel
        if p.is_file() and p.read_bytes() == data:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        changed.append(rel)
    # (what an earlier sync added and the branch no longer has)
    for rel in set(st.get("added", [])) - set(files):
        (d / rel).unlink(missing_ok=True)
    orig = d / "test-sync" / "original"
    added = sorted(set(st.get("added", [])) & set(files) | {r for r in changed if not (orig / r).exists()})
    info = {}
    try:
        info = json.loads(files.get("docs/TEST-BUILD.json") or b"{}")
    except ValueError:
        pass
    release = (orig / "RELEASE").read_text(encoding="utf-8").strip() if (orig / "RELEASE").exists() else "unknown"
    (d / "RELEASE").write_text(f"{release}, test branch {sha[:7]}\n", encoding="utf-8")
    state_file(d).write_text(json.dumps({"sha": sha, "added": added, "at": time.strftime("%Y-%m-%d %H:%M")},
                                        indent=1), encoding="utf-8")
    prs = info.get("merged", [])
    if prs:
        print("  main " + info.get("main", "")[:7] + " with " + ", ".join(f"#{p['number']}" for p in prs))
        for p in prs:
            print(f"    #{p['number']} {p['title']}")
    for p in info.get("left_out", []):
        print(f"  #{p['number']} {p['title']}: left out, it conflicts with those above")
    if not changed:
        print("  Nothing new.")
    elif all(r.startswith("serve/web/") for r in changed):
        print(f"  {len(changed)} files of the page changed: press F5 in Mantissa.")
    else:
        print(f"  {len(changed)} files changed: close Mantissa and open it again.")
    engine_note(d, sha)
    return bool(changed)


def revert(d: Path) -> None:
    orig = d / "test-sync" / "original"
    if not orig.exists():
        sys.exit("Nothing to put back: this folder has not had the test branch.")
    for rel in load_state(d).get("added", []):
        (d / rel).unlink(missing_ok=True)
    for src in orig.rglob("*"):
        if src.is_file():
            dst = d / src.relative_to(orig)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    shutil.rmtree(d / "test-sync")
    (d / "UPDATE-TEST.bat").unlink(missing_ok=True)     # (the release has no tools/sync_test_branch.py for it)
    print("The installed release's files are back: close Mantissa and open it again.")


def bat(d: Path) -> None:
    p = d / "UPDATE-TEST.bat"
    if not p.exists():
        p.write_bytes(b"@echo off\r\nrem Mantissa on the test branch (--watch, --revert)\r\n"
                      b"cd /d \"%~dp0\"\r\n\"python\\python.exe\" tools\\sync_test_branch.py %*\r\npause\r\n")
        print(f"  {p.name} in {d} does this again; UPDATE-TEST.bat --watch keeps up with the branch.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Mantissa on the test branch: main with the open pull requests.")
    ap.add_argument("--watch", action="store_true", help=f"check the branch every {POLL_S} s and take what is new")
    ap.add_argument("--revert", action="store_true", help="back to the installed release's own files")
    ap.add_argument("--dir", help="Mantissa for Windows' folder (default: this file's)")
    a = ap.parse_args(sys.argv[1:] if "__file__" in globals() else [])
    d = app_dir(a.dir)
    if a.revert:
        return revert(d)
    sync(d)
    bat(d)
    while a.watch:
        print(f"Watching the test branch (every {POLL_S} s, Ctrl+C stops) ...", flush=True)
        try:
            while not sync(d, quiet_if_same=True):
                time.sleep(POLL_S)
        except KeyboardInterrupt:
            return
        except Exception as e:                   # (no network for a while: try again next time)
            print(f"  {e}")
            time.sleep(POLL_S)


if __name__ == "__main__":
    main()
