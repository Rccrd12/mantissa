"""packaging/windows/package.py - the prebuilt Windows zip of mantissa-ik2 (Inkling 2 Mini), from a build of it.

    python packaging/windows/package.py --exe build/mantissa-ik2.exe --cuda C:\\cuda --version v1.0 --out dist

makes dist/mantissa-ik2-windows-x64-<version>.zip (and its .sha256) holding:
  bin/                mantissa-ik2.exe and the cuBLAS DLLs it loads (cublas64_*.dll, cublasLt64_*.dll; cudart is linked in)
  python/             the embeddable CPython for Windows with the server's packages, so the PC needs no Python
  serve/, tools/,
  mantissa.py, setup.py   the server (serve/server.py imports the rest)
  mantissa_start.py,
  START-MANTISSA-IK2.bat  the starter: checks the PC, downloads the model when asked, serves http://127.0.0.1:18000/v1
  docs/inkling2-mini  the configs, for running serve/server.py by hand
  models/             where the first start downloads the model

The packages are wheels for win_amd64 and the embeddable Python's version, fetched with --platform, so the zip can be
put together on any OS (the workflow does it on its Windows runner).  --python-dir skips the download (tests).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PYTHON = "3.12.10"   # the last 3.12 with a Windows embeddable build
PACKAGES = ["numpy", "jinja2", "regex", "pyyaml", "tqdm", "requests", "pillow", "psutil", "jsonschema>=4.18,<5",
            "huggingface_hub"]
SKIP = shutil.ignore_patterns("test_*.py", "__pycache__", "*.pyc", "fake_*.py", "*_fake_*.py", "fixtures")

README = """Inkling 2 Mini (mantissa-ik2) for Windows - prebuilt
===============================================

What you need: an NVIDIA GPU of the RTX 30, 40 or 50 series (or an A100 / L4) with 4 GB of VRAM or more
(8 GB for ~35-40 tok/s), the NVIDIA driver 580 or newer, and on cards under 24 GB a PC with 24 GB of RAM or more
(32 GB is comfortable): the model's experts that don't fit in VRAM stay in RAM, ~15 GiB of it.
No CUDA toolkit, Visual Studio or Python to install: they are in this folder.

1. Run the -setup.exe (it installs into %LOCALAPPDATA%\\Programs\\Inkling 2 Mini, no admin needed), or extract
   the whole zip into a folder - on an SSD, with ~20 GB free for the model either way.
2. Start "Inkling 2 Mini" from the Start menu, or double-click START-MANTISSA-IK2.bat. The first start checks the PC, asks before downloading the model
   (Inkling-2-Mini-UD-Q4_K_XL.gguf, 17.6 GB, from huggingface.co/unsloth/Inkling-2-Mini-GGUF) into models\\,
   and writes the tokenizer next to it.
3. When it says it is ready, talk to http://127.0.0.1:18000/v1 with any OpenAI or Anthropic client,
   model "inkling-2-mini".

Options (START-MANTISSA-IK2.bat --help):
  --model D:\\path\\Inkling-2-Mini-UD-Q4_K_XL.gguf   a copy of the model you already have
  --context 131072                                 the longest conversation in tokens (default 65536)
  --port 18000                                     another port
  --check                                          only check the PC
  --bench                                          a speed test (5,500-token prompt, 131K context, 512 tokens)
                                                   and a summary to paste into an issue (bench-result.txt)

At start the engine prints what it picked for this GPU ("plug and play ..."). If it stops with "not enough free
RAM", close other programs and start again.

Source, build and settings: https://github.com/Rccrd12/mantissa (commit {commit}).
"""

THIRD_PARTY = """Third-party components in this folder
=====================================

bin/cublas64_*.dll, bin/cublasLt64_*.dll: NVIDIA cuBLAS, from the CUDA Toolkit {cuda}, redistributed under the
  NVIDIA CUDA Toolkit End User License Agreement (https://docs.nvidia.com/cuda/eula/). mantissa-ik2.exe also links
  the CUDA runtime statically. Copyright NVIDIA Corporation.
python/: the CPython {python} embeddable distribution for Windows, Python Software Foundation License
  (python/LICENSE.txt), and the packages in python/Lib/site-packages, each with its license in its
  *.dist-info folder.
The model is not included; the first start downloads Inkling 2 Mini (Apache 2.0) from Hugging Face.
mantissa-ik2 and the server: MIT (LICENSE), from Project Maya and alesha-pro/maya-inkling-mini.
"""


def find_one(root: Path, pattern: str) -> Path:
    hits = sorted(p for p in root.rglob(pattern) if p.is_file())
    if not hits:
        sys.exit(f"{pattern} not found under {root}")
    return hits[0]


def embeddable_python(dest: Path) -> None:
    url = f"https://www.python.org/ftp/python/{PYTHON}/python-{PYTHON}-embed-amd64.zip"
    print(f"python: {url}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True, help="the built mantissa-ik2.exe")
    ap.add_argument("--cuda", required=True, help="the CUDA toolkit it was built with (cuBLAS's DLLs are taken from it)")
    ap.add_argument("--version", required=True, help="the release's name, e.g. v1.1.70-win1")
    ap.add_argument("--out", default="dist")
    ap.add_argument("--python-dir", help="an embeddable Python already extracted (default: download it)")
    a = ap.parse_args()

    name = f"mantissa-ik2-windows-x64-{a.version}"
    out = Path(a.out).resolve()
    dist = out / name
    if dist.exists():
        shutil.rmtree(dist)
    (dist / "bin").mkdir(parents=True)

    # the engine and cuBLAS (cudart is static: CMakeLists.txt links CUDA::cudart_static on Windows)
    shutil.copy2(a.exe, dist / "bin" / "mantissa-ik2.exe")
    cuda = Path(a.cuda)
    for pat in ("cublas64_*.dll", "cublasLt64_*.dll"):
        dll = find_one(cuda, pat)
        print(f"bin: {dll.name} ({dll.stat().st_size / 2**20:.0f} MiB)", flush=True)
        shutil.copy2(dll, dist / "bin" / dll.name)

    # the server and what it imports
    shutil.copytree(REPO / "serve", dist / "serve", ignore=SKIP)
    shutil.copytree(REPO / "tools", dist / "tools", ignore=SKIP)
    for f in ("mantissa.py", "setup.py", "VERSION", "LICENSE"):
        shutil.copy2(REPO / f, dist / f)
    (dist / "docs").mkdir()
    shutil.copytree(REPO / "docs" / "inkling2-mini", dist / "docs" / "inkling2-mini")
    shutil.copy2(REPO / "docs" / "SETTINGS.md", dist / "docs" / "SETTINGS.md")   # (every setting; --bench's prompt)
    shutil.copy2(HERE / "mantissa_start.py", dist / "mantissa_start.py")
    bat = (HERE / "START-MANTISSA-IK2.bat").read_text(encoding="utf-8")
    (dist / "START-MANTISSA-IK2.bat").write_bytes(bat.replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii"))
    (dist / "models").mkdir()
    (dist / "models" / "the-model-goes-here.txt").write_text(
        "START-MANTISSA-IK2.bat downloads Inkling-2-Mini-UD-Q4_K_XL.gguf here on the first start (after asking).\r\n",
        encoding="utf-8")

    # the Python: embeddable CPython, its ._pth extended with site-packages and the folder above (serve, tools)
    py = dist / "python"
    if a.python_dir:
        shutil.copytree(a.python_dir, py)
    else:
        embeddable_python(py)
    pth = find_one(py, "python*._pth")
    lines = [ln for ln in pth.read_text(encoding="utf-8").splitlines() if ln.strip() and ln.strip() != "#import site"]
    lines += ["Lib\\site-packages", "..", "import site"]
    pth.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    site = py / "Lib" / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    pyver = PYTHON.rsplit(".", 1)[0]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                           "--no-compile", "--only-binary=:all:", "--platform", "win_amd64", "--python-version", pyver,
                           "--implementation", "cp", "--target", str(site), *PACKAGES])

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                            text=True).stdout.strip() or "unknown"
    (dist / "RELEASE").write_text(f"{a.version} (commit {commit})\n", encoding="utf-8")
    cuda_ver = (cuda / "version.json").read_text(encoding="utf-8") if (cuda / "version.json").exists() else ""
    cuda_ver = cuda_ver.split('"cuda": "')[-1].split('"')[0] if cuda_ver else "(unknown version)"
    (dist / "README-WINDOWS.txt").write_text(README.format(commit=commit).replace("\n", "\r\n"), encoding="utf-8")
    (dist / "THIRD-PARTY.txt").write_text(THIRD_PARTY.format(cuda=cuda_ver, python=PYTHON).replace("\n", "\r\n"),
                                          encoding="utf-8")

    zpath = out / f"{name}.zip"
    print(f"zip: {zpath}", flush=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(dist.rglob("*")):
            if p.is_file():
                z.write(p, Path(name) / p.relative_to(dist))
    hs = hashlib.sha256()
    with open(zpath, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            hs.update(b)
    h = hs.hexdigest()
    (out / f"{name}.zip.sha256").write_text(f"{h}  {zpath.name}\n", encoding="utf-8")
    print(f"{zpath.name}: {zpath.stat().st_size / 2**20:.0f} MiB, sha256 {h}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
