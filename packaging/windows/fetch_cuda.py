"""packaging/windows/fetch_cuda.py - the parts of a CUDA toolkit the Windows build needs, from NVIDIA's redistributable
archives (developer.download.nvidia.com/compute/cuda/redist), into one folder laid out as an installed toolkit.

No installer and no admin: the release workflow (.github/workflows/windows-release.yml) builds mantissa-ik2.exe against
it, and the zip takes cuBLAS's DLLs from it.  The components are looked up in the release's redistrib_<version>.json,
and each archive's SHA-256 is checked against it.  A component that release does not have (CUDA 13 split cuda_crt
and libnvvm out of cuda_nvcc; 12.x has neither) is skipped.

    python packaging/windows/fetch_cuda.py --version 13.5.0 --dest C:\\cuda
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
# nvcc and what it reads (crt, nvvm, cccl's headers), the runtime it links (cudart_static, cuda.h), cuBLAS.
CCCL_ANY = "cuda_cccl|cccl|libcccl|nvidia_cccl"
# "a|b": the first name the release has (CCCL is cuda_cccl up to 13.x's first releases, then its own versioned package)
COMPONENTS = ["cuda_nvcc", "cuda_crt", "libnvvm", "cuda_cudart", CCCL_ANY, "libcublas"]
REQUIRED = {"cuda_nvcc", "cuda_cudart", "libcublas"}
PLATFORM = "windows-x86_64"


def cccl_from_pypi(dest: Path, major: str, tmp: str) -> None:
    """CCCL's headers (CUB, Thrust, libcu++) from NVIDIA's nvidia-cuda-cccl wheel, where the release's redistrib
    manifest does not list them (13.5's does not): include/cccl/ as the toolkit's installer lays it out."""
    subprocess.check_call([sys.executable, "-m", "pip", "download", "--quiet", "--no-deps", "--only-binary=:all:",
                           "--platform", "win_amd64", f"nvidia-cuda-cccl<{int(major) + 1}", "-d", tmp])
    whl = next(Path(tmp).glob("nvidia_cuda_cccl-*.whl"))
    print(f"cccl: {whl.name} (PyPI)", flush=True)
    prefix = f"nvidia/cu{major}/include/"
    with zipfile.ZipFile(whl) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.startswith(prefix):
                continue
            out = dest / "include" / info.filename[len(prefix):]
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
    if not (dest / "include" / "cccl").is_dir():
        sys.exit(f"{whl.name}: no include/cccl in it")


def fetch(url: str, dest: Path) -> None:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            return
        except OSError as e:
            if attempt == 3:
                raise
            print(f"  retrying {url}: {e}", flush=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="a CUDA release, e.g. 13.5.0 (redistrib_<version>.json)")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--components", default=",".join(COMPONENTS))
    a = ap.parse_args()
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{BASE}redistrib_{a.version}.json", timeout=60) as r:
        manifest = json.load(r)
    with tempfile.TemporaryDirectory() as tmp:
        for want in a.components.split(","):
            names = want.split("|")
            names += [k for k in manifest if isinstance(manifest[k], dict) and k not in names and
                      any(n.split("_", 1)[-1] in k for n in names if "cccl" in n)]   # (CCCL under another name)
            comp = next((n for n in names if isinstance(manifest.get(n), dict) and PLATFORM in manifest[n]), None)
            if comp is None:
                keys = ", ".join(k for k in manifest if isinstance(manifest[k], dict))
                if want == CCCL_ANY:
                    cccl_from_pypi(dest, a.version.split(".")[0], tmp)
                    continue
                if want in REQUIRED:
                    sys.exit(f"{want}: not in CUDA {a.version} for {PLATFORM} (it has: {keys})")
                print(f"{want}: not in CUDA {a.version} for {PLATFORM}, skipped", flush=True)
                continue
            entry = manifest[comp][PLATFORM]
            zpath = Path(tmp) / Path(entry["relative_path"]).name
            print(f"{comp} {manifest[comp].get('version', '')}: {entry['relative_path']}", flush=True)
            fetch(BASE + entry["relative_path"], zpath)
            if sha256(zpath) != entry["sha256"]:
                sys.exit(f"{comp}: SHA-256 mismatch for {entry['relative_path']}")
            with zipfile.ZipFile(zpath) as z:
                for info in z.infolist():
                    parts = Path(info.filename).parts
                    if len(parts) < 2 or info.is_dir():
                        continue
                    out = dest.joinpath(*parts[1:])   # (the archive's top folder dropped: bin, include, lib, nvvm ...)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
            zpath.unlink()
    (dest / "version.json").write_text(json.dumps({"cuda": a.version}), encoding="utf-8")
    print(f"CUDA {a.version} in {dest}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
