"""packaging/windows/fetch_cuda.py - the parts of a CUDA toolkit the Windows build needs, from NVIDIA's redistributable
archives (developer.download.nvidia.com/compute/cuda/redist), into one folder laid out as an installed toolkit.

No installer and no admin: the release workflow (.github/workflows/windows-release.yml) builds maya-ik2.exe against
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
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
# nvcc and what it reads (crt, nvvm, cccl's headers), the runtime it links (cudart_static, cuda.h), cuBLAS
COMPONENTS = ["cuda_nvcc", "cuda_crt", "libnvvm", "cuda_cudart", "cuda_cccl", "libcublas"]
PLATFORM = "windows-x86_64"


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
        for comp in a.components.split(","):
            entry = manifest.get(comp, {}).get(PLATFORM)
            if not entry:
                print(f"{comp}: not in CUDA {a.version} for {PLATFORM}, skipped", flush=True)
                continue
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
