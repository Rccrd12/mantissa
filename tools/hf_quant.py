"""tools/hf_quant.py - any GGUF quant on Hugging Face as a download manifest, its header looked at before the download.

The setup's quants are pinned in hand-written manifests (tools/qwen/download_*.json): a revision, each file's bytes and
sha256.  This builds the same from the Hugging Face API for any quant of a repository (unsloth's UD-Q6_K, a Q8_0...):
the revision resolved to its commit, the files' bytes and their sha256 (the LFS oid, what the setup checks after the
download), and then reads the first shard's header only - ranged requests, about 1-8 MB, never the weights - with
tools/gguf_inspect.py, to say before tens of GB come down whether an engine runs it: its architecture, the experts'
types the GPU kernels take (native_mmvq_supported), the GiB of experts the RAM holds.

    python tools/hf_quant.py list unsloth/Qwen4-35B-A3B-GGUF [--revision REV]          # its quants and their GB
    python tools/hf_quant.py manifest unsloth/Qwen4-35B-A3B-GGUF UD-Q6_K [--revision REV] [--out FILE] [--no-check]

`manifest` prints the manifest as JSON (or writes it to --out) with a "check" entry: {"ok", "problems", "architecture",
"engine", "experts_gib", "types", ...}; it exits 2 when the check found a problem (no engine for the architecture, an
expert type without a GPU kernel, a type the reader cannot size), 0 otherwise.  Nothing else is written.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_inspect as GI  # noqa: E402

API = "https://huggingface.co/api/models"
UA = "mantissa-hf-quant"
GIB = 1024 ** 3
# a quant's name at the end of a file's stem: unsloth's UD- dynamic quants, llama.cpp's types, the float ones
QUANT_RE = re.compile(r"(?:^|[-_.])((?:UD-)?(?:I?Q\d[A-Z0-9_]*|BF16|F16|F32|MXFP4[A-Z0-9_]*|NVFP4[A-Z0-9_]*))$",
                      re.IGNORECASE)
SHARD_RE = GI.SHARD_RE


def get_json(url: str, opener=None):
    """(the parsed body, the next page's URL from a Link header or None)."""
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with (opener or urllib.request.urlopen)(req) as r:
        body = json.loads(r.read().decode("utf-8"))
        link = (getattr(r, "headers", None) or {}).get("Link") or ""
    m = re.search(r'<([^>]+)>;\s*rel="next"', link)
    return body, (m.group(1) if m else None)


def commit(repo: str, revision: str = "main", opener=None) -> str:
    """The commit a branch, tag or commit of `repo` names (a manifest pins the commit, never "main")."""
    body, _ = get_json(f"{API}/{repo}/revision/{urllib.parse.quote(revision, safe='')}", opener)
    sha = body.get("sha") if isinstance(body, dict) else None
    if not sha:
        raise SystemExit(f"{repo}@{revision}: Hugging Face gave no commit")
    return sha


def tree(repo: str, sha: str, opener=None) -> list[dict]:
    """Every .gguf file of `repo` at `sha`: [{"path", "size", "sha256"}], every page of the listing."""
    url, out = f"{API}/{repo}/tree/{sha}?recursive=true", []
    while url:
        body, url = get_json(url, opener)
        for e in body if isinstance(body, list) else []:
            if e.get("type") != "file" or not str(e.get("path", "")).endswith(".gguf"):
                continue
            lfs = e.get("lfs") or {}
            out.append({"path": e["path"], "size": int(lfs.get("size") or e.get("size") or 0),
                        "sha256": lfs.get("oid") or lfs.get("sha256")})
    return out


def quant_of(path: str) -> str | None:
    """A file's quant: its folder for a file in one (unsloth's shards: UD-Q4_K_XL/...-00001-of-00002.gguf), else the
    end of its stem (gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf -> UD-Q4_K_XL); None for a projector (mmproj), a drafter (mtp*, the
    MTP/ folder) or no match."""
    name = path.rsplit("/", 1)[-1]
    if name.lower().startswith(("mmproj", "mtp")) or path.lower().startswith("mtp/"):
        return None                                   # (a projector, a drafter: not a quant of the model)
    if "/" in path:
        return path.rsplit("/", 1)[0].rsplit("/", 1)[-1]
    stem = SHARD_RE.sub("", name)
    stem = stem[:-5] if stem.endswith(".gguf") else stem
    m = QUANT_RE.search(stem)
    return m.group(1) if m else None


def quants(files: list[dict]) -> dict[str, list[dict]]:
    """{quant: its files, first shard first}, in the order of their total bytes."""
    by: dict[str, list[dict]] = {}
    for f in files:
        q = quant_of(f["path"])
        if q:
            by.setdefault(q, []).append(f)
    for fs in by.values():
        fs.sort(key=lambda f: f["path"])
    return dict(sorted(by.items(), key=lambda kv: sum(f["size"] for f in kv[1])))


def check(repo: str, sha: str, first: str, opener=None) -> dict:
    """The first shard's header (and the other shards', for their tensors) read in ranges: whether an engine runs
    it.  {"ok", "problems", "architecture", "name", "engine", "experts_gib", "types", "types_without_gpu_kernel",
    "unknown_types", "fetched_bytes"}."""
    f0, files, fetched = GI.open_model(f"hf:{repo}/{first}", sha, opener=opener)
    rep = GI.inspect(f0, files)
    problems = []
    if not rep["engine"]:
        problems.append(f"no Mantissa engine runs the architecture {rep['architecture']}")
    if rep["types_without_gpu_kernel"]:
        problems.append("no GPU expert kernel for " + ", ".join(rep["types_without_gpu_kernel"]))
    if rep["unknown_types"]:
        problems.append("types the reader cannot size: " + ", ".join(sorted(rep["unknown_types"])))
    q = rep.get("qwen4exp") or {}
    problems += [f"the Qwen4 engine refuses it: {r}" for r in q.get("refused", [])]
    return {"ok": not problems, "problems": problems, "architecture": rep["architecture"], "name": rep["name"],
            "engine": rep["engine"], "experts_gib": round(rep["bytes"].get("experts", 0) / GIB, 1),
            "types": rep["types"], "types_without_gpu_kernel": rep["types_without_gpu_kernel"],
            "unknown_types": rep["unknown_types"], "fetched_bytes": fetched}


def manifest(repo: str, quant: str, revision: str = "main", opener=None, look: bool = True) -> dict:
    """The download manifest of `quant` in `repo` (the tools/qwen/download_*.json shape: repo, revision - the commit -,
    folder, files {name: [bytes, sha256]}, memory_gb), with "check" (check()) unless look is False."""
    sha = commit(repo, revision, opener)
    by = quants(tree(repo, sha, opener))
    hit = next((k for k in by if k.lower() == quant.lower()), None)
    if hit is None:
        raise SystemExit(f"{repo}@{sha[:8]}: no quant {quant} (there are: {', '.join(by) or 'none'})")
    files = by[hit]
    folders = {f["path"].rsplit("/", 1)[0] if "/" in f["path"] else "" for f in files}
    if len(folders) != 1:
        raise SystemExit(f"{repo}: {hit}'s files are in several folders ({', '.join(sorted(folders))})")
    missing = [f["path"] for f in files if not f["sha256"]]
    if missing:
        raise SystemExit(f"{repo}: no sha256 for {', '.join(missing)} (not an LFS file)")
    model = repo.rsplit("/", 1)[-1].removesuffix("-GGUF").removesuffix("-gguf")
    total = sum(f["size"] for f in files)
    m = {"_": f"Built by tools/hf_quant.py from the Hugging Face API: {repo} at {sha}, each sha256 the file's LFS oid.",
         "name": f"{model}-{hit}", "model": model, "quant": hit, "repo": repo, "revision": sha,
         "folder": folders.pop(), "memory_gb": round(total / 1e9),
         "files": {f["path"].rsplit("/", 1)[-1]: [f["size"], f["sha256"]] for f in files}}
    if look:
        c = check(repo, sha, files[0]["path"], opener)
        m["experts_gib"] = c["experts_gib"]
        m["check"] = c
    return m


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("list", help="a repository's quants and their GB")
    pl.add_argument("repo")
    pl.add_argument("--revision", default="main")
    pm = sub.add_parser("manifest", help="one quant's manifest, its header checked")
    pm.add_argument("repo")
    pm.add_argument("quant")
    pm.add_argument("--revision", default="main")
    pm.add_argument("--out", type=Path)
    pm.add_argument("--no-check", action="store_true", help="the files only, no look at the header")
    a = p.parse_args(argv)
    if a.cmd == "list":
        sha = commit(a.repo, a.revision)
        print(f"{a.repo} at {sha}")
        for q, fs in quants(tree(a.repo, sha)).items():
            print(f"  {q:<16} {sum(f['size'] for f in fs) / 1e9:7.1f} GB  {len(fs)} file{'s' * (len(fs) > 1)}")
        return 0
    m = manifest(a.repo, a.quant, a.revision, look=not a.no_check)
    text = json.dumps(m, indent=1, ensure_ascii=False) + "\n"
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    c = m.get("check")
    if c:
        print(("header: ok - " if c["ok"] else "header: " + "; ".join(c["problems"]) + " - ")
              + f"{c['architecture']}, {c['experts_gib']} GiB of experts, read {c['fetched_bytes'] / 1e6:.1f} MB",
              file=sys.stderr)
    return 0 if not c or c["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
