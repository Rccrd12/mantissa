"""tools/hf_quant.py - any GGUF quant on Hugging Face as a download manifest, its header looked at before the download.

The setup's quants are pinned in hand-written manifests (tools/qwen/download_*.json): a revision, each file's bytes and
sha256.  This builds the same from the Hugging Face API for any quant of a repository (unsloth's UD-Q6_K, a Q8_0...):
the revision resolved to its commit, the files' bytes and their sha256 (the LFS oid, what the setup checks after the
download), and then reads the first shard's header only - ranged requests, about 1-8 MB, never the weights - with
tools/gguf_inspect.py, to say before tens of GB come down whether an engine runs it: its architecture, the experts'
types the GPU kernels take (native_mmvq_supported), the GiB of experts the RAM holds.

    python tools/hf_quant.py list unsloth/Qwen4-35B-A3B-GGUF [--revision REV]          # its quants and their GB
    python tools/hf_quant.py survey unsloth/Qwen4-35B-A3B-GGUF [--json ROWS.json]      # every quant's header checked
    python tools/hf_quant.py manifest unsloth/Qwen4-35B-A3B-GGUF UD-Q6_K [--revision REV] [--out FILE] [--no-check]

`manifest` prints the manifest as JSON (or writes it to --out) with a "check" entry: {"ok", "problems", "architecture",
"engine", "experts_gib", "types", ...}; it exits 2 when the check found a problem (no engine for the architecture, an
expert type without a GPU kernel, a type the reader cannot size), 0 otherwise.  Nothing else is written.
"""
from __future__ import annotations

import argparse
import functools
import json
import re
import sys
from struct import error as struct_error
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_inspect as GI  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402

API = "https://huggingface.co/api/models"
UA = "mantissa-hf-quant"
TIMEOUT = 30          # seconds a Hugging Face request may take (the setup's window waits on these)
GIB = 1024 ** 3
REFUSED = None        # the token Hugging Face answered 401 to (urlopen)
# a quant's name at the end of a file's stem: unsloth's UD- dynamic quants, llama.cpp's types, the float ones, and a
# publisher's own mix named the same way - letters, a digit, then "_" and more (synthetic0x's SMX4_L, SMX3_XL)
QUANT_RE = re.compile(r"(?:^|[-_.])((?:UD-)?(?:I?Q\d[A-Z0-9_]*|BF16|F16|F32|MXFP4[A-Z0-9_]*|NVFP4[A-Z0-9_]*|"
                      r"[A-Z]{2,5}\d_[A-Z0-9_]+))$", re.IGNORECASE)
SHARD_RE = GI.SHARD_RE
# not a model's quant, whatever its name: a projector, a drafter, an importance matrix
NOT_A_QUANT = ("mmproj", "mtp", "dspark", "dflash", "imatrix")
DRAFTER_FOLDERS = ("mtp", "dspark", "dflash")


def token() -> str | None:
    """The user's Hugging Face token, for a gated repository (one whose terms its owner asks to accept): HF_TOKEN (or
    HUGGING_FACE_HUB_TOKEN), else the one `hf auth login` saved; None without one."""
    import os
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(k, "").strip():
            return os.environ[k].strip()
    try:
        t = (Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "token").read_text(
            encoding="utf-8").strip()
    except OSError:
        return None
    return t or None


def urlopen(req):
    """urllib's urlopen with TIMEOUT, the user's token sent to huggingface.co itself only: never on to the CDN a file
    redirects to (an unredirected header).  A token Hugging Face refuses (expired, revoked: a 401 even for a public
    repository) is left out from then on; an error after that has token_refused set."""
    global REFUSED
    t = token()
    if t and t != REFUSED and urllib.parse.urlsplit(req.full_url).hostname == "huggingface.co":
        req.add_unredirected_header("Authorization", f"Bearer {t}")
        try:
            return urllib.request.urlopen(req, timeout=TIMEOUT)
        except urllib.error.HTTPError as e:
            if e.code != 401:
                raise
            e.close()
        REFUSED = t
        req.remove_header("Authorization")
    try:
        return urllib.request.urlopen(req, timeout=TIMEOUT)
    except urllib.error.HTTPError as e:
        e.token_refused = bool(t) and t == REFUSED
        raise


def gated(repo: str, opener=None) -> bool:
    """Whether `repo` asks for its terms to be accepted before its files are read (its card's "gated")."""
    body, _ = get_json(f"{API}/{repo}", opener)
    return bool(isinstance(body, dict) and body.get("gated"))


def get_json(url: str, opener=None):
    """(the parsed body, the next page's URL from a Link header or None)."""
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with (opener or urlopen)(req) as r:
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
    MTP/ folder, DSpark's and DFlash's the same way) or no match."""
    name = path.rsplit("/", 1)[-1]
    if name.lower().startswith(NOT_A_QUANT) or path.lower().split("/")[0] in (*DRAFTER_FOLDERS, "ngram") and "/" in path:
        return None                                   # (a projector, a drafter, an n-gram table: not a quant of the model)
    if "/" in path:
        return path.rsplit("/", 1)[0].rsplit("/", 1)[-1]
    stem = SHARD_RE.sub("", name)
    stem = stem[:-5] if stem.endswith(".gguf") else stem
    m = QUANT_RE.search(stem)
    return m.group(1) if m else None


def loose(repo: str | None) -> bool:
    """Whether a repository's files are named by quant_of alone (unsloth's: always a quant's name), or else also by
    what their name says past the repository's (anyone else's: orcarouter's ...-abliterated-Mix-33G.gguf)."""
    return bool(repo) and not repo.lower().startswith("unsloth/")


def loose_quant(path: str, repo: str) -> str | None:
    """A file of anyone else's repository that quant_of does not name: its name past the repository's own
    (Qwen4-35B-A3B-abliterated-Mix-33G.gguf in orcarouter/Qwen4-35B-A3B-abliterated-GGUF: Mix-33G), else its whole
    name; None for a projector, a drafter, an importance matrix, or a file in a folder."""
    name = path.rsplit("/", 1)[-1]
    if "/" in path or name.lower().startswith(NOT_A_QUANT):
        return None
    stem = SHARD_RE.sub("", name)
    stem = stem[:-5] if stem.lower().endswith(".gguf") else stem
    model = re.sub(r"[-_.]?gguf$", "", repo.rsplit("/", 1)[-1], flags=re.IGNORECASE)
    if stem.lower().startswith(model.lower()) and len(stem) > len(model) + 1:
        stem = stem[len(model) + 1:]
    return stem or None


def quants(files: list[dict], repo: str | None = None) -> dict[str, list[dict]]:
    """{quant: its files, first shard first}, in the order of their total bytes.  repo: anyone else's repository's
    (loose) files are named by loose_quant where quant_of finds no quant's name."""
    by: dict[str, list[dict]] = {}
    for f in files:
        q = quant_of(f["path"]) or (loose_quant(f["path"], repo) if loose(repo) else None)
        if q:
            by.setdefault(q, []).append(f)
    for fs in by.values():
        fs.sort(key=lambda f: f["path"])
    return dict(sorted(by.items(), key=lambda kv: sum(f["size"] for f in kv[1])))


def resolve_url(repo: str, revision: str, folder: str, name: str) -> str:
    """A file's address on Hugging Face at a commit (folder "": the repository's top)."""
    return f"https://huggingface.co/{repo}/resolve/{revision}/{folder + '/' if folder else ''}{name}"


def projector(files: list, beside: str = "") -> dict | str | None:
    """The image encoder (llama.cpp's mmproj) among a repository's files (tree()'s) or a folder's file names: the F16
    one first, of those in the model's own folder (`beside`: its path) or at the root; None: it has none."""
    def path(f):
        return f["path"] if isinstance(f, dict) else str(f)
    folder = beside.rsplit("/", 1)[0] if "/" in beside else ""
    found = [f for f in files if "mmproj" in path(f).rsplit("/", 1)[-1].lower() and path(f).lower().endswith(".gguf")
             and (path(f).rsplit("/", 1)[0] if "/" in path(f) else "") in ("", folder)]

    def rank(f):
        name = path(f).rsplit("/", 1)[-1].lower()
        return next((i for i, t in enumerate((r"(?<!b)f16", "bf16", "q8_0", "f32")) if re.search(t, name)), 4)
    return min(found, key=lambda f: (rank(f), path(f))) if found else None


def _plain_name(text) -> str:
    """A model's name without what differs between its files: "mmproj-Qwen4-35B-A3B-BF16.gguf" and "Qwen4 35B A3B" are
    both "qwen435ba3b"; "" when nothing is left ("mmproj-F16.gguf")."""
    t = re.sub(r"\.gguf$", "", SHARD_RE.sub("", str(text or "")), flags=re.I)
    t = re.sub(r" \(\d+\)$", "", t)
    t = re.sub(r"[-_.](?:UD-)?(?:I?Q\d\w*|BF16|F16|F32)$", "", t, flags=re.I)
    t = re.sub(r"(?i)(?:^|[-_. ])(?:mmproj|model|bf16|f16|f32)(?=$|[-_. ])", " ", t)
    return re.sub(r"[^a-z0-9]", "", t.lower())


def _names_of(md: dict, file: str) -> set:
    """The names a GGUF's header and file give its model, plain (_plain_name): its own, and what it was made from."""
    n = md.get("general.base_model.count")
    keys = ["general.name"] + [f"general.base_model.{i}.name" for i in range(n if isinstance(n, int) else 1)]
    return {x for x in map(_plain_name, [*(md.get(k) for k in keys), file]) if x}


@functools.lru_cache(maxsize=256)
def _projector_header(path: str, size: int, mtime: int) -> tuple:
    """(the widths a projector gives its pictures, the names of its model): read once while the file is the same."""
    g = GGUFFile(Path(path))
    wide = {g.metadata.get(f"clip.{k}projection_dim") for k in ("", "vision.", "audio.")}
    wide |= {t.shape[0] for t in g.tensors if re.fullmatch(r"mm\..*bias", t.name) and t.shape}
    return frozenset(w for w in wide if isinstance(w, int)), frozenset(_names_of(g.metadata, Path(path).name))


def projector_beside(gguf: Path, md: dict | None = None) -> Path | None:
    """The image encoder of a GGUF on this PC, among the files of its folder, or None.  It must give pictures as wide as
    the model's own text (llama.cpp refuses any other), and name the same model - unless the folder has no other model:
    then it is this one's.  md: the model's header, when it is read already."""
    names = sorted(x.name for x in gguf.parent.glob("*.gguf"))
    if not any("mmproj" in n.lower() for n in names):
        return None
    try:
        md = md if md is not None else GGUFFile(gguf).metadata
    except Exception:  # noqa: BLE001 - a header it can't read: no picture for it
        return None
    width = md.get(f"{md.get('general.architecture')}.embedding_length")
    mine = _names_of(md, gguf.name)
    alone = {GI.shard_names(n)[0] for n in names if not n.lower().startswith(NOT_A_QUANT) and "mmproj" not in n.lower()}
    fits = []
    for n in names:
        if "mmproj" not in n.lower():
            continue
        f = gguf.parent / n
        try:
            st = f.stat()
            wide, its = _projector_header(str(f), st.st_size, st.st_mtime_ns)
        except Exception:  # noqa: BLE001 - damaged, or gone
            continue
        if wide and width and width not in wide:
            continue
        if len(alone) < 2 or any(x.startswith(y) or y.startswith(x) for x in mine for y in its):
            fits.append(n)
    name = projector(fits)
    return gguf.parent / name if name else None


def check(repo: str, sha: str, first: str, opener=None, chunk: int = 1 << 20) -> dict:
    """The first shard's header (and the other shards', for their tensors) read in ranges: whether an engine runs
    it.  {"ok", "problems", "architecture", "name", "ple_file" (the shard with the n-gram table, or None),
    "named_types" (the n-gram table's, the head's and the token embedding's types), "engine", "experts_gib", "types",
    "types_without_gpu_kernel", "unknown_types", "fetched_bytes", "blocks_in" (moe_mtp.layers_of)}."""
    import moe_mtp
    f0, files, fetched = GI.open_model(f"hf:{repo}/{first}", sha, opener=opener or urlopen, chunk=chunk)
    return {**verdict(GI.inspect(f0, files), fetched), "blocks_in": moe_mtp.layers_of(files)}


def check_local(path) -> dict:
    """check() for a GGUF on this PC (its first shard or its only file): the headers read from the disk.  And "short":
    [(name, bytes, the bytes a whole one has)] of its files cut short; "not_a_model": what it is, when it is a file
    that goes with a model (not_a_model()); "metadata": the header's."""
    f0, files, _ = GI.open_model(str(path))
    short = [(f.path.name, f.path.stat().st_size, f.whole_size()) for f in files
             if f.path.stat().st_size < f.whole_size()]
    what = not_a_model(f0, files)
    if what:                                           # (no layers to look at)
        c = {"ok": False, "problems": [f"it is {what}, not a model"], "types": {},
             "architecture": f0.metadata.get("general.architecture"), "name": f0.metadata.get("general.name")}
    else:
        import moe_mtp
        c = {**verdict(GI.inspect(f0, files), 0), "blocks_in": moe_mtp.layers_of(files)}
    return {**c, "short": short, "not_a_model": what, "metadata": f0.metadata}


def not_a_model(f0, files: list) -> str | None:
    """What a GGUF is when it goes with a model and is not one itself, by its header - an image encoder, a vocabulary
    with no weights, an n-gram table, a drafter's layer, an adapter -, or None."""
    kind = str(f0.metadata.get("general.type") or "model")
    names = [t.name for f in files for t in f.tensors]
    layers = {int(m.group(1)) for m in map(GI.LAYER_RE.match, names) if m}
    if kind == "mmproj" or f0.metadata.get("general.architecture") == "clip":
        return "an image encoder"
    if kind == "imatrix":
        return "an importance matrix"
    if kind == "adapter":
        return "an adapter"
    if not names:
        return "a vocabulary without a model"
    if all(n.startswith("per_layer_token_embd") for n in names):
        return "an n-gram table"
    if layers and 0 not in layers:                     # (Qwen's MTP layer in a file of its own: blk.40 alone)
        return "a drafter"
    return None


def unread_text(types) -> str:
    """What a file with weights of `types`, which no engine here reads, says to who picked it."""
    return f"Mantissa can't read its {', '.join(sorted(types))} weights, so pick another quant"


def verdict(rep: dict, fetched: int) -> dict:
    """check()'s answer from gguf_inspect's report."""
    problems = []
    if not rep["engine"]:
        problems.append(f"no Mantissa engine runs the architecture {rep['architecture']}")
    unread = {*rep["types_without_gpu_kernel"], *(rep.get("dense_types_unread") or []), *rep["unknown_types"]}
    if unread:                                         # (which of the three it is: the fields below)
        problems.append(unread_text(unread))
    q = rep.get("qwen4exp") or {}
    problems += [f"the Qwen4 engine refuses it: {r}" for r in q.get("refused", [])]
    return {"ok": not problems, "problems": problems, "architecture": rep["architecture"], "name": rep["name"],
            "basename": rep.get("basename"),
            "ple_file": rep.get("ple_file"), "named_types": rep.get("named_types", {}),
            "engine": rep["engine"], "experts_gib": round(rep["bytes"].get("experts", 0) / GIB, 1),
            "types": rep["types"], "types_dense": rep.get("types_dense", {}),
            "types_without_gpu_kernel": rep["types_without_gpu_kernel"],
            "dense_types_unread": rep.get("dense_types_unread", []),
            "unknown_types": rep["unknown_types"], "fetched_bytes": fetched,
            "tokenizer": rep.get("tokenizer") or {}, "context_trained": rep.get("context_trained"),
            "experts": rep.get("experts"), "layers": rep.get("layers"),
            "blocks_new": [b["block"] for b in rep.get("blocks") or [] if b.get("status") in ("new", "removed", "partial")]}


def manifest(repo: str, quant: str, revision: str = "main", opener=None, look: bool = True) -> dict:
    """The download manifest of `quant` in `repo` (the tools/qwen/download_*.json shape: repo, revision - the commit -,
    folder, files {name: [bytes, sha256]}, memory_gb), with "check" (check()) unless look is False."""
    sha = commit(repo, revision, opener)
    by = quants(tree(repo, sha, opener), repo)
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


def survey(repo: str, revision: str = "main", opener=None, look: bool = True) -> list[dict]:
    """Every quant of `repo`: [{"quant", "gb", "files": [(name, bytes, sha256)], "check" (check(); {"error"} when the
    header could not be read)}], smallest first."""
    sha = commit(repo, revision, opener)
    out = []
    for q, fs in quants(tree(repo, sha, opener), repo).items():
        row = {"quant": q, "revision": sha, "gb": round(sum(f["size"] for f in fs) / 1e9, 1),
               "files": [(f["path"], f["size"], f["sha256"]) for f in fs]}
        if look:
            try:
                row["check"] = check(repo, sha, fs[0]["path"], opener)
            except (OSError, ValueError, SystemExit, struct_error) as e:
                row["check"] = {"ok": False, "problems": [f"header: {e}"], "error": str(e)}
        out.append(row)
    return out


def survey_text(repo: str, rows: list[dict]) -> str:
    """A table of survey()'s rows: quant, GB, files, the experts' types, the other weights' types, the problems."""
    def types(d):
        return " ".join(f"{k}:{v}" for k, v in sorted((d or {}).items(), key=lambda kv: -kv[1]))
    lines = [f"{repo} at {rows[0]['revision'] if rows else '?'}",
             "| quant | GB | files | experts | other weights | experts GiB | problems |", "| --- | ---: | ---: | --- | --- | ---: | --- |"]
    for r in rows:
        c = r.get("check") or {}
        lines.append(f"| {r['quant']} | {r['gb']} | {len(r['files'])} | {types(c.get('types'))} | {types(c.get('types_dense'))} | "
                     f"{c.get('experts_gib', '')} | {'; '.join(c.get('problems') or []) or 'none'} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("list", help="a repository's quants and their GB")
    pl.add_argument("repo")
    pl.add_argument("--revision", default="main")
    ps = sub.add_parser("survey", help="every quant of a repository, each header checked: a table (--json: the rows)")
    ps.add_argument("repo")
    ps.add_argument("--revision", default="main")
    ps.add_argument("--json", type=Path, help="also write the rows here")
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
        for q, fs in quants(tree(a.repo, sha), a.repo).items():
            print(f"  {q:<16} {sum(f['size'] for f in fs) / 1e9:7.1f} GB  {len(fs)} file{'s' * (len(fs) > 1)}")
        return 0
    if a.cmd == "survey":
        rows = survey(a.repo, a.revision)
        print(survey_text(a.repo, rows))
        if a.json:
            a.json.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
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
