"""The drafter llama.cpp speeds a model up with, when the model's file has no MTP layers of its own.

It is a small GGUF made for that model: its MTP layers alone, or a DFlash one (DFlash 2 and DSpark too).  in_folder() finds
it in a folder of this PC, in_repo() in the repository the model comes from, known() in llama_drafters.json, the
drafters of models whose repositories have none.  Its header is read before the download: one made for another model keeps
llama-server from starting (fits()).

    python tools/llama_drafter.py pin MODEL_REPO:QUANT DRAFTER_REPO/FILE.gguf    # an entry for llama_drafters.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_choice as EC  # noqa: E402
import gguf_inspect as GI  # noqa: E402
import hf_quant  # noqa: E402

KNOWN = Path(__file__).resolve().with_name("llama_drafters.json")
NAMED = re.compile(r"(?:^|[-_./ ])(mtp|dflash|dspark)(?=\d?(?:[-_./ ]|$))", re.I)
MOST = 0.5              # a drafter's share of the model's bytes at most: more is another quant of the model
# the smaller ones first: a drafter's errors only cost speed, and its VRAM is the model's
QUANTS = ("Q4_K_M", "Q4_K", "Q4_0", "Q5_K", "Q6_K", "Q8_0", "", "BF16", "F16", "F32")


def _size(md: dict, key: str) -> int:
    v = md.get(f"{md.get('general.architecture')}.{key}")
    return v if isinstance(v, int) else 0


def _words(md: dict) -> int:
    return len(md.get("tokenizer.ggml.tokens") or ())


def fits(draft, model: dict) -> str | None:
    """What a file is to the model whose header is `model`: engine_choice.MTP or DFLASH, or None, not a drafter of its.
    draft: the file's (metadata, tensor names)."""
    md, names = draft
    arch, its, width = str(md.get("general.architecture")), str(model.get("general.architecture")), _size(model, "embedding_length")
    if not width or _words(md) and _words(model) and _words(md) != _words(model):
        return None
    if arch == "dflash":
        layers = _size(model, "block_count") * max(1, _size(model, "num_loops"))     # (Nanbeige runs its layers twice)
        return EC.DFLASH if _size(md, "embedding_length") == width and max(md.get("dflash.target_layers") or [0]) <= layers else None
    if arch == EC.GEMMA_MTP:
        return EC.MTP if its == "gemma4" and _size(md, "embedding_length_out") == width else None
    alone = not any(n.startswith("blk.0.") for n in names)
    own = arch == its and arch in EC.MTP_ARCHS and _size(md, "nextn_predict_layers") and _size(md, "embedding_length") == width
    return EC.MTP if own and alone else None


def named(files: list, size: int) -> list:
    """The files a drafter may be among a repository's (hf_quant.tree()'s), best first.  size: the model's bytes."""
    def rank(f):
        name = f["path"].rsplit("/", 1)[-1]
        quant = next((i for i, q in enumerate(QUANTS) if q and re.search(rf"(?<![A-Z]){q}", name, re.I)), QUANTS.index(""))
        return quant, f["size"], f["path"]
    found = [f for f in files if f["path"].lower().endswith(".gguf") and "mmproj" not in f["path"].lower()
             and NAMED.search(f["path"][:-5]) and f["size"] <= size * MOST]
    return sorted(found, key=rank)


def _read(files) -> tuple:
    return files[0].metadata, [t.name for f in files for t in f.tensors]


def whole(gguf: Path) -> int:
    """The bytes of a model on this PC, every shard's."""
    return sum(p.stat().st_size for p in map(Path, GI.shard_names(str(gguf))) if p.is_file())


def in_folder(top: Path, model: dict, size: int) -> Path | None:
    """The model's drafter in a folder of this PC, or in one of its own named after what it is (MTP/, DFlash/); None: none
    there.  size: the model's bytes."""
    files = [p for p in (*top.glob("*.gguf"), *top.glob("*/*.gguf")) if p.parent == top or NAMED.search(p.parent.name)]
    for f in named([{"path": p.relative_to(top).as_posix(), "size": p.stat().st_size} for p in files], size):
        try:
            if fits(_read(GI.open_model(str(top / f["path"]))[1]), model):
                return top / f["path"]
        except Exception:  # noqa: BLE001 - damaged, or not a GGUF
            continue
    return None


def in_repo(repo: str, sha: str, tree: list, model: dict, size: int, opener=None) -> dict | None:
    """The drafter in a model's own repository at the commit `sha`: {"repo", "revision", "path", "size", "sha256"}; None: it
    has none.  OSError: Hugging Face didn't answer."""
    for f in [f for f in named(tree, size) if f.get("sha256")][:4]:
        at = {"repo": repo, "revision": sha, **{k: f[k] for k in ("path", "size", "sha256")}}
        if fits(look(at, opener), model):
            return at
    return None


def known(model: dict, file: str, opener=None) -> dict | None:
    """The drafter llama_drafters.json has for the model, by the names its header and its file give it: a model made from
    another says which.  None: none, or one that doesn't go with it."""
    names = hf_quant._names_of(model, file)
    for name, (repo, revision, path, size, sha256) in json.loads(KNOWN.read_text(encoding="utf-8")).items():
        plain = hf_quant._plain_name(name)
        if any(plain in n for n in names):
            at = {"repo": repo, "revision": revision, "path": path, "size": size, "sha256": sha256}
            if fits(look(at, opener), model):
                return at
    return None


def look(at: dict, opener=None) -> tuple:
    """A drafter's (metadata, tensor names) on Hugging Face: its header alone is read."""
    return _read(GI.open_model(f"hf:{at['repo']}/{at['path']}", at["revision"], opener=opener or hf_quant.urlopen)[1])


def pin(model: str, drafter: str) -> dict:
    """The entry of llama_drafters.json for a drafter that goes with a model, both on Hugging Face."""
    repo, _, quant = model.partition(":")
    m = hf_quant.manifest(repo, quant, look=False)
    first = "/".join(x for x in (m["folder"], next(iter(m["files"]))) if x)
    md = GI.open_model(f"hf:{repo}/{first}", m["revision"], opener=hf_quant.urlopen)[0].metadata
    org, name, path = drafter.split("/", 2)
    sha = hf_quant.commit(f"{org}/{name}")
    f = next(f for f in hf_quant.tree(f"{org}/{name}", sha) if f["path"] == path)
    at = {"repo": f"{org}/{name}", "revision": sha, "path": path, "size": f["size"], "sha256": f["sha256"]}
    kind = fits(look(at), md)
    if not kind:
        raise SystemExit(f"{drafter} is not a drafter of {model}")
    print(f"{kind}: goes with {sorted(hf_quant._names_of(md, first))}", file=sys.stderr)
    return {m["model"]: list(at.values())}


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "pin":
        raise SystemExit(__doc__)
    print(json.dumps(pin(*sys.argv[2:])))
