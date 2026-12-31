"""tools/moe_mtp.py - the MTP drafter of a mixture-of-experts model whose GGUF has none.

A model like GLM-4.7-Flash or DeepSeek V3 is trained with a layer more, which guesses the tokens after the next one (MTP,
"nextn").  mantissa-gemma4 drafts with it when the model's GGUF carries it; most published quants leave it out, and then a GGUF
of the layer alone does, whatever the quant beside it (--mtp-nextn FILE).  Here: whether a model has its own, the file of
the layer among the ones on this PC (beside()), and the one to download where Mantissa knows a checked one
(tools/moe/download_*_mtp.json, published()).

    python tools/moe_mtp.py MODEL.gguf
"""
from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_inspect as GI  # noqa: E402
import hf_quant  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402

MANIFESTS = Path(__file__).resolve().parent / "moe"
BLOCK = re.compile(r"blk\.(\d+)\.")


def look(gguf: Path) -> dict | None:
    """layers_of() a GGUF on this PC, with "whole" (not a download cut short); None when it can't be read or is no
    language model.  A split model: of every shard."""
    try:
        files = [GGUFFile(Path(n)) for n in [str(gguf), *GI.shard_names(str(gguf))[1:]]]
        whole = Path(gguf).stat().st_size >= files[0].whole_size()
    except Exception:  # noqa: BLE001 - a header it can't read, a shard gone
        return None
    m = layers_of(files)
    return m and {**m, "whole": whole}


def layers_of(files: list) -> dict | None:
    """What a model's header (its shards', the first one's first) says of its layers: {"arch", "layers" (the model's own,
    without the MTP one), "embd", "experts", "names", "blocks" (the numbers of the ones in the files), "mtp" (the number of
    its MTP layer, or None)}, or None for no language model."""
    md, tensors = files[0].metadata, [t.name for f in files for t in f.tensors]
    arch = md.get("general.architecture")
    count, embd = md.get(f"{arch}.block_count"), md.get(f"{arch}.embedding_length")
    if not isinstance(count, int) or not isinstance(embd, int):
        return None
    blocks = {int(m.group(1)) for m in map(BLOCK.match, tensors) if m}
    heads = {int(m.group(1)) for n in tensors if ".nextn.eh_proj." in n and (m := BLOCK.match(n))}
    return {"arch": arch, "layers": count - int(md.get(f"{arch}.nextn_predict_layers") or 0), "embd": embd,
            "experts": md.get(f"{arch}.expert_count"), "names": hf_quant._names_of(md, files[0].path.name), "blocks": blocks,
            "mtp": min(heads) if heads else None}


def alone(m: dict | None) -> bool:
    """Whether it is a GGUF of an MTP layer alone."""
    return bool(m) and m["mtp"] is not None and m["blocks"] == {m["mtp"]}


def goes_with(model: dict, layer: dict) -> bool:
    """Whether this MTP layer is one the engine takes for the model: the layer after its last, of the same width."""
    return alone(layer) and layer["whole"] and (layer["arch"], layer["embd"], layer["mtp"]) == (model["arch"], model["embd"], model["layers"])


def beside(model: dict, *folders: Path) -> Path | None:
    """The GGUF of the model's MTP layer in one of these folders, or None.  With more than one, the one that names the
    model."""
    fits = []
    for d in dict.fromkeys(folders):
        for f in sorted(d.glob("*.gguf")) if d.is_dir() else []:
            if "mtp" in f.name.lower() and goes_with(model, m := look(f) or {}):
                named = any(x.startswith(y) or y.startswith(x) for x in model["names"] for y in m["names"])
                fits.append((not named, len(fits), f))
    return min(fits)[2] if fits else None


def published(model: dict) -> dict | None:
    """The checked download of the model's MTP layer, as offer_download's form, or None: its own shape, and its name - or
    that of the model it was made from."""
    for p in sorted(MANIFESTS.glob("download_*_mtp.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        f = m["fits"]
        if (f["architecture"], f["layers"], f["embedding_length"], f["expert_count"]) != \
                (model["arch"], model["layers"], model["embd"], model["experts"]):
            continue
        if any(n.startswith(f["name"]) for n in model["names"]):
            return {**{k: m[k] for k in ("about", "repo", "revision", "folder", "model")},
                    "files": {n: x[0] for n, x in m["files"].items()}, "sha256": {n: x[1] for n, x in m["files"].items()},
                    "download_gb": sum(x[0] for x in m["files"].values()) / 1e9}
    return None


def gone(form: dict, opener=None) -> bool:
    """Whether Hugging Face says a published() file is not there any more (its owner removed it, or closed it): a model is
    set up without a drafter then.  No answer at all is not that: the download says it."""
    url = hf_quant.resolve_url(form["repo"], form["revision"], form["folder"], next(iter(form["files"])))
    try:
        with (opener or hf_quant.urlopen)(urllib.request.Request(url, method="HEAD")):
            return False
    except urllib.error.HTTPError as e:
        return e.code in (401, 403, 404, 410)
    except OSError:
        return False


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[-1].strip())
        return 2
    f = Path(sys.argv[1])
    m = look(f)
    if m is None:
        print(f"{f}: not a model's GGUF")
        return 1
    if m["mtp"] is not None:
        print("the layer alone" if alone(m) else "it has its own MTP layer")
        return 0
    here, there = beside(m, f.parent), published(m)
    print(f"on this PC: {here}" if here else f"to download: https://huggingface.co/{there['repo']} ({there['download_gb']:.1f} GB)" if there
          else "no MTP layer known for it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
