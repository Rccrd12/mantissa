"""tools/model_add.py - "Add a model": a Hugging Face repository or a GGUF file on this PC, looked at before anything is
downloaded, and the engine that runs it.

The Models page (serve/server.py POST /api/models/inspect), the setup window (tools/setup_web.py GET /api/look) and the
setup itself (mantissa.py --add-model) ask the same thing: what is this, and can Mantissa run it?  The answer comes
from the file's header only - tools/hf_quant.py reads it in ranged requests (1-8 MB, never the weights) or from the disk,
tools/gguf_inspect.py says which engine runs its architecture - and is one of:

  * qwen, gemma4, ik2: Qwen4-35B-A3B, Gemma 4 26B-A4B, Inkling 2 Mini - their own setup, as --qwen-repo / --gemma4-repo /
    --inkling-repo (or -gguf) would run it: unsloth's files and anyone else's alike;
  * moe: another mixture-of-experts model the MoE engine (mantissa-gemma4, src/gemma4/gemma4_main.cu) composes from its
    blocks - checked against llama.cpp for qwen3moe, deepseek2 and nemotron_h_moe (MOE_CHECKED), any other only with --arch-untested
    ("untested": it may not start, or answer wrong) - prepared by mantissa.py's set_up_moe;
  * llama: llama.cpp, the second engine (tools/llamacpp.py) - every model Mantissa's own engines do not run or were not
    checked on, dense ones among them, of an architecture llama.cpp knows - prepared by the same set_up_moe;
  * refused: what is missing said (an architecture llama.cpp does not know either, no chat template, a damaged file).

    python tools/model_add.py ORG/NAME              # a repository: its files, by quant
    python tools/model_add.py ORG/NAME:QUANT        # one of them: the verdict
    python tools/model_add.py MODEL.gguf            # a file on this PC (its first shard)

Nothing is written or downloaded.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_quant  # noqa: E402
import llamacpp  # noqa: E402
import mantissa_quants as Q  # noqa: E402

# the architectures with a setup of their own, by the family that sets them up
FAMILY_OF_ARCH = {"qwen4exp": "qwen", "gemma4": "gemma4", "inkling2": "ik2", "inkling2_loop": "ik2"}
FAMILY_SHOWN = {"qwen": "Qwen4-35B-A3B", "gemma4": "Gemma 4 26B-A4B", "ik2": "Inkling 2 Mini"}
# the architectures besides Gemma 4 the MoE engine was checked on against llama.cpp (gemma4_main.cu's kChecked)
MOE_CHECKED = ("qwen3moe", "deepseek2", "nemotron_h_moe")
# ... and the ones it was made to run fast without that check: they stay on it, "untested" (Flint 1.1)
MOE_RUN = ("flint",)
# the engine each family runs on, as users see it
ENGINE_SHOWN = {"qwen": "Qwen4 engine", "gemma4": "MoE engine", "ik2": "Inkling engine", "moe": "MoE engine",
                "llama": llamacpp.LABEL}
REPO_RE = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")
HF_URL = re.compile(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/([^/\s]+)/([^/\s?#]+)(?:/(?:blob|resolve|tree)/"
                    r"([^/\s?#]+)(?:/([^\s?#]+))?)?")

# what the app says (CLAUDE.md, Writing the app's text: the consequence first, short)
NOT_MEASURED = "Not measured by Mantissa: it may run slower or answer worse than the listed files."
UNTESTED = "Mantissa never ran this architecture: it may not start, or answer wrong."
MOE_LIMITS = "Runs on the MoE engine, text only and without a drafter."
LLAMA_LIMITS = "Runs on llama.cpp, text only."
LLAMA_IMAGES = "Runs on llama.cpp and reads images."
LLAMA_DOWNLOAD = "llama.cpp downloads with it once, about 0.7 GB."


def parse(text: str) -> dict:
    """What was typed: {"kind": "repo", "repo", "quant" (or None), "file" (a path in it, or None)} for a Hugging Face
    repository - ORG/NAME, ORG/NAME:QUANT, hf:ORG/NAME, its page's address or a file's -, {"kind": "file", "path"} for
    a GGUF on this PC.  ValueError when it is neither."""
    t = str(text or "").strip().strip('"').strip("'")
    if not t:
        raise ValueError("Type a Hugging Face repository or the path of a GGUF file.")
    p = Path(t).expanduser()
    if t.lower().endswith(".gguf") and not HF_URL.match(t) and not t.startswith("hf:") and (
            p.is_absolute() or "\\" in t or t.startswith((".", "~")) or p.exists()):
        return {"kind": "file", "path": str(p)}
    m = HF_URL.match(t)
    if m:
        repo, path = f"{m.group(1)}/{m.group(2)}", m.group(4)
        quant = None
        if path and path.lower().endswith(".gguf"):
            quant = hf_quant.quant_of(path) or hf_quant.loose_quant(path, repo)
        elif path and "/" not in path.strip("/"):        # (unsloth's quant folder: .../tree/main/UD-Q4_K_XL)
            quant = path.strip("/")
        return {"kind": "repo", "repo": repo, "quant": quant, "file": path if path and path.endswith(".gguf") else None}
    t = t.removeprefix("hf:").strip("/")
    head, sep, tail = t.rpartition(":")
    if sep and REPO_RE.fullmatch(head) and tail:
        return {"kind": "repo", "repo": head, "quant": tail, "file": None}
    if REPO_RE.fullmatch(t):
        return {"kind": "repo", "repo": t, "quant": None, "file": None}
    if t.lower().endswith(".gguf"):
        return {"kind": "file", "path": str(p)}
    raise ValueError("Not a Hugging Face repository or a GGUF file. Write ORG/NAME, or the path of a .gguf file.")


def model_name(c: dict, repo: str | None = None, path: str | None = None) -> str:
    """The model's name as users see it: the repository's past its "-GGUF", else the file's header's (general.name),
    else the file's stem."""
    if repo:
        return re.sub(r"[-_.]?gguf$", "", repo.split("/", 1)[1], flags=re.IGNORECASE) or repo
    if c.get("name"):
        return str(c["name"])
    stem = Path(path or "model.gguf").name
    return re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", stem, flags=re.IGNORECASE)


def shown_name(fam: str | None, c: dict, repo: str | None = None, path: str | None = None) -> str:
    """The name the Models page shows: the family's own model's, when the file is that model; another model of the
    Qwen4 engine (Qwen3.8-Flash-Next: mantissa_quants.qwen_model_of) by its base name; else model_name()."""
    if fam == "qwen" and Q.qwen_model_of(c) != Q.QWEN4_NAME:
        return str(c.get("basename") or model_name(c, repo, path))
    return FAMILY_SHOWN.get(fam) or model_name(c, repo, path)


def tokenizer_problem(c: dict) -> str | None:
    """Why the server could not read the model's tokenizer (strata_tokenizer transcribes a few splits), or None."""
    tk = c.get("tokenizer") or {}
    model, pre = tk.get("model"), tk.get("pre")
    if model == "gemma4":
        return None
    if model != "gpt2":
        return f"its tokenizer is of a kind Mantissa does not read ({model or 'none'})"
    import strata_tokenizer as ST
    if (pre or "qwen35") not in ST.KNOWN_PRE:
        return f"its tokenizer splits text the {pre} way, which Mantissa does not transcribe yet"
    return None


def llama_problems(c: dict) -> list:
    """What keeps llama.cpp from running a file, [] when it runs it."""
    arch, tk = c.get("architecture"), c.get("tokenizer") or {}
    out = []
    if not llamacpp.runs(arch):
        out.append(f"neither Mantissa nor llama.cpp runs the architecture {arch}")
    if c.get("unknown_types"):
        out.append("types the reader cannot size: " + ", ".join(sorted(c["unknown_types"])))
    if not tk.get("model") or tk.get("model") == "none":
        out.append("it has no tokenizer")
    elif not tk.get("chat_template"):
        out.append("it has no chat template")
    return out


def route(c: dict, shards: int = 1) -> dict:
    """hf_quant's check of a file -> {"family" (qwen, gemma4, ik2, moe, llama or None), "untested", "ok", "problems",
    "warnings", "notes"}: which setup runs it, and what stops it.  Mantissa's own engine where it runs the file and was
    checked or tuned on its architecture, else llama.cpp."""
    own = own_route(c, shards)
    if own["ok"] and (not own["untested"] or c.get("architecture") in MOE_RUN):
        return own
    problems = llama_problems(c)
    if problems:                                        # (what the user can act on: their own model's engine's reasons)
        if own["family"] is None:
            own["problems"] = problems
        return own
    return {"family": "llama", "untested": False, "ok": True, "problems": [], "warnings": [],
            "notes": [LLAMA_LIMITS] + ([] if llamacpp.installed() else [LLAMA_DOWNLOAD])}


def own_route(c: dict, shards: int = 1) -> dict:
    """route()'s answer among Mantissa's own engines."""
    arch = c.get("architecture")
    problems = list(c.get("problems") or [])
    warnings: list = []
    notes: list = []
    dense = c.get("experts") == 0
    family = None if dense else FAMILY_OF_ARCH.get(arch)   # (a dense Gemma 4: not the model its engine was written for)
    untested = False
    if family is None and not dense and c.get("engine") and "MoE engine" in str(c["engine"]):
        family = "moe"
        untested = arch not in MOE_CHECKED
    if family is None and not any("no Mantissa engine" in p for p in problems):
        problems.insert(0, f"no Mantissa engine runs the architecture {arch}")
    if family is None and dense:
        problems.append("it is a dense model, and Mantissa's engines run mixture-of-experts models")
    if family is None and c.get("blocks_new"):
        problems.append("blocks no engine has: " + ", ".join(c["blocks_new"]))
    if family == "ik2" and shards > 1:
        problems.append(f"it is split in {shards} files, and the Inkling engine reads one")
    if family == "moe":
        why = tokenizer_problem(c)
        if why:
            problems.append(why)
        if not (c.get("tokenizer") or {}).get("chat_template"):
            problems.append("it has no chat template")
        if untested:
            warnings.append(UNTESTED)
        notes.append(MOE_LIMITS)
    return {"family": family, "untested": untested, "ok": family is not None and not problems,
            "problems": problems, "warnings": warnings, "notes": notes}


def verdict(c: dict, *, repo: str | None = None, quant: str | None = None, path: str | None = None,
            files: dict | None = None, gated: bool = False, unsloth_listed: bool = False, images: bool = False) -> dict:
    """The answer for one file: what it is, its size, the family that sets it up and the key the setup takes
    (--add-model's: ORG/NAME:QUANT, or the file's path), the problems and warnings."""
    r = route(c, len(files or {}) or 1)
    gb = round(sum(v[0] for v in (files or {}).values()) / 1e9, 1) if files else None
    w = list(r["warnings"])
    if not unsloth_listed:
        w.insert(0, NOT_MEASURED)
    fam = r["family"]
    if fam == "llama" and images:
        r["notes"] = [LLAMA_IMAGES if n == LLAMA_LIMITS else n for n in r["notes"]]
    return {"kind": "file", "ok": r["ok"], "family": fam, "untested": r["untested"],
            "engine": ENGINE_SHOWN.get(fam), "name": shown_name(fam, c, repo, path),
            "file_name": model_name(c, repo, path), "architecture": c.get("architecture"),
            "repo": repo, "quant": quant, "path": path, "source": f"{repo}:{quant}" if repo else path,
            "size_gb": gb, "files": len(files or {}) or 1, "experts_gib": c.get("experts_gib"),
            "context_trained": c.get("context_trained"), "types": sorted(c.get("types") or {}),
            "gated": gated, "need_token": bool(gated and not hf_quant.token()),
            "problems": r["problems"], "warnings": w if r["ok"] else [], "notes": r["notes"] if r["ok"] else []}


def look(text: str, quant: str | None = None, opener=None) -> dict:
    """The answer for what was typed: a repository without a quant -> {"kind": "repo", "repo", "gated", "quants":
    [{"quant", "size_gb", "files"}] smallest first}; one file -> verdict().  ValueError for what is not a model's
    address or a GGUF; OSError when Hugging Face or the disk cannot be read."""
    src = parse(text)
    if src["kind"] == "file":
        p = Path(src["path"])
        if not p.is_file():
            raise ValueError(f"No such file: {p}")
        import gguf_inspect as GI
        first = Path(GI.shard_names(str(p.resolve()))[0])
        try:
            c = hf_quant.check_local(first)
        except SystemExit as e:                           # (a shard missing beside it)
            raise ValueError(str(e)) from None
        except Exception as e:  # noqa: BLE001 - not a GGUF: its header breaks the reader anywhere
            raise ValueError(f"{first.name} is not a GGUF file Mantissa can read ({e})") from None
        shards = [Path(n) for n in GI.shard_names(str(first))]
        files = {s.name: [s.stat().st_size, None] for s in shards if s.exists()}
        return verdict(c, path=str(first), files=files, unsloth_listed=False,
                       images=bool(hf_quant.projector([x.name for x in first.parent.glob("*.gguf")])))
    repo, quant = src["repo"], quant or src["quant"]
    try:
        sha = hf_quant.commit(repo, "main", opener)
        gated = hf_quant.gated(repo, opener)
        tree = hf_quant.tree(repo, sha, opener)
        by = hf_quant.quants(tree, repo)
    except SystemExit as e:
        raise ValueError(str(e)) from None
    except OSError as e:
        code = getattr(e, "code", None)
        if code in (401, 403) and getattr(e, "token_refused", False):
            raise ValueError(f"{repo} is gated, private or not there, and Hugging Face refused your token: "
                             "set a new HF_TOKEN.") from None
        if code in (401, 403):
            raise ValueError(f"{repo} is gated or private: accept its terms on Hugging Face and set HF_TOKEN.") from None
        if code == 404:
            raise ValueError(f"{repo} was not found on Hugging Face.") from None
        raise
    if not by:
        raise ValueError(f"{repo} has no GGUF file.")
    if not quant:
        return {"kind": "repo", "repo": repo, "gated": gated, "need_token": bool(gated and not hf_quant.token()),
                "quants": [{"quant": q, "size_gb": round(sum(f["size"] for f in fs) / 1e9, 1), "files": len(fs)}
                           for q, fs in by.items()]}
    hit = next((k for k in by if k.lower() == quant.lower()), None)
    if hit is None:
        raise ValueError(f"{repo} has no file {quant}. It has: {', '.join(by)}.")
    fs = by[hit]
    try:
        c = hf_quant.check(repo, sha, fs[0]["path"], opener)
    except SystemExit as e:
        raise ValueError(str(e)) from None
    files = {f["path"].rsplit("/", 1)[-1]: [f["size"], f["sha256"]] for f in fs}
    return verdict(c, repo=repo, quant=hit, files=files, gated=gated, images=bool(hf_quant.projector(tree, fs[0]["path"])),
                   unsloth_listed=repo.lower().startswith("unsloth/") and FAMILY_OF_ARCH.get(c.get("architecture"))
                   is not None)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="ORG/NAME, ORG/NAME:QUANT, a Hugging Face address, or a .gguf file")
    ap.add_argument("--quant", help="the repository's quant (else listed)")
    a = ap.parse_args(argv)
    try:
        out = look(a.source, a.quant)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1))
    return 0 if out.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
