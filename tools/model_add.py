"""tools/model_add.py - "Add a model": a Hugging Face repository, or a GGUF file or a folder of them on this PC, looked at
before anything is downloaded, and the engine that runs it.

The Models page (serve/server.py POST /api/models/inspect), the setup window (tools/setup_web.py GET /api/look) and the
setup itself (mantissa.py --add-model) ask the same thing: what is this, and can Mantissa run it?  The answer comes
from the file's header only - tools/hf_quant.py reads it in ranged requests (1-8 MB, never the weights) or from the disk,
tools/gguf_inspect.py says which engine runs its architecture - and is one of:

  * qwen, gemma4, ik2: Qwen4-35B-A3B, Gemma 4 26B-A4B, Inkling 2 Mini - their own setup, as --qwen-repo / --gemma4-repo /
    --inkling-repo (or -gguf) would run it: unsloth's files and anyone else's alike;
  * moe: another mixture-of-experts model the MoE engine (mantissa-gemma4, src/gemma4/gemma4_main.cu) composes from its
    blocks - checked against llama.cpp for qwen3moe and deepseek2 (MOE_CHECKED), any other only with --arch-untested
    ("untested": it may not start, or answer wrong) - prepared by mantissa.py's set_up_moe;
  * llama: llama.cpp, the second engine (tools/llamacpp.py) - every model Mantissa's own engines do not run or were not
    checked on, dense ones among them, of an architecture llama.cpp knows - prepared by the same set_up_moe;
  * refused: what is missing said (an architecture llama.cpp does not know either, no chat template, a damaged file).

A folder is listed like a repository (folder()): every model in it, a split one once, with what stops the ones that
cannot run; the files that only go with a model (image encoders, drafters, vocabularies, n-gram tables) are left out.

    python tools/model_add.py ORG/NAME              # a repository: its files, by quant
    python tools/model_add.py ORG/NAME:QUANT        # one of them: the verdict
    python tools/model_add.py MODEL.gguf            # a file on this PC (its first shard)
    python tools/model_add.py D:\\models             # a folder on this PC: its models, each with its verdict

Nothing is written or downloaded.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_inspect as GI  # noqa: E402
import hf_quant  # noqa: E402
import llamacpp  # noqa: E402
import mantissa_import as MI  # noqa: E402
import mantissa_quants as Q  # noqa: E402

# the architectures with a setup of their own, by the family that sets them up
FAMILY_OF_ARCH = {"qwen4exp": "qwen", "gemma4": "gemma4", "inkling2": "ik2", "inkling2_loop": "ik2"}
FAMILY_SHOWN = {"qwen": "Qwen4-35B-A3B", "gemma4": "Gemma 4 26B-A4B", "ik2": "Inkling 2 Mini",
                "mistral5": "Mistral 5 Nano"}
# the architectures besides Gemma 4 the MoE engine was checked on against llama.cpp (gemma4_main.cu's kChecked)
MOE_CHECKED = ("qwen3moe", "deepseek2")
# ... and the ones it was made to run fast without that check: they stay on it, "untested" (Flint 1.1)
MOE_RUN = ("flint",)
# an architecture with an engine and a setup of its own that take the files of the Models page's list alone: its family,
# its name (a file of the list is recognised: listed_file, listed_repo)
LISTED_ONLY = {"nemochonk": ("mistral5", "Mistral 5 Nano")}
# the engine each family runs on, as users see it
ENGINE_SHOWN = {"qwen": "Qwen4 engine", "gemma4": "MoE engine", "ik2": "Inkling engine", "moe": "MoE engine",
                "mistral5": "Mistral engine", "llama": llamacpp.LABEL}
REPO_RE = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")
HF_URL = re.compile(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/([^/\s]+)/([^/\s?#]+)(?:/(?:blob|resolve|tree)/"
                    r"([^/\s?#]+)(?:/([^\s?#]+))?)?")

# what the app says (CLAUDE.md, Writing the app's text: the consequence first, short)
NOT_MEASURED = "Not measured by Mantissa: it may run slower or answer worse than the listed files."
UNTESTED = "Mantissa never ran this architecture: it may not start, or answer wrong."
MOE_LIMITS = "Runs on the MoE engine, text only."
MTP_WITH_IT = "Its MTP drafter downloads with it, {:.0f} GB."
LISTED_NOTE = "One of the files Mantissa lists."
LLAMA_LIMITS = "Runs on llama.cpp, text only."
LLAMA_IMAGES = "Runs on llama.cpp and reads images."
LLAMA_DOWNLOAD = "llama.cpp downloads with it once, about 0.7 GB."
FOLDER_HERE = "A folder can be listed only on the PC Mantissa runs on."

# a folder's listing: how deep it looks (Hugging Face's cache, LM Studio's publisher/repository), the most models it
# lists, the seconds it may take to find them and then to read their headers (0.1 s each on an SSD; past it the others
# are listed unread, and looked at when picked)
FOLDER_DEPTH, FOLDER_MODELS, FOLDER_SCAN_S, FOLDER_READ_S = MI.QUICK_DEPTH, 200, 20.0, 20.0


def parse(text: str) -> dict:
    """What was typed: {"kind": "repo", "repo", "quant" (or None), "file" (a path in it, or None)} for a Hugging Face
    repository - ORG/NAME, ORG/NAME:QUANT, hf:ORG/NAME, its page's address or a file's -, {"kind": "file", "path"} for
    a GGUF on this PC, {"kind": "folder", "path"} for any other path (nothing on the disk is looked at).  ValueError
    when it is none of them."""
    t = str(text or "").strip().strip('"').strip("'")
    if not t:
        raise ValueError("Type a Hugging Face repository, or the path of a GGUF file or a folder.")
    p = Path(t).expanduser()
    if not HF_URL.match(t) and not t.startswith("hf:"):
        a_path = p.is_absolute() or "\\" in t or t.startswith((".", "~")) or bool(re.match(r"[A-Za-z]:(/|$)", t))
        if t.lower().endswith(".gguf") and (a_path or p.exists()):
            return {"kind": "file", "path": str(p)}
        if a_path:
            return {"kind": "folder", "path": str(p) + (os.sep if re.fullmatch(r"[A-Za-z]:", t) else "")}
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
    raise ValueError("Not a Hugging Face repository or a GGUF file. Write ORG/NAME, or the path of a .gguf file or a "
                     "folder.")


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
    if arch in LISTED_ONLY and not llamacpp.runs(arch):
        return [f"Mantissa runs {LISTED_ONLY[arch][1]} only in the files its Models page lists"]
    if not llamacpp.runs(arch):
        out.append(f"neither Mantissa nor llama.cpp runs the architecture {arch}")
    if c.get("unknown_types"):
        out.append(hf_quant.unread_text(c["unknown_types"]))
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


def drafter_gb(c: dict, path: str | None) -> float:
    """The GB of the MTP layer that the setup downloads with a model of the MoE engine whose GGUF has none (tools/moe_mtp.py);
    0 when there is none to download, or it is beside the file on this PC."""
    import moe_mtp
    m = c.get("blocks_in")
    if not m or m["mtp"] is not None or path and moe_mtp.beside(m, Path(path).parent):
        return 0.0
    form = moe_mtp.published(m)
    return form["download_gb"] if form else 0.0


def setup_module():
    """mantissa.py, for the files the setup lists (running already, or imported: nothing runs on import)."""
    main = sys.modules.get("__main__")
    if hasattr(main, "MISTRAL5_QUANTS"):
        return main
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(1, root)
    import mantissa
    return mantissa


def listed_file(arch: str | None, first: Path) -> tuple | None:
    """(family, the setup's key) of a GGUF on this PC that is one of the files the setup lists, for a model whose
    engine takes those alone; else None."""
    if arch not in LISTED_ONLY:
        return None
    key = setup_module().mistral5_listed(first)
    return (LISTED_ONLY[arch][0], key) if key else None


def listed_repo(repo: str, files: list) -> tuple | None:
    """(family, the setup's key, {a file's name: [bytes, sha256]}, {a file its repository doesn't have: its address})
    of a repository's quant (`files`: hf_quant.quants') that the setup lists itself - Qwen4-35B-A3B's by the first
    file's sha256, Mistral 5 Nano's by its repository and file -, or None."""
    first = files[0]
    for key in Q.QWEN4_QUANTS:
        try:
            m = json.loads((Q.QWEN4_MANIFESTS / Q.qwen4_manifest_name(key)).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        sums = [v[1] for v in m["files"].values()] + [x for k, v in (m.get("also_sha256") or {}).items() if k != "_" for x in v]
        if key in Q.QWEN4_EXTERNAL or str(m.get("repo")).lower() != repo.lower() or first["sha256"] not in sums:
            continue
        hub, src = m.get("hub_names") or {}, m.get("sources") or {}
        return "qwen", key, m["files"], {n: hf_quant.resolve_url(v["repo"], v["revision"], v.get("folder", ""), hub.get(n, n))
                                         for n, v in src.items()}
    M = setup_module()
    name = first["path"].rsplit("/", 1)[-1]
    for key, (its, _, _) in M.MISTRAL5_QUANTS.items():
        pinned = M.MISTRAL5_PINNED.get(key)
        if name == its and repo.lower() == (pinned[0] if pinned else M.MISTRAL5_REPO).lower() and \
                (not pinned or first["size"] == pinned[2]):
            return "mistral5", key, {f["path"].rsplit("/", 1)[-1]: [f["size"], f["sha256"]] for f in files}, {}
    return None


def verdict(c: dict, *, repo: str | None = None, quant: str | None = None, path: str | None = None,
            files: dict | None = None, gated: bool = False, unsloth_listed: bool = False, images: bool = False,
            listed: tuple | None = None) -> dict:
    """The answer for one file: what it is, its size, the family that sets it up and the key the setup takes
    (--add-model's: ORG/NAME:QUANT, or the file's path), the problems and warnings.  listed: (family, the setup's key)
    of a file the setup lists itself ("listed": that key)."""
    if listed:
        unsloth_listed = listed not in Q.NOT_TESTED
        r = {"family": listed[0], "untested": False, "ok": True, "problems": [], "warnings": [], "notes": [LISTED_NOTE]}
    else:
        r = route(c, len(files or {}) or 1)
    gb = round(sum(v[0] for v in (files or {}).values()) / 1e9, 1) if files else None
    w = list(r["warnings"])
    if not unsloth_listed:
        w.insert(0, NOT_MEASURED)
    fam = r["family"]
    if fam == "llama" and images:
        r["notes"] = [LLAMA_IMAGES if n == LLAMA_LIMITS else n for n in r["notes"]]
    draft = drafter_gb(c, path) if fam == "moe" and r["ok"] else 0.0
    if draft:
        r["notes"] = [*r["notes"], MTP_WITH_IT.format(draft)]
    return {"kind": "file", "ok": r["ok"], "family": fam, "untested": r["untested"],
            "engine": ENGINE_SHOWN.get(fam), "name": shown_name(fam, c, repo, path), "listed": listed[1] if listed else None,
            "file_name": model_name(c, repo, path), "architecture": c.get("architecture"),
            "repo": repo, "quant": quant, "path": path, "source": f"{repo}:{quant}" if repo else path,
            "size_gb": gb, "drafter_gb": draft, "files": len(files or {}) or 1, "experts_gib": c.get("experts_gib"),
            "context_trained": c.get("context_trained"), "types": sorted(c.get("types") or {}),
            "gated": gated, "need_token": bool(gated and not hf_quant.token()),
            "problems": r["problems"], "warnings": w if r["ok"] else [], "notes": r["notes"] if r["ok"] else []}


def lost_text(lost: list, files: int) -> str:
    """What a split model says when some of its `files` files are not beside the others."""
    what = f"{lost[0]} is" if len(lost) == 1 else f"{len(lost)} of its {files} files are"
    return f"{what} missing, so put {'it' if len(lost) == 1 else 'them'} in the same folder or download the model again"


def look_file(p: Path) -> dict:
    """verdict() for a GGUF on this PC, any of its shards: a file cut short, or one that is not a model, does not run.
    ValueError when it is not there or is not a GGUF."""
    if not p.is_file():
        raise ValueError(f"No such file: {p}")
    first = Path(GI.shard_names(str(GI.named_path(p)))[0])
    lost = [Path(n).name for n in GI.shard_names(str(first)) if not Path(n).is_file()]
    if lost:
        raise ValueError(f"{lost_text(lost, len(GI.shard_names(str(first))))}.")
    try:
        c = hf_quant.check_local(first)
    except SystemExit as e:
        raise ValueError(str(e)) from None
    except Exception as e:  # noqa: BLE001 - not a GGUF: its header breaks the reader anywhere
        raise ValueError(f"{first.name} is not a GGUF file Mantissa can read ({e})") from None
    shards = [Path(n) for n in GI.shard_names(str(first))]
    files = {s.name: [s.stat().st_size, None] for s in shards if s.exists()}
    images = not c["not_a_model"] and hf_quant.projector_beside(first, c["metadata"]) is not None
    v = verdict(c, path=str(first), files=files, unsloth_listed=False, images=images,
                listed=None if c["not_a_model"] else listed_file(c["architecture"], first))
    cut = [f"{'it' if len(shards) == 1 else name} is incomplete, {have / 1e9:.1f} GB of {whole / 1e9:.1f}"
           for name, have, whole in c["short"]]
    if c["not_a_model"]:
        v.update(ok=False, problems=c["problems"], warnings=[], notes=[], name=first.name, file_name=first.name)
    elif cut:
        v.update(ok=False, problems=([] if v["ok"] else v["problems"]) + cut, warnings=[], notes=[])
    return dict(v, not_a_model=c["not_a_model"])


def beside_a_model(rel: str) -> bool:
    """Whether a file's name, or its folder's, says it goes with a model and is not one (hf_quant.quant_of's rule): an
    image encoder, a drafter, an importance matrix.  rel: its path in the folder looked in."""
    *folders, name = rel.replace("\\", "/").lower().split("/")
    return "mmproj" in name or name.startswith(hf_quant.NOT_A_QUANT) or bool({*hf_quant.DRAFTER_FOLDERS} & set(folders))


def folder(p: Path) -> dict:
    """The models in a folder of this PC and the folders in it (or `p` itself, a GGUF), as a repository's files are
    listed: {"kind": "folder", "path", "partial" (it holds more than was looked at), "files": [{"name", "where" (its
    folder in this one), "path" (the first shard: what look() takes), "size_gb", "files", "ok" (None: its header not
    read yet), "family", "engine", "problems"}]}, those that run first.  Only headers are read.  ValueError when no
    model is in it."""
    end = [1.0]
    found = [(p, p.stat().st_size)] if p.is_file() else MI.scan(
        [p], lambda name, size: name.lower().endswith(".gguf"), budget=FOLDER_SCAN_S, depth=FOLDER_DEPTH,
        progress=lambda folders, where, done: end.__setitem__(0, done), away=())
    base = p.parent if p.is_file() else p
    groups, seen, others = {}, set(), 0
    for f, size in sorted(found, key=lambda x: str(x[0]).lower()):
        if beside_a_model(str(f.relative_to(base))):
            others += 1
            continue
        groups.setdefault(GI.shard_names(str(f))[0], {})[f.name] = size
    rows, started = [], time.monotonic()
    for first, sizes in groups.items():
        path = Path(first)
        whole = [Path(n) for n in GI.shard_names(first)]
        lost = [s.name for s in whole if not s.is_file()]
        if not lost:
            st = path.stat()                           # (one file under two names: listed once)
            same = (st.st_dev, st.st_ino) if st.st_ino else first
            if same in seen:
                continue
            seen.add(same)
        if len(rows) >= FOLDER_MODELS:
            end[0] = 0.0
            break
        where = path.parent.relative_to(base).as_posix()
        row = {"name": re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", path.name, flags=re.IGNORECASE),
               "where": "" if where == "." else where, "path": first, "files": len(whole),
               "size_gb": round(sum(s.stat().st_size for s in whole if s.is_file()) / 1e9, 1),
               "ok": None, "family": None, "engine": None, "problems": []}
        if lost:
            row.update(ok=False, problems=[lost_text(lost, len(whole))])
        elif time.monotonic() - started < FOLDER_READ_S:
            try:
                v = look_file(path)
            except (ValueError, OSError):
                row.update(ok=False, problems=["it is damaged, or not a GGUF Mantissa can read"])
            else:
                if v["not_a_model"]:
                    others += 1
                    continue
                row.update({k: v[k] for k in ("ok", "family", "engine", "problems")})
        rows.append(row)
    if not rows:
        raise ValueError(f"No model in {p}, only files that go with one." if others else f"No GGUF file in {p}.")
    rows.sort(key=lambda r: r["ok"] is False)          # (each half stays in its names' order)
    return {"kind": "folder", "path": str(p), "partial": end[0] < 1.0, "files": rows}


def look(text: str, quant: str | None = None, opener=None, folders: bool = True) -> dict:
    """The answer for what was typed: a repository without a quant -> {"kind": "repo", "repo", "gated", "quants":
    [{"quant", "size_gb", "files"}] smallest first}; a folder -> folder() (folders=False: refused, asked from another
    device); one file -> verdict().  ValueError for what is not a model's address, a GGUF or a folder with one; OSError
    when Hugging Face or the disk cannot be read."""
    src = parse(text)
    if src["kind"] in ("file", "folder"):
        p = Path(src["path"])
        if not folders and (src["kind"] == "folder" or p.is_dir()):
            raise ValueError(FOLDER_HERE)
        try:
            if p.is_dir():
                return folder(p)
            if src["kind"] == "folder":
                raise ValueError(f"{p.name} is not a .gguf file." if p.is_file() else f"No such folder: {p}")
            return look_file(p)
        except OSError:                                # (never taken for Hugging Face not answering)
            raise ValueError(f"{p} can't be read.") from None
    repo, quant = src["repo"], quant or src["quant"]
    try:
        sha = hf_quant.commit(repo, "main", opener)
        gated = hf_quant.gated(repo, opener)
        tree = hf_quant.tree(repo, sha, opener)
        by = hf_quant.quants(tree, repo)
    except SystemExit as e:
        raise ValueError(str(e)) from None
    except OSError as e:
        raise answered(e, repo, f"{repo} was not found on Hugging Face.") from None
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
    family, key, files, away = listed_repo(repo, fs) or (None, None, {f["path"].rsplit("/", 1)[-1]: [f["size"], f["sha256"]]
                                                                      for f in fs}, {})
    lost = [n for n in GI.shard_names(fs[0]["path"].rsplit("/", 1)[-1]) if n not in files]
    if lost:
        raise ValueError(f"{repo} doesn't have the whole {hit}: {lost[0]} is missing.")
    try:
        c = hf_quant.check(repo, sha, fs[0]["path"], redirected(away, opener))
    except SystemExit as e:
        raise ValueError(str(e)) from None
    except OSError as e:
        raise answered(e, repo, f"{repo} doesn't have the whole {hit}, so pick another quant.") from None
    return verdict(c, repo=repo, quant=hit, files=files, gated=gated, images=bool(hf_quant.projector(tree, fs[0]["path"])),
                   unsloth_listed=repo.lower().startswith("unsloth/") and FAMILY_OF_ARCH.get(c.get("architecture"))
                   is not None, listed=(family, key) if key else None)


def answered(e: OSError, repo: str, gone: str) -> Exception:
    """The error to raise for a request to Hugging Face that failed: a ValueError saying what it answered (gone: for a
    404), or `e` itself when it didn't answer at all (no connection: the pages say so)."""
    code = getattr(e, "code", None)
    if code in (401, 403) and getattr(e, "token_refused", False):
        return ValueError(f"{repo} is gated, private or not there, and Hugging Face refused your token: "
                          "set a new HF_TOKEN.")
    if code in (401, 403):
        return ValueError(f"{repo} is gated or private: accept its terms on Hugging Face and set HF_TOKEN.")
    if code == 404:
        return ValueError(gone)
    if code == 429:
        return ValueError("Hugging Face is busy. Try again in a minute.")
    return ValueError(f"Hugging Face answered with error {code}. Try again later.") if code else e


def redirected(away: dict, opener=None):
    """The opener that reads a file its repository doesn't have where the setup's list says it is: {its name: address}."""
    if not away:
        return opener

    def f(req):
        url = away.get(req.full_url.rsplit("/", 1)[-1])
        if url:
            req = urllib.request.Request(url, headers=dict(req.header_items()))
        return (opener or hf_quant.urlopen)(req)
    return f


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="ORG/NAME, ORG/NAME:QUANT, a Hugging Face address, a .gguf file, or a folder of them")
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
