"""serve/models.py - the web app's Models page: the run configs the setup wrote (mantissa-<model>.json beside mantissa.py), what
each one runs with, the engine settings the page changes in them, and a model deleted (delete_plan, delete).

A config's settings, as the page shows them (None: the engine's own default, or "auto"):
  both:      context, images, gpus, env
  Qwen (the `mantissa` engine; its server always loads the MTP drafter - "none" is --mtp-max-t 1): reserve_mib,
             draft ("auto" | "dflash2" | "mtp" | "none"), expert_cache, prefill, kv ("fp16" | "int8" | "k8v4" | "q4_0" | "nvfp4"), ram_gb (the
             experts' RAM tier, MANTISSA_EXPERT_RAM_GB), low_memory (True: the experts give RAM back to the PC when it
             runs short, MANTISSA_SPILL=1)
  Inkling (mantissa-ik2: it stops at a flag it does not know - only its own are written): parallel, cache_gb,
             prefill_chunk, cpu_threads
  Gemma 4 (mantissa-gemma4, the same: only its own): cache_gb, prefill_chunk, cpu_threads
  Mistral 5 Nano (mantissa-nemochonk, the same): cpu_threads; its other settings through env
  a model on llama.cpp: llama_settings.KEYS (tools/)
A model with an engine of its own can run on llama.cpp instead (tools/engine_choice.py): the settings are then those of
llama.cpp, and its own engine's wait as they are.
apply() writes them back into the config's "args", "env", "gpu" and "vision" - its other keys as they are."""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import engine_choice  # noqa: E402  (tools/) a model on its own engine or on llama.cpp
import llama_settings  # noqa: E402  (tools/) llama.cpp's settings, as its arguments
import llamacpp  # noqa: E402  (tools/) llama.cpp's release
import mantissa_names  # noqa: E402  (tools/) a setting under either of its names
import mantissa_quants  # noqa: E402  (tools/) the quants' names users see, and each config's family

SWITCH_FILE = ".mantissa-switch.json"           # the server's note to mantissa.py: start this config next (a switch)
DELETE_FILE = ".mantissa-delete.json"           # ... and to the next server: delete this config (it was the one running)
CONTEXTS = [8192, 32768, 65536, 131072]       # the setup's choices (a config's own size is offered too)
QWEN_CONTEXTS = [32768, 65536, 131072, 262144, 524288, 1048576]   # ... and Qwen's (mantissa.py's QWEN4_CONTEXTS)
QWEN_TRAINED_CONTEXT = 1048576  # Qwen4-35B-A3B's own context (its card: 1M natively); its pack does not say
CONTEXT_MIN = 4096          # the dashboard's Context size: the smallest it offers ...
CONTEXT_FALLBACK_MAX = 262144   # ... and the largest when the model file does not say what it was trained for
CONTEXT_TESTED = {}      # the largest context offered without an "untested" warning, by engine (others: the default)
CONTEXT_TESTED_DEFAULT = 262144
QWEN_KV = ("fp16", "int8", "k8v4", "q4_0", "nvfp4")               # the Qwen path's --kv
OTHER_QUANTS = {}   # files the setup's quant list (tools/mantissa_quants.py) does not name, by their config's installer key
ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# variables that change which code the engine's process loads or runs (a library preloaded, the program search path):
# never set or changed from the page - with remote access on, the page is a network client; a config's own are kept
SECRET = re.compile(r"key|token|secret|password", re.I)   # (the server's report: the same names left out)
MASK = "***"
ENV_LOADER = re.compile(r"^(?:LD_\w*|DYLD_\w*|PYTHON\w*|PATH|PATHEXT|BASH_ENV|ENV|IFS|COMSPEC|SYSTEMROOT)$", re.I)
QWEN_KEYS = ("context", "images", "gpus", "reserve_mib", "env", "draft", "expert_cache", "prefill", "kv", "ram_gb", "low_memory")
IK2_KEYS = ("context", "images", "gpus", "env", "parallel", "cache_gb", "prefill_chunk", "cpu_threads")
# Gemma 4 (mantissa-gemma4: one GPU, one answer at a time, text only; it stops at a flag it does not know): its expert
# cache (--cache-gb), prompt chunk (--chunk) and CPU lane's threads (--cpu-threads: 0 none, empty the engine's own)
GEMMA4_KEYS = ("context", "images", "gpus", "env", "cache_gb", "prefill_chunk", "cpu_threads", "draft")
LLAMA_KEYS = ("context", "images", "gpus", "env", *llama_settings.KEYS)   # (images: its "vision" is the mmproj alone, llama.cpp runs it)
MISTRAL5_KEYS = ("context", "images", "gpus", "env", "draft", "cpu_threads")   # (mantissa-nemochonk: the others through env)


# ------------------------------------------------------------------ the engine's arguments
def llama_args(cfg: dict) -> list:
    """What llama.cpp starts with: the config's arguments, its drafting and the model's image encoder, when it is here."""
    cfg = engine_choice.running(cfg)
    mm = str((cfg.get("vision") or {}).get("mmproj") or "")
    args, drafting = engine_choice.split_drafting(cfg)
    return args + drafting + (["--mmproj", mm] if mm and Path(mm).is_file() else [])


def flag(args: list, name: str, default=None):
    """The value after `name` in the arguments, else `default`."""
    args = [str(a) for a in args]
    return args[args.index(name) + 1] if name in args[:-1] else default


def set_flag(args: list, name: str, value) -> list:
    """The arguments with `name value` (replaced where it was, else added at the end)."""
    out = [str(a) for a in args]
    if name in out[:-1]:
        out[out.index(name) + 1] = str(value)
    else:
        out += [name, str(value)]
    return out


def drop_flag(args: list, name: str) -> list:
    out, i, args = [], 0, [str(a) for a in args]
    while i < len(args):
        if args[i] == name and i + 1 < len(args):
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out


def _int(v, default=None):
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return default


def _float(v, default=None):
    try:
        f = float(str(v).strip())
    except (TypeError, ValueError):
        return default
    return f if f == f else default                    # (not NaN)


def family(cfg: dict) -> str:
    """"qwen", "ik2", "gemma4", "moe", "mistral5" or "llama" (mantissa_quants.family_of, as mantissa.py and the server read it):
    what the model is set up as, also while llama.cpp runs it in its engine's place (engine)."""
    return mantissa_quants.family_of(cfg)


def engine(cfg: dict) -> str:
    """The family whose engine runs a config, for its engine settings: "moe" (another mixture-of-experts model) runs
    on Gemma 4's mantissa-gemma4, "llama" also where llama.cpp was picked in place of the model's own engine."""
    if engine_choice.on_llama(cfg):
        return "llama"
    return mantissa_quants.engine_family(family(cfg))


def gpus_of(cfg: dict) -> list:
    g = cfg.get("gpu")
    if isinstance(g, list):
        return [int(x) for x in g if str(x).strip().isdigit()]
    if isinstance(g, int):
        return [g]
    if isinstance(g, str):
        return [int(x) for x in g.split(",") if x.strip().isdigit()]
    return []


def is_qwen4(cfg: dict) -> bool:
    """A Qwen4-35B-A3B config (any of its quants): the model mantissa_quants' KV sizes are for."""
    inst = cfg.get("installer") or {}
    if family(cfg) != "qwen":
        return False
    if cfg.get("model_name"):                          # (another model of the Qwen4 engine: its own name)
        return str(cfg["model_name"]).startswith("qwen4-")
    return str(inst.get("qwen_quant") or "").startswith("qwen4-")


def kv_for_context(cfg: dict, args: list, ctx: int, gpus: list | None = None) -> list:
    """`args` with Qwen4's KV placement for an `ctx`-token context, as a setup at that size places it
    (mantissa_quants.qwen4_kv_window): all in VRAM (--kv-streaming off) while it fits, else the latest cells in VRAM
    and the rest streamed from pinned RAM (--kv-resident), so the expert cache keeps its VRAM.  The KV format stays the
    one chosen.  Unchanged for another model, a layer split (KV streaming runs on one GPU), --kv k8v4 (not streamed)
    and a GPU whose VRAM nvidia-smi does not give.  gpus: machine_gpus()'s list (asked when None)."""
    args = [str(a) for a in args]
    sel = gpus_of(cfg) or [0]
    kv = flag(args, "--kv", "fp16")
    if engine_choice.on_llama(cfg) or not is_qwen4(cfg) or len(set(sel)) > 1 or kv == "k8v4":
        return args
    vram = next((g.get("vram_gb") for g in (machine_gpus() if gpus is None else gpus) if g.get("index") == sel[0]), None)
    if not vram:
        return args
    window = mantissa_quants.qwen4_kv_window(kv, int(ctx), float(vram))
    args = drop_flag(args, "--kv-resident")
    if window:
        return drop_flag(args, "--kv-streaming") + ["--kv-resident", str(window)]
    return set_flag(args, "--kv-streaming", "off")


def pack_of(cfg: dict) -> Path | None:
    """The folder a config's model is in: Qwen's --pack, Inkling's and Gemma 4's --model GGUF's folder."""
    args = cfg.get("args") or []
    p = flag(args, "--pack")
    if p:
        return Path(p)
    m = flag(args, "--model")
    return Path(m).parent if m else None


# ------------------------------------------------------------------ the context a model was trained for
def trained_context(model_dir) -> int | None:
    """The context the model was trained for (`<arch>.context_length` in its first GGUF's header): the top of the
    dashboard's Context size.  None when there is no readable GGUF."""
    try:
        from gguf_reader import GGUFFile                # (tools/, on the path above)
        shards = sorted(Path(model_dir).glob("*-00001-of-*.gguf")) or sorted(Path(model_dir).glob("*.gguf"))
        if not shards:
            return None
        md = GGUFFile(shards[0]).metadata
        n = md.get(f"{md.get('general.architecture', '')}.context_length")
        return int(n) if isinstance(n, int) and n > 0 else None
    except Exception:  # noqa: BLE001 - a header it can't read: the fallback range
        return None


_trained: dict = {}


def trained_context_of(cfg: dict) -> int | None:
    """A config's model's trained context, as the server reads it when it runs that config (Inkling: its GGUF's header
    beside --model; Qwen4-35B-A3B's, QWEN_TRAINED_CONTEXT: its pack does not say; another model of the Qwen4 engine:
    its GGUF's header beside --native); kept once found (a header read is not free)."""
    qwen = family(cfg) == "qwen"
    if qwen and is_qwen4(cfg):
        return QWEN_TRAINED_CONTEXT
    m = flag(cfg.get("args") or [], "--native" if qwen else "--model")
    if not m or not (qwen or engine(cfg) in ("ik2", "gemma4", "llama")):
        return None
    key, read_it = ("gguf", str(Path(m).resolve().parent)), trained_context
    if key not in _trained:
        n = read_it(key[1])
        if n is None:
            return None                                 # (not kept: the files may still be on their way)
        _trained[key] = n
    return _trained[key]


def context_range(trained: int | None, current: int, engine_kind: str = "") -> dict:
    """The dashboard's Context size slider for one model (Settings > Model for the running one, the Models page's
    Engine settings for each): CONTEXT_MIN up to what the model was trained for (else CONTEXT_FALLBACK_MAX), never
    below the size it has now; `tested`: past it the page says the size is untested on this engine."""
    return {"min": CONTEXT_MIN, "max": max(trained or CONTEXT_FALLBACK_MAX, int(current or 0)), "trained": trained,
            "tested": CONTEXT_TESTED.get(engine_kind, CONTEXT_TESTED_DEFAULT)}


# ------------------------------------------------------------------ what a config can be switched to
# DFlash 2 (the engine's --dflash2 DIR: a block drafter that drafts in place of the MTP, its head scoring the MTP's
# draft vocabulary): its flags, kept together; while Drafting is MTP or off they wait in the config's "dflash2_off".
# Drafting "auto" keeps both drafters loaded (--draft-switch): each round drafts with the one that is paying on the text
# being written - the MTP on prose, chat and code, DFlash 2 on structured output (JSON, tables, lists).
DFLASH2_FLAGS = ("--dflash2", "--dflash2-vocab", "--dflash2-t", "--dflash2-weights", "--dflash2-tap")
DRAFT_SWITCH = "--draft-switch"


def dflash2_args(args: list) -> list:
    """The DFlash 2 flags in `args`, with their values."""
    out = []
    for f in DFLASH2_FLAGS:
        v = flag(args, f)
        if v is not None:
            out += [f, str(v)]
    return out


def dflash2_paths(cfg: dict) -> list:
    """DFlash 2's drafter folder (and its vocabulary file) the config names, on or switched off."""
    on, off = cfg.get("args") or [], cfg.get("dflash2_off") or []
    return [v for a in (on, off) for v in (flag(a, "--dflash2"), flag(a, "--dflash2-vocab")) if isinstance(v, str) and v]


def qwen_dflash2(cfg: dict) -> Path | None:
    """The DFlash 2 drafter folder the config drafts with or keeps switched off, when it is on this PC."""
    for a in (cfg.get("args") or [], cfg.get("dflash2_off") or []):
        d = flag(a, "--dflash2")
        if d and Path(d).is_dir():
            return Path(d)
    return None


def qwen_mtp(cfg: dict) -> Path | None:
    """Qwen's MTP drafter: the one the config drafts with, else the one its setup built in the pack (<pack>/mtp,
    tools/mtp_from_gguf.py), or None."""
    p = flag(cfg.get("args") or [], "--mtp")
    pack = pack_of(cfg)
    for d in ([Path(p)] if p else []) + ([pack / "mtp"] if pack else []):
        if (d / "dense.txt").is_file():
            return d
    return None


def choices(cfg: dict) -> dict:
    """What this config can be set to beyond what it is: a drafter and an image encoder that exist on this PC."""
    return _choices(engine_choice.running(cfg))


def engines(cfg: dict) -> dict | None:
    """The engines this config can run on, for the page's Engine: {"mantissa" and "llama": {"why" (why it can't, None: it
    can), "draft" (its drafters), "now" (how it is set there: {"draft", "images"})}}.  None: llama.cpp only."""
    if engine_choice.only_llama(cfg):
        return None
    mine = cfg.get(engine_choice.KEY)
    own = {k: v for k, v in cfg.items() if k != engine_choice.KEY}
    s, why = settings_of(own), engine_choice.why_not(cfg)
    drafts = None if why else engine_choice.drafts_with(engine_choice.running(cfg))
    there = {"draft": drafts or "none", "images": s["images"]}
    if isinstance(mine, dict):
        there = {"draft": llama_settings.read(mine.get("args"), drafts)["draft"], "images": bool(mine.get("images"))}
    return {"mantissa": {"why": None, "draft": _choices(own)["draft"], "now": {"draft": s.get("draft"), "images": s["images"]}},
            "llama": {"why": why, "draft": [drafts, "none"] if drafts else [], "now": there}}


def own_mtp(cfg: dict) -> bool | None:
    """Whether a model on mantissa-gemma4 drafts with an MTP block that is a layer of the model (GLM-4.7-Flash, DeepSeek V3):
    its GGUF's, which the engine takes by itself, or an MTP-only GGUF's (--mtp-nextn FILE).  None: it has none."""
    args = cfg.get("args") or []
    if engine(cfg) != "gemma4" or flag(args, "--mtp") or cfg.get("mtp_off"):
        return None
    v = flag(args, "--mtp-nextn")
    if v not in (None, "0", "1"):
        return True
    if not cfg.get("mtp_nextn_off") and not (engine_choice.header(cfg) or {}).get("mtp"):
        return None
    return v != "0"


_layers: dict = {}


def mtp_to_get(cfg: dict) -> dict | None:
    """The MTP layer a model on the MoE engine can still be given, where its GGUF has none (tools/moe_mtp.py): {"gb",
    "here" (its file is beside the model: nothing to download)}, or None."""
    gguf = flag(cfg.get("args") or [], "--model")
    if family(cfg) != "moe" or not gguf or own_mtp(cfg) is not None:
        return None
    try:
        st = Path(gguf).stat()
        key = (gguf, st.st_size, st.st_mtime_ns)
        if key not in _layers:
            import moe_mtp
            _layers[key] = moe_mtp.look(Path(gguf))
        m = _layers[key]
        if m is None:
            return None
        import moe_mtp
        f, there = moe_mtp.beside(m, Path(gguf).parent, model_folder(cfg) or Path(gguf).parent), moe_mtp.published(m)
        gb = f.stat().st_size / 1e9 if f else there["download_gb"] if there else None
        return None if gb is None else {"gb": gb, "here": f is not None}
    except Exception:  # noqa: BLE001 - a nicety: the model is shown without a drafter
        return None


def _choices(cfg: dict) -> dict:
    if family(cfg) == "llama":
        images = bool(cfg.get("vision") or cfg.get("vision_off"))
        drafts = engine_choice.drafts_with(cfg)
        return {"draft": [drafts, "none"] if drafts else [], "images": images, "text_only": not images,
                "experts": bool((engine_choice.header(cfg) or {}).get("experts"))}
    if family(cfg) == "qwen":                          # (images: the setup's mantissa-vision entry, on or kept off)
        df, mtp = qwen_dflash2(cfg) is not None, qwen_mtp(cfg) is not None
        return {"draft": (["auto"] if df and mtp else []) + (["dflash2"] if df else []) +
                         (["mtp", "none"] if mtp else ["none"]),
                "images": bool(cfg.get("vision") or cfg.get("vision_off"))}
    if engine(cfg) in ("gemma4", "mistral5"):          # (its MTP drafter: --mtp, or kept off in "mtp_off")
        mtp = bool(flag(cfg.get("args") or [], "--mtp") or cfg.get("mtp_off") or own_mtp(cfg) is not None)
        return {"draft": ["mtp", "none"] if mtp else [], "images": bool(cfg.get("vision") or cfg.get("vision_off"))}
    # Inkling: mantissa-ik2's --draft is Inkling-2-Mini's drafter, given by hand (not offered); images: the vision entry
    return {"draft": [], "images": bool(cfg.get("vision") or cfg.get("vision_off"))}


# ------------------------------------------------------------------ settings <-> the config
def settings_of(cfg: dict) -> dict:
    cfg = engine_choice.running(cfg)
    args = cfg.get("args") or []
    env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
    out = {"context": _int(flag(args, "--max-context"), 32768), "gpus": gpus_of(cfg), "env": env}
    if family(cfg) == "qwen":
        ec, pf = flag(args, "--expert-cache", "auto"), flag(args, "--prefill", "auto")
        ram = mantissa_names.lookup(env, "MANTISSA_EXPERT_RAM_GB")
        out.update(images=bool(cfg.get("vision")), reserve_mib=_int(flag(args, "--vram-reserve-mib")),
                   draft="none" if flag(args, "--mtp-max-t") == "1" else
                   "auto" if DRAFT_SWITCH in args and flag(args, "--dflash2") else
                   "dflash2" if flag(args, "--dflash2") else "mtp" if flag(args, "--mtp") else "none",
                   expert_cache=None if ec == "auto" else _int(ec), prefill=None if pf == "auto" else _int(pf),
                   kv=flag(args, "--kv", "fp16"), ram_gb=_int(ram),
                   low_memory=str(mantissa_names.lookup(env, "MANTISSA_SPILL") or "0").strip() not in ("", "0"))
        return out
    if engine(cfg) == "llama":
        out.update(images=bool(cfg.get("vision")), **llama_settings.read(args, engine_choice.drafts_with(cfg)))
        return out
    if engine(cfg) == "mistral5":                       # (mantissa-nemochonk: its other settings are its env's)
        out.update(images=bool(cfg.get("vision")), draft="mtp" if flag(args, "--mtp") else "none",
                   cpu_threads=_int(flag(args, "--cpu-threads")))
        return out
    if engine(cfg) == "gemma4":                         # (mantissa-gemma4's own defaults where the config names none)
        out.update(images=bool(cfg.get("vision")), cache_gb=_float(flag(args, "--cache-gb")),
                   prefill_chunk=_int(flag(args, "--chunk")), cpu_threads=_int(flag(args, "--cpu-threads")),
                   draft="mtp" if flag(args, "--mtp") or own_mtp(cfg) else "none")
        return out
    # (mantissa-ik2's own defaults where the config names none: its expert cache and prompt chunk from the free memory)
    out.update(images=bool(cfg.get("vision")), parallel=_int(flag(args, "--parallel"), 1),
               cache_gb=_float(flag(args, "--cache-gb")), prefill_chunk=_int(flag(args, "--chunk")),
               cpu_threads=_int(flag(args, "--threads")))
    return out


def _num(s: dict, key: str, lo: int, hi: int, what: str, none_ok: bool = True):
    v = s.get(key)
    if v is None or v == "":
        if none_ok:
            return None
        raise ValueError(f"{what}: a number is needed")
    if isinstance(v, bool) or _int(v) is None:
        raise ValueError(f"{what}: a whole number, please")
    v = _int(v)
    if not lo <= v <= hi:
        raise ValueError(f"{what}: from {lo} to {hi}")
    return v


def _dec(s: dict, key: str, lo: float, hi: float, what: str):
    """A decimal setting: None where empty (the engine's own), else a number from lo to hi."""
    v = s.get(key)
    if v is None or v == "":
        return None
    if isinstance(v, bool) or _float(v) is None:
        raise ValueError(f"{what}: a number, please")
    v = _float(v)
    if not lo <= v <= hi:
        raise ValueError(f"{what}: from {lo:g} to {hi:g}")
    return v


def apply(cfg: dict, settings: dict) -> dict:
    """The config with `settings` written into it (a ValueError says what is wrong, nothing changed).  Keys left out
    keep the config's value."""
    if not isinstance(settings, dict):
        raise ValueError("the settings must be a JSON object")
    if engine_choice.on_llama(cfg):
        return engine_choice.kept(cfg, apply(engine_choice.running(cfg), settings))
    fam = engine(cfg)                                  # (another MoE model: Gemma 4's engine, its settings)
    known = QWEN_KEYS if fam == "qwen" else GEMMA4_KEYS if fam == "gemma4" else MISTRAL5_KEYS if fam == "mistral5" \
        else LLAMA_KEYS if fam == "llama" else IK2_KEYS
    unknown = sorted(set(settings) - set(known))
    if unknown:
        raise ValueError(f"not a setting of this model: {', '.join(unknown)}")
    s = {**settings_of(cfg), **settings}
    can = choices(cfg)
    out = copy.deepcopy(cfg)
    args = [str(a) for a in out.get("args") or []]
    args = set_flag(args, "--max-context", _num(s, "context", 1024, 1048576, "Context size", none_ok=False))

    gpus = s.get("gpus")
    if not isinstance(gpus, list) or not gpus or not all(isinstance(g, int) and not isinstance(g, bool) and 0 <= g < 64
                                                        for g in gpus):
        raise ValueError("GPUs: pick at least one")
    if gpus != gpus_of(cfg):
        out["gpu"] = sorted(set(gpus))

    env = s.get("env") or {}
    if not isinstance(env, dict):
        raise ValueError("Environment: name = value pairs")
    clean = {}
    for k, v in env.items():
        k = str(k).strip()
        if not k:
            continue
        if not ENV_NAME.match(k):
            raise ValueError(f"Environment: {k!r} is not a variable name (letters, digits and _)")
        if str(v) == MASK and SECRET.search(k) and k in (cfg.get("env") or {}):
            v = (cfg.get("env") or {})[k]                # (the page's mask of a secret: its value as it was)
        if ENV_LOADER.match(k) and str((cfg.get("env") or {}).get(k)) != str(v):
            raise ValueError(f"Environment: {k} changes which programs or libraries the engine loads - not from the "
                             "page (the setup's --env sets it)")
        if fam == "llama" and llama_settings.MANAGED_ENV.match(k) and str((cfg.get("env") or {}).get(k)) != str(v):
            raise ValueError(f"Environment: {k} can't be set here")
        clean[k] = str(v)
    if clean:
        out["env"] = clean
    else:
        out.pop("env", None)

    if fam == "gemma4" and len(set(gpus)) > 1:
        raise ValueError("GPUs: Gemma 4's engine runs on one GPU - pick one")
    if fam == "mistral5" and len(set(gpus)) > 1:
        raise ValueError("GPUs: Mistral 5 Nano's engine runs on one GPU - pick one")
    if fam == "gemma4" and s.get("images") and not (out.get("vision") or out.get("vision_off")):
        raise ValueError("Images: Gemma 4 was set up without its image encoder (run the setup again, without "
                         "--no-vision, with an engine that reads pictures)")
    if s.get("images") and not out.get("vision"):
        if not out.get("vision_off"):
            raise ValueError("Images: this model was set up without its image encoder (the setup adds it)")
        out["vision"] = out.pop("vision_off")
    elif not s.get("images") and out.get("vision"):
        out["vision_off"] = out.pop("vision")           # (kept, so Images can be switched on again)
    if fam == "llama":
        drafts = engine_choice.drafts_with(cfg)
        out["args"] = llama_settings.write(args, s, llama_settings.read(args, drafts), drafts, _num)
        return out
    if fam == "qwen":
        if s.get("draft") not in can["draft"]:
            raise ValueError("Drafting: this pack has no MTP drafter (the setup builds it)" if s.get("draft") == "mtp"
                             else "Drafting: this config names no DFlash 2 drafter on this PC"
                             if s.get("draft") in ("dflash2", "auto") else "Drafting: Auto, DFlash 2, MTP or none")
        if qwen_mtp(cfg) is not None:   # (loaded either way - the server needs it; "none" keeps its drafts off)
            args = set_flag(args, "--mtp", qwen_mtp(cfg))
        # the windows follow the drafter when Drafting goes to or from DFlash 2 (alone or switched): its block of 8, the
        # MTP drafter's own (8 from Qwen's updated MTP layer, 2 from the one before).  Auto: DFlash 2's 8, the MTP's rounds
        # capped at QWEN4_AUTO_MTP_SPEC (--mtp-max-t).  A --spec-min-p is what the setup wrote before the engine sized the
        # MTP's windows itself: it goes, and the windows of then with it
        block = ("dflash2", "auto")
        mtp_spec = mantissa_quants.qwen4_mtp_spec(qwen_mtp(cfg)) if qwen_mtp(cfg) is not None else None
        dated = flag(args, "--spec-min-p") is not None
        args = drop_flag(args, "--spec-min-p")
        if (dated or (settings_of(cfg)["draft"] in block) != (s["draft"] in block)) and flag(args, "--spec") is not None:
            args = set_flag(args, "--spec", mantissa_quants.QWEN4_DFLASH2_SPEC if s["draft"] in block else mtp_spec)
        args = drop_flag(args, "--mtp-max-t") if s["draft"] in ("mtp", "dflash2") else \
            set_flag(args, "--mtp-max-t", min(mtp_spec, mantissa_quants.QWEN4_AUTO_MTP_SPEC) if s["draft"] == "auto" else 1)
        args = [a for a in args if a != DRAFT_SWITCH]
        df = dflash2_args(args) or list(out.get("dflash2_off") or [])
        for f in DFLASH2_FLAGS:
            args = drop_flag(args, f)
        out.pop("dflash2_off", None)
        if s["draft"] in block:                         # (DFlash 2 drafts in place of the MTP, which stays loaded;
            args += df + ([DRAFT_SWITCH] if s["draft"] == "auto" else [])   # Auto: the two take turns)
        elif df:
            out["dflash2_off"] = df                     # (kept, so DFlash 2 can be switched on again)
        # (images: the config's "vision" - mantissa-vision with the model's mmproj - and the engine's bare --vision flag)
        args = [x for x in args if x != "--vision"] + (["--vision"] if out.get("vision") else [])
        reserve = _num(s, "reserve_mib", 0, 65536, "VRAM kept free")
        args = set_flag(args, "--vram-reserve-mib", reserve) if reserve is not None else \
            drop_flag(args, "--vram-reserve-mib")
        ec = _num(s, "expert_cache", 1, 1000000, "Expert cache")

        args = set_flag(args, "--expert-cache", "auto" if ec is None else ec)
        pf = _num(s, "prefill", 64, 65536, "Prompt chunk")
        args = set_flag(args, "--prefill", "auto" if pf is None else pf)
        kv = str(s.get("kv") or "fp16")
        if kv not in QWEN_KV:
            raise ValueError("KV cache: " + ", ".join(f.upper() for f in QWEN_KV))
        args = set_flag(args, "--kv", kv) if kv != "fp16" or "--kv" in args else args
        before = settings_of(cfg)                       # (a new size, KV format or GPU: the KV placed for it)
        if any(s.get(k) != before.get(k) for k in ("context", "kv", "gpus")):
            args = kv_for_context(out, args, _int(s.get("context")))
        ram = _num(s, "ram_gb", 0, 4096, "Experts in RAM (GB)")
        env2 = dict(out.get("env") or {})
        if ram is None:
            for name in mantissa_names.all_names("MANTISSA_EXPERT_RAM_GB"):   # (set under any of its names)
                env2.pop(name, None)
        else:
            for name in mantissa_names.all_names("MANTISSA_EXPERT_RAM_GB"):
                env2.pop(name, None)
            env2["MANTISSA_EXPERT_RAM_GB"] = str(ram)
        if "low_memory" in s:   # (a page of before sends none: settings_of keeps what the config has)
            for name in mantissa_names.all_names("MANTISSA_SPILL"):
                env2.pop(name, None)
            if s["low_memory"] is True:
                env2["MANTISSA_SPILL"] = "1"
            elif s["low_memory"] not in (False, None):
                raise ValueError("Low memory: on or off")
        if env2:
            out["env"] = env2
        else:
            out.pop("env", None)
    elif fam == "mistral5":
        v = _num(s, "cpu_threads", 1, 256, "CPU threads")   # (with 0 it has no CPU lane, and its MTP needs one)
        args = set_flag(args, "--cpu-threads", v) if v is not None else drop_flag(args, "--cpu-threads")
        args = _mtp_switch(out, args, s.get("draft") or "none", can)
    elif fam == "gemma4":
        # (mantissa-gemma4: empty, the engine's own - its expert cache from the free VRAM, its chunk, half the CPU's
        #  threads for the CPU lane)
        v = _dec(s, "cache_gb", 0, 4096, "Expert cache (GB)")
        args = set_flag(args, "--cache-gb", f"{v:g}") if v is not None else drop_flag(args, "--cache-gb")
        for key, name, lo, hi, what in (("prefill_chunk", "--chunk", 1, 65536, "Prompt chunk"),
                                        ("cpu_threads", "--cpu-threads", 0, 512, "CPU threads")):
            v = _num(s, key, lo, hi, what)
            args = set_flag(args, name, v) if v is not None else drop_flag(args, name)
        args = _mtp_switch(out, args, s.get("draft") or "none", can)
    else:
        # (mantissa-ik2: one answer at a time unless asked; its --gpus counts the cards the config picks, in their order -
        #  the server shows the engine only those; empty: the engine's own expert cache, prompt chunk and threads)
        par = _num(s, "parallel", 1, 8, "Answers at once", none_ok=False)
        if par > 1 and len(set(gpus)) > 1:
            raise ValueError("Answers at once: more than one needs a single GPU")
        args = set_flag(args, "--parallel", par) if par > 1 or "--parallel" in args else args
        if gpus != gpus_of(cfg) or "--gpus" in args:
            n = len(set(gpus))
            args = set_flag(args, "--gpus", n) if n > 1 else drop_flag(args, "--gpus")
        v = _dec(s, "cache_gb", 0, 4096, "Expert cache (GB)")
        args = set_flag(args, "--cache-gb", f"{v:g}") if v is not None else drop_flag(args, "--cache-gb")
        for key, name, lo, hi, what in (("prefill_chunk", "--chunk", 16, 65536, "Prompt chunk"),
                                        ("cpu_threads", "--threads", 1, 512, "CPU threads")):
            v = _num(s, key, lo, hi, what)
            args = set_flag(args, name, v) if v is not None else drop_flag(args, name)
    out["args"] = args
    return out


def _mtp_switch(out: dict, args: list, draft: str, can: dict) -> list:
    """Drafting MTP or off for an engine that takes --mtp FILE (Gemma 4's, Mistral 5 Nano's): off keeps the file in
    the config's "mtp_off", so it can be switched on again.  A block of the model's own (own_mtp) is --mtp-nextn's."""
    if draft not in ("mtp", "none") or (draft == "mtp" and "mtp" not in can["draft"]):
        raise ValueError("Drafting: this model was set up without its MTP drafter (the setup downloads it)"
                         if draft == "mtp" else "Drafting: MTP or off")
    own = own_mtp(out | {"args": args})
    if own is not None:
        if draft == "none" and own:
            if (file := flag(args, "--mtp-nextn")) not in (None, "1"):
                out["mtp_nextn_off"] = file
            args = set_flag(args, "--mtp-nextn", "0")
        elif draft == "mtp" and not own:
            file = out.pop("mtp_nextn_off", None)
            args = set_flag(args, "--mtp-nextn", file) if file else drop_flag(args, "--mtp-nextn")
        return args
    if draft == "mtp" and not flag(args, "--mtp"):
        args = set_flag(args, "--mtp", out.pop("mtp_off"))
    elif draft == "none" and flag(args, "--mtp"):
        out["mtp_off"] = flag(args, "--mtp")          # (kept, so Drafting can be switched on again)
        args = drop_flag(args, "--mtp")
    return args


def shown_env(env: dict | None) -> dict:
    """A config's environment as the page gets it: a secret's value (a name with key, token, secret or password in it,
    as the server's report leaves them out) masked - a save that sends the mask back keeps the config's value."""
    return {str(k): (MASK if SECRET.search(str(k)) and str(v) else str(v)) for k, v in (env or {}).items()}


def shown_settings(cfg: dict) -> dict:
    return {**settings_of(cfg), "env": shown_env(engine_choice.running(cfg).get("env"))}


def command(cfg: dict) -> dict:
    """What the config runs: the engine, its arguments and its environment (the page's preview, secrets masked)."""
    if engine(cfg) == "llama":
        args = ["--ctx-size" if a == "--max-context" else a for a in llama_args(cfg)]
        return {"exe": llamacpp.exe_name(), "args": args, "env": shown_env(engine_choice.running(cfg).get("env"))}
    return {"exe": Path(str(cfg.get("exe") or "mantissa")).name, "args": [str(a) for a in cfg.get("args") or []],
            "env": shown_env(cfg.get("env"))}


# ------------------------------------------------------------------ the list
def config_paths(root: Path) -> list:
    """The installed models' configs, the most recently used first (mantissa.py's configs())."""
    try:
        found = mantissa_names.config_files(root)
        return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []


def read(path: Path) -> dict:
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


def write(path: Path, cfg: dict):
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def model_folder(cfg: dict) -> Path | None:
    """The folder a config's model files are in: the one Qwen's pack is in, Inkling's --model GGUF's own."""
    pack = pack_of(cfg)
    return pack.parent if pack is not None and flag(cfg.get("args") or [], "--pack") else pack


def folder_size(cfg: dict) -> int | None:
    """The model's files: its folder's (the GGUF shards beside the pack) and the pack's, one level each; a --model GGUF's
    own parts, drafter and image encoder, never the rest of the folder it sits in (Downloads, beside other models)."""
    folder, pack = model_folder(cfg), pack_of(cfg)
    if folder is None:
        return None
    gguf = flag(cfg.get("args") or [], "--model") if not flag(cfg.get("args") or [], "--pack") else None
    if gguf:
        files = gguf_parts(Path(gguf)) + [p for p in (drafter_of(cfg), *vision_files(cfg)) if p is not None]
        return sum(_size(p) for p in dict.fromkeys(files)) or None
    total = 0
    for d in dict.fromkeys((folder, pack)):
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.is_file(follow_symlinks=False):
                        total += e.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return total or None


def parts(cfg: dict) -> dict:
    """What the files a config runs from weigh, by the part of the model they are (bytes; None: it has none, on or
    switched off) - what the page adds up as a quant, a drafter and images are picked: "model" (its GGUF; Qwen's folder
    with the pack and the MTP drafter in it, which its engine always loads), "mtp" (a drafter in a file of its own),
    "dflash2" and "images" (the image encoder's mmproj, without the few MB of its vocabulary)."""
    args = cfg.get("args") or []
    pack, mtp = flag(args, "--pack"), drafter_of(cfg)
    first = flag(args, "--native" if pack else "--model")
    own = gguf_parts(Path(first)) if first else []
    mm = (cfg.get("vision") or cfg.get("vision_off") or {}).get("mmproj")
    images = Path(mm) if isinstance(mm, str) and mm else None
    if pack:                                           # (folder_size: the folder and the pack, one level each)
        inside, counted = qwen_mtp(cfg), (model_folder(cfg), Path(pack))
        model = (folder_size(cfg) or 0) + (_size(inside) if inside is not None else 0) - \
            (_size(images) if images is not None and images.parent in counted else 0)
    else:
        model = sum(_size(p) for p in own)
    block = next((v for v in (flag(a, "--dflash2") for a in (args, cfg.get("dflash2_off") or [])) if v), None)
    if cfg.get("drafter") and engine_choice.drafter_kind(mtp) == engine_choice.DFLASH:
        block, mtp = mtp, None
    return {"model": model or None, "mtp": _size(mtp) or None if mtp is not None else None,
            "dflash2": _size(Path(block)) or None if block else None,
            "images": _size(images) or None if images is not None else None}


def weights_id(cfg: dict) -> str | None:
    """The model files a config runs, as one string: two configs with the same one are the same quant (the page lists it
    once) - a GGUF's name and size, wherever each copy is; Qwen's folder."""
    args = cfg.get("args") or []
    if flag(args, "--pack"):
        d = _res(model_folder(cfg))
        return str(d) if d else None
    gguf = flag(args, "--model")
    return f"{Path(gguf).name}:{sum(_size(p) for p in gguf_parts(Path(gguf)))}" if gguf else None


# the engines whose MTP drafter and image encoder are files beside the model, the same ones for every quant of it (Inkling:
# the encoder alone, its drafter is given by hand)
SHARED_PARTS = ("gemma4", "mistral5", "ik2")


def with_shared_parts(cfg: dict, root: Path) -> dict:
    """`cfg` with the MTP drafter and the image encoder that another quant of the same model has on this PC, where its
    own setup left them out: kept as switched off ("mtp_off", "vision_off"), so the page can switch them on.  A config
    with both, and any other engine's: as it is."""
    if family(cfg) not in SHARED_PARTS:
        return cfg
    out = cfg
    for p in config_paths(root):
        c = read(p)
        if family(c) != family(cfg) or c.get("model_name") != cfg.get("model_name"):
            continue
        mtp, v = drafter_of(c), c.get("vision") or c.get("vision_off")
        if family(cfg) != "ik2" and not (flag(out.get("args") or [], "--mtp") or out.get("mtp_off")) \
                and mtp is not None and mtp.is_file():
            out = {**out, "mtp_off": str(mtp)}
        if not (out.get("vision") or out.get("vision_off")) and isinstance(v, dict) and Path(str(v.get("mmproj"))).is_file():
            v, gguf = dict(v), flag(out.get("args") or [], "--model")
            if gguf and v.get("model") == flag(c.get("args") or [], "--model"):
                v["model"] = gguf                      # (the encoder reads the vocabulary from the quant's own GGUF)
            out = {**out, "vision_off": v}
    return out


gguf_quant = mantissa_quants.gguf_quant


def gguf_parts(p: Path) -> list:
    """A GGUF and, for a split one, every part of it."""
    part = GGUF_PART.match(p.name)
    if not part:
        return [p]
    n = int(part.group(3))
    return [p.with_name(f"{part.group(1)}-{i:05d}-of-{part.group(3)}.gguf") for i in range(1, n + 1)]


def quant_label(cfg: dict, path: Path) -> str:
    """The files a config runs, as shown after the model's name (the setup's names, mantissa_quants); else its installer
    key, or the config's own name for one the setup did not write."""
    fam, key = family(cfg), mantissa_quants.config_key(cfg)
    what = mantissa_quants.tier(fam, key) or mantissa_quants.OTHERS.get((fam, key)) or OTHER_QUANTS.get((fam, str(key).lower()))
    if fam == "qwen" and not what and key:
        qwen_register(path.parent)
        what = mantissa_quants.OTHERS.get((fam, key))
        if not what and str(key).startswith(mantissa_quants.QWEN4_LOCAL_PREFIX):   # (a file of this PC, its manifest gone)
            inst = cfg.get("installer") or {}
            own, model = re.sub(r"^local-", "", str(inst.get("quant") or "")), str(inst.get("shown") or "")
            what = (own[len(model):] if model and own.lower().startswith(model.lower()) else own).strip("-_ ")
    if fam in ("moe", "llama"):
        what = mantissa_quants.moe_label(key)
    if not what and not key and not flag(cfg.get("args") or [], "--pack"):   # (a config written by hand: its GGUF's quant)
        what = gguf_quant(flag(cfg.get("args") or [], "--model") or "")
    src = mantissa_quants.source_of(key)
    if not what and src[0] != "unsloth":               # (a file on this PC, or of anyone else's repository: never its path)
        what = mantissa_quants.local_label(src[1]) if src[0] == "local" else mantissa_quants.source_label(key)
    return str(what or key or mantissa_names.bare_config_name(path.stem))


def missing(cfg: dict) -> str | None:
    """What keeps a config from starting (mantissa.py stops at it - a switch to it would leave no model running): None when
    its engine and pack are named and the pack is on this PC."""
    pack = pack_of(cfg)
    if not cfg.get("exe") or pack is None:
        return "its engine or pack is not set"
    if family(cfg) == "llama" and not Path(cfg["exe"]).is_file():
        return "llama.cpp is not on this PC"
    if not pack.is_dir():
        return f"its model files are not on this PC ({model_folder(cfg)})"
    return None


def shown_name(cfg: dict) -> str | None:
    """A model's own name, from the setup, where its API id does not say it all; None: the page writes it from the id."""
    return (cfg.get("installer") or {}).get("shown") if family(cfg) in ("moe", "qwen", "llama") else None


def describe(path: Path, running: str | None) -> dict:
    cfg = with_shared_parts(read(path), Path(path).parent)
    folder = model_folder(cfg)
    why = missing(cfg)
    inst = cfg.get("installer") or {}
    script = next((s.name for s in (path.with_name(f"run-{path.stem}.sh"), path.with_name(f"run-{path.stem}.bat"))
                   if s.is_file()), None)
    try:
        used = path.stat().st_mtime
    except OSError:
        used = None
    cur = shown_settings(cfg)
    rng = context_range(trained_context_of(cfg), cur.get("context"), family(cfg))
    # (what the setup wrote; a setting it did not note, a newer version's, as it is)
    setup = {**cur, **((engine_choice.running(cfg).get("installer") or {}).get("as_set_up") or {})}
    setup["env"] = shown_env(setup.get("env"))
    return {"file": path.name, "path": str(path), "model": cfg.get("model_name") or "", "family": family(cfg),
            "engine": engine_choice.engine_of(cfg), "engines": engines(cfg),
            "shown": shown_name(cfg),
            "quant": quant_label(cfg, path), "key": mantissa_quants.config_key(cfg),
            "source": src[1] if (src := mantissa_quants.source_of(mantissa_quants.config_key(cfg)))[0] == "local" else None,   # (its file, when added from this PC)
            "backend": cfg.get("backend") or "cuda", "written": inst.get("written"),
            "used": used, "running": running is not None and str(path.resolve()) == str(Path(running).resolve()),
            "port": cfg.get("port"), "script": script, "folder": str(folder) if folder else None,
            "size": folder_size(cfg), "parts": parts(cfg), "weights": weights_id(cfg), "ok": why is None, "missing": why,
            "settings": cur, "setup": setup, "choices": choices(cfg), "command": command(cfg),
            "mtp": mtp_to_get(cfg) if why is None and inst.get("written") else None,
            "contexts": [c for c in QWEN_CONTEXTS if c <= (rng["trained"] or c)] if engine(cfg) == "qwen" else CONTEXTS,
            # (the Engine settings' Context size slider: the same range as Settings > Model's for this model)
            "context_range": rng}


_gpu_cache: dict = {}


def machine_gpus(backend: str = "cuda") -> list:
    """This PC's GPUs as the setup numbers them ([{index, name, vram_gb}]), asked once a minute."""
    now = time.time()
    hit = _gpu_cache.get(backend)
    if hit and now - hit[0] < 60:
        return hit[1]
    found = []
    try:
        import setup as SU                              # (the project's setup.py: nvidia-smi)
        found = [{"index": int(g["index"]), "name": g.get("name"), "vram_gb": g.get("vram_gb")}
                 for g in SU.gpus() or []]
    except (ImportError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        found = []
    _gpu_cache[backend] = (now, found)
    return found


def listing(root: Path, running: str | None) -> dict:
    qwen_register(root)
    models = [describe(p, running) for p in config_paths(root)]
    backend = next((m["backend"] for m in models if m["running"]), models[0]["backend"] if models else "cuda")
    gpus = machine_gpus(backend)
    seen = {g["index"] for g in gpus}
    for m in models:                                   # (a GPU a config names that the PC does not list now)
        for i in m["settings"]["gpus"]:
            if i not in seen:
                seen.add(i)
                gpus.append({"index": i, "name": None, "vram_gb": None})
    return {"models": models, "gpus": sorted(gpus, key=lambda g: g["index"]), "contexts": CONTEXTS}


def own_defaults(path: Path) -> bool:
    """A switch to the config at `path` (the Models page): its model's own sampling and thinking level
    (mantissa_quants.MODEL_DEFAULTS, as the setup writes them) written into it where they differ - a config from an older
    setup, or with another model's values - the one before kept beside it (<config>.prev).  True when it changed."""
    cfg = read(path)
    if not cfg:
        return False
    sampling, effort = mantissa_quants.model_defaults(cfg)
    if cfg.get("sampling") == sampling and cfg.get("reasoning_effort") == effort:
        return False
    p = Path(path)
    p.with_name(p.name + ".prev").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    st = p.stat()
    write(p, {**cfg, "sampling": sampling, "reasoning_effort": effort})
    os.utime(p, (st.st_atime, st.st_mtime))
    return True


def _commit(path: Path, cfg: dict, new: dict) -> dict:
    """`new` written over the config at `path` (`cfg` as it was): its settings before kept beside it (<config>.prev), and
    the first time the page changes it, what the setup wrote (installer.as_set_up).  "changed": the engine's command or
    environment is not what it was - a restart is due (a Turbo marker alone is not one)."""
    a, b = engine_choice.running(new), engine_choice.running(cfg)
    changed = any(a.get(k) != b.get(k) for k in ("exe", "args", "env", "gpu", "vision", "vision_off"))
    if new == cfg:
        return {"changed": False}
    inst = engine_choice.notes(new)
    if "as_set_up" not in inst and engine_choice.engine_of(new) == engine_choice.engine_of(cfg):
        inst["as_set_up"] = settings_of(cfg)
    prev = Path(path).with_name(Path(path).name + ".prev")
    prev.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    st = Path(path).stat()
    write(path, new)
    os.utime(path, (st.st_atime, st.st_mtime))         # (its time says when it last ran: a start picks the latest)
    return {"changed": changed, "prev": prev.name}


def save(path: Path, settings: dict) -> dict:
    """The settings written into the config at `path` (its settings before kept beside it, <config>.prev, and the
    first time the page changes it, what the setup wrote: installer.as_set_up, the page's Reset)."""
    cfg = read(path)
    if not cfg:
        raise ValueError(f"{Path(path).name}: not a config Mantissa can read")
    return _commit(path, cfg, applied(path, cfg, settings))


def applied(path: Path, cfg: dict, settings: dict) -> dict:
    """The config `cfg` at `path` with `settings` written into it (apply), a drafter or an image encoder of the model's
    other quants among what they can switch on (with_shared_parts) - written into it only once they are.  Its "engine"
    (the picker's): the engine the rest is for, and the config runs on."""
    full = with_shared_parts(cfg, Path(path).parent)
    if isinstance(settings, dict) and "engine" in settings:
        full, settings = engine_choice.pick(full, settings["engine"]), {k: v for k, v in settings.items() if k != "engine"}
        new = apply(full, settings) if settings else full   # (the engine alone: its settings as they were)
    else:
        new = apply(full, settings)
    now = settings_of(new) if engine_choice.on_llama(new) else {}   # (llama.cpp takes them from where they are)
    for k, used in (("mtp_off", now.get("draft") == "mtp"), ("vision_off", now.get("images"))):
        if k not in cfg and k in full and new.get(k) == full[k] and not used:
            new.pop(k)
    return new


# ------------------------------------------------------------------ Turbo (the page's Turbo button)
# The fastest settings the engine has, for people who play with speed and run benchmarks.  What the engine needs a start
# for is written into the config (the same "settings saved, Mantissa starts again" flow); the config keeps a "turbo" note:
# what it was before, so that switching Turbo off puts every one of these back.  The request-level half (greedy
# decoding, the fastest thinking level, coding prompts) lives in the page (serve/web/turbo-core.js).
# Qwen drafts with its MTP block (the fastest it has); one answer at a time is the fastest one.
TURBO_DRAFT = {"qwen": "mtp"}


def turbo_patch(cfg: dict) -> dict:
    """The engine settings Turbo changes in `cfg` (only those that differ from what it has now), for apply()."""
    fam, cur, can = engine(cfg), settings_of(cfg), choices(cfg)
    patch = {}
    if (cur.get("parallel") or 1) > 1:
        patch["parallel"] = 1
    want = TURBO_DRAFT.get(fam)
    if want and want in can["draft"] and cur.get("draft") not in (want, "dflash2", "auto"):   # (DFlash 2: left as it is)
        patch["draft"] = want
    return patch


def turbo_on(cfg: dict) -> bool:
    return isinstance(cfg.get("turbo"), dict)


def turbo_info(cfg: dict) -> dict:
    """What the page needs: whether Turbo is on, and what switching it on would change (before -> after)."""
    cur = settings_of(cfg)
    if turbo_on(cfg):
        return {"on": True, "family": family(cfg), "since": cfg["turbo"].get("since"), "plan": {}}
    patch = turbo_patch(cfg)
    return {"on": False, "family": family(cfg),
            "plan": {k: {"from": cur.get(k), "to": v} for k, v in patch.items() if k != "env"},
            "env": {k: v for k, v in (patch.get("env") or {}).items() if cur["env"].get(k) != v}}


def turbo_enable(path: Path) -> dict:
    """Turbo on: its settings written into the config at `path`, and the note that undoes them.  "changed": the engine
    must start again."""
    cfg = read(path)
    if not cfg:
        raise ValueError(f"{Path(path).name}: not a config Mantissa can read")
    if turbo_on(cfg):
        raise ValueError("Turbo is already on")
    cur, patch = settings_of(cfg), turbo_patch(cfg)
    new = apply(cfg, patch)
    new["turbo"] = {"since": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "before": {k: cur.get(k) for k in patch},            # (the settings Turbo changed, as they were)
                    "args": list(cfg.get("args") or []), "env": cfg.get("env"),   # (and the command and environment whole)
                    "applied": {"args": list(new.get("args") or []), "env": new.get("env")}}
    return _commit(path, cfg, new)


def turbo_disable(path: Path) -> dict:
    """Turbo off: the config as it was before.  The command and environment come back whole when nothing else changed
    them since; if they were changed meanwhile (the context raised, a setting edited), only the settings Turbo changed go
    back to what they were."""
    cfg = read(path)
    if not cfg:
        raise ValueError(f"{Path(path).name}: not a config Mantissa can read")
    note = cfg.get("turbo")
    if not isinstance(note, dict):
        raise ValueError("Turbo is not on")
    applied = note.get("applied") or {}
    if list(cfg.get("args") or []) == applied.get("args") and cfg.get("env") == applied.get("env"):
        new = copy.deepcopy(cfg)
        new["args"] = list(note.get("args") or [])
        if note.get("env"):
            new["env"] = note["env"]
        else:
            new.pop("env", None)
    else:
        own = cfg if engine_choice.only_llama(cfg) else engine_choice.pick(cfg, engine_choice.OWN)   # (its engine's settings)
        new = apply(own, dict(note.get("before") or {}))
        if engine_choice.on_llama(cfg):
            new[engine_choice.KEY]["on"] = True
    new.pop("turbo", None)
    return _commit(path, cfg, new)


# ------------------------------------------------------------------ deleting a model (the page's Delete)
# Off the list: its config, its start scripts and what Mantissa keeps beside it.  With its files: what the setup downloaded
# for it and the pack Mantissa built - never a file another model here runs from (a vision tower or drafter several configs
# use, a pack built in another model's folder: they stay, and the page says so), nor one outside the models folders
# the setup downloaded into (a GGUF of your own stays, and a pack built beside it).  Its drafter goes too when no other
# model drafts with it.
GGUF_PART = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.I)


def _res(p) -> Path | None:
    try:
        return Path(p).expanduser().resolve() if p else None
    except (OSError, RuntimeError, ValueError, TypeError):
        return None


def _within(p: Path, d: Path) -> bool:
    """`p` is `d` or in it."""
    return p == d or d in p.parents


def drafter_of(cfg: dict) -> Path | None:
    """The drafter file a config drafts with outside a pack: Inkling's --draft, Gemma 4's and Mistral 5 Nano's --mtp,
    another model's --mtp-nextn (or their "mtp_off" and "mtp_nextn_off", while Drafting is off), llama.cpp's "drafter".  Qwen's
    --mtp is a folder of its pack: not this."""
    args = cfg.get("args") or []
    p = flag(args, "--draft") or cfg.get("drafter")
    if not p and not flag(args, "--pack"):
        p = flag(args, "--mtp") or cfg.get("mtp_off")
        if not p:
            own = flag(args, "--mtp-nextn")
            p = own if own not in (None, "0", "1") else cfg.get("mtp_nextn_off")
    return Path(p) if isinstance(p, str) and p else None


def vision_files(cfg: dict) -> list:
    """The image encoder: its mmproj and vocab files (on or switched off)."""
    out = []
    for key in ("vision", "vision_off"):
        v = cfg.get(key)
        if isinstance(v, dict):
            out += [Path(v[k]) for k in ("mmproj", "model") if isinstance(v.get(k), str) and v[k]]
    return out


def pack_shards(pack: Path) -> list:
    """The model files a pack indexes, in its folder: its sources.json's list, else the GGUF its native_experts.txt
    names (every part of a split one)."""
    names = []
    try:
        rec = json.loads((pack / "sources.json").read_text(encoding="utf-8")).get("files") or []
        names = [r["name"] for r in rec if isinstance(r, dict) and isinstance(r.get("name"), str)]
    except (OSError, ValueError, AttributeError):
        names = []
    if not names:
        try:
            with open(pack / "native_experts.txt", encoding="utf-8") as f:
                m = re.search(r"absolute offsets in ([^,)]+)", f.readline())
        except OSError:
            m = None
        first = Path(m.group(1).strip()).name if m else None
        part = GGUF_PART.match(first) if first else None
        names = ([f"{part.group(1)}-{i:05d}-of-{part.group(3)}.gguf" for i in range(1, int(part.group(3)) + 1)]
                 if part else [first] if first else [])
    return [pack.parent / Path(n).name for n in names]   # (by name: nothing outside the pack's folder)


def runs_from(cfg: dict) -> list:
    """Every path a config runs from: its pack and the model files in it, its drafter, image encoder and tokenizer, and
    the folder or GGUF its setup named."""
    pack = pack_of(cfg) if flag(cfg.get("args") or [], "--pack") else None
    found = ([pack] + pack_shards(pack)) if pack else []
    found += [Path(m) for m in (flag(cfg.get("args") or [], "--model"),) if m]
    inst = cfg.get("installer") or {}
    found += [Path(inst[k]) for k in ("model_dir", "gguf", "gguf_dir") if isinstance(inst.get(k), str) and inst[k]]
    found += [Path(v) for v in (drafter_of(cfg), flag(cfg.get("args") or [], "--mtp"), cfg.get("tokenizer"))
              if isinstance(v, (str, Path)) and str(v)]
    found += [Path(v) for v in dflash2_paths(cfg)]   # (DFlash 2's block drafter, also while it is switched off)
    # (the file its MTP drafter was built from - Qwen's updated MTP layer: a setup again needs it, the engine does not)
    mtp = qwen_mtp(cfg) if pack else None
    src = mantissa_quants.mtp_source(mtp).get("path") if mtp else None
    found += [Path(src)] if isinstance(src, str) and src else []
    found += vision_files(cfg)
    return [r for r in map(_res, found) if r is not None]


def file_id(p):
    """What makes two paths one file (a hard link, a link): its drive and number on it, else its resolved path; None when
    it is not there."""
    try:
        st = os.stat(p)
        return (st.st_dev, st.st_ino) if st.st_ino else _res(p)
    except (OSError, ValueError, TypeError):
        return None


def files_here(root: Path) -> set:
    """The files (file_id) of the models in the page's list: those the configs run from, and Qwen4's quants downloaded."""
    found = [p for c in config_paths(root) for p in runs_from(read(c))]
    for q in downloaded_quants(root):
        found += [Path(q["folder"]) / n for n in qwen_manifest(root, q["id"]).get("files") or {}]
    return {file_id(p) for p in found} - {None}


def _size(p: Path) -> int:
    try:
        st = os.lstat(p)
    except OSError:
        return 0
    if not stat.S_ISDIR(st.st_mode):
        return st.st_size if stat.S_ISREG(st.st_mode) else 0
    total = 0
    for dp, _, files in os.walk(p):                     # (symlinked folders: not followed)
        for n in files:
            try:
                st = os.lstat(os.path.join(dp, n))
            except OSError:
                continue
            # (a hard link another model's folder also holds frees nothing when this one goes: the data stays with the
            # last link, so it is not counted)
            total += st.st_size if stat.S_ISREG(st.st_mode) and st.st_nlink <= 1 else 0
    return total


def _linkers(roots: list, p: Path) -> list:
    """The names of `roots` ([(name, folder)]: other models' folders) under which a symbolic link points into `p`:
    deleting `p` would leave it dangling."""
    seen, out = 0, []
    for name, r in roots:
        if name in out or not r.is_dir():
            continue
        for dp, dirs, files in os.walk(r):
            if any(os.path.islink(os.path.join(dp, n)) and _within(_res(os.path.join(dp, n)) or Path(dp, n), p)
                   for n in dirs + files):
                out.append(name)
                break
            seen += len(dirs) + len(files)
            if seen > 20000:
                return out
    return out


def _hard_links(p: Path) -> int:
    """How many files in `p` (or `p` itself) are hard links another folder holds too: deleting them frees nothing."""
    try:
        st = os.lstat(p)
    except OSError:
        return 0
    if not stat.S_ISDIR(st.st_mode):
        return int(stat.S_ISREG(st.st_mode) and st.st_nlink > 1)
    n = 0
    for dp, _, files in os.walk(p):
        for f in files:
            try:
                s = os.lstat(os.path.join(dp, f))
            except OSError:
                continue
            n += int(stat.S_ISREG(s.st_mode) and s.st_nlink > 1)
    return n


def delete_plan(root: Path, path: Path) -> dict:
    """What deleting the config at `path` with its files would delete: {"ok", "why" (when not ok), "items": [{"path",
    "what" (folder, pack, gguf, vision, drafter), "bytes", "linked" (hard links in it: they free nothing)}], "bytes",
    "folder", "gguf" (model files), "pack", "vision", "drafter" (its bytes, or None), "drafter_users" (the other configs
    drafting with its drafter: it stays then), "shared" (what stays because another model uses it: [{"path", "what",
    "users" (their configs), "files" (model files, for "gguf")}]), "linked" (hard links in all), "kept" (what else stays,
    said)}.  Only what is inside a models folder the setup downloaded into (models_dirs: never the folder itself, a drive's
    root, the project or the home folder), by its real path: a link out of it is never followed."""
    path = Path(path)
    cfg = read(path)
    me = _res(path)
    others = [(p, read(p)) for p in config_paths(root) if _res(p) != me]
    refs = [(p.name, runs_from(c)) for p, c in others]
    # (their folders, and what they run from: a link in one of them into this model's files keeps those)
    homes = [(p.name, h.parent) for p, h in ((p, _res(pack_of(c))) for p, c in others) if h is not None]
    homes += [(n, r) for n, rs in refs for r in rs]
    out = {"ok": False, "why": None, "items": [], "bytes": 0, "folder": None, "gguf": 0, "pack": False,
           "vision": False, "drafter": None, "drafter_users": [], "shared": [], "linked": 0, "kept": []}
    models = _res((cfg.get("installer") or {}).get("models_dir"))
    pack = _res(pack_of(cfg))
    if models is None or pack is None:
        out["why"] = "Mantissa's setup did not download this model's files, so it does not know which ones are its own"
        return out
    # (the folders the setup downloads into: every config's --models-dir and its own Mantissa-data/models - never a drive's
    # root, the home folder or one it is in)
    home = Path.home().resolve()
    known = [k for k in [_res((read(p).get("installer") or {}).get("models_dir")) for p in config_paths(root)] +
             [_res(d) for d in mantissa_names.own_models_dirs(root)]
             if k is not None and k.is_dir() and k != Path(k.anchor) and not _within(home, k)]
    if models not in known:
        out["why"] = f"its models folder {models} is not one Mantissa downloads into, so Mantissa deletes nothing in it"
        return out
    folder = pack.parent
    out["folder"] = str(folder)
    project = _res(Path(root))
    items: list = []

    def inside(p: Path) -> bool:                        # (in a models folder Mantissa knows, not the folder itself)
        return any(_within(p, k) and p != k for k in known) and not (project and _within(project, p))

    def users(p: Path) -> list:                         # (another model runs from it, from something in it, or links to it)
        names = [n for n, rs in refs if any(_within(r, p) for r in rs)]
        return names + [n for n in _linkers(homes, p) if n not in names]

    def keep(p: Path, what: str, names: list, files: int = 0):
        out["shared"].append({"path": str(p), "what": what, "users": names, **({"files": files} if files else {})})

    def covered(p: Path) -> bool:
        return any(_within(p, it) for it, _ in items)

    def add(p: Path, what: str):
        if covered(p) or not (p.exists() or p.is_symlink()):
            return
        if inside(p):
            items.append((p, what))
        elif what == "pack":
            out["kept"].append(f"The pack Mantissa built in {p} stays: it is outside Mantissa's models folders, so Mantissa does "
                               "not delete it. Delete it by hand if you no longer want it.")

    downloaded = _within(folder, models)
    in_folder = users(folder) if downloaded else []
    if (downloaded and folder != models and not in_folder and not _within(project, folder)
            and not _within(Path.home().resolve(), folder)):
        add(folder, "folder")                           # (its own folder: the files, the pack, the image encoder)
    else:                                               # (a folder other models' files are in too, or your own)
        if in_folder and folder != models:
            keep(folder, "folder", in_folder)
        u = users(pack)
        if u:
            keep(pack, "pack", u)
        else:
            add(pack, "pack")
        if downloaded:
            held: dict = {}
            for f in pack_shards(pack):
                u = users(f)
                if u:
                    held.setdefault(tuple(u), []).append(f)
                else:
                    add(f, "gguf")
            for u, fs in held.items():
                keep(folder, "gguf", list(u), len(fs))
        else:
            out["kept"].insert(0, f"Your own model files in {folder} stay" + ("; only the pack Mantissa built from them goes."
                                   if any(it == pack for it, _ in items) else "."))
    for v in map(_res, vision_files(cfg)):
        if v is not None and _within(v, models) and not covered(v):
            u = users(v)
            if u:
                keep(v, "vision", u)
            else:
                add(v, "vision")
    d = _res(drafter_of(cfg))
    if d is not None and d.is_file() and _within(d, models):
        out["drafter_users"] = [n for n in users(d)]
        if out["drafter_users"]:                        # (another model drafts with it: it stays theirs)
            keep(d, "drafter", out["drafter_users"])
        else:
            add(d, "drafter")
    for p, what in items:
        n = _size(p)
        out["items"].append({"path": str(p), "what": what, "bytes": n, "linked": _hard_links(p)})
        out["linked"] += out["items"][-1]["linked"]
        out["bytes"] += n
        if what == "drafter":
            out["drafter"] = n
        elif what == "vision":
            out["vision"] = True
        elif what == "pack":
            out["pack"] = True
        elif what == "gguf":
            out["gguf"] += 1
        else:                                           # (its folder: the GGUF files in it, the pack, the encoder)
            try:
                out["gguf"] += sum(1 for e in p.iterdir() if e.suffix.lower() == ".gguf" and e.is_file())
                out["pack"] = out["pack"] or pack.is_dir()
                out["vision"] = out["vision"] or any(v is not None and _within(v, p) and v.exists()
                                                     for v in map(_res, vision_files(cfg)))
            except OSError:
                pass
    out["ok"] = True
    return out


def delete(root: Path, path: Path, files: bool = False) -> dict:
    """The config at `path` off the list: it, its start scripts, the settings kept beside it (.prev,
    .shared-settings.json, the chats' start); with `files`, delete_plan's files first (a file that cannot be deleted keeps the config,
    and says which).  {"deleted", "freed" (bytes), "drafter_users" (always [] now: a drafter another model drafts with
    stays)}."""
    path = Path(path)
    freed, users, errors = 0, [], []
    if files:
        plan = delete_plan(root, path)
        if not plan["ok"]:
            raise ValueError(plan["why"])
        for it in plan["items"]:
            p = Path(it["path"])
            try:
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p)
                else:
                    p.unlink()
                freed += it["bytes"]
            except FileNotFoundError:
                pass
            except OSError as e:
                errors.append(f"{p} ({e.strerror or e})")
                continue
            if it["what"] == "drafter":                 # (only a drafter no other model drafts with: delete_plan)
                try:
                    p.parent.rmdir()                    # (its folder, when nothing else is in it)
                except OSError:
                    pass
        if errors:
            raise OSError("could not delete " + "; ".join(errors) + " - the model stays on the list")
    for p in (path, path.with_name(f"run-{path.stem}.sh"), path.with_name(f"run-{path.stem}.bat"),
              path.with_name(path.name + ".prev"), path.with_name(path.stem + ".shared-settings.json"),
              path.with_name("." + path.stem + ".chat-start.json")):
        try:
            p.unlink()
        except FileNotFoundError:
            pass
    return {"deleted": path.name, "freed": freed, "files": bool(files), "drafter_users": users}


# ------------------------------------------------------------------ files no model here runs from
# What the models folders hold that no config here names: a download whose config was deleted by hand or by an older
# version, a quant set up again into another folder.  Only what is in a folder the setup downloaded into: at its top a
# folder or a file of 100 MB or more (a download's log is not listed), and one level down in a folder another model
# runs from only a folder with a pack of its own (a folder without one is never taken for unused).  Never a hidden
# one, the project or the home folder.  Mantissa may not have downloaded it: the page says what is in it, and deletes one at
# a time.
LEFTOVER_MIN = 10 ** 8
PACK_MARKS = ("sources.json", "tensors.txt", "native_experts.txt", "index.txt")


def models_dirs(root: Path) -> list:
    """The folders the setup downloaded into: each config's, and the setup's own (Mantissa-data/models beside the project)
    - not the home folder, nor one the project is in."""
    project, home = _res(root), Path.home().resolve()
    found = [_res((read(p).get("installer") or {}).get("models_dir")) for p in config_paths(root)]
    found += [_res(d) for d in mantissa_names.own_models_dirs(root)]
    out = []
    for d in found:
        if d is None or d in out or not d.is_dir() or _within(home, d) or (project and _within(project, d)):
            continue
        out.append(d)
    return out


def _has_pack(p: Path) -> bool:
    """A pack Mantissa built is in `p` (or `p` is one), two folders deep at most."""
    try:
        return any(next(p.glob(pat + m), None) is not None for pat in ("", "*/", "*/*/") for m in PACK_MARKS)
    except OSError:
        return False


# ------------------------------------------------------------------ Qwen4's other quants, downloaded here
# The setup keeps one config for Qwen4-35B-A3B (mantissa-qwen4-35b.json: Lumo reads it by that name): setting up another
# quant rewrites it, and the quant before stays in its folder.  A quant whose files are all there (each at its published
# size) with the pack the setup built for them is a model the page can switch to: the config is pointed at its folder,
# every engine setting kept; one without its pack (or its files) is listed as files no model uses, saying which.
QWEN_PACK_NEEDS = ("index.txt", "native_experts.txt", "dense.bin", "tokenizer/vocab.json", "mtp/dense.txt")


def qwen_manifest(root: Path, key: str) -> dict:
    """A Qwen4 quant's manifest (tools/qwen/download_qwen4_35b[_<quant>].json beside the configs), or {}."""
    quant = mantissa_quants.QWEN4_QUANTS.get(key)
    if not quant:
        return {}
    name = mantissa_quants.qwen4_manifest_name(key)
    m = read(Path(root) / "tools" / "qwen" / name)
    return m if isinstance(m.get("files"), dict) and m.get("ngram") else {}


def qwen_quant_folder(key: str) -> str:
    """The folder the setup downloads a quant into (mantissa.py's QWEN_UNSLOTH): anyone else's by its manifest's name
    (Qwen4-35B-A3B-ISTA-DASLab-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS), unsloth's Qwen4-35B-A3B-<quant>."""
    return mantissa_quants.QWEN4_FOLDERS.get(key) or f"Qwen4-35B-A3B-{mantissa_quants.QWEN4_QUANTS[key]}"


def qwen_register(root: Path) -> None:
    """The manifests Add a model wrote in tools/qwen since the server started (another process: the setup) added to
    the quants it knows."""
    folder = Path(root) / "tools" / "qwen"
    if folder.is_dir():
        mantissa_quants.qwen4_hf_register(folder)


_header_model: dict = {}


def header_model(gguf: Path) -> str | None:
    """The model a qwen4exp GGUF is (mantissa_quants.qwen_model_of on its header: Qwen4-35B-A3B, Qwen3.8-Flash-Next),
    or None when its header can't be read; kept by the file's size and time (a header read is not free)."""
    try:
        st = gguf.stat()
    except OSError:
        return None
    key = (str(gguf), st.st_size, st.st_mtime_ns)
    if key not in _header_model:
        try:
            from gguf_reader import GGUFFile           # (tools/, on the path above)
            md = GGUFFile(gguf).metadata
        except Exception:  # noqa: BLE001 - a header it can't read: not said
            return None
        a = lambda k: md.get(f"qwen4exp.{k}")          # noqa: E731
        blocks = a("block_count")
        _header_model[key] = mantissa_quants.qwen_model_of({
            "layers": blocks - int(a("nextn_predict_layers") or 0) if isinstance(blocks, int) else None,
            "experts": a("expert_count"), "basename": md.get("general.basename"), "name": md.get("general.name")})
    return _header_model[key]


def _qwen_files_whole(folder: Path, man: dict) -> bool:
    try:
        return all((folder / n).stat().st_size == v[0] for n, v in man["files"].items())
    except (OSError, TypeError, IndexError):
        return False


def _qwen_pack_ready(folder: Path, man: dict) -> bool:
    """The pack in folder/pack is whole and was built for these very files (its sources.json: their sizes and times,
    as mantissa.py's pack_stale reads it)."""
    pack = folder / "pack"
    if not all((pack / f).exists() for f in QWEN_PACK_NEEDS):
        return False
    try:
        rec = {r.get("name"): r for r in json.loads((pack / "sources.json").read_text(encoding="utf-8")).get("files")}
        for n in man["files"]:
            st = (folder / n).stat()
            if (rec.get(n) or {}).get("size") != st.st_size or (rec.get(n) or {}).get("mtime_ns") != st.st_mtime_ns:
                return False
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    return True


def qwen_quant_of_folder(folder: Path) -> str | None:
    """The quant key whose download folder this is (by its name), or None."""
    return next((k for k in mantissa_quants.QWEN4_QUANTS if folder.name == qwen_quant_folder(k)), None)


def downloaded_quants(root: Path) -> list:
    """Qwen4's quants downloaded whole in the models folders that the Qwen config does not run now: [{"id" (the setup's
    key), "model", "quant" (as the page shows it), "folder", "bytes", "ready" (its pack is built for these files: a
    switch needs no setup), "why" (else what is missing)}], the config's models folder first."""
    qwen_register(root)
    qwen = [read(p) for p in config_paths(root)]
    qwen = [c for c in qwen if family(c) == "qwen"]
    used = {_res(model_folder(c)) for c in qwen}
    served = {c.get("model_name") or mantissa_quants.QWEN4_ID for c in qwen}
    out, seen = [], set()
    for d in models_dirs(root):
        for key in mantissa_quants.QWEN4_QUANTS:
            folder = d / qwen_quant_folder(key)
            man = qwen_manifest(root, key)
            if key in seen or not man or not folder.is_dir() or _res(folder) in used or not _qwen_files_whole(folder, man):
                continue
            seen.add(key)
            ready = _qwen_pack_ready(folder, man)
            why = None if ready else "its pack is not built yet: set it up from Add a model"
            model, said = mantissa_quants.qwen_model(key), man.get("model") or mantissa_quants.QWEN4_NAME
            if key in mantissa_quants.QWEN4_EXTERNAL and said == mantissa_quants.QWEN4_NAME:
                # (set up before 2.0.4 as a quant of Qwen4 whatever model it was: its header says which, and it is set
                #  up again as that model - its pack's drafter and profile were Qwen4's)
                seen_as = header_model(folder / next(iter(man["files"])))
                if seen_as and seen_as != model:
                    model, ready, why = seen_as, False, "set it up again from Add a model"
            mid = mantissa_quants.QWEN4_ID if model == mantissa_quants.QWEN4_NAME else mantissa_quants.slug(model)
            out.append({"id": key, "model": mid, "shown": None if model == mantissa_quants.QWEN4_NAME else model,
                        "quant": mantissa_quants.OTHERS.get(("qwen", key), key),
                        "folder": str(folder), "bytes": sum(v[0] for v in man["files"].values()), "ready": ready,
                        "why": why, "can_switch": ready and mid in served})
    return out


def quant_home(root: Path, model: str | None) -> Path | None:
    """The Qwen config a downloaded quant of `model` (downloaded_quants' "model") is run from: that model's own, the
    most recently used one; None when it has none here."""
    want = model or mantissa_quants.QWEN4_ID
    return next((p for p in config_paths(root) if family(read(p)) == "qwen" and
                 (read(p).get("model_name") or mantissa_quants.QWEN4_ID) == want), None)


def quant_options(root: Path, q: dict) -> dict:
    """What the page's picker offers for a quant downloaded here (one of downloaded_quants'), as describe() says it for
    a config: "choices", "settings" (those its model's config keeps for it), "parts", "engine" and "engines"."""
    p = quant_home(root, q["model"]) if q["can_switch"] and qwen_manifest(root, q["id"]) else None
    if p is None:
        return {"choices": {"draft": [], "images": False}, "settings": {}, "parts": {"model": q["bytes"]}, "engines": None}
    cfg = _pointed(read(p), root, q)
    return {"choices": choices(cfg), "settings": shown_settings(cfg), "parts": parts(cfg),
            "engine": engine_choice.engine_of(cfg), "engines": engines(cfg)}


def quant_config(cfg: dict, root: Path, key: str) -> dict:
    """The Qwen config `cfg` pointed at the quant `key` downloaded here (downloaded_quants): its pack, model files,
    tokenizer, MTP drafter, expert profile and image encoder's files from that folder, every engine setting kept.  A
    ValueError when the quant is not ready."""
    q = next((x for x in downloaded_quants(root) if x["id"] == key), None)
    if q is None:
        raise ValueError(f"{key}: not a Qwen4 quant downloaded whole here")
    if not q["ready"]:
        raise ValueError(f"{q['quant']}: {q['why']}")
    return _pointed(cfg, root, q)


def _pointed(cfg: dict, root: Path, q: dict) -> dict:
    """quant_config's work, for a quant that is ready (`q`: downloaded_quants' entry)."""
    key = q["id"]
    man, new = qwen_manifest(root, key), Path(q["folder"])
    old = model_folder(cfg)
    first = new / next(iter(man["files"]))
    pack = new / "pack"
    out = copy.deepcopy(cfg)
    args = [str(a) for a in out.get("args") or []]
    args = set_flag(args, "--pack", pack)
    args = set_flag(args, "--native", first)
    args = set_flag(args, "--ple-gguf", new / man["ngram"])
    if flag(args, "--mtp"):
        args = set_flag(args, "--mtp", pack / "mtp")
    if flag(args, "--expert-profile"):
        args = set_flag(args, "--expert-profile", pack / "expert-profile.bin") \
            if (pack / "expert-profile.bin").exists() else drop_flag(args, "--expert-profile")

    def moved(v):                                      # (another path in the old model folder: the same one in the new)
        if old is None or not isinstance(v, str):
            return v
        try:
            rel = Path(v).relative_to(old)
        except ValueError:
            return v
        there = new / rel
        return str(there) if there.exists() else v
    args = [moved(a) for a in args]
    out["args"] = args
    out["tokenizer"] = str(pack / "tokenizer")
    for k in ("vision", "vision_off"):
        if isinstance(out.get(k), dict):
            v = dict(out[k])
            voc = new / "vision" / mantissa_quants.QWEN4_VISION_VOCAB   # (Gyro's: tools/vision_vocab.py)
            v["model"] = str(voc if voc.exists() else first)
            mm = v.get("mmproj")
            if isinstance(mm, str) and (new / "vision" / Path(mm).name).exists():
                v["mmproj"] = str(new / "vision" / Path(mm).name)
            out[k] = v
    if out.get("dflash2_off"):
        out["dflash2_off"] = [moved(a) for a in out["dflash2_off"]]
    inst = dict(out.get("installer") or {})
    inst.update(quant=new.name, qwen_quant=key, model_dir=str(new))
    out["installer"] = inst
    return engine_choice.carry(cfg, out)               # (on llama.cpp: as long as it reads this quant)


def leftovers(root: Path) -> dict:
    """{"folders": the models folders, "items": [{"path", "name", "bytes", "folder" (a folder, else a file), "pack" (a
    pack Mantissa built is in it), "hub" (downloaded from the Hugging Face Hub), "modified"}], "bytes"}: what no model here
    runs from, largest first."""
    project, home = _res(root), Path.home().resolve()
    refs = [r for p in config_paths(root) for r in runs_from(read(p))]
    refs += [r for r in (_res(q["folder"]) for q in downloaded_quants(root)) if r is not None]   # (listed as models)
    dirs, items = models_dirs(root), []

    def entries(d: Path) -> list:
        try:
            return [e for e in d.iterdir() if not e.name.startswith(".") and not e.is_symlink()]
        except OSError:
            return []

    def add(e: Path):
        n = _size(e)
        if n >= LEFTOVER_MIN:
            key = qwen_quant_of_folder(e) if e.is_dir() else None
            items.append({"path": str(e), "name": e.name, "bytes": n, "folder": e.is_dir(),
                          "pack": e.is_dir() and _has_pack(e), "hub": (e / ".cache" / "huggingface").is_dir(),
                          "modified": e.stat().st_mtime,
                          # (a quant's folder: which one, and that its model files are not all there)
                          "quant": mantissa_quants.OTHERS.get(("qwen", key)) if key else None,
                          "files_missing": bool(key) and not _qwen_files_whole(e, qwen_manifest(root, key))})

    for d in dirs:
        for e in entries(d):
            try:
                if not (e.is_dir() or e.is_file()) or (project and _within(project, e)) or _within(home, e):
                    continue
                if not any(_within(r, e) for r in refs):
                    add(e)
                elif e.is_dir() and not any(_within(e, r) for r in refs):   # (another model runs from a part of it)
                    for c in entries(e):
                        if c.is_dir() and not any(_within(r, c) for r in refs) and _has_pack(c):
                            add(c)
            except OSError:
                continue
    items.sort(key=lambda i: -i["bytes"])
    return {"folders": [str(d) for d in dirs], "items": items, "bytes": sum(i["bytes"] for i in items)}


def delete_leftover(root: Path, path) -> dict:
    """One of leftovers()'s items deleted, checked again first (a model set up since may run from it now).
    {"deleted", "freed" (bytes)}."""
    item = next((i for i in leftovers(root)["items"] if i["path"] == str(path or "")), None)
    if item is None:
        raise ValueError(f"{path} is not a file no model uses here (gone, or a model runs from it now)")
    p = Path(item["path"])
    if item["folder"]:
        shutil.rmtree(p)
    else:
        p.unlink()
    return {"deleted": str(p), "freed": item["bytes"]}
