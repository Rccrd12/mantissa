"""Which engine a model runs on: its own, or llama.cpp picked in its place on the Models page.

A run config stays its own engine's, whole: its program, arguments, files and tokenizer are never rewritten, so what a
delete, a setup or another quant reads in it holds on either engine.  What llama.cpp runs it with is beside, in "llama":

    {"on": true, "args": ["--max-context", "65536", "--threads", "8"], "env": {}, "gpu": [0], "images": true,
     "installer": {"tuned": ..., "as_set_up": ...}}

running() is the config of what runs, as the setup writes one for a model that is on llama.cpp only; kept() puts a
changed one back.  Switched off, the "llama" part waits with its settings.  With llama.cpp gone from this PC the model
runs on its own engine."""
from __future__ import annotations

import copy
import functools
import re
from pathlib import Path

import gguf_inspect
import llamacpp
import mantissa_quants as Q
from gguf_reader import GGUFFile

KEY = "llama"
OWN, LLAMA = "mantissa", "llama"                # the two choices
CONTEXT = 65536                                 # the most a first switch starts with: llama.cpp's KV cache is all in VRAM
# a config's keys that are its engine's: llama.cpp has its own, or none
ENGINE_KEYS = ("exe", "args", "env", "gpu", "tokenizer", "lib_dirs", "layer_split", "vision", "vision_off", "mtp_off",
               "mtp_nextn_off", "dflash2_off", "turbo", "drafter", KEY)
NOTES = ("tuned", "no_auto_tune", "as_set_up")  # the installer record's notes on an engine's settings: each has its own
# Drafting: on unless the config says "--spec-type none", with what the model has (drafts_with)
SPEC, TOKENS, DRAFTER = "--spec-type", "--spec-draft-n-max", "--spec-draft-model"
SPEC_OFF = "none"
MTP, DFLASH = "mtp", "dflash"
# their --spec-type (draft-dflash runs DFlash 2 and DSpark too: it reads which one from the file), and the tokens a round
SPEC_TYPES = {MTP: "draft-mtp", DFLASH: "draft-dflash"}
# (Qwen3.5-9B on an RTX 5070 Laptop: 57 tok/s without, MTP 71, 89, 105, 103 and 101 with 1 to 5, DFlash 2 131 with 4, 154 with 7)
DRAFT_TOKENS = {MTP: 3, DFLASH: 7}
# the architectures whose own MTP layers llama.cpp v1.2.0 drafts with (the graph_mtp of its src/models)
MTP_ARCHS = frozenset("""
bailingmoe3 cohere2moe deepseek2 deepseek32 deepseek4 glm-dsa glm4moe glm5-next hy_v3 mellum mimo2 nemotron_h_moe
qwen35 qwen35moe qwen3next qwen4exp step35 xing4_0
""".split())
GEMMA_MTP = "gemma4-assistant"                  # (Gemma 4's MTP is always a file of its own)


def value(args, name: str):
    args = [str(a) for a in args or []]
    return args[args.index(name) + 1] if name in args[:-1] else None


def without(args, *names) -> list:
    """The arguments without these options and their values."""
    out, i, args = [], 0, [str(a) for a in args or []]
    while i < len(args):
        if args[i] in names:
            i += 2
        else:
            out.append(args[i])
            i += 1
    return out


# ------------------------------------------------------------------ the model's file
def gguf_of(cfg: dict) -> Path | None:
    """The GGUF a config's model is in: the one Qwen's pack indexes (--native), else --model's."""
    args = cfg.get("args") or []
    p = value(args, "--native" if value(args, "--pack") else "--model")
    return Path(p) if p else None


@functools.lru_cache(maxsize=256)
def _header(path: str, size: int, mtime: int) -> dict | None:
    try:
        shards = [GGUFFile(Path(p)) for p in gguf_inspect.shard_names(path) if Path(p).is_file()]
        md = shards[0].metadata
    except Exception:  # noqa: BLE001 - a header it can't read
        return None
    arch = str(md.get("general.architecture") or "")
    a = lambda k: int(md.get(f"{arch}.{k}") or 0)      # noqa: E731
    blocks, mtp = a("block_count"), a("nextn_predict_layers")
    return {"arch": arch, "experts": a("expert_count") > 0,
            "mtp": bool(mtp) and any(t.name.startswith(f"blk.{blocks - mtp}.") for s in shards for t in s.tensors),
            "gyro": any(t.type_name.startswith("TQ") and t.type_id >= 144 for s in shards for t in s.tensors)}


def header(cfg: dict) -> dict | None:
    """What the model's GGUF says of it: {"arch", "experts" (it has some), "mtp" (its own MTP layers are in it), "gyro"};
    None when it can't be read.  Kept by the file's size and time."""
    p = gguf_of(cfg)
    try:
        st = p.stat()
        return _header(str(p), st.st_size, st.st_mtime_ns)
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def drafter(cfg: dict) -> str | None:
    """The drafter llama.cpp takes from a file of its own: the config's "drafter" (the setup's), or Gemma 4's MTP, on or
    switched off for its own engine."""
    p = (value(cfg.get("args"), "--mtp") or cfg.get("mtp_off")) if Q.family_of(cfg) == "gemma4" else cfg.get("drafter")
    return str(p) if isinstance(p, str) and Path(p).is_file() else None


def drafter_kind(path) -> str | None:
    """What a drafter's file is to llama.cpp: MTP or DFLASH; None: no drafter Mantissa gives it."""
    h = header({"args": ["--model", str(path)]}) or {}
    if h.get("arch") == "dflash":
        return DFLASH
    return MTP if h.get("arch") == GEMMA_MTP or h.get("mtp") and h["arch"] in MTP_ARCHS else None


def _own_mtp(cfg: dict) -> bool:
    """Whether the model's file has MTP layers llama.cpp drafts with."""
    h = header(cfg)
    return bool(h and h["mtp"] and h["arch"] in MTP_ARCHS)


def drafts_with(cfg: dict) -> str | None:
    """What llama.cpp drafts with for this model: MTP (its own layers, or a file of them), DFLASH (a file), or None."""
    p = value(cfg.get("args"), DRAFTER)
    if not p and _own_mtp(cfg):
        return MTP
    p = p or drafter(cfg)
    return drafter_kind(p) if p else None


def split_drafting(cfg: dict) -> tuple[list, list]:
    """A running() config's arguments without its drafting, and the options that turn it on ([]: it has nothing to draft
    with, or Drafting is off).  Another --spec-type, or a drafter of another kind, was written by hand: it stays."""
    args = [str(a) for a in cfg.get("args") or []]
    spec, by_hand, kind = value(args, SPEC), value(args, DRAFTER), drafts_with(cfg)
    if spec not in (None, SPEC_OFF, *SPEC_TYPES.values()) or by_hand and not kind and spec != SPEC_OFF:
        return args, []
    plain = without(args, SPEC, DRAFTER, TOKENS)
    if not kind or spec == SPEC_OFF:
        return plain, []
    file = by_hand or (None if _own_mtp(cfg) else drafter(cfg))
    return plain, [SPEC, SPEC_TYPES[kind], TOKENS, value(args, TOKENS) or str(DRAFT_TOKENS[kind]), *([DRAFTER, file] if file else [])]


# ------------------------------------------------------------------ which engine
def only_llama(cfg: dict) -> bool:
    return Q.family_of(cfg) == "llama"


def on_llama(cfg: dict) -> bool:
    """llama.cpp was picked in place of the model's own engine, and it is here."""
    mine = cfg.get(KEY)
    return isinstance(mine, dict) and mine.get("on") is True and not only_llama(cfg) and gguf_of(cfg) is not None \
        and llamacpp.exe().is_file()


def engine_of(cfg: dict) -> str:
    return LLAMA if only_llama(cfg) or on_llama(cfg) else OWN


def why_not(cfg: dict) -> str | None:
    """Why llama.cpp can't run this model, for the page; None: it can."""
    why = llamacpp.unsupported()
    if why:
        return "It has no build for this computer."
    h = header(cfg)
    if h is None:
        return "The model's file can't be read."
    if h["gyro"]:
        return "It can't read Gyro files."
    if not llamacpp.runs(h["arch"]):
        return f"Version {llamacpp.shown(llamacpp.installed()).lstrip('v') or llamacpp.VERSION} can't run this model."
    return None


def running(cfg: dict) -> dict:
    """The config of what runs: `cfg` itself on its own engine, else the one llama.cpp runs."""
    if not on_llama(cfg):
        return cfg
    mine = cfg[KEY]
    out = {k: copy.deepcopy(v) for k, v in cfg.items() if k not in ENGINE_KEYS}
    out.update(exe=str(llamacpp.exe()), args=["--model", str(gguf_of(cfg)), *[str(a) for a in mine.get("args") or []]],
               gpu=copy.deepcopy(mine.get("gpu", cfg.get("gpu"))))
    if mine.get("env"):
        out["env"] = dict(mine["env"])
    if drafter(cfg):
        out["drafter"] = drafter(cfg)
    mm = (cfg.get("vision") or cfg.get("vision_off") or {}).get("mmproj")
    if isinstance(mm, str) and mm:
        out["vision" if mine.get("images") else "vision_off"] = {"mmproj": mm}
    out["installer"] = {**{k: v for k, v in (out.get("installer") or {}).items() if k not in NOTES},
                        **copy.deepcopy(mine.get("installer") or {}), "family": "llama", "own_family": Q.family_of(cfg)}
    return out


def kept(cfg: dict, ran: dict) -> dict:
    """`cfg` with what changed in `ran`, its running() config."""
    if not on_llama(cfg):
        return ran
    out = copy.deepcopy(cfg)
    inst = dict(ran.get("installer") or {})
    for k in ("family", "own_family"):
        inst.pop(k, None)
    out[KEY] = {**out[KEY], "args": without(ran.get("args"), "--model"), "env": dict(ran.get("env") or {}), "gpu": ran.get("gpu"),
                "images": bool(ran.get("vision")), "installer": {k: inst.pop(k) for k in NOTES if k in inst}}
    for k in [k for k in out if k not in ENGINE_KEYS and k not in ran]:
        del out[k]
    out.update({k: v for k, v in ran.items() if k not in ENGINE_KEYS and k != "installer"})
    if inst or "installer" in cfg:
        own = cfg.get("installer") or {}
        out["installer"] = {**inst, **{k: own[k] for k in ("family", *NOTES) if k in own}}
    return out


def notes(cfg: dict) -> dict:
    """The record that holds the running engine's notes (NOTES), to be changed in place."""
    return (cfg[KEY] if on_llama(cfg) else cfg).setdefault("installer", {})


def pick(cfg: dict, engine: str) -> dict:
    """`cfg` set to run on `engine`; a ValueError says why it can't.  llama.cpp starts with the model's context (CONTEXT
    at most), GPUs and images, and the rest at its own defaults; after that each engine keeps its own settings."""
    if engine not in (OWN, LLAMA):
        raise ValueError("Engine: mantissa or llama")
    if engine == engine_of(cfg):
        return cfg
    if only_llama(cfg):
        raise ValueError("Engine: this model runs on llama.cpp only")
    out = copy.deepcopy(cfg)
    if engine == OWN:
        out[KEY]["on"] = False
        return out
    why = why_not(cfg)
    if why:
        raise ValueError(f"llama.cpp: {why[0].lower()}{why[1:].rstrip('.')}")
    if not llamacpp.exe().is_file():
        raise ValueError("llama.cpp is not on this PC yet: download it first")
    if not isinstance(out.get(KEY), dict):
        ctx = value(cfg.get("args"), "--max-context") or ""
        out[KEY] = {"args": ["--max-context", str(min(int(ctx) if ctx.isdigit() else CONTEXT, CONTEXT))],
                    "gpu": copy.deepcopy(cfg.get("gpu")), "images": bool(cfg.get("vision"))}
    out[KEY]["on"] = True
    return out


def carry(old: dict, cfg: dict) -> dict:
    """A setup's new config `cfg` with the llama.cpp settings the one before had, in place; on its own engine when its
    file is now one llama.cpp can't run."""
    mine = old.get(KEY)
    if isinstance(mine, dict) and not only_llama(cfg):
        cfg[KEY] = copy.deepcopy(mine)
        if mine.get("on") and why_not(cfg):
            cfg[KEY]["on"] = False
    return cfg


# ------------------------------------------------------------------ llama.cpp's options, as they are typed
def split_options(text: str) -> list:
    """The options in `text`, split at the spaces outside quotes; a backslash is a character like any other (Windows'
    paths)."""
    out, quote = [], None
    word = None
    for c in str(text or ""):
        if quote:
            if c == quote:
                quote = None
            else:
                word += c
        elif c in "\"'":
            quote, word = c, word or ""
        elif c.isspace():
            if word is not None:
                out.append(word)
            word = None
        else:
            word = (word or "") + c
    if quote:
        raise ValueError("a quote is not closed")
    return out + ([word] if word is not None else [])


def join_options(args) -> str:
    def said(a: str) -> str:
        if a and not re.search(r"[\s\"']", a):
            return a
        return f"'{a}'" if '"' in a else f'"{a}"'
    return " ".join(said(str(a)) for a in args)
