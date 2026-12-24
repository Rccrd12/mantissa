"""The first-load check of a model whose architecture the MoE engine (mantissa-gemma4) was not checked on.

The engine runs gemma4, qwen3moe, deepseek2 and nemotron_h_moe as checked against llama.cpp; another MoE whose layers are
all of kinds it composes runs with --arch-untested and says so in its INFO line (arch_checked=0).  A piece it reads wrong - a norm in the
wrong place, a rope of the wrong kind - does not crash it: the model answers nonsense.  So at that model's first load the
server has the engine score a fixed text (arch_check.txt, English, Italian and code; the engine's PPL command): a working
model predicts it well, a broken one far worse than any working model does.  A model that fails is not served, with a
message; one that passes runs with all of the engine's speed-ups.  The verdict is kept beside the run config for that
model file and that engine, so the check (a few seconds) runs once.

The thresholds are provisional: calibrated on a real GPU with working models and deliberately broken pieces.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

MAX_PERPLEXITY = 60.0    # a working model scores ~3-15 on this text, a broken piece hundreds to thousands
MIN_TOP1 = 0.25          # ... and guesses ~40-60 % of its tokens right, a broken one a few
SKIP = 32                # the text's first tokens only as context: too little before them to predict them
TIMEOUT_S = 600.0        # the scoring is ~500 tokens a few at a time: seconds on a GPU, minutes on a slow CPU lane

TEXT_PATH = Path(__file__).with_name("arch_check.txt")

REFUSED = ("Mantissa does not run this model correctly yet, so it was not loaded. "
           "Choose another model.")


class ArchRefused(RuntimeError):
    """The model failed the check: its answers would be nonsense, so it is not served."""


def text() -> str:
    return TEXT_PATH.read_text(encoding="utf-8")


def _stat(p) -> list:
    try:
        st = Path(p).stat()
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return [None, None]


def key(model: str, exe: str, version=None) -> str:
    """The model file and the engine the verdict is for: either changed (a new download, a new engine), it runs again."""
    m = str(Path(model).resolve()) if model else ""
    return json.dumps([m, *_stat(model), str(Path(exe).resolve()) if exe else "", *_stat(exe), str(version or "")])


def _file_of(k: str) -> str:
    try:
        v = json.loads(k)
        return str(v[0]) if isinstance(v, list) and v else ""
    except ValueError:
        return ""


def cache_path(config_path) -> Path | None:
    """Beside the run config: `gemma4-....json` -> `gemma4-....arch-check.json`."""
    if not config_path:
        return None
    return Path(str(Path(config_path).with_suffix("")) + ".arch-check.json")


def read_cache(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def write_cache(path: Path | None, d: dict):
    if path is None:
        return
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as e:   # (only the next load checks again)
        print(f"[mantissa] the model check's result was not saved: {e}", flush=True)


def parse(line: str) -> tuple[float, float, int]:
    """The engine's `PPL <mean nll> <hits> <scored>` -> (perplexity, share of best guesses right, tokens scored)."""
    f = line.split()
    if len(f) != 4 or f[0] != "PPL":
        raise ValueError(f"not a PPL line: {line!r}")
    nll, hits, n = float(f[1]), int(f[2]), int(f[3])
    if n <= 0:
        raise ValueError("no token scored")
    return (math.exp(min(nll, 50.0)) if math.isfinite(nll) else math.inf), hits / n, n


def passes(ppl: float, top1: float) -> bool:
    return math.isfinite(ppl) and ppl <= MAX_PERPLEXITY and top1 >= MIN_TOP1


def model_of(args) -> str:
    """The GGUF the engine's command line loads (--model / -m)."""
    args = [str(a) for a in args or []]
    for flag in ("--model", "-m"):
        if flag in args[:-1]:
            return args[args.index(flag) + 1]
    return ""


def encode(tok, s: str) -> list[int]:
    """The text's ids, with the model's BOS first when it has one (the engine reads a text as the model was trained to)."""
    ids = list(tok.encode(s, parse_special=False))
    bos = (getattr(tok, "special_ids", None) or {}).get("bos")
    return ([int(bos)] if bos is not None else []) + [int(t) for t in ids]


class Check:
    """One run config's check: its model, its engine, where its verdicts are kept."""

    def __init__(self, model: str, exe: str, config_path=None):
        self.model, self.exe, self.path = model, exe, cache_path(config_path)
        self.last = None                                  # the last verdict: {ok, ppl, top1, n, arch}

    def run(self, engine, tok) -> dict:
        """The verdict for the engine that has just loaded the model: from the cache, else scored now.  Nothing to do
        (ok) when the engine's INFO does not say arch_checked=0."""
        info = getattr(engine, "info", {}) or {}
        if str(info.get("arch_checked", "")) != "0":
            return {"ok": True, "checked": True}
        arch = str(info.get("arch") or "?")
        k = key(self.model, self.exe, info.get("version"))
        cache = read_cache(self.path)
        got = cache.get(k)
        if isinstance(got, dict) and "ok" in got:
            self.last = got
            return got
        ids = encode(tok, text())
        line = engine.command(f"PPL {SKIP} {','.join(str(t) for t in ids)}", "PPL ", timeout=TIMEOUT_S)
        ppl, top1, n = parse(line)
        v = {"ok": passes(ppl, top1), "ppl": round(ppl, 3), "top1": round(top1, 4), "n": n, "arch": arch}
        print(f"[mantissa] model check ({arch}, an architecture the engine was not checked on): perplexity "
              f"{ppl:.2f} (at most {MAX_PERPLEXITY:g}), best guess right {top1:.0%} (at least {MIN_TOP1:.0%}) on "
              f"{n} tokens - {'passed' if v['ok'] else 'FAILED: the model is not served'}", flush=True)
        cache = {kk: vv for kk, vv in cache.items() if _file_of(kk) != _file_of(k)}   # (that file's older verdicts go)
        cache[k] = v
        write_cache(self.path, cache)
        self.last = v
        return v
