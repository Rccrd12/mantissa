"""Tune the engine's hardware-dependent settings on this PC (run by hand, with a config).

Three settings depend on the machine more than on the model, and the defaults are right for the PC they were
measured on (a Ryzen 5 7600 + RTX 5070 on PCIe 5):
  --pcie-frac     the share of the experts missing from VRAM that are copied over PCIe and run on the GPU instead of
                  on the CPU.  A fast PCIe link and a slow CPU want more; a laptop's x8 link or a fast CPU want less.
  --spec-min-p    how sure the draft layer must be to extend a verify window by another guess.  A slower CPU pays more
                  per extra window row (more experts per window), so it wants a higher floor.
  --pool-workers  the CPU threads that compute experts.  Every physical core is not always best: on hybrid CPUs the
                  efficiency cores can make the whole window wait for them.
The first two are measured through one engine (per-request `strata_tune` keys); the worker count needs a restart
per value.  Decode speed only: the prompt path streams every expert whatever these settings say.

Single measurements are noisy by 10-15% on a laptop (measured on an RTX 5070 Laptop: the GPU at its power limit moves
its clock by hundreds of MHz, the adaptive expert tier keeps learning, greedy decoding does not always give the same
text, so the drafts accepted change), and a code prompt decodes much faster than prose.  So every value is measured
right beside the default, prompt by prompt, and the best one is kept only when it beats the default in each of
CONFIRM_ROUNDS more pairs and by more than MIN_GAIN overall.  The whole run stops at MAX_SECONDS: what it had not
confirmed by then stays default.

    python tools/calibrate.py <config>.json           # measure and print
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

MIN_GAIN = 0.03                    # a setting must beat the default by this much to be kept
PCIE_FRACS = (0.0, 0.35, 0.55, 0.75)
SPEC_MIN_PS = (0.3, 0.5, 0.7)
SWEEP_PAIRS = 2                    # each value against the default, twice (once each going first)
CONFIRM_ROUNDS = 3                 # the best value against the default again: it must win every round
MAX_SECONDS = 480                  # past this the measuring stops and the defaults stay (about 4-5 minutes on a laptop)
MAX_NEW = 128
PROMPTS = (
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
    "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
    "List twelve European capitals with one sentence about each.",
)


def chat_ids(tok, text: str) -> list[int]:
    return tok.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                      parse_special=True)


def arg_value(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def with_arg(args: list[str], flag: str, value: str | None) -> list[str]:
    """`args` with `flag value` set (replaced if present), or removed when value is None."""
    out = list(args)
    if flag in out:
        i = out.index(flag)
        del out[i:i + 2]
    if value is not None:
        out += [flag, value]
    return out


def worker_candidates(default: int) -> list[int]:
    """The engine's own count, and fewer: two thirds and a half (at least 2), without repeats."""
    c = [default]
    for w in (round(default * 2 / 3), round(default / 2)):
        if w >= 2 and w not in c:
            c.append(w)
    return c


def pick(measured: dict, default_key, min_gain: float = MIN_GAIN):
    """The key with the best median tok/s, or `default_key` unless the best beats it by more than min_gain."""
    med = {k: statistics.median(v) for k, v in measured.items() if v}
    if not med or default_key not in med:
        return default_key
    best = max(med, key=med.get)
    return best if med[best] > med[default_key] * (1.0 + min_gain) else default_key


class Session:
    """One running engine: decode tok/s for a setting, one rate per prompt (the same prompts in the same order every
    time, so two settings are compared prompt by prompt: a code prompt decodes much faster than prose, because more of
    its drafted tokens are accepted, and a median over mixed prompts moves with that alone)."""

    def __init__(self, engine, ids_list):
        self.engine = engine
        self.ids_list = ids_list

    def rates(self, tune: dict | None = None) -> list[float]:
        out = []
        for ids in self.ids_list:
            sampling = {"temperature": 0}
            if tune:
                sampling["strata_tune"] = tune
            n = sum(1 for t in self.engine.generate(ids, MAX_NEW, sampling, threading.Event()) if t is not None)
            ms = (self.engine.last or {}).get("decode_ms") or 0.0
            out.append(n / (ms / 1000.0) if n > 8 and ms > 0 else 0.0)
        return out

    def rate(self, tune: dict | None = None) -> float:
        r = [x for x in self.rates(tune) if x > 0]
        return statistics.median(r) if r else 0.0

    def warm_up(self, rounds: int = 2):
        for _ in range(rounds):
            self.rates()


def ratios(a: list[float], b: list[float]) -> list[float]:
    """b over a, prompt by prompt (a prompt that failed on either side is left out)."""
    return [y / x for x, y in zip(a, b) if x > 0 and y > 0]


def paired(s: Session, dflt: dict, cand: dict, flip: bool = False) -> tuple[list[float], list[float], list[float]]:
    """The default and the candidate measured back to back (in that order, or the other one with flip): the expert
    cache and the GPU's clock are as close as they get between the two.  Returns (default rates, candidate rates,
    candidate/default per prompt)."""
    if flip:
        c = s.rates(cand)
        d = s.rates(dflt)
    else:
        d = s.rates(dflt)
        c = s.rates(cand)
    return d, c, ratios(d, c)


def gain(r: list[float]) -> float:
    return statistics.median(r) if r else 0.0


def t_crit(df: int) -> float:
    """Student's t, one-sided 97.5% (a few values are compared against the default, so stricter than 95%)."""
    table = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 12: 2.18,
             15: 2.13, 20: 2.09, 30: 2.04}
    for k in sorted(table):
        if df <= k:
            return table[k]
    return 1.96


def sure_gain(r: list[float], min_gain: float = MIN_GAIN) -> bool:
    """The per-prompt ratios say the candidate is faster by more than min_gain, and faster for sure: the mean of their
    logarithms is over log(1 + min_gain), and over 0 by Student's t at 97.5% one-sided."""
    if len(r) < 3:
        return False
    lg = [math.log(x) for x in r]
    m = statistics.mean(lg)
    se = statistics.stdev(lg) / math.sqrt(len(lg))
    return m > math.log(1.0 + min_gain) and m - t_crit(len(lg) - 1) * se > 0.0


class OutOfTime(Exception):
    pass


def run(cfg: dict, say=print, start_engine=None) -> dict:
    """Measure on the engine `cfg` describes; returns {"settings": {flag: value}, "report": {...}}.
    `start_engine(args)` returns a started engine (serve.server.StrataEngine or a stand-in in tests)."""
    if start_engine is None:
        from serve.server import StrataEngine, child_env

        def start_engine(args):
            return StrataEngine(cfg["exe"], args, cwd=cfg.get("cwd"), log=cfg.get("log"), env=child_env(cfg))
    import strata_tokenizer as ST
    tpath = Path(cfg["tokenizer"])
    vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    tok = ST.Tokenizer(toks, (tpath / "merges.txt").read_text(encoding="utf-8").split("\n"),
                       json.loads((tpath / "token_type.json").read_text()))
    ids_list = [chat_ids(tok, p) for p in PROMPTS]
    args = list(cfg["args"])
    if isinstance(cfg.get("gpu"), list) and "--layer-split" not in args:   # several cards: measured as it runs
        args += ["--layer-split", str(cfg.get("layer_split") or "auto")]
    return measure(args, ids_list, start_engine, say)


def measure(base_args: list[str], ids_list, start_engine, say=print, budget_s: float = MAX_SECONDS,
            clock=time.monotonic) -> dict:
    """Every value is measured against the default right beside it, prompt by prompt; the best is confirmed in
    CONFIRM_ROUNDS more pairs (alternating which goes first) and kept only when it wins every one of them and its
    median gain is over MIN_GAIN.  Past `budget_s` the measuring stops and what was not confirmed stays default."""
    t0 = clock()
    report: dict = {}
    settings: dict = {}

    def check():
        if clock() - t0 > budget_s:
            raise OutOfTime()

    say("  Loading the model for the measurements ...")
    base_args = apply(base_args, {})                   # the product defaults: what the measurements must beat
    eng = start_engine(base_args)
    d_workers = None
    base_rate = None
    chosen = None
    try:
        info = dict(getattr(eng, "info", {}) or {})
        d_pcie = round(float(info.get("pcie_frac", 0.55)), 2)
        d_minp = round(float(info.get("spec_min_p", 0.5)), 2)
        d_workers = int(info.get("pool_workers", 0)) or None
        dflt = (d_pcie, d_minp)
        chosen = dflt
        tune = lambda k: {"pcie_frac": k[0], "spec_min_p": k[1]}   # noqa: E731
        s = Session(eng, ids_list)
        s.warm_up()
        report["default"] = {"pcie_frac": d_pcie, "spec_min_p": d_minp, "pool_workers": d_workers}
        try:
            # 1. the PCIe share, at the default draft floor; 2. the draft floor, at the best share
            sweep = {}
            for f in [x for x in PCIE_FRACS if round(x, 2) != d_pcie]:
                check()
                k = (round(f, 2), d_minp)
                r = []
                for i in range(SWEEP_PAIRS):
                    r += paired(s, tune(dflt), tune(k), flip=bool(i % 2))[2]
                sweep[k] = gain(r)
                say(f"    PCIe share {f:.2f}: {100 * (sweep[k] - 1):+.1f}% against {d_pcie:.2f}")
            best = max(sweep, key=sweep.get) if sweep else dflt
            best_pcie = best[0] if sweep.get(best, 0) > 1.0 else d_pcie
            for p in [x for x in SPEC_MIN_PS if round(x, 2) != d_minp]:
                check()
                k = (best_pcie, round(p, 2))
                r = []
                for i in range(SWEEP_PAIRS):
                    r += paired(s, tune(dflt), tune(k), flip=bool(i % 2))[2]
                sweep[k] = gain(r)
                say(f"    draft floor {p:.2f} (PCIe {best_pcie:.2f}): {100 * (sweep[k] - 1):+.1f}% against the default")
            report["sweep"] = {f"{k[0]}/{k[1]}": round(v, 3) for k, v in sweep.items()}
            cand = max(sweep, key=sweep.get) if sweep else dflt
            # 3. the best against the default again, CONFIRM_ROUNDS pairs: it must win each one
            if cand != dflt and sweep[cand] > 1.0 + MIN_GAIN:
                rounds, all_r, rate_d, rate_c = [], [], [], []
                for i in range(CONFIRM_ROUNDS):
                    check()
                    d, c, r = paired(s, tune(dflt), tune(cand), flip=bool(i % 2))
                    rounds.append(round(gain(r), 3))
                    all_r += r
                    rate_d += d
                    rate_c += c
                won = all(g > 1.0 for g in rounds) and sure_gain(all_r)
                report["confirm"] = {"candidate": f"{cand[0]}/{cand[1]}", "rounds": rounds,
                                     "gain": round(gain(all_r), 3), "kept": won}
                say(f"    {cand[0]:.2f}/{cand[1]:.2f} again: {', '.join(f'{100 * (g - 1):+.1f}%' for g in rounds)}"
                    f" -> {'kept' if won else 'not kept (the default stays)'}")
                if won:
                    chosen = cand
                base_rate = statistics.median([x for x in (rate_c if won else rate_d) if x > 0] or [0.0]) or None
        except OutOfTime:
            report["out_of_time"] = "sweep"
            say("    out of time: the default settings stay")
    finally:
        close(eng)
    if chosen != dflt:
        settings["--pcie-frac"] = f"{chosen[0]:.2f}"
        settings["--spec-min-p"] = f"{chosen[1]:.2f}"
    # 4. fewer CPU workers (a restart each), with the chosen settings; the default is measured first and last, and a
    # count is kept only when it beats both by more than MIN_GAIN, for sure (a restart's cache and clocks are never the
    # same)
    if d_workers and len(worker_candidates(d_workers)) > 1 and "out_of_time" not in report:
        tuned = with_arg(with_arg(base_args, "--pcie-frac", f"{chosen[0]:.2f}"), "--spec-min-p", f"{chosen[1]:.2f}")
        cands = worker_candidates(d_workers)
        by_workers: dict = {}
        try:
            for w in cands + [d_workers]:
                check()
                say(f"  Measuring with {w} CPU workers (restarts the engine) ...")
                e = start_engine(with_arg(tuned, "--pool-workers", None if w == d_workers else str(w)))
                try:
                    sw = Session(e, ids_list)
                    sw.warm_up(1)
                    by_workers.setdefault(w, []).append(sw.rates() + sw.rates())
                    say(f"    {w} workers: {statistics.median([x for x in by_workers[w][-1] if x > 0] or [0.0]):.1f} tok/s")
                finally:
                    close(e)
        except OutOfTime:
            report["out_of_time"] = "workers"
            say("    out of time: the worker count stays")
        dw = by_workers.get(d_workers, [])
        best_w, best_g = d_workers, 1.0 + MIN_GAIN
        for w, runs in by_workers.items():
            if w == d_workers or len(dw) < 2:
                continue
            each = [ratios(d, runs[0]) for d in dw]
            g = min(gain(r) for r in each)
            both = [math.sqrt(a * b) if a > 0 and b > 0 else 0.0 for a, b in zip(dw[0], dw[1])]  # the default's two
            if g > best_g and sure_gain(ratios(both, runs[0])):
                best_w, best_g = w, g
        report["workers"] = {str(k): [round(statistics.median([x for x in r if x > 0] or [0.0]), 1) for r in v]
                             for k, v in by_workers.items()}
        if best_w != d_workers:
            settings["--pool-workers"] = str(best_w)
            base_rate = statistics.median([x for x in by_workers[best_w][0] if x > 0] or [0.0])
        elif dw:
            base_rate = statistics.median([x for r in dw for x in r if x > 0] or [0.0])
    report["seconds"] = round(clock() - t0)
    report["tok_s"] = round(base_rate, 1) if base_rate else None
    return {"settings": settings, "report": report}


def close(eng):
    proc = getattr(eng, "proc", None)
    if proc is None:
        return
    try:
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.stdin.close()
        proc.wait(60)
    except Exception:
        proc.kill()


DEFAULTS = {"--pcie-frac": None, "--spec-min-p": "0.5", "--pool-workers": None}   # None: the engine's own choice


def apply(args: list[str], settings: dict) -> list[str]:
    """`args` with the calibrated settings; a setting the calibration did not change goes back to the product
    default (setup's --spec-min-p 0.5, the engine's own PCIe share and worker count), so an older calibration's
    values never linger."""
    out = list(args)
    for flag, default in DEFAULTS.items():
        out = with_arg(out, flag, settings.get(flag, default))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: calibrate.py <strata-*.json>")
    res = run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig")))
    print(json.dumps(res, indent=1))
