"""Tune the engine's hardware-dependent settings on this PC (run by hand or at the end of the setup, with a config).

Some settings depend on the machine more than on the model; the defaults are right for the 8 GB laptop Mantissa is
measured on (RTX 5070 Laptop, Core Ultra 9 285H, 32 GB), not always for another PC.  Per engine:
  Qwen4 (mantissa)
    --pcie-frac     the share of the experts missing from VRAM that are copied over PCIe and run on the GPU instead of
                    on the CPU.  A fast PCIe link and a slow CPU want more; a laptop's x8 link or a fast CPU want less.
    --spec-min-p    how sure the draft layer must be to extend a verify window by another guess.  A slower CPU pays
                    more per extra window row (more experts per window), so it wants a higher floor.
    --pool-workers  the CPU threads that compute experts.  Every physical core is not always best: on hybrid CPUs the
                    efficiency cores can make the whole window wait for them.
  Gemma 4 (mantissa-gemma4)
    the CPU lane    on, or off (--cpu-threads 0): whether an expert missing from VRAM is computed by the CPU or copied
                    to the GPU.  It depends on the quant's types and on the CPU: a gain on UD-Q6_K, a loss on UD-Q2_K_XL
                    on the laptop.
    --mtp-min-p     how sure the MTP drafter must be to add another guess.
    --cpu-threads   the lane's threads, while it stays on.
  Inkling (mantissa-ik2)
    --threads       its CPU threads.
The per-request ones are measured through one engine (`strata_tune` keys); the thread counts need a restart per value.
Decode speed only: the prompt path streams every expert whatever these settings say.

Single measurements are noisy by 10-15% on a laptop (measured on an RTX 5070 Laptop: the GPU at its power limit moves
its clock by hundreds of MHz, the adaptive expert tier keeps learning, greedy decoding does not always give the same
text, so the drafts accepted change), and a code prompt decodes much faster than prose.  So every value is measured
right beside the default, prompt by prompt, and the best one is kept only when it beats the default in each of
CONFIRM_ROUNDS more pairs and by more than MIN_GAIN overall, for sure.  The whole run stops at MAX_SECONDS: what it had
not confirmed by then stays default.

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
PCIE_FRACS = (0.0, 0.35, 0.55, 0.75)             # Qwen4
SPEC_MIN_PS = (0.3, 0.5, 0.7)
GEMMA_MTP_MIN_PS = (0.4, 0.6, 0.8)                # Gemma 4's MTP drafter
SWEEP_PAIRS = 2                    # each value against the default, twice (once each going first)
CONFIRM_ROUNDS = 3                 # the best value against the default again: it must win every round
MAX_SECONDS = 480                  # past this the measuring stops and the defaults stay (about 4-5 minutes on a laptop)
MAX_NEW = 128
PROMPTS = (
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
    "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
    "List twelve European capitals with one sentence about each.",
)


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


class Knob:
    """A setting measured in one running engine, a request at a time (`strata_tune` key `key`)."""

    def __init__(self, key: str, label: str, default: float, values, flags):
        self.key, self.label, self.default = key, label, round(float(default), 2)
        self.values = [round(float(v), 2) for v in values if round(float(v), 2) != self.default]
        self.flags = flags              # value -> {flag: value} for the run config


class Plan:
    """What is measured for an engine: its per-request knobs (in order: each one at the best of those before it) and
    the setting that needs a restart per value (the CPU threads)."""

    def __init__(self, family: str, knobs: list[Knob], restart_flag: str | None = None, restart_default: int | None = None,
                 restart_label: str = "CPU threads", restart_if=None):
        self.family, self.knobs = family, knobs
        self.restart_flag, self.restart_default, self.restart_label = restart_flag, restart_default, restart_label
        self.restart_if = restart_if or (lambda chosen: True)


def _num(info: dict, key: str, default: float) -> float:
    try:
        return float(info.get(key, default))
    except (TypeError, ValueError):
        return default


def plan_for(family: str, info: dict) -> Plan:
    """Qwen4 (mantissa): the PCIe share and the draft floor per request, the expert pool's workers by restart.
    Gemma 4 (mantissa-gemma4): the CPU lane on or off and the MTP drafter's floor per request, the lane's threads by
    restart (only while the lane stays on).  Inkling (mantissa-ik2): its CPU threads by restart."""
    tune = set(str(info.get("tune") or "").split(","))
    if family == "gemma4":
        knobs = []
        lane = int(_num(info, "cpu_lane", 0))
        if lane > 0 and "cpu_lane" in tune:
            knobs.append(Knob("cpu_lane", "CPU lane", 1, (0,), lambda v: {"--cpu-threads": "0"} if v == 0 else {}))
        if int(_num(info, "mtp", 0)) and "mtp_min_p" in tune:
            knobs.append(Knob("mtp_min_p", "MTP floor", _num(info, "mtp_min_p", 0.6), GEMMA_MTP_MIN_PS,
                              lambda v: {"--mtp-min-p": f"{v:.2f}"}))
        return Plan(family, knobs, "--cpu-threads" if lane > 0 else None, lane or None, "CPU lane threads",
                    restart_if=lambda chosen: chosen.get("cpu_lane", 1) != 0)
    if family == "ik2":
        return Plan(family, [], "--threads", int(_num(info, "threads", 0)) or None)
    return Plan("qwen", [
        Knob("pcie_frac", "PCIe share", _num(info, "pcie_frac", 0.55), PCIE_FRACS, lambda v: {"--pcie-frac": f"{v:.2f}"}),
        Knob("spec_min_p", "draft floor", _num(info, "spec_min_p", 0.5), SPEC_MIN_PS,
             lambda v: {"--spec-min-p": f"{v:.2f}"}),
    ], "--pool-workers", int(_num(info, "pool_workers", 0)) or None, "CPU workers")


def prompt_ids(tpath: Path, texts=PROMPTS) -> list[list[int]]:
    """The prompts as the server sends them: the model's own chat template, thinking off."""
    import strata_tokenizer as ST
    from serve.frontend import ChatTemplate
    from serve.server import chat_template_path
    tok = ST.Tokenizer.from_dir(tpath)
    tpl = ChatTemplate(chat_template_path(tpath))
    out = []
    for t in texts:
        p = tpl.render([{"role": "user", "content": t}], enable_thinking=False)
        if p.endswith("<think>"):                       # (a template that opens it whatever it is told: closed empty)
            p += "\n\n</think>\n\n"
        out.append(tok.encode(p, parse_special=True))
    return out


def run(cfg: dict, say=print, start_engine=None) -> dict:
    """Measure on the engine `cfg` describes; returns {"settings": {flag: value}, "report": {...}, "family": ...}.
    `start_engine(args)` returns a started engine (serve.server.StrataEngine or a stand-in in tests)."""
    if start_engine is None:
        from serve.server import StrataEngine, child_env

        def start_engine(args):
            return StrataEngine(cfg["exe"], args, cwd=cfg.get("cwd"), log=cfg.get("log"), env=child_env(cfg))
    from serve import models
    family = models.family(cfg)
    ids_list = prompt_ids(Path(cfg["tokenizer"]))
    args = list(cfg["args"])
    if family == "qwen" and isinstance(cfg.get("gpu"), list) and "--layer-split" not in args:
        args += ["--layer-split", str(cfg.get("layer_split") or "auto")]   # several cards: measured as it runs
    return measure(args, ids_list, start_engine, say, family=family)


def measure(base_args: list[str], ids_list, start_engine, say=print, budget_s: float = MAX_SECONDS,
            clock=time.monotonic, family: str = "qwen") -> dict:
    """Every value is measured against the default right beside it, prompt by prompt; the best is confirmed in
    CONFIRM_ROUNDS more pairs (alternating which goes first) and kept only when it wins every one of them and its
    gain is sure (sure_gain).  Past `budget_s` the measuring stops and what was not confirmed stays default."""
    t0 = clock()
    report: dict = {"family": family}
    settings: dict = {}

    def check():
        if clock() - t0 > budget_s:
            raise OutOfTime()

    say("  Loading the model for the measurements ...")
    base_args = apply(base_args, {}, family)           # the product defaults: what the measurements must beat
    eng = start_engine(base_args)
    base_rate = None
    plan = plan_for(family, dict(getattr(eng, "info", {}) or {}))
    dflt = {k.key: k.default for k in plan.knobs}
    chosen = dict(dflt)
    name = lambda t: "/".join(f"{t[k]:g}" for k in t) or "-"   # noqa: E731
    # what a candidate changes, as the Models page says it ("PCIe share 0.35, draft floor 0.7")
    said = lambda t: ", ".join(f"{k.label} " + ("off" if k.key == "cpu_lane" and not t[k.key] else f"{t[k.key]:g}")  # noqa: E731
                               for k in plan.knobs if t[k.key] != k.default)
    tried: list = []                                   # [{what, gain}]: each value against the defaults, for the page
    dflt_rates: list = []                              # the defaults' rates in the knobs' engine (no gain kept: the speed)
    gain_all = 1.0                                     # what is kept against the defaults, both steps together
    try:
        report["default"] = {**dflt, **({plan.restart_flag: plan.restart_default} if plan.restart_flag else {})}
        if plan.knobs:
            s = Session(eng, ids_list)
            s.warm_up()
            try:
                # 1. each knob's values, the knobs before it at their best so far
                sweep: list[tuple[dict, float]] = []
                best = dict(dflt)
                for knob in plan.knobs:
                    mine = []
                    for v in knob.values:
                        check()
                        cand = dict(best, **{knob.key: v})
                        r = []
                        for i in range(SWEEP_PAIRS):
                            d, _, ri = paired(s, dflt, cand, flip=bool(i % 2))
                            r += ri
                            dflt_rates += d
                        mine.append((cand, gain(r)))
                        tried.append({"what": said(cand), "gain": round(gain(r), 3)})
                        say(f"    {knob.label} {v:g}: {100 * (gain(r) - 1):+.1f}% against the default")
                    sweep += mine
                    top = max(mine, key=lambda x: x[1]) if mine else None
                    if top and top[1] > 1.0:
                        best = top[0]
                report["sweep"] = {name(t): round(g, 3) for t, g in sweep}
                cand, g = max(sweep, key=lambda x: x[1]) if sweep else (dflt, 1.0)
                # 2. the best against the default again, CONFIRM_ROUNDS pairs: it must win each one
                if cand != dflt and g > 1.0 + MIN_GAIN:
                    rounds, all_r, rate_d, rate_c = [], [], [], []
                    for i in range(CONFIRM_ROUNDS):
                        check()
                        d, c, r = paired(s, dflt, cand, flip=bool(i % 2))
                        rounds.append(round(gain(r), 3))
                        all_r += r
                        rate_d += d
                        rate_c += c
                        dflt_rates += d
                    won = all(x > 1.0 for x in rounds) and sure_gain(all_r)
                    report["confirm"] = {"candidate": name(cand), "what": said(cand), "rounds": rounds,
                                         "gain": round(gain(all_r), 3), "kept": won}
                    say(f"    {name(cand)} again: {', '.join(f'{100 * (x - 1):+.1f}%' for x in rounds)}"
                        f" -> {'kept' if won else 'not kept (the default stays)'}")
                    if won:
                        chosen = cand
                        gain_all = gain(all_r)
                    base_rate = statistics.median([x for x in (rate_c if won else rate_d) if x > 0] or [0.0]) or None
            except OutOfTime:
                report["out_of_time"] = "sweep"
                say("    out of time: the default settings stay")
    finally:
        close(eng)
    for knob in plan.knobs:
        if chosen[knob.key] != knob.default:
            settings.update(knob.flags(chosen[knob.key]))
    # 3. fewer CPU threads (a restart each), with the chosen settings; the default is measured first and last, and a
    # count is kept only when it beats both by more than MIN_GAIN, for sure (a restart's cache and clocks are never the
    # same)
    d_w = plan.restart_default
    if plan.restart_flag and d_w and len(worker_candidates(d_w)) > 1 and "out_of_time" not in report and \
            plan.restart_if(chosen):
        tuned = list(base_args)
        for f, v in settings.items():
            tuned = with_arg(tuned, f, v)
        by_workers: dict = {}
        try:
            for w in worker_candidates(d_w) + [d_w]:
                check()
                say(f"  Measuring with {w} {plan.restart_label} (restarts the engine) ...")
                e = start_engine(with_arg(tuned, plan.restart_flag, None if w == d_w else str(w)))
                try:
                    sw = Session(e, ids_list)
                    sw.warm_up(1)
                    by_workers.setdefault(w, []).append(sw.rates() + sw.rates())
                    say(f"    {w}: {statistics.median([x for x in by_workers[w][-1] if x > 0] or [0.0]):.1f} tok/s")
                finally:
                    close(e)
        except OutOfTime:
            report["out_of_time"] = "threads"
            say("    out of time: the thread count stays")
        dw = by_workers.get(d_w, [])
        best_w, best_g = d_w, 1.0 + MIN_GAIN
        for w, runs in by_workers.items():
            if w == d_w or len(dw) < 2:
                continue
            g = min(gain(ratios(d, runs[0])) for d in dw)
            both = [math.sqrt(a * b) if a > 0 and b > 0 else 0.0 for a, b in zip(dw[0], dw[1])]  # the default's two
            if g > best_g and sure_gain(ratios(both, runs[0])):
                best_w, best_g = w, g
            tried.append({"what": f"{plan.restart_label} {w}", "gain": round(g, 3)})
        report["threads"] = {str(k): [round(statistics.median([x for x in r if x > 0] or [0.0]), 1) for r in v]
                             for k, v in by_workers.items()}
        if best_w != d_w:
            settings[plan.restart_flag] = str(best_w)
            gain_all *= best_g
            base_rate = statistics.median([x for x in by_workers[best_w][0] if x > 0] or [0.0])
        elif dw:
            base_rate = statistics.median([x for r in dw for x in r if x > 0] or [0.0])
    if base_rate is None and dflt_rates:               # (nothing confirmed, no thread step: the defaults' own speed)
        base_rate = statistics.median([x for x in dflt_rates if x > 0] or [0.0]) or None
    report["seconds"] = round(clock() - t0)
    report["tok_s"] = round(base_rate, 1) if base_rate else None
    # the speed before and after, for the Models page: what is kept is measured right beside the defaults, so the
    # defaults' speed is the kept one's over its gain (two engine starts differ by 10% on a laptop: never compared)
    report["gain"] = round(gain_all, 3)
    report["default_tok_s"] = round(base_rate / gain_all, 1) if base_rate else None
    report["tried"] = tried
    return {"settings": settings, "report": report, "family": family}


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


# what a calibration may set, per engine, and the product default each goes back to (None: the engine's own choice)
DEFAULTS = {
    "qwen": {"--pcie-frac": None, "--spec-min-p": "0.5", "--pool-workers": None},
    "gemma4": {"--cpu-threads": None, "--mtp-min-p": None},
    "ik2": {"--threads": None},
}


# what the Models page calls them
LABELS = {"--pcie-frac": "PCIe share", "--spec-min-p": "Draft floor", "--pool-workers": "CPU workers",
          "--cpu-threads": "CPU lane threads", "--mtp-min-p": "MTP floor", "--threads": "CPU threads"}


def tuning_of(args: list[str], family: str = "qwen") -> dict:
    """The settings a calibration may set, as `args` has them ({flag: value}, None: the engine's own choice)."""
    return {flag: arg_value(args, flag) for flag in DEFAULTS.get(family, DEFAULTS["qwen"])}


def at_defaults(args: list[str], family: str = "qwen") -> bool:
    """Whether `args` has the product defaults for every setting a calibration may set (nothing to reset)."""
    return tuning_of(args, family) == dict(DEFAULTS.get(family, DEFAULTS["qwen"]))


def apply(args: list[str], settings: dict, family: str = "qwen") -> list[str]:
    """`args` with the calibrated settings; a setting the calibration did not change goes back to the product
    default (Qwen4: setup's --spec-min-p 0.5, the engine's own PCIe share and worker count; Gemma 4 and Inkling: the
    engine's own), so an older calibration's values never linger."""
    out = list(args)
    for flag, default in DEFAULTS.get(family, DEFAULTS["qwen"]).items():
        out = with_arg(out, flag, settings.get(flag, default))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: calibrate.py <strata-*.json>")
    res = run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig")))
    print(json.dumps(res, indent=1))
