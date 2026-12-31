"""Tune the engine's hardware-dependent settings on this PC (run by hand or at the end of the setup, with a config).

Some settings depend on the machine more than on the model; the defaults are right for the 8 GB laptop Mantissa is
measured on (RTX 5070 Laptop, Core Ultra 9 285H, 32 GB), a guess on another PC.  Per engine:
  Qwen4 (mantissa)
    --pcie-frac     the share of the experts missing from VRAM that are copied over PCIe and run on the GPU instead of
                    on the CPU.  A fast PCIe link and a slow CPU want more; a laptop's x8 link or a fast CPU want less.
    the drafter     DFlash 2 (or Auto) against the MTP drafter, from the Models page only (the setup measures it in its
                    own speed calibration): a restart each, the current one measured before and after the other, and
                    the other kept only when it beats both by more than DRAFT_MARGIN, for sure.  On an RTX 30 card
                    (sm_86) DFlash 2's block can cost more than it saves.
    --pool-workers  the CPU threads that compute experts.  Every physical core is not always best: on hybrid CPUs the
                    efficiency cores can make the whole window wait for them, and on a Ryzen 9 the threads of one L3
                    wait for the other's.
  Gemma 4 (mantissa-gemma4)
    the CPU lane    on, or off (--cpu-threads 0): whether an expert missing from VRAM is computed by the CPU or copied
                    to the GPU.  It depends on the quant's types and on the CPU: a gain on UD-Q6_K, a loss on UD-Q2_K_XL
                    on the laptop.
    --mtp-min-p     how sure the MTP drafter must be to add another guess.
    --cpu-threads   the lane's threads, while it stays on.
  Inkling (mantissa-ik2) and Mistral 5 Nano (mantissa-nemochonk)
    --threads, --cpu-threads   their CPU threads.
The per-request ones are measured through one engine (`strata_tune` keys); the thread counts need a restart per value.
Decode speed only: the prompt path streams every expert whatever these settings say.

Single measurements are noisy by 10-15% on a laptop (measured on an RTX 5070 Laptop: the GPU at its power limit moves
its clock by hundreds of MHz, the adaptive expert tier keeps learning, greedy decoding does not always give the same
text, so the drafts accepted change), and a code prompt decodes much faster than prose.  Two starts of the engine differ
by up to 10% too, so the best thread count is started and measured again, with the default beside it, before it is kept.
So every value is measured
right beside the default, prompt by prompt (the two alternate which goes first from one prompt to the next, so a
GPU clock that drifts favours neither), and the best one is kept only when it beats the default in each of
CONFIRM_ROUNDS more rounds and by more than MIN_GAIN overall, for sure.  Each prompt is asked in both orders and the two
count as one: the second to answer finds the prompt's experts already in VRAM and can be 20% faster (an RTX 3070).
With each order judged by itself, three prompts gave two of the three to one side, the next round to the other, and
almost nothing won every round.

The defaults' side of a pair names no setting, so the engine runs it as it runs for the user: with DFlash 2 on an RTX 50
it sets its own PCIe share while it writes (generate.cpp's PcieAuto), and naming the share it started from held it there.

A slow PC's answers are shorter (ANSWER_S each), so a run takes about the same time everywhere.  With a budget
(MAX_SECONDS in the setup) what is left is planned as it goes: fewer values are tried, and the best of those tried is
still confirmed; what was not confirmed stays default.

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
DRAFT_MARGIN = 0.05                # the other drafter must beat the current one by this much (mantissa.py's DRAFTER_MARGIN)
DRAFT_NAMES = {"dflash2": "DFlash 2", "auto": "Auto", "mtp": "MTP", "none": "off"}
DRAFT_KEY = "drafting"             # a tuning's change of drafter, in installer.tuned.changed (not an engine flag)
PCIE_FRACS = (0.0, 0.35, 0.55, 0.75)             # Qwen4
GEMMA_MTP_MIN_PS = (0.4, 0.6, 0.8)                # Gemma 4's MTP drafter
SWEEP_PAIRS = 2                    # each value against the default, twice (once each going first)
CONFIRM_ROUNDS = 2                 # the best value against the default again, twice a round (once each going first): it
#                                    must win every round
CONFIRM_UNITS = CONFIRM_ROUNDS * 2 * 2             # ... in rates() runs
MAX_SECONDS = 480                  # the setup's budget: what does not fit in it is not tried (4-5 minutes on a laptop)
ANSWER_S = 4.0                     # what one answer may take, within MIN_NEW and MAX_NEW tokens (32 tok/s: MAX_NEW)
MIN_NEW, MAX_NEW = 32, 128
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


def worker_candidates(default: int, near: int = 0) -> list[int]:
    """The engine's own count, and fewer: two thirds and a half (at least 2), without repeats.  `near`: the threads that
    fit on the CPU's fast cores, or on one of its two L3s (the engine's INFO pool_near; 0: neither), in place of the
    nearest of the two: a Ryzen 9 7900 tries 11, 7 and 5, where its half was 6, one thread over on the other L3."""
    c = [default]
    for w in (round(default * 2 / 3), round(default / 2)):
        if w >= 2 and w not in c:
            c.append(w)
    if 2 <= near < default and near not in c:
        less = c[1:]
        if less:
            less.remove(min(less, key=lambda w: (abs(w - near), w)))
        c = [default, *sorted([*less, near], reverse=True)]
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

    def __init__(self, engine, ids_list, cancel: threading.Event | None = None, max_new: int = MAX_NEW):
        self.engine = engine
        self.ids_list = ids_list
        self.cancel = cancel
        self.max_new = max_new

    def one(self, ids, tune: dict | None = None) -> float:
        """Decode tok/s for one prompt (0.0 when it gave too few tokens to say)."""
        ev = self.cancel if self.cancel is not None else threading.Event()
        if ev.is_set():
            raise Cancelled()
        sampling = {"temperature": 0}
        if tune:
            sampling["strata_tune"] = tune
        n = sum(1 for t in self.engine.generate(ids, self.max_new, sampling, ev) if t is not None)
        if ev.is_set():
            raise Cancelled()
        ms = (self.engine.last or {}).get("decode_ms") or 0.0
        return n / (ms / 1000.0) if n > 8 and ms > 0 else 0.0

    def rates(self, tune: dict | None = None) -> list[float]:
        return [self.one(ids, tune) for ids in self.ids_list]

    def rates_pair(self, a: dict | None, b: dict | None, flip: bool = False) -> tuple[list[float], list[float]]:
        """`a` and `b` prompt by prompt, back to back, alternating which goes first (a first on the first prompt, or b
        with flip), so a clock that drifts favours neither.  The second to answer a prompt finds its experts in the
        cache: only this run and its flip, counted as one (as_one), are fair to both."""
        ra, rb = [], []
        for i, ids in enumerate(self.ids_list):
            if (i + int(flip)) % 2 == 0:
                ra.append(self.one(ids, a))
                rb.append(self.one(ids, b))
            else:
                rb.append(self.one(ids, b))
                ra.append(self.one(ids, a))
        return ra, rb

    def rate(self, tune: dict | None = None) -> float:
        r = [x for x in self.rates(tune) if x > 0]
        return statistics.median(r) if r else 0.0

    def warm_up(self, rounds: int = 2) -> list[float]:
        last: list[float] = []
        for _ in range(rounds):
            last = self.rates()
        return last


def answer_tokens(tok_s: float | None) -> int:
    """How many tokens an answer of the measurements has on a PC that writes at tok_s."""
    return int(min(MAX_NEW, max(MIN_NEW, tok_s * ANSWER_S))) if tok_s else MAX_NEW


def estimate_s(family: str, tok_s: float | None, load_s: float | None, drafter: bool = False) -> int | None:
    """About how long a tuning with no budget takes on a PC that writes at tok_s and loads the model in load_s; None
    when it can't say (llama.cpp's depends on what is on the GPU)."""
    if not tok_s or not load_s or family not in ("qwen", "gemma4", "ik2", "mistral5"):
        return None
    # three thread counts and the default again; the model back (a count that wins takes two starts more, to confirm it)
    threads, starts = 4 * 3, 1 + 4 + 1
    rounds = threads
    if family not in ("ik2", "mistral5"):
        values = len(PCIE_FRACS) - 1 if family == "qwen" else 1 + len(GEMMA_MTP_MIN_PS) - 1
        rounds += 2 + values * SWEEP_PAIRS * 2 + CONFIRM_UNITS
    if drafter:
        rounds, starts = rounds + 5, starts + 2
    tokens = len(PROMPTS) * (MAX_NEW + (rounds - 1) * answer_tokens(tok_s))
    return round(tokens / tok_s + 0.3 * len(PROMPTS) * rounds + starts * load_s)


def ratios(a: list[float], b: list[float]) -> list[float]:
    """b over a, prompt by prompt (a prompt that failed on either side is left out)."""
    return [y / x for x, y in zip(a, b) if x > 0 and y > 0]


def as_one(*runs: list[float]) -> list[float]:
    """Several runs of the same prompts as one: each prompt's geometric mean (0.0 where one of its runs failed)."""
    return [math.prod(x) ** (1 / len(x)) if min(x) > 0 else 0.0 for x in zip(*runs)]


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


class Cancelled(Exception):
    """The user cancelled the tuning from the live tuning screen (or closed the window)."""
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
                 restart_label: str = "CPU threads", restart_if=None, restart_near: int = 0):
        self.family, self.knobs = family, knobs
        self.restart_near = restart_near                # worker_candidates' near
        self.restart_flag, self.restart_default, self.restart_label = restart_flag, restart_default, restart_label
        self.restart_if = restart_if or (lambda chosen: True)


def _num(info: dict, key: str, default: float) -> float:
    try:
        return float(info.get(key, default))
    except (TypeError, ValueError):
        return default


def plan_for(family: str, info: dict) -> Plan:
    """Qwen4 (mantissa): the PCIe share per request, the expert pool's workers by restart.
    Gemma 4 (mantissa-gemma4): the CPU lane on or off and the MTP drafter's floor per request, the lane's threads by
    restart (only while the lane stays on).  Inkling (mantissa-ik2), Mistral 5 Nano (mantissa-nemochonk): their CPU
    threads by restart."""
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
    if family == "mistral5":
        return Plan(family, [], "--cpu-threads", int(_num(info, "cpu_threads", 0)) or None)
    knobs = [Knob("pcie_frac", "PCIe share", _num(info, "pcie_frac", 0.55), PCIE_FRACS,
                  lambda v: {"--pcie-frac": f"{v:.2f}"})]
    return Plan("qwen", knobs, "--pool-workers", int(_num(info, "pool_workers", 0)) or None, "CPU workers",
                restart_near=int(_num(info, "pool_near", 0)))


def drafter_alternative(cfg: dict) -> dict | None:
    """The drafter a tuning measures against the one the Qwen config drafts with: the MTP drafter against DFlash 2
    (alone or Auto), DFlash 2 against the MTP drafter when the config keeps it switched off.  {"current", "other",
    "args": the config's arguments drafting with the other, as the Models page's Drafting writes them}, or None (another
    engine, drafting off, a drafter missing on this PC)."""
    try:
        from serve import models
        if models.family(cfg) != "qwen":
            return None
        cur = models.settings_of(cfg).get("draft")
        other = "mtp" if cur in ("dflash2", "auto") else "dflash2" if cur == "mtp" else None
        if other is None or other not in (models.choices(cfg).get("draft") or []):
            return None
        alt = models.apply(cfg, {"draft": other})
    except Exception:                                   # (a config it can't read: the drafter is not measured)
        return None
    return {"current": cur, "other": other, "args": [str(a) for a in alt.get("args") or []]}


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


def run(cfg: dict, say=print, start_engine=None, on_progress=None, cancel: threading.Event | None = None,
        budget_s: float | None = MAX_SECONDS, drafters: bool = False) -> dict:
    """Measure on the engine `cfg` describes; returns {"settings": {flag: value}, "report": {...}, "family": ...}.
    `start_engine(args)` returns a started engine (serve.server.StrataEngine or a stand-in in tests).
    `on_progress(snapshot)` receives live step/ETA snapshots; `cancel` stops cleanly and raises Cancelled;
    `budget_s=None` runs all steps without a time cutoff; `drafters`: the other drafter measured too (drafter_alternative)."""
    if start_engine is None:
        from serve.server import StrataEngine, child_env, llamacpp
        from serve.models import family as family_of

        def start_engine(args):
            if family_of(cfg) == "llama":
                eng = llamacpp.LlamaEngine(cfg["exe"], [*args, "--log-verbosity", "4"], cwd=cfg.get("cwd"),
                                           log=cfg.get("log"), env=child_env(cfg), start=False)
                eng.lenient = False
                return eng
            return StrataEngine(cfg["exe"], args, cwd=cfg.get("cwd"), log=cfg.get("log"), env=child_env(cfg))
    from serve import models
    family = models.engine(cfg)
    if family == "llama":
        import calibrate_llama
        import engine_choice
        # (from the defaults: Drafting on, where an earlier tuning turned it off too)
        plain, drafting = engine_choice.split_drafting({**cfg, "args": apply([str(a) for a in cfg["args"]], {}, "llama")})
        plain = models.llama_args({**cfg, "args": [*plain, "--spec-type", "none"]}) if drafting else models.llama_args(cfg)
        return calibrate_llama.measure(plain, start_engine, say, budget_s, on_progress, cancel, drafting=drafting,
                                       sampling=cfg.get("sampling"))
    ids_list = prompt_ids(Path(cfg["tokenizer"]))
    args = list(cfg["args"])
    if family == "qwen" and isinstance(cfg.get("gpu"), list) and "--layer-split" not in args:
        args += ["--layer-split", str(cfg.get("layer_split") or "auto")]   # several cards: measured as it runs
    drafter = drafter_alternative(cfg) if drafters else None
    return measure(args, ids_list, start_engine, say, budget_s=budget_s, family=family,
                   on_progress=on_progress, cancel=cancel, drafter=drafter)


def initial_steps(family: str = "qwen", prep_detail: str = "Loading the model…", drafter: bool = False) -> list[dict]:
    """Expected tuning steps shown from second 0 (before the engine finishes loading and reports its exact plan)."""
    row = lambda sid, label, state="wait", detail=None: {  # noqa: E731
        "id": sid, "label": label, "state": state, "detail": detail,
        "sub_frac": None, "result": None, "elapsed_s": None,
        "est_s": None, "rem_s": None, "ends_in_s": None, "positive": False,
    }
    steps = [row("prep", "Prepare engine for tuning", "run", prep_detail)]
    if family == "qwen":
        steps += [
            row("baseline", "Measure baseline (defaults)"),
        ] + ([row("drafter", "Compare drafters")] if drafter else []) + [
            row("knob_pcie_frac", "Test PCIe share"),
            row("confirm", f"Confirm winner vs defaults ({CONFIRM_ROUNDS} rounds)"),
            row("threads", "Test CPU workers"),
            row("save", "Save fastest settings & reload model"),
        ]
    elif family == "gemma4":
        steps += [
            row("baseline", "Measure baseline (defaults)"),
            row("knob_cpu_lane", "Test CPU lane"),
            row("confirm", f"Confirm winner vs defaults ({CONFIRM_ROUNDS} rounds)"),
            row("threads", "Test CPU lane threads"),
            row("save", "Save fastest settings & reload model"),
        ]
    elif family == "llama":
        steps += [
            row("baseline", "Measure baseline (defaults)"),
            row("drafting", "Test without drafting"),
            row("fit", "Test what goes on the GPU"),
            row("threads", "Test CPU threads"),
            row("ubatch", "Test the prompt batch"),
            row("confirm", "Confirm winner vs defaults"),
            row("save", "Save fastest settings & reload model"),
        ]
    else:
        steps += [
            row("threads", "Test CPU threads"),
            row("save", "Save fastest settings & reload model"),
        ]
    return steps


def measure(base_args: list[str], ids_list, start_engine, say=print, budget_s: float | None = MAX_SECONDS,
            clock=time.monotonic, family: str = "qwen", on_progress=None,
            cancel: threading.Event | None = None, drafter: dict | None = None) -> dict:
    """Every value is measured against the default right beside it, prompt by prompt; the best is confirmed in
    CONFIRM_ROUNDS more rounds (each prompt in both orders, counted as one) and kept only when it wins every one of them
    and its gain is sure (sure_gain).  A thread count needs a start of its own: the best is started once more, the default after
    it, and kept only when it wins again by more than MIN_GAIN; one that does not run is left out.  With a `budget_s`, values that would not leave the time to confirm are not tried, and what
    was not confirmed stays default.  When `cancel` is set, stops cleanly and raises Cancelled.  `drafter`
    (drafter_alternative's): the other drafter measured first, by restart, between two runs of the current one; the
    knobs are then measured with the drafter kept.  The result's "draft" names the other drafter when it is kept, else
    None."""
    t0 = clock()
    report: dict = {"family": family}
    settings: dict = {}

    def check(budget: bool = True):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if budget and budget_s is not None and clock() - t0 > budget_s:
            raise OutOfTime()

    # Live progress tracker (step list, per-step state, baseline/best tok/s, dynamic ETA).
    # Pre-populate the expected steps from second 0 so the UI never jumps from 1 row to 7 after loading.
    steps: list[dict] = initial_steps(family, drafter=bool(drafter))
    rate_samples: list[float] = []                     # wall seconds per single Session.rates() call
    answer_len: list = [None]                          # the tokens of each answer (answer_tokens), once known
    load_s_est = [0.0]
    work = {"done_units": 0, "total_units": 1, "done_restarts": 0, "total_restarts": 0,
            "baseline_tok_s": None, "best_tok_s": None, "best_gain": 1.0, "best_label": None, "current_tok_s": None}

    def _med(xs):
        pos = [x for x in xs if x > 0]
        return statistics.median(pos) if pos else None

    def _step(sid: str) -> dict | None:
        return next((x for x in steps if x["id"] == sid), None)

    def _avg_rate_s() -> float | None:
        return sum(rate_samples) / len(rate_samples) if rate_samples else None

    def room(units: int, starts: int = 0) -> bool:
        """Whether that many more rates() and engine starts fit in the budget, as long as those so far took."""
        return budget_s is None or clock() - t0 + units * (_avg_rate_s() or 0.0) + starts * load_s_est[0] <= budget_s

    def _eta_s() -> float | None:
        avg = _avg_rate_s()
        if avg is None:
            return None
        rem_u = max(0, work["total_units"] - work["done_units"])
        rem_r = max(0, work["total_restarts"] - work["done_restarts"])
        return rem_u * avg + rem_r * load_s_est[0]

    def _refresh_step_ests():
        avg = _avg_rate_s()
        if avg is None:
            return
        cum = 0.0
        for st in steps:
            if st["state"] == "run":
                rem_u = max(0, st.get("_units", 0) - st.get("_done_units", 0))
                rem_r = max(0, st.get("_restarts", 0) - st.get("_done_restarts", 0))
                rem = rem_u * avg + rem_r * load_s_est[0]
                cum += rem
                st["rem_s"] = round(rem) if (rem_u or rem_r) else None
                st["ends_in_s"] = round(cum) if cum > 0 else None
            elif st["state"] == "wait":
                dur = st.get("_units", 0) * avg + st.get("_restarts", 0) * load_s_est[0]
                cum += dur
                st["est_s"] = round(dur) if dur > 0 else None
                st["rem_s"] = None
                st["ends_in_s"] = round(cum) if cum > 0 else None
            else:
                st["rem_s"] = None
                st["ends_in_s"] = None

    def emit(phase: str = "running"):
        if on_progress is None:
            return
        _refresh_step_ests()
        done_steps = sum(1 for x in steps if x["state"] in ("done", "skip"))
        run_step = next((i for i, x in enumerate(steps) if x["state"] == "run"), None)
        step_idx = (run_step + 1) if run_step is not None else min(done_steps, len(steps))
        total_u = max(1, work["total_units"])
        frac = min(0.98, work["done_units"] / total_u) if phase == "running" else (1.0 if phase == "done" else work["done_units"] / total_u)
        on_progress({
            "phase": phase,
            "step_index": step_idx,
            "step_count": len(steps),
            "frac": round(frac, 4),
            "elapsed_s": round(max(0.0, clock() - t0), 1),
            "eta_s": round(_eta_s()) if _eta_s() is not None and phase == "running" else None,
            "baseline_tok_s": round(work["baseline_tok_s"], 1) if work["baseline_tok_s"] else None,
            "best_tok_s": round(work["best_tok_s"], 1) if work["best_tok_s"] else None,
            "best_gain": round(work["best_gain"], 4),
            "best_label": work["best_label"],
            "current_tok_s": round(work["current_tok_s"], 1) if work["current_tok_s"] else None,
            "steps": [{k: v for k, v in st.items() if not k.startswith("_")} for st in steps],
        })

    def timed_rates(sess: Session, tune: dict | None = None) -> list[float]:
        first = answer_len[0] is None                  # (the first round of all says how long the answers are)
        sess.max_new = answer_len[0] or MAX_NEW
        t_a = clock()
        vals = sess.rates(tune)
        took = max(0.0, clock() - t_a)
        if first:
            answer_len[0] = answer_tokens(_med(vals))
            took *= answer_len[0] / MAX_NEW
        rate_samples.append(took)
        work["done_units"] += 1
        cur_st = next((x for x in steps if x["state"] == "run"), None)
        if cur_st is not None:
            cur_st["_done_units"] = cur_st.get("_done_units", 0) + 1
        m = _med(vals)
        if m:
            work["current_tok_s"] = m
        return vals

    def timed_paired(sess: Session, df: dict, ca: dict, flip: bool = False):
        sess.max_new = answer_len[0] or MAX_NEW
        own = lambda t: {k: v for k, v in t.items() if v != dflt.get(k)} or None   # noqa: E731 - (the defaults: unnamed)
        t_a = clock()
        d, c = sess.rates_pair(own(df), own(ca), flip)   # (prompt by prompt, alternating which goes first)
        half = max(0.0, clock() - t_a) / 2.0
        rate_samples.extend((half, half))
        work["done_units"] += 2
        cur_st = next((x for x in steps if x["state"] == "run"), None)
        if cur_st is not None:
            cur_st["_done_units"] = cur_st.get("_done_units", 0) + 2
        m = _med(c)
        if m:
            work["current_tok_s"] = m
        return d, c

    emit("running")
    say("  Loading the model for the measurements ...")
    base_args = apply(base_args, {}, family)           # the product defaults: what the measurements must beat
    if family != "qwen" or not drafter or not drafter.get("args"):
        drafter = None
    alt_args = apply(drafter["args"], {}, family) if drafter else None
    t_load0 = clock()
    eng = start_engine(base_args)
    live = [eng]                                       # the engine running now (the drafter step restarts it)
    load_s_est[0] = max(1.0, clock() - t_load0)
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
    draft_kept = None                                  # the other drafter, when it is kept

    # Build the complete step plan now that the engine reported its knobs and worker count
    d_w = plan.restart_default
    w_cands = worker_candidates(d_w, plan.restart_near) if (plan.restart_flag and d_w) else []
    has_threads = bool(plan.restart_flag and d_w and len(w_cands) > 1)
    steps[0].update(state="done", detail=None, elapsed_s=round(load_s_est[0]), result="Done")
    del steps[1:]
    total_units = 0
    total_restarts = 0

    def knob_steps(pl: Plan) -> tuple[list[dict], int]:
        out, units = [], 0
        for knob in pl.knobs:
            vals_str = " / ".join("off" if knob.key == "cpu_lane" and not v else f"{v:g}" for v in knob.values)
            u = len(knob.values) * SWEEP_PAIRS * 2
            out.append({"id": f"knob_{knob.key}", "label": f"Test {knob.label} ({vals_str})", "state": "wait",
                        "detail": None, "sub_frac": None, "result": None, "elapsed_s": None, "est_s": None,
                        "positive": False, "_units": u, "_restarts": 0})
            units += u
        if pl.knobs:
            out.append({"id": "confirm", "label": f"Confirm winner vs defaults ({CONFIRM_ROUNDS} rounds)",
                        "state": "wait", "detail": None, "sub_frac": None, "result": None, "elapsed_s": None,
                        "est_s": None, "positive": False, "_units": CONFIRM_UNITS, "_restarts": 0})
            units += CONFIRM_UNITS
        return out, units

    if plan.knobs or drafter:
        steps.append({"id": "baseline", "label": "Measure baseline (defaults)", "state": "wait", "detail": None,
                      "sub_frac": None, "result": None, "elapsed_s": None, "est_s": None, "positive": False,
                      "_units": 2, "_restarts": 0})
        total_units += 2
    if drafter:
        # the other drafter (a start: warm-up + 2), then the current one again (a start: warm-up + 1)
        steps.append({"id": "drafter", "label": f"Test {DRAFT_NAMES.get(drafter['other'], drafter['other'])} drafter",
                      "state": "wait", "detail": None, "sub_frac": None, "result": None, "elapsed_s": None,
                      "est_s": None, "positive": False, "_units": 5, "_restarts": 2})
        total_units += 5
        total_restarts += 2
    ks, ku = knob_steps(plan)
    steps += ks
    total_units += ku
    if has_threads:
        w_runs = len(w_cands) + 1 + 2                  # each candidate, the default again, then the best and the default
        w_units = w_runs * 3                           # 1 warm-up + 2 measured rates() per worker run
        w_str = " / ".join(str(w) for w in w_cands)
        steps.append({"id": "threads", "label": f"Test {plan.restart_label} ({w_str})", "state": "wait",
                      "detail": None, "sub_frac": None, "result": None, "elapsed_s": None, "est_s": None,
                      "positive": False, "_units": w_units, "_restarts": w_runs})
        total_units += w_units
        total_restarts += w_runs
    steps.append({"id": "save", "label": "Save fastest settings & reload model", "state": "wait", "detail": None,
                  "sub_frac": None, "result": None, "elapsed_s": None, "est_s": round(load_s_est[0]),
                  "positive": False, "_units": 0, "_restarts": 1})
    work["total_units"] = max(1, total_units)
    work["total_restarts"] = total_restarts + 1
    emit("running")

    try:
        check(budget=False)
        report["default"] = {**dflt, **({plan.restart_flag: plan.restart_default} if plan.restart_flag else {})}
        if plan.knobs or drafter:
            s = Session(eng, ids_list, cancel=cancel)
            st_base = _step("baseline")
            t_b0 = clock() if on_progress is not None else 0.0
            st_base.update(state="run", detail="Warming up (1 of 2)…", sub_frac=0.0)
            emit("running")
            timed_rates(s)
            st_base.update(detail="Measuring defaults (2 of 2)…", sub_frac=0.5)
            emit("running")
            warm = timed_rates(s)
            b_med = _med(warm)
            if b_med:
                work["baseline_tok_s"] = b_med
                work["best_tok_s"] = b_med
            st_base.update(state="done", detail=None, sub_frac=None,
                           elapsed_s=round(clock() - t_b0) if on_progress is not None else None,
                           result=f"{b_med:.1f} tok/s" if b_med else "Done")
            emit("running")
            try:
                # 0. the other drafter: a start of its own, between the current one's first run (the baseline) and a
                # second; kept only when it beats both by more than DRAFT_MARGIN, for sure (two starts differ by up to
                # 10% on a laptop, so one run of each would crown either)
                if drafter:
                    cur_n = DRAFT_NAMES.get(drafter["current"], drafter["current"])
                    oth_n = DRAFT_NAMES.get(drafter["other"], drafter["other"])
                    st_d = _step("drafter")
                    t_d0 = clock() if on_progress is not None else 0.0
                    check()
                    st_d.update(state="run", detail=f"Loading the {oth_n} drafter…", sub_frac=0.0)
                    emit("running")
                    close(live[0])
                    say(f"  Measuring the {oth_n} drafter (restarts the engine) ...")
                    t_r0 = clock()
                    b1, b2, d_err = [], [], None
                    try:
                        live[0] = start_engine(alt_args)
                        load_s_est[0] = 0.5 * load_s_est[0] + 0.5 * max(1.0, clock() - t_r0)
                        sd = Session(live[0], ids_list, cancel=cancel)
                        st_d.update(detail=f"Measuring the {oth_n} drafter…", sub_frac=0.2)
                        emit("running")
                        timed_rates(sd)
                        b1 = timed_rates(sd)
                        b2 = timed_rates(sd)
                    except (Cancelled, OutOfTime):
                        raise
                    except Exception as e:  # noqa: BLE001 - it did not start or answer: the current drafter stays
                        d_err = str(e)[:200]
                        say(f"    the {oth_n} drafter did not run ({d_err}): {cur_n} stays")
                    work["done_restarts"] += 1
                    st_d["_done_restarts"] = 1
                    close(live[0])
                    check()
                    st_d.update(detail=f"Measuring the {cur_n} drafter again…", sub_frac=0.6)
                    emit("running")
                    t_r0 = clock()
                    live[0] = start_engine(base_args)
                    load_s_est[0] = 0.5 * load_s_est[0] + 0.5 * max(1.0, clock() - t_r0)
                    work["done_restarts"] += 1
                    st_d["_done_restarts"] = 2
                    s = Session(live[0], ids_list, cancel=cancel)
                    timed_rates(s)
                    a2 = timed_rates(s)
                    a1 = warm
                    g_d = min(gain(ratios(a, b1) + ratios(a, b2)) for a in (a1, a2)) if b1 and b2 else 0.0
                    both = as_one(a1, a2)
                    kept_d = g_d > 1.0 + DRAFT_MARGIN and sure_gain(ratios(both, b1) + ratios(both, b2), DRAFT_MARGIN)
                    report["drafter"] = {"current": drafter["current"], "other": drafter["other"],
                                         "gain": round(g_d, 3), "kept": kept_d, "error": d_err,
                                         "tok_s": {drafter["current"]: round(_med(a1 + a2) or 0.0, 1),
                                                   drafter["other"]: round(_med(b1 + b2) or 0.0, 1)}}
                    if d_err is None:
                        tried.append({"what": f"Drafting {oth_n}", "gain": round(g_d, 3)})
                    say(f"    {oth_n} drafter: {100 * (g_d - 1):+.1f}% against {cur_n}"
                        f" -> {'kept' if kept_d else 'not kept'}")
                    if kept_d:
                        # the knobs are measured with the drafter kept: its own engine
                        draft_kept = drafter["other"]
                        gain_all = g_d
                        close(live[0])
                        live[0] = start_engine(alt_args)
                        base_args = alt_args
                        s = Session(live[0], ids_list, cancel=cancel)
                        timed_rates(s)
                        plan = plan_for(family, dict(getattr(live[0], "info", {}) or {}))
                        dflt = {k.key: k.default for k in plan.knobs}
                        chosen = dict(dflt)
                        report["default"] = {**dflt, **({plan.restart_flag: plan.restart_default}
                                                        if plan.restart_flag else {})}
                        old = [x for x in steps if x["id"].startswith("knob_") or x["id"] == "confirm"]
                        work["total_units"] -= sum(x.get("_units", 0) for x in old)
                        steps[:] = [x for x in steps if x not in old]
                        ks, ku = knob_steps(plan)
                        at = steps.index(st_d) + 1
                        steps[at:at] = ks
                        work["total_units"] += ku
                        work["best_gain"] = g_d
                        work["best_label"] = f"Drafting {oth_n}"
                        if work["baseline_tok_s"]:
                            work["best_tok_s"] = work["baseline_tok_s"] * g_d
                    st_d.update(state="done", detail=None, sub_frac=None,
                                elapsed_s=round(clock() - t_d0) if on_progress is not None else None,
                                result=(f"{oth_n} faster ({100 * (g_d - 1):+.1f}%)" if kept_d
                                        else f"{cur_n} stays"), positive=kept_d)
                    emit("running")
                # 1. each knob's values, the knobs before it at their best so far
                sweep: list[tuple[dict, float]] = []
                best = dict(dflt)
                for knob in plan.knobs:
                    st_k = _step(f"knob_{knob.key}")
                    t_k0 = clock() if on_progress is not None else 0.0
                    total_p = max(1, len(knob.values) * SWEEP_PAIRS)
                    done_p = 0
                    st_k.update(state="run", detail="Starting…", sub_frac=0.0)
                    emit("running")
                    mine = []
                    for i_v, v in enumerate(knob.values):
                        check(budget=False)
                        if not room(SWEEP_PAIRS * 2 + CONFIRM_UNITS):   # (the time to confirm the best so far stays)
                            report["out_of_time"] = "sweep"
                            work["done_units"] += (len(knob.values) - i_v) * SWEEP_PAIRS * 2
                            break
                        cand = dict(best, **{knob.key: v})
                        v_txt = "off" if knob.key == "cpu_lane" and not v else f"{v:g}"
                        runs = []
                        for i in range(SWEEP_PAIRS):
                            st_k.update(detail=f"Testing {v_txt} — pass {i + 1} of {SWEEP_PAIRS}…",
                                        sub_frac=done_p / total_p)
                            emit("running")
                            d, c_r = timed_paired(s, dflt, cand, flip=bool(i % 2))
                            runs.append((d, c_r))
                            dflt_rates += d
                            done_p += 1
                            st_k.update(sub_frac=done_p / total_p)
                            if _med(dflt_rates):        # (the knobs' default runs the kept drafter: over its gain)
                                work["baseline_tok_s"] = _med(dflt_rates) / gain_all
                                work["best_tok_s"] = work["baseline_tok_s"] * work["best_gain"]
                            emit("running")
                        cand_g = gain(ratios(*(as_one(*x) for x in zip(*runs))))
                        mine.append((cand, cand_g))
                        tried.append({"what": said(cand), "gain": round(cand_g, 3)})
                        if gain_all * cand_g > work["best_gain"] and work["baseline_tok_s"]:
                            work["best_gain"] = gain_all * cand_g
                            work["best_tok_s"] = work["baseline_tok_s"] * work["best_gain"]
                            work["best_label"] = said(cand)
                        say(f"    {knob.label} {v:g}: {100 * (cand_g - 1):+.1f}% against the default")
                    sweep += mine
                    top = max(mine, key=lambda x: x[1]) if mine else None
                    if top and top[1] > 1.0:
                        best = top[0]
                    top_v = top[0][knob.key] if top else None
                    top_txt = ("off" if knob.key == "cpu_lane" and not top_v else f"{top_v:g}") if top_v is not None else ""
                    if top and top[1] > 1.0 + MIN_GAIN:
                        st_k.update(state="done", detail=None, sub_frac=None,
                                    elapsed_s=round(clock() - t_k0) if on_progress is not None else None,
                                    result=f"Best: {top_txt} ({100 * (top[1] - 1):+.1f}%)", positive=True)
                    elif not top:
                        st_k.update(state="skip", detail=None, sub_frac=None, result="Skipped (no time left)")
                    else:
                        st_k.update(state="done", detail=None, sub_frac=None,
                                    elapsed_s=round(clock() - t_k0) if on_progress is not None else None,
                                    result="Defaults fastest", positive=False)
                    emit("running")
                report["sweep"] = {name(t): round(g, 3) for t, g in sweep}
                cand, g = max(sweep, key=lambda x: x[1]) if sweep else (dflt, 1.0)
                st_c = _step("confirm") or {}
                # 2. the best against the default again, CONFIRM_ROUNDS rounds: it must win each one
                if cand != dflt and g > 1.0 + MIN_GAIN:
                    t_c0 = clock() if on_progress is not None else 0.0
                    rounds, all_r, rate_d, rate_c = [], [], [], []
                    for i in range(CONFIRM_ROUNDS):
                        check(budget=False)
                        st_c.update(state="run", detail=f"Round {i + 1} of {CONFIRM_ROUNDS} ({said(cand)})…",
                                    sub_frac=i / CONFIRM_ROUNDS)
                        emit("running")
                        (d, c), (d2, c2) = (timed_paired(s, dflt, cand, flip=f) for f in (False, True))
                        r = ratios(as_one(d, d2), as_one(c, c2))
                        rounds.append(round(gain(r), 3))
                        all_r += r
                        rate_d += d + d2
                        rate_c += c + c2
                        dflt_rates += d + d2
                        st_c.update(sub_frac=(i + 1) / CONFIRM_ROUNDS)
                        emit("running")
                    won = all(x > 1.0 for x in rounds) and sure_gain(all_r)
                    report["confirm"] = {"candidate": name(cand), "what": said(cand), "rounds": rounds,
                                         "gain": round(gain(all_r), 3), "kept": won}
                    say(f"    {name(cand)} again: {', '.join(f'{100 * (x - 1):+.1f}%' for x in rounds)}"
                        f" -> {'kept' if won else 'not kept (the default stays)'}")
                    if won:
                        chosen = cand
                        gain_all *= gain(all_r)                # (the drafter's gain, when one was kept, times this)
                        work["best_gain"] = gain_all
                    else:
                        work["best_gain"] = gain_all
                        work["best_label"] = f"Drafting {DRAFT_NAMES.get(draft_kept, draft_kept)}" if draft_kept else None
                    base_rate = statistics.median([x for x in (rate_c if won else rate_d) if x > 0] or [0.0]) or None
                    if base_rate:
                        work["best_tok_s"] = base_rate
                        work["baseline_tok_s"] = base_rate / gain_all
                    st_c.update(state="done", detail=None, sub_frac=None,
                                elapsed_s=round(clock() - t_c0) if on_progress is not None else None,
                                result=f"Kept ({100 * (gain(all_r) - 1):+.1f}%)" if won else "Not kept (defaults stay)",
                                positive=won)
                    emit("running")
                else:
                    work["done_units"] += CONFIRM_UNITS
                    st_c.update(state="skip", detail=None, sub_frac=None, result="Skipped (defaults ahead)")
                    emit("running")
            except OutOfTime:
                report["out_of_time"] = "sweep"
                say("    out of time: the default settings stay")
    finally:
        close(live[0])
    for knob in plan.knobs:
        if chosen[knob.key] != knob.default:
            settings.update(knob.flags(chosen[knob.key]))
    # 3. fewer CPU threads (a restart each), with the chosen settings; the default is measured first and last, and a
    # count is kept only when it beats both by more than MIN_GAIN, for sure, and then once more, started again with the
    # default after it (a restart's cache and clocks are never the same)
    st_t = _step("threads")
    w_seq = w_cands + [d_w]
    if has_threads and plan.restart_if(chosen):
        while len(w_seq) > 2 and not room(3 * len(w_seq) + 6, len(w_seq) + 2):   # (fewer counts; one alone says nothing)
            del w_seq[-2]
            work["total_units"] -= 3
            work["total_restarts"] -= 1
            report["out_of_time"] = report.get("out_of_time") or "threads"
    if has_threads and len(w_seq) > 2 and plan.restart_if(chosen):
        t_t0 = clock() if on_progress is not None else 0.0
        tuned = list(base_args)
        for f, v in settings.items():
            tuned = with_arg(tuned, f, v)
        by_workers: dict = {}
        failed: dict = {}                              # {count: why it did not run}
        st_t.update(label=f"Test {plan.restart_label} ({' / '.join(str(w) for w in w_seq[:-1])})",
                    _units=3 * len(w_seq) + 6, _restarts=len(w_seq) + 2)

        def run_count(w: int) -> list[float] | None:
            """The engine started with w threads: its rates (a warm-up, then two rounds), or None when it does not run
            (the other counts, and what is already kept, stay)."""
            units, e = work["done_units"] + 3, None
            t_r0 = clock()
            try:
                e = start_engine(with_arg(tuned, plan.restart_flag, None if w == d_w else str(w)))
                load_s_est[0] = 0.5 * load_s_est[0] + 0.5 * max(1.0, clock() - t_r0)
                check(budget=False)
                sw = Session(e, ids_list, cancel=cancel)
                timed_rates(sw)
                emit("running")
                r = timed_rates(sw)
                emit("running")
                r = r + timed_rates(sw)
                say(f"    {w}: {statistics.median([x for x in r if x > 0] or [0.0]):.1f} tok/s")
                return r
            except (Cancelled, OutOfTime):
                raise
            except Exception as err:  # noqa: BLE001 - this count is left out
                failed[w] = str(err)[:200]
                say(f"    {w} {plan.restart_label} did not run ({failed[w]}): left out")
                st_t["_done_units"] = st_t.get("_done_units", 0) + units - work["done_units"]
                work["done_units"] = units
                return None
            finally:
                work["done_restarts"] += 1
                st_t["_done_restarts"] = st_t.get("_done_restarts", 0) + 1
                if e is not None:
                    close(e)

        for idx, w in enumerate(w_seq):
            check(budget=False)
            if 0 < idx < len(w_seq) - 1 and not room(12, 4):   # (its run, the default's second and the confirmation)
                report["out_of_time"] = report.get("out_of_time") or "threads"
                continue
            if idx == len(w_seq) - 1 and len(by_workers) < 2:   # (no other count measured: nothing to compare)
                break
            st_t.update(state="run", detail=f"Testing {w} {plan.restart_label} ({idx + 1} of {len(w_seq)})…",
                        sub_frac=idx / (len(w_seq) + 2))
            emit("running")
            say(f"  Measuring with {w} {plan.restart_label} (restarts the engine) ...")
            r = run_count(w)
            if r is None and w == d_w:                 # (nothing to compare the others with)
                break
            if r is not None:
                by_workers.setdefault(w, []).append(r)
                if work["baseline_tok_s"] is None and w == d_w and _med(r):
                    work["baseline_tok_s"] = work["best_tok_s"] = _med(r)
            st_t.update(sub_frac=(idx + 1) / (len(w_seq) + 2))
            emit("running")
        dw = by_workers.get(d_w, [])
        best_w, best_g = d_w, 1.0 + MIN_GAIN
        for w, runs in by_workers.items():
            if w == d_w or len(dw) < 2:
                continue
            g = min(gain(ratios(d, runs[0])) for d in dw)
            both = as_one(dw[0], dw[1])            # the default's two
            if g > best_g and sure_gain(ratios(both, runs[0])):
                best_w, best_g = w, g
            tried.append({"what": f"{plan.restart_label} {w}", "gain": round(g, 3)})
        tried += [{"what": f"{plan.restart_label} {w}", "gain": None} for w in failed if w != d_w]
        if best_w != d_w and not room(6, 2):
            report["out_of_time"] = report.get("out_of_time") or "threads"
            say("    out of time: the thread count stays")
            best_w = d_w
        elif best_w != d_w:
            st_t.update(detail=f"Confirming {best_w} {plan.restart_label}…", sub_frac=len(w_seq) / (len(w_seq) + 2))
            emit("running")
            say(f"  Measuring {best_w} {plan.restart_label} again, and the default after it ...")
            again = run_count(best_w)
            d_again = run_count(d_w) if again is not None else None
            best_g = gain(ratios(d_again, again)) if d_again is not None else 0.0
            won = best_g > 1.0 + MIN_GAIN
            report["threads_confirm"] = {"threads": best_w, "gain": round(best_g, 3), "kept": won}
            for w, r in ((best_w, again), (d_w, d_again)):
                if r is not None:
                    by_workers[w].append(r)
            tried.append({"what": f"{plan.restart_label} {best_w}, measured again",
                          "gain": round(best_g, 3) if d_again is not None else None})
            say(f"    {best_w} again: " + (f"{100 * (best_g - 1):+.1f}%" if d_again is not None else "did not run")
                + f" -> {'kept' if won else 'not kept (the default stays)'}")
            if not won:
                best_w = d_w
        else:                                          # (nothing to confirm)
            work["total_units"] -= 6
            work["total_restarts"] -= 2
        report["threads"] = {str(k): [round(statistics.median([x for x in r if x > 0] or [0.0]), 1) for r in v]
                             for k, v in by_workers.items()}
        if failed:
            report["threads_failed"] = {str(k): v for k, v in failed.items()}
        if best_w != d_w:
            settings[plan.restart_flag] = str(best_w)
            gain_all *= best_g
            base_rate = statistics.median([x for x in by_workers[best_w][-1] if x > 0] or [0.0])
            work["best_gain"] = gain_all
            work["best_tok_s"] = base_rate
            st_t.update(state="done", detail=None, sub_frac=None,
                        elapsed_s=round(clock() - t_t0) if on_progress is not None else None,
                        result=f"Best: {best_w} ({100 * (best_g - 1):+.1f}%)", positive=True)
        else:
            if dw:
                base_rate = statistics.median([x for r in dw for x in r if x > 0] or [0.0])
            st_t.update(state="done", detail=None, sub_frac=None,
                        elapsed_s=round(clock() - t_t0) if on_progress is not None else None,
                        result=f"Default ({d_w}) stays", positive=False)
        emit("running")
    elif st_t is not None:
        st_t.update(state="skip", detail=None, sub_frac=None, result="Skipped")
        emit("running")
    if base_rate is None and dflt_rates:               # (nothing confirmed, no thread step: the defaults' own speed)
        base_rate = statistics.median([x for x in dflt_rates if x > 0] or [0.0]) or None
    report["seconds"] = round(clock() - t0)
    report["tok_s"] = round(base_rate, 1) if base_rate else None
    # the speed before and after, for the Models page: what is kept is measured right beside the defaults, so the
    # defaults' speed is the kept one's over its gain (two engine starts differ by 10% on a laptop: never compared)
    report["gain"] = round(gain_all, 3)
    report["default_tok_s"] = round(base_rate / gain_all, 1) if base_rate else None
    report["tried"] = tried
    st_save = _step("save")
    if st_save is not None:
        st_save.update(state="run", detail="Saving settings & reloading model…", sub_frac=None)
    emit("saving")
    return {"settings": settings, "report": report, "family": family, "draft": draft_kept}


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
    "qwen": {"--pcie-frac": None, "--spec-min-p": None, "--pool-workers": None},
    "gemma4": {"--cpu-threads": None, "--mtp-min-p": None},
    "ik2": {"--threads": None},
    "mistral5": {"--cpu-threads": None},
    "llama": {"--spec-type": None, "--cpu-weights": None, "--fit-target": None, "--threads": None, "--ubatch-size": None},
}
DEFAULTS["moe"] = DEFAULTS["gemma4"]            # (another mixture-of-experts model: the same engine)


# what the Models page calls them
LABELS = {"--pcie-frac": "PCIe share", "--spec-min-p": "Draft floor", "--pool-workers": "CPU workers",
          "--cpu-threads": "CPU lane threads", "--mtp-min-p": "MTP floor", "--threads": "CPU threads",
          "--fit-target": "VRAM kept free", "--cpu-weights": "MiB on the CPU", "--ubatch-size": "Prompt batch",
          "--spec-type": "Drafting"}
# llama.cpp drafts unless its --spec-type is "none": a tuning sets that or nothing; one not here was written by hand and stays
SPEC_OURS = (None, "none", "draft-mtp", "draft-dflash")


def tuning_of(args: list[str], family: str = "qwen") -> dict:
    """The settings a calibration may set, as `args` has them ({flag: value}, None: the engine's own choice)."""
    out = {flag: arg_value(args, flag) for flag in DEFAULTS.get(family, DEFAULTS["qwen"])}
    if out.get("--spec-type") not in (None, "none"):
        out["--spec-type"] = None
    return out


def at_defaults(args: list[str], family: str = "qwen") -> bool:
    """Whether `args` has the product defaults for every setting a calibration may set (nothing to reset)."""
    return tuning_of(args, family) == dict(DEFAULTS.get(family, DEFAULTS["qwen"]))


def apply(args: list[str], settings: dict, family: str = "qwen") -> list[str]:
    """`args` with the calibrated settings; a setting the calibration did not change goes back to the product
    default (the engine's own choice), so an older calibration's values never linger."""
    out = list(args)
    for flag, default in DEFAULTS.get(family, DEFAULTS["qwen"]).items():
        if flag != "--spec-type" or arg_value(out, flag) in SPEC_OURS:
            out = with_arg(out, flag, settings.get(flag, default))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: calibrate.py <strata-*.json>")
    res = run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig")))
    print(json.dumps(res, indent=1))
