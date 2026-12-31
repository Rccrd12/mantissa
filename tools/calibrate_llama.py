"""Tune llama.cpp for this PC (tools/calibrate.py's run, for a model that runs on llama.cpp).

Nothing here changes what the model writes, only how fast: whether it drafts (on by default, for a model that has a
drafter: the text decides what it gains, the PC what each try costs), what goes on the GPU (llama.cpp's --fit-target, or for a dense
model larger than the VRAM the weights serve/llamacpp.py's on_cpu picks for the CPU), the CPU threads for the layers left on the CPU, and the tokens it reads at once.  Each of them is a start option,
so each value is a start of llama-server, with the same prompts every time.  llama.cpp's own choices come first and
again at the end: a value is kept only when it wins against both, so a PC that warms up or slows down keeps the defaults.

What is not worth a start is not tried: a model that is whole on the GPU has no layer to move and no use for the threads.
"""
import re
import statistics
import threading
import time

import calibrate as CAL

SPEC, OFF = "--spec-type", "none"
PLACE, FIT, THREADS, UBATCH = "--cpu-weights", "--fit-target", "--threads", "--ubatch-size"
OWN_FIT = 1024                      # llama.cpp's own
PLACE_FREE = 384                    # MiB kept free when Mantissa places the weights
FIT_TARGETS = (512, 256)            # MiB of VRAM kept free (llama.cpp's own: 1024)
WRITERS = (SPEC, PLACE, FIT, THREADS)   # what makes the answers faster; UBATCH is for the prompts
UBATCHES = (1024, 2048)             # tokens read at once (llama.cpp's own: 512)
MIN_READ_GAIN = 0.10                # reading must be this much faster for a larger batch, which takes VRAM
MAX_WRITE_LOSS = 0.02               # ... with the answers no slower than this
WRITE_S, READ_S = 4.0, 4.0          # what one measured answer, and one measured prompt, may take
WRITE_TOKENS, READ_TOKENS, READS = (24, 128), (2048, 4096), 3
LOADING = "Loading the model…"
FITS = re.compile(r"free device memory, no changes needed|can be met on all devices, no changes needed")
ON_GPU = re.compile(r"MiB of (?:free )?device memory")
TOO_LARGE = re.compile(r"cannot meet free memory target of \d+ MiB, need to reduce device memory by (\d+) MiB")
THREADS_SAID = re.compile(r"n_threads\s*=\s*(\d+)")


class Run:
    """One start of the engine measured: the speed of each answer and of each prompt read, in tokens per second."""
    def __init__(self, write, read, whole, threads, gpu, over):
        self.write, self.read, self.whole, self.threads, self.gpu = write, read, whole, threads, gpu
        self.over = over                # the MiB that did not fit beside the VRAM kept free

    @property
    def tok_s(self) -> float:
        return statistics.median(self.write)


def whole_on_gpu(log: str) -> bool:
    """Whether llama.cpp's log (--log-verbosity 4) says the model fits the GPU as it is, with nothing left on the CPU."""
    return bool(FITS.search(log))


def can_place(args: list, mib: int) -> bool:
    from serve.llamacpp import flag, on_cpu
    return bool(on_cpu(flag(args, "--model") or "", mib))


def thread_values(own: int) -> list:
    """Fewer threads than llama.cpp's own, one a core: two cores left to the rest of the PC, a third of them, half."""
    return [t for t in dict.fromkeys((own - 2, *CAL.worker_candidates(own)[1:])) if 2 <= t < own]


def words(seed: int, n: int) -> str:
    """n words with no pattern to them, others for each seed: a prompt never read before."""
    some = "river stone cloud engine letter window garden copper winter signal market forest paper bridge silver".split()
    out = []
    for _ in range(n):
        seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(some[(seed >> 16) % len(some)])
    return " ".join(out)


class Bench:
    """The measurements, the same for every start: the first start's speed decides how long they are."""
    def __init__(self, sampling: dict | None = None):
        self.n_write = self.n_read = None
        # (a drafter guesses fewer of the words a model picks at its own temperature than of the likeliest ones)
        self.sampling = {"temperature": 0, "seed": 1, **{k: v for k, v in (sampling or {}).items()
                                                         if k in ("temperature", "top_p", "top_k", "min_p") and v is not None}}

    def ask(self, eng, prompt, n: int) -> dict:
        return eng.ask("/completion", {"prompt": prompt, "n_predict": n, "ignore_eos": True, "cache_prompt": False,
                                       **self.sampling})["timings"]

    def run(self, eng) -> Run:
        log = eng.start_log()
        said = THREADS_SAID.search(log)
        large = TOO_LARGE.search(log)
        first = self.ask(eng, CAL.PROMPTS[0], 16)           # (the first answer of a start is slower: not counted)
        if self.n_write is None:
            low, high = WRITE_TOKENS
            self.n_write = int(min(high, max(low, first["predicted_per_second"] * WRITE_S)))
            room = max(64, eng.max_context - 64)
            t = self.ask(eng, self.tokens(eng, 0, min(READ_TOKENS[0], room)), 1)
            self.n_read = int(min(READ_TOKENS[1], room, max(READ_TOKENS[0], t["prompt_per_second"] * READ_S)))
        write = [self.ask(eng, p, self.n_write)["predicted_per_second"] for p in CAL.PROMPTS]
        read = [self.ask(eng, self.tokens(eng, i + 1, self.n_read), 1)["prompt_per_second"] for i in range(READS)]
        return Run(write, read, whole_on_gpu(log), int(said.group(1)) if said else None,
                   bool(ON_GPU.search(log)), int(large.group(1)) if large else 0)

    @staticmethod
    def tokens(eng, seed: int, n: int) -> list:
        return eng.ask("/tokenize", {"content": words(seed + 1, n)})["tokens"][:n]


def measure(args: list, start_engine, say=print, budget_s=CAL.MAX_SECONDS, on_progress=None,
            cancel: threading.Event | None = None, clock=time.monotonic, drafting=(), sampling: dict | None = None) -> dict:
    """calibrate.run's result for llama.cpp.  `start_engine(args)` returns a serve.llamacpp.LlamaEngine, not
    started yet.  `args` don't draft; `drafting`: the options that do, the default, when the model has a drafter.  The
    answers are then written with `sampling`, the model's own."""
    t0 = clock()
    cancel = cancel or threading.Event()
    base = CAL.apply(args, {}, "llama")
    bench, took, tried = Bench(sampling if drafting else None), [], []
    steps = CAL.initial_steps("llama")
    seen = {"baseline_tok_s": None, "best_tok_s": None, "best_gain": 1.0, "best_label": None, "current_tok_s": None}
    todo = [1 + bool(drafting) + len(FIT_TARGETS) + 2 + len(UBATCHES) + 2]   # (the starts still to come, for the time left)

    def step(sid):
        return next(s for s in steps if s["id"] == sid)

    def emit(phase="running"):
        if on_progress is None:
            return
        each = statistics.mean(took) if took else None
        run = next((i for i, s in enumerate(steps) if s["state"] in ("run", "wait")), len(steps) - 1)
        on_progress({"phase": phase, "step_index": run + 1, "step_count": len(steps), "elapsed_s": round(clock() - t0, 1),
                     "frac": round(min(0.98, len(took) / max(1, len(took) + todo[0])), 4),
                     "eta_s": round(each * todo[0]) if each and phase == "running" else None, **seen,
                     "steps": [dict(s) for s in steps]})

    def begin(sid, detail=None):
        step(sid).update(state="run", detail=detail)
        step(sid)["_t0"] = clock()
        emit()

    def end(sid, result, positive=False, state="done"):
        s = step(sid)
        s.update(state=state, detail=None, sub_frac=None, result=result, positive=positive)
        if "_t0" in s:
            s["elapsed_s"] = round(clock() - s.pop("_t0"))
        emit()

    def stop_if_cancelled():
        if cancel.is_set():
            raise CAL.Cancelled()

    def run(settings: dict, must: bool = False) -> Run | None:
        """The engine started with `settings` and measured; None when it did not run with them (`must`: its error)."""
        stop_if_cancelled()
        a, eng, over = clock(), None, threading.Event()
        try:
            drafts = [] if settings.get(SPEC) == OFF else list(drafting)
            eng = start_engine(CAL.apply(base, {k: v for k, v in settings.items() if k != SPEC}, "llama") + drafts)

            def watch(eng=eng):                             # (a cancel does not wait for the load or the answer)
                while not over.wait(0.2):
                    if cancel.is_set():
                        eng.close()
            threading.Thread(target=watch, daemon=True).start()
            eng.restart()
            for s in steps:                                 # (loaded: its speed is being measured)
                if s["state"] == "run" and s["detail"] == LOADING:
                    s["detail"] = "Writing and reading…"
                    emit()
            r = bench.run(eng)
        except (RuntimeError, OSError, KeyError, ValueError) as e:
            stop_if_cancelled()
            if must:
                raise
            say(f"    {named(settings) or 'drafting'}: llama.cpp did not run with it ({e})")
            r = None
        finally:
            over.set()
            if eng is not None:
                eng.close()
                eng.gpu_release(eng.proc.pid if eng.proc is not None else 0)
        took.append(clock() - a)
        todo[0] = max(0, todo[0] - 1)
        if r is not None:
            seen["current_tok_s"] = round(r.tok_s, 1)
            say(f"    {named(settings) or 'defaults'}: writes {r.tok_s:.1f} tok/s, reads {statistics.median(r.read):.0f} tok/s"
                + ("" if r.whole else ", part of the model on the CPU"))
        return r

    def out_of_time() -> bool:
        """Whether one more start, and the two that confirm, would not fit the time there is."""
        return budget_s is not None and clock() - t0 + 3 * statistics.mean(took) > budget_s

    def named(settings: dict) -> str:
        return ", ".join(said(f, v) for f, v in settings.items())

    def said(flag, v) -> str:
        return "Drafting off" if flag == SPEC else f"{CAL.LABELS[flag]} {v}"

    report = {"tried": tried, "confirm": None, "out_of_time": False}

    def try_values(sid, flag, values, better, shown) -> None:
        """Each value of `flag` on top of what won so far; `better(new, best)` says whether it is the best now."""
        nonlocal best, chosen
        won = None
        for i, v in enumerate(values):
            if out_of_time():
                report["out_of_time"] = True
                todo[0] = max(0, todo[0] - (len(values) - i))
                break
            step(sid).update(detail=said(flag, v), sub_frac=i / len(values))
            emit()
            r = run({**chosen, flag: str(v)})
            tried.append({"what": said(flag, v) + (", reading" if shown == "read" else ""),
                          "gain": round(CAL.gain(CAL.ratios(getattr(before[sid], shown), getattr(r, shown))), 3) if r else None})
            if r is not None and better(r, best):
                best, chosen, won = r, {**chosen, flag: str(v)}, v
                if shown == "write":
                    seen["best_gain"] = round(CAL.gain(CAL.ratios(base_run.write, r.write)), 4)
                    seen["best_tok_s"], seen["best_label"] = round(r.tok_s, 1), named(chosen)
            elif flag == THREADS and r is not None and writes_faster(best, r):
                todo[0] = max(0, todo[0] - (len(values) - i - 1))
                break                                       # (slower already: fewer still would be too)
        end(sid, (f"Best: {won}" if flag != SPEC else "Faster without") if won is not None else "Default fastest",
            positive=won is not None)

    def writes_faster(new, old):
        return CAL.gain(CAL.ratios(old.write, new.write)) > 1 + CAL.MIN_GAIN

    def reads_faster(new, old):
        return (CAL.gain(CAL.ratios(old.read, new.read)) > 1 + MIN_READ_GAIN
                and CAL.gain(CAL.ratios(old.write, new.write)) >= 1 - MAX_WRITE_LOSS)

    say("  Loading the model for the measurements ...")
    end("prep", "Done")
    begin("baseline", LOADING)
    base_run = best = run({}, must=not drafting)
    # (its drafter doesn't run with the model, or with this llama.cpp: off, and everything measured without)
    fixed = {SPEC: OFF} if base_run is None else {}
    if fixed:
        base_run = best = run(fixed, must=True)
    chosen, before = dict(fixed), {}
    seen["baseline_tok_s"] = seen["best_tok_s"] = round(base_run.tok_s, 1)
    end("baseline", f"{base_run.tok_s:.1f} tok/s")

    begin("drafting")
    before["drafting"] = best
    if drafting and not fixed:
        try_values("drafting", SPEC, [OFF], writes_faster, "write")
    else:
        end("drafting", "Its drafter does not run" if fixed else "No drafter for this model", state="skip")

    # a dense model that does not fit: every layer on the GPU, and what is too much computed by the CPU.  (With images on,
    # or a DFlash drafter, their room is in what was too much already, and the VRAM kept free as small as it can be:
    # llamacpp.FIT_TARGET_MIB.)
    from serve.llamacpp import drafter_mib
    least = "--mmproj" in args or SPEC not in chosen and drafter_mib([*args, *drafting]) > 0
    place = best.over - (0 if least else OWN_FIT - PLACE_FREE)
    if best.whole or best.over <= 0 or place <= 0 or not can_place(args, place):
        place = 0
    fits = () if best.whole or not best.gpu or least else FIT_TARGETS
    todo[0] += bool(place) - (len(FIT_TARGETS) - len(fits))
    begin("fit")
    before["fit"] = best
    if place:
        try_values("fit", PLACE, [place], writes_faster, "write")
        todo[0] -= len(fits) if PLACE in chosen else 0
    if fits and PLACE not in chosen:
        try_values("fit", FIT, fits, writes_faster, "write")
    elif place:
        pass
    else:
        end("fit", "The whole model is on the GPU" if best.whole else "Already the least" if best.gpu else "No GPU",
            state="skip")

    threads = [] if best.whole or not best.threads else thread_values(best.threads)
    # a larger batch takes VRAM: with the weights placed by Mantissa it would be the VRAM kept free, and llama.cpp ran out
    # of it on 8 GB with 2048 and was 100 MiB from it with 1024
    ubatches = [u for u in UBATCHES if u <= bench.n_read] if PLACE not in chosen else []
    todo[0] = len(threads) + len(ubatches) + 2
    begin("threads")
    before["threads"] = best
    if threads:
        try_values("threads", THREADS, threads, writes_faster, "write")
    else:
        end("threads", "The whole model is on the GPU" if best.whole else "Skipped", state="skip")

    begin("ubatch")
    before["ubatch"] = best
    if ubatches:
        try_values("ubatch", UBATCH, ubatches, reads_faster, "read")
    else:
        end("ubatch", "The VRAM holds weights instead" if PLACE in chosen else "Skipped", state="skip")

    write_gain, last = 1.0, base_run
    if chosen != fixed:
        begin("confirm", named(chosen))
        todo[0] = 2
        again = run(chosen)                                 # (the best then the defaults: they began the other way round)
        last = run(fixed) or base_run
        rounds = [(base_run, best), (last, again)] if again else []
        w = [x for a, b in rounds for x in CAL.ratios(a.write, b.write)]
        r = [x for a, b in rounds for x in CAL.ratios(a.read, b.read)]
        kept = dict(chosen)
        if not CAL.sure_gain(w):                            # the settings for writing go together
            for f in WRITERS:
                kept.pop(f, None)
        if not (CAL.sure_gain(r, MIN_READ_GAIN) and CAL.gain(w) >= 1 - MAX_WRITE_LOSS):
            kept.pop(UBATCH, None)
        kept.update(fixed)
        # (a larger batch chosen with more layers on the GPU was not measured without them)
        if UBATCH in kept and len(kept) != len(chosen):
            kept = dict(fixed)
        write_only = any(f in chosen and f not in fixed for f in WRITERS)
        report["confirm"] = {"what": named(chosen), "kept": kept != fixed,
                             "rounds": [round(CAL.gain(CAL.ratios(a.write, b.write) if write_only else
                                                       CAL.ratios(a.read, b.read)), 3) for a, b in rounds]}
        if any(f in kept and f not in fixed for f in WRITERS):
            write_gain = CAL.gain(w)
        if UBATCH in kept:
            report["read_tok_s"], report["read_gain"] = round(statistics.median(again.read)), round(CAL.gain(r), 3)
        chosen = kept
        end("confirm", "Kept" if kept != fixed else "Not kept", positive=kept != fixed)
    else:
        end("confirm", "Nothing to confirm", state="skip")
    speed = again.tok_s if chosen != fixed else last.tok_s
    report.update(seconds=round(clock() - t0), tok_s=round(speed, 1), gain=round(write_gain, 3),
                  default_tok_s=round(speed / write_gain, 1))
    stop_if_cancelled()
    begin("save", "Saving settings & reloading model…")
    emit("saving")
    return {"settings": chosen, "report": report, "family": "llama", "draft": None}
