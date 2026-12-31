"""serve/benchmark.py - the app's Benchmark: what this model does in one second on this PC.

It writes four kinds of text and reads a long document, three rounds each, with the engine as it is set up here and the
sampling the user's chats have, and keeps each one's median.  A warm-up comes first and is not counted.  The rounds go to
the engine directly, as the load's warm-up does (Service.warm_up): they are in no chat, nor in the Monitor's requests, the
usage count or the transcript.  A request never waits for a round: the round gives the engine up and runs again after it.

Every speed is by the engine's own clock (its DONE line); an engine that keeps none is timed here.  The page draws each
token of a second as a mark, so a round also keeps when each came and whether the drafter guessed it: the tokens of one
drafting step come together, the last of them the model's own.  The result stays on this PC, beside the run config
(<config>.benchmark), without the user's or the PC's name (tools/mantissa_privacy.py)."""
from __future__ import annotations

import json
import random
import sys
import threading
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import engine_choice  # noqa: E402  (tools/, as the next one)
import mantissa_privacy  # noqa: E402
from serve import llamacpp, models  # noqa: E402

ROUNDS = 3
WRITE_TOKENS, WRITE_S = 600, 10.0       # a writing round ends at the first of the two (or with the answer)
MIN_ANSWER = 64                         # a shorter answer says little about the speed (as --bench's BENCH_MIN_ANSWER)
READ_TOKENS, READ_S = 6260, 25.0        # the document, and a reading round's longest: a slow PC reads a shorter one
READ_FIRST = 2048                       # the warm-up's document, which says how fast this PC reads
BURST_MS = 2.0                          # tokens closer than this came from one drafting step
LIVE_MS = 2600                          # how much of the running round the page is sent
OURS_S = 3.0                            # after an answer the GPU's load is still the model's for that long
GPU_BUSY = 25                           # the idle GPU's load (%) that says another app is using it
SAMPLING = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty",
            "penalty_last_n")

# What is asked: long enough to fill a round.  The number changes from round to round, so that no round finds its
# question read already, and none writes the text of the one before again.
LANES = {
    "code": ("In about {n} lines, write a Python script that renames the photos in a folder by the date they were taken, "
             "with a dry run and an undo. Only the code.", range(80, 120)),
    "json": ("List {n} well-known novels as a JSON array of objects with title, author, year, pages, language and a "
             "one-sentence summary. Only the JSON.", range(20, 40)),
    "chat": ("Explain to someone who is {n} years old how a rainbow forms, why its colours come in that order, and why a "
             "second one sometimes shows above it.", range(20, 60)),
    "story": ("Write a story of about {n} words about a night at sea.", range(600, 900)),
}
DOCUMENT = "{text}\n\n---\nIn one sentence, what is the text above about?"


class Stopped(Exception):
    """Stop was pressed, or the server is ending."""


class Changed(Exception):
    """What was being measured is not there any more."""


class Round:
    """One answer: when each of its tokens came (ms from the first) and which of them the drafter guessed."""

    def __init__(self, drafts: bool):
        self.drafts, self.t0, self.first, self.t, self.guessed, self.text = drafts, time.perf_counter(), None, [], [], ""
        self.last: dict = {}

    def add(self, text: str) -> None:
        now = time.perf_counter()
        if self.first is None:
            self.first = now
        ms = (now - self.first) * 1000
        if self.drafts and self.t and ms - self.t[-1] < BURST_MS:
            self.guessed[-1] = 1                          # (another came with it: only a step's last is the model's own)
        self.t.append(ms)
        self.guessed.append(0)
        self.text = (self.text + text)[-600:]

    def settle(self) -> None:
        """The engine's count of the drafts kept, once it is known: the tokens left are the model's own, one a step, and
        the steps begin after the longest waits."""
        n, kept = len(self.t), self.last.get("drafts_accepted")
        if kept is None:
            return
        own = max(1, min(n, n - int(kept)))
        waits = sorted(range(1, n), key=lambda i: self.t[i] - self.t[i - 1], reverse=True)[:own - 1]
        ends = {i - 1 for i in waits} | {n - 1}
        self.guessed = [0 if i in ends else 1 for i in range(n)]

    @property
    def first_ms(self) -> float | None:
        return None if self.first is None else (self.first - self.t0) * 1000

    def writes(self) -> float | None:
        """Tokens a second, by the engine's clock."""
        n, ms = self.last.get("generated") or 0, self.last.get("decode_ms") or 0
        if n and ms > 0:
            return n / ms * 1000
        return (len(self.t) - 1) / self.t[-1] * 1000 if len(self.t) > 1 and self.t[-1] > 0 else None

    def reads(self, prompt_tokens: int) -> float | None:
        """Prompt tokens a second: only the ones read now, not those the engine had kept."""
        n, ms = prompt_tokens - int(self.last.get("reused") or 0), self.last.get("prompt_ms") or self.first_ms or 0
        return n / ms * 1000 if n > 0 and ms > 0 else None

    def second(self, tok_s: float) -> str:
        """One second of it, a character a token: 1 guessed by the drafter, 0 the model's own."""
        n, all_ = max(1, round(tok_s)), self.guessed
        if not all_:
            return ""
        at = max(0, (len(all_) - n) // 2)
        out = all_[at:at + n]
        while len(out) < n:                               # (an answer shorter than a second)
            out = out + all_[:n - len(out)]
        return "".join(map(str, out))


class Benchmark:
    def __init__(self, svc, server):
        """`server`: the server's module (its Detokenizer, its check of a request's sampling)."""
        self.svc, self.server = svc, server
        self.lock = threading.Lock()
        self.halt = threading.Event()
        self.thread = None
        self.now: dict = {}                               # what runs: phase, lane, round, what is measured so far
        self.round: Round | None = None
        self.round_cancel: threading.Event | None = None
        self.error = None
        self.result = None
        self.read_file = False
        self.settle_s = OURS_S + .2                             # how long after the end the GPU is looked at

    # ---------------------------------------------------------------------------------------- what the page asks
    def running(self) -> bool:
        return bool(self.now)

    def start(self, sampling: dict | None = None) -> dict:
        svc = self.svc
        given = {k: v for k, v in (sampling or {}).items() if k in SAMPLING and v is not None}
        self.server.check_request_sampling(given)
        svc._restart_busy()
        if svc.stopping:
            raise ValueError("Mantissa is closing")
        with self.lock:
            if self.now:
                raise ValueError("the benchmark is running already")
            self.halt = threading.Event()
            self.error = None
            self.now = {"phase": "start", "lane": None, "round": 0, "lanes": {k: [] for k in LANES}, "read": [],
                        "began": time.time(), "checks": self.checks(), "write_s": None, "read_s": None, "read_v": None,
                        "read_tokens": self.document_tokens(), "drafters": self.drafters()}
            kw = {k: v for k, v in {**svc.sampling_defaults, **svc.shared, **given}.items() if k in SAMPLING}
            self.thread = threading.Thread(target=self._run, args=(self.halt, kw), name="benchmark", daemon=True)
            self.thread.start()
        return self.snapshot()

    def stop(self) -> dict:
        self.close()
        return self.snapshot()

    def close(self) -> None:
        self.halt.set()
        cancel = self.round_cancel
        if cancel is not None:
            cancel.set()

    def snapshot(self) -> dict:
        now = self.now
        if not now:
            return {"running": False, "error": self.error, "result": self.last_result(), "checks": self.checks(),
                    "read_tokens": self.document_tokens(), "drafters": self.drafters()}
        lanes = {k: {"rounds": [round(r["v"], 1) for r in rs], **self._middle(rs)} for k, rs in now["lanes"].items() if rs}
        means = {k: x["tok_s"] for k, x in lanes.items()}
        live, r = None, self.round
        if r is not None:
            live = self._live(r, now)
            if now["phase"] == "write" and now["lane"] not in means and live.get("tok_s"):
                means[now["lane"]] = live["tok_s"]
        reads = [x["v"] for x in now["read"]]
        return {"running": True, "phase": now["phase"], "lane": now["lane"], "round": now["round"], "rounds": ROUNDS,
                "left_s": self._left(now), "lanes": lanes, "live": live, "drafters": now["drafters"],
                "writes": round(sum(means.values()) / len(means), 1) if means else None,
                "reads": round(median(reads)) if reads else None, "read_rounds": [round(x) for x in reads],
                "read_tokens": now["read_tokens"], "read_v": now["read_v"], "load_pct": self.svc.load_progress()}

    def _live(self, r: Round, now: dict) -> dict:
        n = len(r.t)                                      # (the round goes on meanwhile: the tokens there are now)
        if r.first is None:
            return {"n": 0, "at": 0, "t": [], "guessed": "", "text": "", "waited": round((time.perf_counter() - r.t0) * 1000)}
        at, i = (time.perf_counter() - r.first) * 1000, n
        while i and r.t[i - 1] > at - LIVE_MS:
            i -= 1
        # the speed of the last two seconds (of all of it, in the first ones)
        lo = i if n - i > 8 else 0
        span = r.t[n - 1] - r.t[lo]
        return {"n": n, "at": round(at), "t": [round(x) for x in r.t[i:n]], "guessed": "".join(map(str, r.guessed[i:n])),
                "text": r.text[-420:], "tok_s": round((n - 1 - lo) / span * 1000, 1) if n - lo > 16 and span > 0 else None}

    def _left(self, now: dict) -> int:
        """About how many seconds are left."""
        w = now["write_s"] or min(WRITE_S, 6.0)
        r = now["read_s"] or 4.0
        done_w, done_r = sum(len(x) for x in now["lanes"].values()), len(now["read"])
        left = (len(LANES) * ROUNDS - done_w) * w + (ROUNDS - done_r) * r
        rd = self.round
        if rd is not None and now["phase"] in ("write", "read"):
            left -= min(w if now["phase"] == "write" else r, time.perf_counter() - rd.t0)
        if now["phase"] in ("start", "load", "warm"):
            left += 2 * r
        return max(1, round(left))

    @staticmethod
    def _middle(rounds: list) -> dict:
        """The median round: its speed and its second."""
        rs = sorted(rounds, key=lambda r: r["v"])
        mid = rs[len(rs) // 2] if len(rs) % 2 else rs[len(rs) // 2 - 1]
        return {"tok_s": round(median(r["v"] for r in rs), 1), "second": mid["second"]}

    # ---------------------------------------------------------------------------------------- what it runs on
    def drafters(self) -> list:
        svc, eng = self.svc, self.svc.engine
        spawn = getattr(eng, "spawn", None)
        return self.server.speculation_modes(dict(getattr(eng, "info", None) or {}), lookup=getattr(svc, "lookup", None),
                                             args=spawn[1] if isinstance(spawn, tuple) and len(spawn) > 1 else None)

    def _hardware(self) -> tuple[dict, dict]:
        tel = getattr(self.svc, "telemetry", None)
        return (dict(tel.now), dict(tel.static)) if tel is not None else ({}, {})

    def checks(self) -> dict:
        """What could slow it down, None when this PC doesn't say: the power cable, and the GPU free of other apps."""
        plugged = None
        try:
            import psutil
            power = psutil.sensors_battery()
            plugged = None if power is None else power.power_plugged
        except Exception:  # noqa: BLE001 - psutil is optional, and not every PC has the reading
            pass
        load, svc = self._hardware()[0].get("gpu_util"), self.svc
        with svc.status_lock:
            busy = bool(svc.status.get("busy") or svc.active or time.time() - (svc.last_request_at or 0) < OURS_S)
        return {"plugged": plugged, "gpu_free": None if load is None or busy or self.now else load <= GPU_BUSY}

    def document_tokens(self) -> int:
        return max(256, min(READ_TOKENS, self.svc.context_room(0) - 256))

    def settings_word(self, cfg: dict) -> str | None:
        """How this model is set up: as the setup left it ("default"), "tuned" for this PC, with "turbo", or by hand."""
        if not cfg:
            return None
        if models.turbo_on(cfg):
            return "turbo"
        own = engine_choice.running(cfg)
        cur = models.settings_of(cfg)
        was = {**cur, **((own.get("installer") or {}).get("as_set_up") or {})}
        moved = {k for k in cur if k != "context" and cur[k] != was.get(k)}
        if self.server.can_undo_tuning(own) and moved <= {"draft"}:
            return "tuned"
        import calibrate                                  # (tools/)
        plain = calibrate.at_defaults([str(a) for a in own.get("args") or []], models.engine(cfg))
        return "custom" if moved or not plain else "default"

    def _spec(self, sampling: dict) -> dict:
        svc, (hw, st) = self.svc, self._hardware()
        cfg = models.read(Path(svc.config_path)) if svc.config_path else {}
        llama = hasattr(svc.engine, "chat")
        gib = lambda b: round(b / 2**30) if b else None  # noqa: E731
        out = {"version": self.server.MANTISSA_VERSION, "model": svc.model, "context": svc.engine.max_context,
               "quant": models.quant_label(cfg, Path(svc.config_path)) if cfg else None, "settings": self.settings_word(cfg),
               "engine": "llama.cpp" if llama else None, "drafters": self.drafters(),
               "temperature": sampling.get("temperature", None if llama else 0),
               "gpu": st.get("gpu_name"), "gpu_gb": gib(hw.get("gpu_mem_total")), "cpu": st.get("cpu_name"),
               "ram_gb": gib(hw.get("ram_total"))}
        return {k: mantissa_privacy.scrub(v) if isinstance(v, str) else v for k, v in out.items()}

    # ---------------------------------------------------------------------------------------- the result, kept
    def _file(self) -> Path | None:
        return Path(str(self.svc.config_path) + ".benchmark") if self.svc.config_path else None

    def last_result(self) -> dict | None:
        f = self._file()
        if self.result is None and not self.read_file and f is not None:
            self.read_file = True
            try:
                got = json.loads(f.read_text(encoding="utf-8"))
                self.result = got if isinstance(got, dict) and got.get("v") == 1 else None
            except (OSError, ValueError):
                pass
        return self.result

    def _keep(self, result: dict) -> None:
        self.result, f = result, self._file()
        if f is not None:
            try:
                f.write_text(json.dumps(result), encoding="utf-8")
            except OSError as e:
                print(f"[mantissa] the benchmark's result was not saved: {e}", flush=True)

    # ---------------------------------------------------------------------------------------- the run
    def _run(self, halt: threading.Event, sampling: dict) -> None:
        now, svc = self.now, self.svc
        result = None
        try:
            with svc.awake.answering():
                result = self._measure(now, halt, sampling)
            self._keep(result)
            print(f"[mantissa] benchmark: writes {result['writes']} tokens/s, reads {result['reads']} "
                  f"({', '.join(k['id'] + ' ' + str(round(k['tok_s'])) for k in result['lanes'])})", flush=True)
        except Stopped:
            pass
        except Exception as e:  # noqa: BLE001 - told on the page: a benchmark never takes the server down
            if not halt.is_set():
                dead = hasattr(svc.engine, "alive") and not svc.engine.alive()
                self.error = str(e) if isinstance(e, Changed) else \
                    "The model stopped during the benchmark. Your next message loads it again." if dead else \
                    mantissa_privacy.scrub(f"The benchmark could not finish: {e}")
                print(f"[mantissa] benchmark: {type(e).__name__}: {e}", flush=True)
        finally:
            self.round = self.round_cancel = None
            svc.last_request_at = time.time()             # (the idle unload counts from here)
            with self.lock:
                self.now = {}
        if result is not None:
            self._look_again(result, halt)

    def _look_again(self, result: dict, halt: threading.Event) -> None:
        """The GPU a moment after the end, with nothing of ours on it: an app that came meanwhile is on the result."""
        self.svc.touch_telemetry()
        if halt.wait(self.settle_s) or self.running():
            return
        if self.checks()["gpu_free"] is False and not result["gpu_shared"]:
            self._keep({**result, "gpu_shared": True})

    def _measure(self, now: dict, halt: threading.Event, sampling: dict) -> dict:
        svc, checks = self.svc, now["checks"]
        numbers = {k: random.sample(span, ROUNDS) for k, (_, span) in LANES.items()}
        go = lambda *a, **kw: self._turn(now, halt, sampling, *a, **kw)  # noqa: E731

        # the warm-up: the first answer and the first prompt after a load are slower
        now["phase"] = "warm"
        go(lambda: "Say hello in twenty languages, one a line.", 128, seconds=WRITE_S / 2)
        now["read_tokens"] = self.document_tokens()       # (loaded now: a llama.cpp model says its context only then)
        first = min(READ_FIRST, now["read_tokens"])
        r = go(lambda: self._document(first), 1, what="warm")
        v = r.reads(r.prompt_tokens) or 1000.0
        now["read_tokens"] = n = int(min(now["read_tokens"], max(1024, v * READ_S)))
        if n > first and n / v < 6:                  # (its size the first time, where that costs a moment)
            r = go(lambda: self._document(n), 1, what="warm")
            v = r.reads(r.prompt_tokens) or v
        now.update(read_v=v, read_s=n / v + .5, context=svc.engine.max_context)

        for lane, (ask, _) in LANES.items():
            for k in range(ROUNDS):
                now.update(phase="write", lane=lane, round=k + 1)
                r = go(lambda ask=ask, lane=lane, k=k: ask.format(n=numbers[lane][k]), WRITE_TOKENS, seconds=WRITE_S,
                       seed=1009 * (k + 1), what="write")
                got = r.writes()
                if not got:
                    raise RuntimeError("the model gave no answer")
                now["lanes"][lane] = now["lanes"][lane] + [
                    {"v": got, "n": len(r.t), "first": r.first_ms, "second": r.second(got),
                     "offered": r.last.get("drafts_offered")}]
                now["write_s"] = time.perf_counter() - r.t0
        for k in range(ROUNDS):
            now.update(phase="read", lane="read", round=k + 1)
            r = go(lambda: self._document(n), 1, what="read")
            got = r.reads(r.prompt_tokens)
            if not got:
                raise RuntimeError("the model read nothing")
            now["read"] = now["read"] + [{"v": got, "n": r.prompt_tokens, "first": r.first_ms}]
            now["read_v"] = got
        return self._result(now, checks, sampling)

    def _result(self, now: dict, checks: dict, sampling: dict) -> dict:
        lanes, firsts, spread = [], [], 0.0
        for k, rs in now["lanes"].items():
            firsts += [r["first"] for r in rs]
            full = [r for r in rs if r["n"] >= MIN_ANSWER] or rs
            lanes.append({"id": k, "rounds": [round(r["v"], 1) for r in rs], **self._middle(full)})
            spread = max(spread, self._spread([r["v"] for r in full]))
        reads = [r["v"] for r in now["read"]]
        spread = max(spread, self._spread(reads))
        after = self.checks()
        return {"v": 1, "at": round(time.time()), "took_s": round(time.time() - now["began"]), **self._spec(sampling),
                "writes": round(sum(x["tok_s"] for x in lanes) / len(lanes), 1), "reads": round(median(reads)), "lanes": lanes,
                "read_rounds": [round(x) for x in reads], "read_tokens": round(median(r["n"] for r in now["read"])),
                "first_ms": round(median(firsts)), "first_doc_ms": round(median(r["first"] for r in now["read"])),
                "spread": round(spread, 3), "gpu_shared": checks["gpu_free"] is False,
                "on_battery": checks["plugged"] is False or after["plugged"] is False}

    @staticmethod
    def _spread(vs: list) -> float:
        return (max(vs) - min(vs)) / median(vs) if vs else 0.0

    def _turn(self, now, halt, sampling, question, tokens, seconds=None, seed=None, what="warm") -> Round:
        """One round with the engine to itself; given up when a request waits, and run again after it."""
        svc, phase = self.svc, now["phase"]
        while True:
            place, held = svc.fifo.enqueue(), False
            try:
                while not held:
                    if halt.is_set() or svc.stopping:
                        raise Stopped
                    held = svc.fifo.wait_turn(place, timeout=0.1)
                    if not held:
                        now["phase"] = "wait"
                if svc.reloading() or svc.tuning():
                    raise Changed("The model was changed during the benchmark. Run it again.")
                if hasattr(svc.engine, "alive") and not svc.engine.alive():
                    now["phase"] = "load"
                    svc.ensure_engine()
                    now["drafters"] = self.drafters()
                if now.get("context") not in (None, svc.engine.max_context):
                    raise Changed("The context size was changed during the benchmark. Run it again.")
                now["phase"] = phase
                r = self._ask(question(), tokens, {**sampling, **({"seed": seed} if seed else {})}, seconds, halt, what)
                svc.last_request_at = time.time()
                if r is not None:
                    return r
                now["phase"] = "wait"
            finally:
                svc.fifo.leave(place)
                if held:
                    svc.fifo.release()

    def _ask(self, question: str, tokens: int, sampling: dict, seconds, halt, what) -> Round | None:
        """The question's answer, timed.  None: a request waits, and this round makes way for it."""
        svc = self.svc
        ids, _, tokens = svc.prepare([{"role": "user", "content": question}], None, {"enable_thinking": False}, tokens, guard=False)
        cancel = self.round_cancel = threading.Event()
        r = Round(bool(self.now.get("drafters")) and what != "read")
        r.prompt_tokens = len(ids)
        self.round, way = r, False
        stream = self._stream(ids, tokens, sampling, cancel, r)
        try:
            for text in stream:
                if text is not None:
                    r.add(text)
                    if seconds and r.t[-1] >= seconds * 1000 and len(r.t) >= 16:
                        cancel.set()                      # (long enough: the engine stops, and says what it did)
                if halt.is_set() or svc.stopping:
                    cancel.set()
                elif svc.fifo.waiting():
                    way = True
                    cancel.set()
        finally:
            stream.close()                                # (the engine's own end is read here: its clock)
        if halt.is_set() or svc.stopping:
            raise Stopped
        if way:
            return None
        if hasattr(svc.engine, "last") and not r.last:
            r.last = dict(svc.engine.last or {})
        r.settle()
        return r

    def _stream(self, ids, tokens, sampling, cancel, r: Round):
        """The answer's text, a token at a time; None while the engine only says it is there."""
        svc, engine = self.svc, self.svc.engine
        body = getattr(ids, "body", None)
        if body is not None:                              # llama.cpp
            body = {**body, **llamacpp.sampling_body(sampling, [], None), "max_tokens": tokens, "stream": True,
                    "return_progress": True, "cache_prompt": True, "timings_per_token": True}
            chunks = engine.chat(body, cancel)
            try:
                for c in chunks:
                    r.last = llamacpp.figures(c or {}) or r.last
                    d = ((c or {}).get("choices") or [{}])[0].get("delta") or {}
                    yield d.get("content") or d.get("reasoning_content") or None
            finally:
                chunks.close()
            return
        engine.last = {}
        det, out = self.server.Detokenizer(svc.tok), engine.generate(ids, tokens, sampling, cancel)
        try:
            for t in out:
                if t is None:
                    yield None
                elif t in svc.stop_ids:                   # (the end of the answer: the engine's DONE follows)
                    if t not in svc.eos_ids:
                        return
                else:
                    yield det.push(t)
        finally:
            out.close()

    def _document(self, tokens: int) -> str:
        """About `tokens` tokens of Mantissa's own documentation, from another place every time: nothing of it is in the
        engine's memory from a round before."""
        if not hasattr(self, "_text"):
            files = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
            text = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in files if p.is_file())
            self._text = text or "Mantissa runs large language models on this PC. " * 200
        text, need = self._text, tokens * 4                # (about four characters a token, then as many as it takes)
        while len(text) < need * 2 + 4000:
            text += "\n\n" + self._text
        read = self.__dict__.setdefault("_read", set())    # (a long line is hit often: the places taken are not taken again)
        for _ in range(50):
            at = text.find("\n", random.randrange(len(text) - need * 2 - 1000)) + 1
            if at not in read:
                break
        read.add(at)
        for _ in range(2):
            need = min(need * 2, round(need * tokens / max(1, len(self.svc.tok.encode(text[at:at + need])))))
        return DOCUMENT.format(text=text[at:at + need].strip())
