"""tools/draft_modes_warm.py - the app's four Drafting settings (Auto, DFlash 2, MTP, Off) on Qwen4-35B-A3B, measured
the way the app runs them: through the server, every start warm.

    python tools/draft_modes_warm.py --config <the setup's mantissa-qwen4-35b.json> --out drafting-warm [--cycles 5]

A warm start is what the app does at every load (docs/SETTINGS.md, A warm start): the server has the engine answer a
short question first, and the expert cache starts from the experts the last runs used (`<config>.experts-learned.bin`).
tools/dflash2_bench.py runs the CLI, a new process per answer, so none of its runs is warm; this one is its warm twin,
and its results.json reads in tools/draft_modes_chart.py as dflash2_bench's does.

What it does:
1. Writes one config per setting beside the setup's (`<config>.warm-<arm>.json`, so its relative paths still hold),
   the setting applied by serve/models.py as the Models page applies it, so each arm is what the app runs.
2. Primes each arm: one start that answers three questions of its own (PRIME, not the measured prompts), so
   the arm's own learned experts (`<config>.warm-<arm>.experts-learned.bin`, copied first from the setup's) hold what
   this PC's conversations use before anything is measured.
3. Each cycle starts every arm once and asks it the six prompts in turn, then stops it as the app does (its stdin pipe
   closed: the engine gets QUIT and keeps what it learned); the arms' order alternates between cycles.  A start counts
   only when the server's log shows both warm-start lines (the warm-up answer, and the expert cache starting from the
   learned experts); a cold start is reported and left out.

`--arms rate` is Drafting Auto choosing by measured rates (the engine's MANTISSA_DRAFT_RULE=rate).  `--prompts held`
runs the prompts held out from tuning (HELD: more code, chat, prose, math and JSON, an agent's turn, thinking on, a
~20K-token context) and `mixed`; with rate, df and mtp3p measured, the verdict against the criterion closes the run.
`--prompts ...,mixed` adds an answer that changes kind (prose, code, JSON; greedy, 768 tokens).  The prompts are
dflash2_bench's: code, chat and math (greedy, 384 tokens), and basalt-bench's conversation, prose
(temperature 0.6, top-p 0.95, top-k 20, seed 1, up to 1,200 tokens) and structured output (greedy, up to 8,192
tokens), their user text decoded from bench/basalt-fixtures and sent through the chat API, so the server's own Qwen4
template wraps them as it wraps the fixtures (thinking off).  Decode = (tokens - 1) / (last token - first
token), measured by this client on the stream, as bench/engines_client.py does.

--trace: the engine traces every decode round (MANTISSA_SWITCH_TRACE: drafter, tokens, time) and times where a round
goes (MANTISSA_DECODE_TIMING); each answer's lines are copied from the engine's log to `<out>/trace/<arm>-<cycle>-
<prompt>.txt`, for src/spec/draft_switch_replay.cpp.  (An engine without the trace writes none: the files then hold
the timing lines alone.)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from dflash2_bench import BASALT, BASALT_DIR, PROMPTS  # noqa: E402

ARMS = {"auto": "auto", "df": "dflash2", "mtp3p": "mtp", "off": "none",   # results.json's names -> the app's settings
        "rate": "auto", "shadow": "auto", "dft8": "auto", "sht8": "auto", "autod0": "auto", "dfin": "auto", "mtpin": "auto",
        "accept": "auto", "acceptp0": "auto", "dfec": "dflash2", "mtpec": "mtp", "dqchk": "auto", "acceptdq": "auto", "acceptpm": "auto",
        "accepthot64": "auto", "accepthot32": "auto", "accepthot128": "auto", "accepthot0": "auto"}
# the engine's environment of an arm: `rate` is Drafting Auto choosing by measured rates (MANTISSA_DRAFT_RULE=rate);
# `shadow` drafts with DFlash 2 always and measures the MTP's shadow all the same (a calibration: against `df` the
# shadow's cost, against `mtp3p` its estimate of the MTP's rate, from the "draft rule shadow" line of each answer)
ARM_ENV = {"rate": {"MANTISSA_DRAFT_RULE": "rate"}, "shadow": {"MANTISSA_DRAFT_RULE": "shadow"},
           # a check that the shadow never changes the output: both drafters loaded, DFlash 2 drafting every round in a
           # fixed window of 8, without (dft8) and with (sht8) the shadow - the same config, the same windows
           "dft8": {"MANTISSA_DRAFT_RULE": "shadow", "MANTISSA_SHADOW_EVERY": "1000000000", "MANTISSA_DFLASH2_T": "8"},
           "sht8": {"MANTISSA_DRAFT_RULE": "shadow", "MANTISSA_DFLASH2_T": "8"},
           # the old rule with DFlash 2 taking every round's rows at once, as before the deferred commit (a check of it)
           "autod0": {"MANTISSA_DFLASH2_DEFER": "0"},
           # both drafters loaded, DFlash 2 drafting every round with its own window and no shadow: against `shadow`
           # the shadow's cost alone, against `df` what loading the MTP beside it costs
           "dfin": {"MANTISSA_DRAFT_RULE": "shadow", "MANTISSA_SHADOW_EVERY": "1000000000"},
           # both drafters loaded, the MTP drafting every round: the real rate the shadow estimates, in the same config
           "mtpin": {"MANTISSA_DRAFT_RULE": "mtp"},
           # Drafting Auto by each drafter's own tokens a round (AcceptSwitch: no shadow)
           "accept": {"MANTISSA_DRAFT_RULE": "accept"},
           # the cost of holding both drafters, knob by knob: Auto with no expert over PCIe (acceptp0); each drafter alone
           # with Auto's expert cache, --expert-cache (dfec, mtpec)
           "acceptp0": {"MANTISSA_DRAFT_RULE": "accept", "MANTISSA_PCIE_FRAC": "0"},
           # the MTP's rows waiting while DFlash 2 drafts (MANTISSA_MTP_DEFER): checked against keying them every
           # round (dqchk: its log compares K/V and drafts at each catch-up), and as it would run (acceptdq)
           "dqchk": {"MANTISSA_DRAFT_RULE": "accept", "MANTISSA_MTP_DEFER": "1024", "MANTISSA_MTP_DEFER_CHECK": "1"},
           "acceptdq": {"MANTISSA_DRAFT_RULE": "accept", "MANTISSA_MTP_DEFER": "1024"},
           # the PCIe share on DFlash 2's windows only (MANTISSA_PCIE_MTP0): the MTP's take none
           "acceptpm": {"MANTISSA_DRAFT_RULE": "accept", "MANTISSA_PCIE_MTP0": "1"},
           # the MTP's routed experts out of VRAM but the H hottest (MANTISSA_MTP_HOT): the rest read over PCIe, the
           # VRAM freed going to the expert cache
           "accepthot64": {"MANTISSA_DRAFT_RULE": "accept", "MANTISSA_MTP_HOT": "64"},
           "accepthot32": {"MANTISSA_DRAFT_RULE": "accept", "MANTISSA_MTP_HOT": "32"},
           "accepthot128": {"MANTISSA_DRAFT_RULE": "accept", "MANTISSA_MTP_HOT": "128"},
           # every MTP expert read over PCIe: no hot set to rank (its counts and coverage are still logged)
           "accepthot0": {"MANTISSA_DRAFT_RULE": "accept", "MANTISSA_MTP_HOT": "0"}}
CHAT = ("code", "chat", "math")
# text that changes kind inside one answer, as an agent's does: prose, then code, then JSON (greedy, 768 tokens) - where
# Drafting Auto's switching within an answer can beat either drafter alone
MIXED = ("Explain in two short paragraphs what an LRU cache is and when to use one. Then write a Python class "
         "LRUCache with get and put in O(1), with type hints. Then give a JSON object with the keys \"get\" and "
         "\"put\", each with its time and space complexity.")
# held out: prompts never used to tune either rule, two or more of each kind, plus an agent's turn, thinking on and a long
# context (greedy; thinking prompts at reasoning_effort low; max tokens in HELD_MAX)
HELD = {   # (longctx ~20K tokens: the app's context is 32K or more)
    "code2": "Write a Rust function that parses a semantic version string like 1.4.0-beta.2 into a struct, with unit tests.",
    "code3": "Write a SQL schema for a small library: books, members and loans, with indexes, then three example queries.",
    "chat2": "I just moved to a new city and feel a bit lonely. Any ideas for meeting people that are not too awkward?",
    "chat3": "What should I pack for a three day hiking trip in the mountains in early autumn?",
    "prose2": "Write a short story of about 400 words about a lighthouse keeper who receives a letter with no sender.",
    "math2": "A tank holds 1200 liters. Pipe A fills it in 6 hours, pipe B in 4 hours, and a drain empties it in 8 hours. "
             "Starting empty with all three open, how long until it is full? Show every step.",
    "json2": "Return only a JSON array of 12 invented products for an outdoor shop, each with id, name, category, price, "
             "weight_grams, colors (an array) and in_stock.",
    "agent": "You are a coding agent. The user says: the tests in tests/test_parser.py fail with KeyError 'version' since "
             "the last commit. First explain in two sentences what you will check, then write the fixed function "
             "parse_manifest(text: str) -> dict that reads key = value lines and returns defaults for missing keys, then "
             "output the tool call as JSON: {\"tool\": \"run_tests\", \"args\": {\"path\": \"tests/test_parser.py\"}}.",
    "think": "How many positive integers below 1000 are divisible by 3 or 5 but not by 15? Explain briefly.",
    "longctx": None,   # (built at run time: ~20K tokens of the repository's docs, then a question about them)
    # (pre-registered 2026-12-11 before hot64-2's result: a long answer that changes kind six times, each part ~300
    # tokens, so switching within the answer can pay off; the same paired 5% criterion as every held-out prompt)
    "mixed2k": "Write a short guide to a rate limiter for a web API, in six parts with these exact headings. "
               "1. Prose: about 220 words on what a token bucket is and why an API needs one. "
               "2. Code: a Python class TokenBucket with allow(cost: int) -> bool, thread safe, with type hints and "
               "docstrings. 3. JSON: a config object for five endpoints, each with path, method, capacity, "
               "refill_per_second and burst. 4. Prose: about 220 words on choosing limits for free and paid users. "
               "5. Code: pytest tests for TokenBucket covering refill, burst and concurrency. 6. JSON: an array of six "
               "example log events, each with timestamp, client_id, endpoint, allowed and tokens_left.",
}
HELD_MAX = {"prose2": 768, "json2": 1024, "agent": 768, "think": 1536, "longctx": 512, "mixed2k": 2048}
HELD_THINK = ("think",)
LONG_QUESTION = ("\n\nAbove are several documents of a project. Summarize in about 200 words what the project does, "
                 "then give a JSON object listing up to 8 settings it mentions, each with a one line description.")


def long_context(chars: int = 80_000) -> str:
    """~20K tokens of the repository's own docs (about 4 characters a token), then a question about them."""
    parts, size = [], 0
    for f in sorted((ROOT / "docs").rglob("*.md")):
        t = f.read_text(encoding="utf-8", errors="replace")
        parts.append(f"# {f.relative_to(ROOT)}\n{t}")
        size += len(t)
        if size > chars:
            break
    return "\n\n".join(parts)[:chars] + LONG_QUESTION


PRIME = ["Explain how a hash map handles collisions, with a short example in C.",
         "Write a friendly email to a colleague asking to move a meeting to Thursday afternoon.",
         "List the main differences between TCP and UDP, then say when you would pick each one."]
WARM_LINES = ("warm-up: one short answer", "expert cache: starts from the experts the last runs used")


def arm_config(base: dict, setting: str, expert_cache: int | None = None) -> dict:
    """The setup config with Drafting set to `setting` (auto, dflash2, mtp, none) as the Models page sets it (and its
    Expert cache, when given)."""
    from serve import models
    s = models.settings_of(base)
    s["draft"] = setting
    if expert_cache:
        s["expert_cache"] = expert_cache
    if not s["gpus"]:                                   # (a config that names no GPU: the engine's own, kept so)
        s["gpus"] = [0]
        out = models.apply(base, s)
        out.pop("gpu", None)
        return out
    return models.apply(base, s)


def post(port: int, path: str, body: dict, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def user_text(port: int, ids_file: Path) -> str:
    """A basalt-bench fixture's user turn: its ids decoded by the server's tokenizer, its template taken off."""
    ids = [int(x) for x in ids_file.read_text(encoding="utf-8").replace(",", " ").split()]
    with post(port, "/detokenize", {"tokens": ids}, 60) as r:
        text = json.loads(r.read())["content"]
    start, end = "<|im_start|>user\n", "<|im_end|>"
    i = text.find(start)
    j = text.find(end, i + len(start)) if i >= 0 else -1
    return text[i + len(start):j] if i >= 0 and j > i else text


def request(name: str, text: str) -> dict:
    """The chat request of one prompt: its length and sampling (dflash2_bench's), thinking off, streamed."""
    body = {"model": "qwen4", "messages": [{"role": "user", "content": text}], "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
    if name in BASALT:
        _, max_new, temp = BASALT[name]
        body["max_tokens"] = max_new
        body.update({"temperature": temp, "top_p": 0.95, "top_k": 20, "seed": 1} if temp > 0 else
                    {"temperature": 0, "top_k": 1})
    else:
        body.update(max_tokens=HELD_MAX.get(name, 768 if name == "mixed" else 384), temperature=0, top_k=1)
    if name in HELD_THINK:
        body["reasoning_effort"] = "low"
    return body


def stream(port: int, body: dict) -> dict:
    t0 = time.time()
    t1 = t2 = None
    n, usage = 0, {}
    h = hashlib.sha256()   # (the answer's text: greedy answers must be the same whichever drafter drafts)
    with post(port, "/v1/chat/completions", body) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except ValueError:
                continue
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    h.update((d.get("reasoning_content") or "").encode() + (d.get("content") or "").encode())
                    n += 1
                    t2 = time.time()
                    t1 = t1 or t2
    ct = usage.get("completion_tokens") or n
    r = {"tokens": ct, "prompt_tokens": usage.get("prompt_tokens"), "wall_s": round(time.time() - t0, 2),
         "text_sha": h.hexdigest()[:16]}
    if ct > 1 and t1 and t2 > t1:                     # (no "tps" without two timed tokens, as draft_modes_chart reads)
        r["tps"] = round((ct - 1) / (t2 - t1), 2)
    return r


def engine_log(cfg: dict, cfg_path: Path) -> Path | None:
    """The engine's log file, as serve/server.py opens it (the config's "log", relative to its "cwd")."""
    log = cfg.get("log")
    if not log:
        return None
    p = Path(log)
    return p if p.is_absolute() else Path(cfg.get("cwd") or cfg_path.parent) / p


def trace_lines(log: Path, offset: int, timeout=15.0) -> tuple[list, int]:
    """The engine's trace lines of the answer that ended after `offset`, and the log's new end: the round lines up to
    "ST end", and the answer's draft-switch and decode-timing lines (they follow it)."""
    keep = ("ST ", "SH ", "mantissa decode timing", "mantissa serve: draft switch", "mantissa serve: draft rule",
            "mantissa serve: mtp ", "mantissa mtp hot:")
    deadline = time.time() + timeout
    while True:
        with open(log, "rb") as f:
            f.seek(offset)
            data = f.read()
        lines = data.decode("utf-8", "replace").splitlines()
        if any(x.startswith("ST end") for x in lines) and any("decode timing: between" in x for x in lines) or \
                time.time() > deadline:
            time.sleep(0.3)   # (the lines after it)
            with open(log, "rb") as f:
                f.seek(offset)
                data = f.read()
            return [x for x in data.decode("utf-8", "replace").splitlines() if x.startswith(keep)], offset + len(data)
        time.sleep(0.3)


class Server:
    """serve/server.py with one arm's config, its log in <out>/<arm>-<tag>.log."""

    def __init__(self, a, cfg_path: Path, log: Path, env: dict | None = None):
        self.log = log
        self.f = open(log, "w", encoding="utf-8")
        engine = [] if a.mock else ["--engine", "mantissa", "--config", str(cfg_path)]
        # --parent-pipe: closing its stdin stops it as the app does (the engine gets QUIT and writes the learned
        # experts); a terminate() on Windows is TerminateProcess, which would leave the engine holding the GPU
        self.p = subprocess.Popen([a.python, str(ROOT / "serve" / "server.py"), *engine, "--port", str(a.port),
                                   "--parent-pipe"], stdin=subprocess.PIPE, stdout=self.f, stderr=subprocess.STDOUT,
                                  cwd=str(cfg_path.parent), env=dict(os.environ, PYTHONUNBUFFERED="1", **(env or {})))
        deadline = time.time() + a.load_timeout
        while time.time() < deadline:
            if self.p.poll() is not None:
                raise RuntimeError(f"the server ended at start (see {log})")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=5) as r:
                    if r.status == 200 and json.loads(r.read() or b"{}").get("status", "ok") in ("ok", "ready"):
                        break
            except Exception:
                pass
            time.sleep(2)
        else:
            self.stop()
            raise RuntimeError(f"the server did not answer within {a.load_timeout} s (see {log})")

    def warm(self) -> bool:
        self.f.flush()
        text = self.log.read_text(encoding="utf-8", errors="replace")
        return all(w in text for w in WARM_LINES)

    def stop(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.close()
            except OSError:
                pass
            try:
                self.p.wait(120)
            except subprocess.TimeoutExpired:
                print(f"the server did not stop within 120 s: ended by force (see {self.log})", flush=True)
                self.p.kill()
                self.p.wait(30)
        self.f.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="the setup's Qwen4 config (Drafting Auto, both drafters)")
    ap.add_argument("--out", default="drafting-warm")
    ap.add_argument("--arms", default="auto,df,mtp3p,off")
    ap.add_argument("--prompts", default="code,chat,math,bconv,bprose,bstruct")
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--python", default=sys.executable, help="the Python that runs serve/server.py")
    ap.add_argument("--learned", help="an experts-learned.bin to start every arm from (default: the config's own, "
                                      "if it has one); each arm is primed on top of it")
    ap.add_argument("--load-timeout", type=int, default=600)
    ap.add_argument("--trace", action="store_true", help="each round's drafter, tokens and time, from the engine's log")
    ap.add_argument("--mock", action="store_true", help="serve/server.py's scripted engine: checks the flow, no GPU")
    ap.add_argument("--expert-cache", type=int, help="the expert cache the arms dfec and mtpec run with (Auto's)")
    ap.add_argument("--settle", action="store_true", help="after each engine start, one short answer not measured "
                    "(the experts paged back in after a restart land there, not on the first measured prompt), and "
                    "the prompts' order turned by one each cycle")
    ap.add_argument("--warmup", action="store_true", help="cycle 0 is a warm-up: run, kept in results.json, left out "
                    "of every table (its traces moved to trace/warmup)")
    ap.add_argument("--cores", action="store_true", help="Windows: typeperf logs each core's busy %% every second "
                    "(cores.csv), and each answer gets its P, E and LP-E cores' mean; the power plan and AC or battery "
                    "go in meta.json at the start and the end")
    ap.add_argument("--paging", action="store_true", help="Windows: typeperf logs the pages read from disk each second "
                    "beside the run (paging.csv), and each answer is matched to its seconds")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    perf = None
    if a.paging:   # (outside the engine, at no cost to it: Pages Input/sec counts reads from the disk, not soft faults)
        # (the counters' names are the system language's: English, else Italian - `typeperf -q Memory` lists them)
        for names in ([r"\Memory\Pages Input/sec", r"\Memory\Available MBytes", r"\Paging File(_Total)\% Usage"],
                      [r"\Memoria\Input pagine/sec", r"\Memoria\MByte disponibili", r"\File di paging(_Total)\% In uso"]):
            perf = subprocess.Popen(["typeperf", *names, "-si", "1", "-o", str(out / "paging.csv"), "-y"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(4)
            # (typeperf drops a counter it doesn't know without failing: the header must have all three)
            head = (out / "paging.csv").read_text(encoding="utf-8", errors="replace").splitlines()[:1] \
                if (out / "paging.csv").exists() else []
            if perf.poll() is None and head and head[0].count('","') >= 3:
                break
            if perf.poll() is None:
                perf.terminate()
            perf = None
        print("paging: typeperf", "running" if perf else "FAILED (no paging.csv)", flush=True)
    cperf, power0 = None, power_state() if a.cores else None
    if a.cores:   # (read only, beside the engine: nothing about the machine is changed)
        cperf = start_cores(out / "cores.csv")
        print("cores: typeperf", "running" if cperf else "FAILED (no cores.csv)", "-", power0, flush=True)
    cfg_path = Path(a.config).resolve()
    base = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    learned = Path(a.learned) if a.learned else cfg_path.with_name(cfg_path.stem + ".experts-learned.bin")
    arms = [x for x in a.arms.split(",") if x]
    names = [x for x in a.prompts.split(",") if x]
    if a.prompts == "held":
        names = list(HELD) + ["mixed"]
    bad = [x for x in arms if x not in ARMS] + [x for x in names if x not in CHAT and x not in BASALT and x not in HELD
                                                 and x != "mixed"]
    if bad:
        ap.error("unknown: " + ", ".join(bad))
    paths = {}
    for arm in arms:
        p = cfg_path.with_name(f"{cfg_path.stem}.warm-{arm}.json")
        cfg = dict(base) if a.mock else arm_config(base, ARMS[arm], a.expert_cache if arm.endswith("ec") else None)
        p.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        mine = p.with_name(p.stem + ".experts-learned.bin")
        if learned.exists() and not mine.exists():
            shutil.copyfile(learned, mine)
        paths[arm] = p
    meta = {"config": str(cfg_path), "arms": {k: ARMS[k] for k in arms},
            "arm_configs": {k: str(v) for k, v in paths.items()}, "prompts": names, "cycles": a.cycles,
            "learned_from": str(learned) if learned.exists() else None, "started": time.strftime("%Y-%m-%d %H:%M"),
            "cold_starts": [], "settle": a.settle, "power_start": power0}
    if a.trace:
        os.environ["MANTISSA_SWITCH_TRACE"] = "1"
        os.environ["MANTISSA_DECODE_TIMING"] = "1"
        (out / "trace").mkdir(exist_ok=True)
    texts: dict = {}
    print("priming:", ", ".join(arms), flush=True)
    for arm in arms:
        s = Server(a, paths[arm], out / f"{arm}-prime.log", ARM_ENV.get(arm))
        try:
            for name in names:
                if name in BASALT and name not in texts:   # (the mock's tokenizer reads bytes, not Qwen4's ids)
                    texts[name] = f"The {name} fixture." if a.mock else user_text(a.port, BASALT_DIR / BASALT[name][0])
            for t in PRIME:
                stream(a.port, {"model": "qwen4", "messages": [{"role": "user", "content": t}], "max_tokens": 256,
                                "temperature": 0, "top_k": 1, "stream": True, "reasoning_effort": "none"})
        finally:
            s.stop()
    for name in names:
        if name == "longctx":   # (the mock's tokenizer reads bytes: a context it holds)
            texts[name] = long_context(20_000 if a.mock else 80_000)
        texts.setdefault(name, MIXED if name == "mixed" else HELD.get(name) or PROMPTS.get(name, ""))
    res: dict = {}
    settles: dict = {}   # (--settle: each start's MIXED answer cold, then warm)
    for cyc in range(a.cycles):
        order = arms if cyc % 2 == 0 else arms[::-1]
        for arm in order:
            elog = engine_log(json.loads(paths[arm].read_text(encoding="utf-8")), paths[arm])
            eoff = elog.stat().st_size if elog and elog.exists() else 0
            s = Server(a, paths[arm], out / f"{arm}-{cyc}.log", ARM_ENV.get(arm))
            try:
                warm = a.mock or s.warm()
                if elog and elog.exists():   # (the start's slots and the MTP's VRAM, from the engine's own lines)
                    with open(elog, "rb") as f:
                        f.seek(eoff)
                        new = f.read().decode("utf-8", "replace").splitlines()
                    meta.setdefault("startup", {})[f"{arm}-{cyc}"] = [
                        x for x in new if "expert cache" in x and "slots" in x or "draft layer loaded" in x
                        or "mantissa mtp hot: " in x and "in VRAM (" in x]
                if not warm:
                    meta["cold_starts"].append(f"{arm} cycle {cyc}")
                    print(f"cycle {cyc} {arm}: NOT a warm start (see {s.log.name}): left out", flush=True)
                    continue
                log = engine_log(json.loads(paths[arm].read_text(encoding="utf-8")), paths[arm]) if a.trace else None
                if a.settle:
                    # (prose, code and JSON in one answer, twice: the first takes what a fresh start leaves cold, the
                    #  second is the same answer warm - their ratio is the first answer's cost; neither is in the tables)
                    for tag in ("_cold", "_warm"):
                        off = log.stat().st_size if log and log.exists() else 0
                        t0 = time.time()
                        r = stream(a.port, {"model": "qwen4", "messages": [{"role": "user", "content": MIXED}],
                                            "max_tokens": 512, "temperature": 0, "top_k": 1, "stream": True,
                                            "reasoning_effort": "none"})
                        r["t0"], r["t1"], r["cycle"] = t0, time.time(), cyc
                        if log and log.exists():
                            lines, _ = trace_lines(log, off)
                            (out / "trace" / f"{arm}-{cyc}-{tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                        settles.setdefault(f"{arm}|{tag}", []).append(r)
                        print(f"cycle {cyc} {arm:5} {tag:7} {r.get('tps')} tok/s  {r['tokens']} tokens (not measured)", flush=True)
                order_n = names[cyc % len(names):] + names[:cyc % len(names)] if a.settle else names
                for name in order_n:
                    off = log.stat().st_size if log and log.exists() else 0
                    t0 = time.time()
                    r = stream(a.port, request(name, texts[name]))   # (the same text for every arm: same answers)
                    r["t0"], r["t1"] = t0, time.time()   # (the wall clock: matched to paging.csv's seconds)
                    if log and log.exists():
                        lines, _ = trace_lines(log, off)
                        (out / "trace" / f"{arm}-{cyc}-{name}.txt").write_text("\n".join(lines) + "\n",
                                                                              encoding="utf-8")
                        r["rounds"] = sum(1 for x in lines if x.startswith("ST d="))
                    r["cycle"] = cyc
                    r["first"] = name == order_n[0]   # (the first measured answer after the engine's start)
                    res.setdefault(f"{arm}|{name}", []).append(r)
                    print(f"cycle {cyc} {arm:5} {name:7} {r.get('tps')} tok/s  {r['tokens']} tokens", flush=True)
            finally:
                s.stop()
        (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        if settles:
            (out / "settle.json").write_text(json.dumps(settles, indent=1), encoding="utf-8")
    meta["ended"] = time.strftime("%Y-%m-%d %H:%M")
    meta["warmup"] = bool(a.warmup)   # (draft_rescore.py leaves cycle 0 out too)
    if a.warmup:   # (results.json keeps cycle 0; the tables below see the kept cycles only)
        res = {k: [r for r in v if r["cycle"] > 0] for k, v in res.items()}
        if a.trace:
            (out / "trace" / "warmup").mkdir(exist_ok=True)
            for f in (out / "trace").glob("*-0-*.txt"):
                f.rename(out / "trace" / "warmup" / f.name)
    if perf is not None or cperf is not None:
        time.sleep(3)   # (the last answers' seconds written before typeperf stops)
    for pr in (perf, cperf):
        if pr is None:
            continue
        pr.terminate()
        try:
            pr.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pr.kill()
    if a.cores:
        meta["power_end"], meta["core_classes"] = power_state(), core_classes()
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("\narm    prompt   median tok/s (runs)")
    for key, rs in res.items():
        arm, name = key.split("|")
        v = [r["tps"] for r in rs if r.get("tps")]
        print(f"{arm:6} {name:8} {statistics.median(v):7.1f} ({', '.join(f'{x:.1f}' for x in v)})" if v else
              f"{arm:6} {name:8} -")
    if meta["cold_starts"]:
        print("cold starts left out:", ", ".join(meta["cold_starts"]))
    same_text(res, names)
    print("\ntext_sha by arm, prompt and cycle:")
    for key, rs in res.items():
        print(f"  {key:16} " + "  ".join(f"c{r['cycle']} {r.get('text_sha')} ({r['tokens']} tok)" for r in rs))
    if a.trace and "shadow" in arms:
        calibration(out / "trace", names)
    if a.trace:
        cost_table(out / "trace", names, arms)
        defer_summary(out / "trace", names, arms)
        handover_table(out / "trace", names, arms)
    if settles:
        print("\nthe first answer after each start against the same answer right after it (MIXED, 512 tokens; decode "
              "tok/s, from the first token to the last): cold, warm, cold/warm per cycle - an upper bound on the first "
              "answer's cost, since the warm answer finds exactly its own experts in VRAM")
        for arm in arms:
            c, w = settles.get(f"{arm}|_cold", []), settles.get(f"{arm}|_warm", [])
            pairs = [(x["tps"], y["tps"], x["cycle"]) for x, y in zip(c, w) if x.get("tps") and y.get("tps")]
            if pairs:
                print(f"  {arm:9} median {statistics.median(p[0] / p[1] for p in pairs):6.3f}   " +
                      "  ".join(f"c{k} {x:.1f}/{y:.1f} {x / y:.2f}" for x, y, k in pairs))
    if a.paging:
        paging_table(out / "paging.csv", {**res, **settles})
    if a.cores:
        cores_table(out / "cores.csv", {**res, **settles}, meta.get("core_classes") or {})
    if meta.get("startup"):
        startup_table(meta["startup"], arms)
    if a.trace and any(x.startswith("accepthot") for x in arms):
        mtp_hot_table(out / "trace", arms)
    verdict(res, names, out / "trace" if a.trace else None)
    for hot in (x for x in arms if x.startswith("accepthot")):
        print(f"\n----- {hot} in place of accept -----")
        paired_verdict(res, names, hot)
        hot_keep(res, names, hot)
    if "accepthot0" in arms and "accepthot64" in arms:
        hot0_or_64(res, names)


def hot0_or_64(res: dict, names: list) -> None:
    """Fixed before hot64-2 (2026-12-11 23:05 UTC): accepthot0 is preferred to accepthot64 - simpler, no ranking -
    when it passes the keep rule against accept itself and is not worse than accepthot64 on bprose: the paired
    accepthot0 / accepthot64 interval's low end is not below 0.97 (a tie, or better)."""
    tps = {key: {r["cycle"]: r["tps"] for r in rs if r.get("tps")} for key, rs in res.items()}
    print("\npaired, per cycle: accepthot0 / accepthot64 of the same cycle")
    out = {}
    for n in names:
        a, b = tps.get(f"accepthot0|{n}", {}), tps.get(f"accepthot64|{n}", {})
        r = [a[c] / b[c] for c in sorted(set(a) & set(b))]
        if r:
            med, lo, hi = ci90(r)
            out[n] = (lo, hi)
            print(f"  {n:9} {med:6.3f} [{lo:6.3f} - {hi:6.3f}]  " + " ".join(f"{x:.3f}" for x in r))
    ok = "bprose" in out and out["bprose"][0] >= 0.97
    print("PREFER accepthot0:", "YES, if KEEP accepthot0 above is YES" if ok else "NO (worse than accepthot64 on bprose)")


def startup_table(startup: dict, arms: list) -> None:
    """Each arm's expert cache and the MTP's VRAM at its starts (the engine's lines), one line per distinct value."""
    import re
    print("\nstartup: expert cache slots and the MTP's VRAM, per arm (distinct values over its starts)")
    for arm in arms:
        slots, mtp = set(), set()
        for key, lines in startup.items():
            if key.rsplit("-", 1)[0] != arm:
                continue
            for x in lines:
                if m := re.search(r"expert cache (\d+) slots, ([\d.]+) GiB", x):
                    slots.add(f"{m.group(1)} slots ({m.group(2)} GiB)")
                if m := re.search(r"draft layer loaded, (\d+) MiB of VRAM \(experts (\d+)", x):
                    mtp.add(f"MTP {m.group(1)} MiB (experts {m.group(2)})")
        print(f"  {arm:12} {', '.join(sorted(slots)) or '-'}   {', '.join(sorted(mtp)) or ''}")


def mtp_hot_table(trace: Path, arms: list) -> None:
    """MANTISSA_MTP_HOT's own lines over the kept answers: the expert reads, the share served from VRAM, and the coverage
    curve - the share of the reads the top 16/32/64/128 experts would serve - weighted by reads (the line at an answer's
    start counts the answer before it)."""
    import re
    pat = re.compile(r"mantissa mtp hot: H=(\d+) ranking \d+: (\d+) expert reads since the last, ([\d.]+)% from VRAM; "
                     r"their top 16/32/64/128 experts cover ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+)%; (\d+) moved in, ([\d.]+) ms")
    print("\nMTP hot experts (MANTISSA_MTP_HOT): reads, % from VRAM, coverage by the top 16/32/64/128, moved in, ms a ranking")
    for arm in (x for x in arms if x.startswith("accepthot")):
        rows = [m for f in sorted(trace.glob(f"{arm}-*.txt")) for x in f.read_text(encoding="utf-8").splitlines()
                if (m := pat.search(x))]
        n = sum(int(m.group(2)) for m in rows)
        if not n:
            print(f"  {arm:12} no rankings logged")
            continue
        w = lambda g: sum(float(m.group(g)) * int(m.group(2)) for m in rows) / n   # noqa: E731
        print(f"  {arm:12} {n} reads over {len(rows)} rankings, {w(3):5.1f}% from VRAM; top 16/32/64/128 cover "
              f"{w(4):.1f}/{w(5):.1f}/{w(6):.1f}/{w(7):.1f}%; {sum(int(m.group(8)) for m in rows)} moved in, "
              f"{statistics.median(float(m.group(9)) for m in rows):.2f} ms median")


def hot_keep(res: dict, names: list, hot: str) -> None:
    """The rule fixed before the run (2026-12-11 21:05 UTC): the hot arm is kept only if its paired ratio against accept,
    per cycle, has a 90% interval above 1.00 on code and one whose low end is not below 0.97 on bprose."""
    tps = {key: {r["cycle"]: r["tps"] for r in rs if r.get("tps")} for key, rs in res.items()}
    out = {}
    print(f"paired, per cycle: {hot} / accept of the same cycle (keep: code's interval above 1.00, bprose's low end >= 0.97)")
    for n in names:
        h, b = tps.get(f"{hot}|{n}", {}), tps.get(f"accept|{n}", {})
        r = [h[c] / b[c] for c in sorted(set(h) & set(b))]
        if not r:
            continue
        med, lo, hi = ci90(r)
        out[n] = (lo, hi)
        print(f"  {n:9} {med:6.3f} [{lo:6.3f} - {hi:6.3f}]  " + " ".join(f"{x:.3f}" for x in r))
    if "code" not in out or "bprose" not in out:
        print(f"KEEP {hot}: needs code and bprose")
        return
    code_ok, prose_ok = out["code"][0] > 1.0, out["bprose"][0] >= 0.97
    print(f"KEEP {hot}:", "YES" if code_ok and prose_ok else "NO",
          "" if code_ok else "(code's interval not above 1.00)", "" if prose_ok else "(bprose's low end under 0.97)")


def pdh_name(index: int) -> str | None:
    """A performance counter's or object's name in the system's language, from its fixed index (238 Processor, 6 %
    Processor Time): typeperf only takes the local names, and these don't depend on the language."""
    import ctypes
    try:
        buf, size = ctypes.create_unicode_buffer(256), ctypes.c_ulong(256)
        if ctypes.windll.pdh.PdhLookupPerfNameByIndexW(None, index, buf, ctypes.byref(size)) == 0:
            return buf.value
    except (AttributeError, OSError):
        pass
    return None


def core_classes() -> dict:
    """Each logical processor's [efficiency class, last-level cache] (GetSystemCpuSetInformation): on a hybrid Intel the
    P cores have the highest class; the low-power E cores share the E cores' class but not their cache.  {} where it
    can't be read."""
    import ctypes
    try:
        k32, need = ctypes.windll.kernel32, ctypes.c_ulong(0)
        k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(need), None, 0)
        buf = ctypes.create_string_buffer(need.value)
        if not k32.GetSystemCpuSetInformation(buf, need, ctypes.byref(need), None, 0):
            return {}
        raw, at, out = buf.raw, 0, {}
        while at + 19 <= need.value:
            size = int.from_bytes(raw[at:at + 4], "little")
            if size == 0:
                break
            if int.from_bytes(raw[at + 4:at + 8], "little") == 0:   # (CpuSetInformation)
                out[str(raw[at + 14])] = [raw[at + 18], raw[at + 16]]   # (LogicalProcessorIndex: class, cache)
            at += size
        return out
    except (AttributeError, OSError):
        return {}


def power_state() -> dict:
    """The power plan and whether the laptop is on AC, read only (powercfg, GetSystemPowerStatus)."""
    import ctypes
    st = {}
    try:
        st["plan"] = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True,
                                    timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        st["plan"] = None
    try:
        class SPS(ctypes.Structure):
            _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("pct", ctypes.c_ubyte),
                        ("saver", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
        x = SPS()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(x)):
            st["ac"] = {0: "battery", 1: "AC"}.get(x.ac, "unknown")
            st["battery_pct"], st["saver"] = x.pct, bool(x.saver)
    except (AttributeError, OSError):
        st["ac"] = None
    return st


def start_cores(path: Path):
    """typeperf on every core's busy %, once a second, into path; None if it doesn't start or writes no core column."""
    proc, pct = pdh_name(238), pdh_name(6)
    for obj, ctr in ((proc, pct), ("Processor", "% Processor Time"), ("Processore", "% Tempo processore")):
        if not obj or not ctr:
            continue
        pr = subprocess.Popen(["typeperf", "\\" + obj + "(*)\\" + ctr, "-si", "1", "-o", str(path), "-y"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(4)
        head = path.read_text(encoding="utf-8", errors="replace").splitlines()[:1] if path.exists() else []
        if pr.poll() is None and head and head[0].count('","') >= 2:
            return pr
        if pr.poll() is None:
            pr.terminate()
    return None


def pdh_epoch(stamp: str, fmt: str, bias_min: int | None) -> float:
    """A typeperf time (local) as epoch seconds.  With the header's bias - "(W. Europe Standard Time)(-60)": UTC is
    local + bias minutes - the zone is typeperf's own; without it, Python's (which a TZ variable Windows' C runtime
    doesn't know, such as TZ=Europe/Rome, silently turns into UTC: every answer an hour off the rows)."""
    import calendar
    import datetime
    t = datetime.datetime.strptime(stamp.strip(), fmt)
    if bias_min is None:
        return time.mktime(t.timetuple())
    return calendar.timegm(t.timetuple()) + t.microsecond / 1e6 + bias_min * 60


def pdh_bias(head0: str) -> int | None:
    """The bias in minutes from a typeperf CSV's first header cell, or None."""
    import re
    m = re.search(r"\((-?\d+)\)\s*$", head0.strip())
    return int(m.group(1)) if m else None


def csv_rows(path: Path, lo: float, hi: float) -> tuple:
    """A typeperf file's header and rows as (epoch seconds, [values]); the date month or day first, as paging_rows."""
    import csv
    import datetime
    if not path.exists():
        return [], []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        raw = list(csv.reader(f))
    head, raw, rows = (raw[0] if raw else []), raw[1:], []
    bias = pdh_bias(head[0]) if head else None
    for fmt in ("%m/%d/%Y %H:%M:%S.%f", "%d/%m/%Y %H:%M:%S.%f"):
        rows = []
        for r in raw:
            try:
                t = pdh_epoch(r[0], fmt, bias)
                rows.append((t, [float(x) if x.strip() else 0.0 for x in r[1:]]))
            except (ValueError, IndexError):
                continue
        if rows and lo - 3600 <= rows[0][0] <= hi + 3600:
            break
    return head, rows


def cores_table(path: Path, res: dict, classes: dict) -> None:
    """Each answer's mean busy % on each class of core (--cores): the P cores, the E cores, the low-power E cores, and the
    busiest single core; answers more than 25% off their arm's median on that prompt marked, as in paging_table."""
    import re
    every = [r for rs in res.values() for r in rs if r.get("t0")]
    if not every:
        return
    lo, hi = min(r["t0"] for r in every), max(r["t1"] for r in every)
    head, rows = csv_rows(path, lo, hi)
    for _ in range(10):
        if rows and rows[-1][0] >= hi - 1:
            break
        time.sleep(2)
        head, rows = csv_rows(path, lo, hi)
    cols = {}   # (column -> logical processor, from "\\HOST\Processor(3)\% Processor Time"; _Total left out)
    for i, h in enumerate(head[1:]):
        m = re.search(r"\((\d+)\)\\[^\\]*$", h)
        if m:
            cols[i] = m.group(1)
    if not rows or not cols:
        print("\ncores: no per-core rows read from", path)
        return
    kinds = {lp: tuple(v) if isinstance(v, list) else (v, 0) for lp, v in classes.items()}
    # (highest class first; in a class, the cache most cores share first: the P cores, the E cores, then the LP-E cores)
    share = {c: sum(1 for k in kinds.values() if k[1] == c[1]) for c in set(kinds.values())}
    ranks = sorted(set(kinds.values()), key=lambda c: (-c[0], -share[c]))
    label = {c: n for c, n in zip(ranks, ("P", "E", "LP-E"))} if len(ranks) <= 3 else \
        {c: f"class{c[0]}-cache{c[1]}" for c in ranks}
    groups = {}
    for i, lp in cols.items():
        groups.setdefault(label.get(kinds.get(lp), "?"), []).append(i)
    order = [g for g in ("P", "E", "LP-E") if g in groups] + sorted(g for g in groups if g not in ("P", "E", "LP-E"))
    print(f"\ncores during each answer: mean busy % per class ({', '.join(f'{g} {len(groups[g])}' for g in order)}), "
          "the busiest core's mean; * = more than 25% off its arm's median")
    for key, rs in res.items():
        v = [r["tps"] for r in rs if r.get("tps")]
        med = statistics.median(v) if v else None
        for r in rs:
            if not r.get("t0"):
                continue
            w = [x[1] for x in rows if r["t0"] - 0.5 <= x[0] <= r["t1"] + 0.5]
            if not w:
                continue
            mean = {i: statistics.mean(x[i] for x in w if i < len(x)) for i in cols}
            off = "*" if med and r.get("tps") and abs(r["tps"] / med - 1) > 0.25 else " "
            print(f"  {key:16} c{r['cycle']} {r.get('tps') or 0:7.1f} tok/s{off} " +
                  "  ".join(f"{g} {statistics.mean(mean[i] for i in groups[g]):5.1f}%" for g in order) +
                  f"  max {max(mean.values()):5.1f}%")


def paging_rows(path: Path, lo: float, hi: float) -> list:
    """typeperf's rows as (epoch seconds, pages read from disk a second, MB available, page file %): its first column is
    the local time, month or day first by locale - the order that puts the rows inside [lo, hi] is taken."""
    import csv
    import datetime
    rows = []
    if not path.exists():
        return rows
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        raw = [r for r in csv.reader(f)]
    bias = pdh_bias(raw[0][0]) if raw and raw[0] else None
    raw = raw[1:]
    for fmt in ("%m/%d/%Y %H:%M:%S.%f", "%d/%m/%Y %H:%M:%S.%f"):
        rows = []
        for r in raw:
            try:
                t = pdh_epoch(r[0], fmt, bias)
                rows.append((t, float(r[1] or 0), float(r[2] or 0), float(r[3] or 0)))
            except (ValueError, IndexError):
                continue
        if rows and lo - 3600 <= rows[0][0] <= hi + 3600:
            return rows
    return rows


def paging_table(path: Path, res: dict) -> None:
    """Each answer against the disk reads during it (typeperf, --paging): pages read from disk over the answer, the
    most in one second, the least memory available; answers more than 25% off their arm's median on that prompt marked."""
    every = [r for rs in res.values() for r in rs if r.get("t0")]
    if not every:
        return
    lo, hi = min(r["t0"] for r in every), max(r["t1"] for r in every)
    rows = paging_rows(path, lo, hi)
    for _ in range(10):   # (a killed typeperf's file can reach the disk late: read again until it covers the last answer)
        if rows and rows[-1][0] >= hi - 1:
            break
        time.sleep(2)
        rows = paging_rows(path, lo, hi)
    if rows and rows[-1][0] < hi - 1:
        print(f"\npaging: typeperf's rows end {hi - rows[-1][0]:.0f} s before the last answer - the table is partial")
    if not rows:
        print("\npaging: no typeperf rows read from", path)
        return
    print("\npaging during each answer: pages read from disk (total, most in a second), least MB available; "
          "* = more than 25% off its arm's median")
    per_arm: dict = {}
    for key, rs in res.items():
        v = [r["tps"] for r in rs if r.get("tps")]
        med = statistics.median(v) if v else None
        for r in rs:
            if not r.get("t0"):
                continue
            w = [x for x in rows if r["t0"] - 0.5 <= x[0] <= r["t1"] + 0.5]
            pages = sum(x[1] for x in w)
            peak = max((x[1] for x in w), default=0.0)
            avail = min((x[2] for x in w), default=0.0)
            off = "*" if med and r.get("tps") and abs(r["tps"] / med - 1) > 0.25 else " "
            print(f"  {key:16} c{r['cycle']} {r.get('tps') or 0:7.1f} tok/s{off} {pages:9.0f} pages {peak:7.0f}/s max "
                  f"{avail:7.0f} MB min")
            arm = key.split("|")[0]
            if not key.split("|")[1].startswith("_"):   # (the measured answers only)
                tot = per_arm.setdefault(arm, [0.0, float("inf"), 0])
                tot[0], tot[1], tot[2] = tot[0] + pages, min(tot[1], avail if w else tot[1]), tot[2] + 1
    print("per arm, measured answers: pages read from disk in all, the least MB available in any")
    for arm, (pages, avail, n) in per_arm.items():
        print(f"  {arm:12} {pages:10.0f} pages over {n} answers, {avail:7.0f} MB min")


def worst_stretch(path: Path, span: int = 128) -> float | None:
    """The slowest stretch of an answer, tokens a millisecond over its rounds of about `span` tokens one after another
    (every round, switches and captures included: a drop inside the answer shows here, not in its mean)."""
    rounds = []
    for x in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        if x.startswith("ST d="):
            f = dict(kv.split("=", 1) for kv in x.split()[1:] if "=" in kv)
            rounds.append((int(f["tok"]), float(f["ms"])))
    worst, i, tok, ms = None, 0, 0, 0.0
    for j, (t, m) in enumerate(rounds):
        tok, ms = tok + t, ms + m
        while tok - rounds[i][0] >= span:
            tok, ms, i = tok - rounds[i][0], ms - rounds[i][1], i + 1
        if tok >= span and ms > 0:
            worst = tok / ms if worst is None else min(worst, tok / ms)
    return worst


def rounds_rate(path: Path, inside_run: bool = False) -> float | None:
    """Tokens a millisecond of an answer's measured rounds (its ST lines); `inside_run`: only the MTP's rounds past the
    first 3 of a run (run > 3), as the shadow's time table counts them."""
    tok = ms = 0.0
    for x in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        if x.startswith("ST d="):
            f = dict(kv.split("=", 1) for kv in x.split()[1:] if "=" in kv)
            if inside_run and not (f.get("d") == "mtp" and int(f.get("run", "0")) > 3):
                continue
            if f.get("m") == "1":
                tok += int(f["tok"])
                ms += float(f["ms"])
    return tok / ms if ms > 0 else None


def round_costs(path: Path) -> dict:
    """An answer's measured rounds (m=1, no graph capture), their ms by drafter and window T: {(d, T): [ms, ...]}."""
    out: dict = {}
    for x in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        if x.startswith("ST d="):
            f = dict(kv.split("=", 1) for kv in x.split()[1:] if "=" in kv)
            if f.get("m") == "1" and f.get("cap", "0") == "0":
                out.setdefault((f["d"], int(f["T"])), []).append(float(f["ms"]))
    return out


def cost_table(trace: Path, names: list, arms: list) -> None:
    """What a cost knob (pcie_frac, slots) does, apart from what the text does: each drafter's ms a round at equal T.
    Per prompt and drafter, every answer's mean ms at each T is weighted by the T mix of all arms' rounds pooled, so
    two arms are compared on the same windows whichever text they drew.  One value an answer, shown per cycle; the
    median beside it.  tok/s moves with the text even on greedy prompts; this moves only with the round's cost."""
    print("\nms a round at equal T (each drafter's rounds, T mix pooled over the arms; per cycle, then the median)")
    for n in names:
        per = {arm: {int(f.stem.split("-")[-2]): round_costs(f) for f in sorted(trace.glob(f"{arm}-*-{n}.txt"))
                     if f.stem.split("-")[-2].isdigit()} for arm in arms}
        for d in ("df", "mtp"):
            mix: dict = {}
            for cyc in per.values():
                for rc in cyc.values():
                    for (dd, t), v in rc.items():
                        if dd == d:
                            mix[t] = mix.get(t, 0) + len(v)
            total = sum(mix.values())
            if total < 20:
                continue
            print(f"  {n} {d}: T mix " + " ".join(f"{t}:{c / total:.0%}" for t, c in sorted(mix.items()) if c / total >= 0.05))
            base = None
            for arm in arms:
                vals = []
                for cyc, rc in sorted(per[arm].items()):
                    w = s = 0.0
                    for t, c in mix.items():
                        v = rc.get((d, t))
                        if v:
                            w, s = w + c, s + c * statistics.fmean(v)
                    vals.append((cyc, s / w if w >= 0.5 * total else None))
                ok = [v for _, v in vals if v is not None]
                if not ok:
                    continue
                m = statistics.median(ok)
                base = base or (arm, m)
                rel = f" {m / base[1] - 1:+6.1%} vs {base[0]}" if base[0] != arm else ""
                print(f"    {arm:9} {m:6.2f} ms{rel}   " + "  ".join(f"c{c} {v:.2f}" if v is not None else f"c{c} -"
                                                                   for c, v in vals))


def defer_summary(trace: Path, names: list, arms: list) -> None:
    """MANTISSA_MTP_DEFER: per arm and prompt, the rows that waited, their catch-ups and what they cost, the rows
    dropped; with the check (dqchk), the catch-ups whose K/V matched and the drafts that matched, out of those compared."""
    import re
    print("\nthe MTP's waiting rows: rows keyed in, catch-ups, ms, dropped; the check's K/V and drafts the same")
    for arm in (x for x in arms if x in ("dqchk", "acceptdq")):
        for n in names:
            rows = ups = drop = kv = kv_same = dr = dr_same = 0
            ms = 0.0
            diff = []
            for f in sorted(trace.glob(f"{arm}-*-{n}.txt")):
                for x in f.read_text(encoding="utf-8").splitlines():
                    m = re.search(r"mtp rows waited: (\d+) keyed in (\d+) catch-ups \(([\d.]+) ms\), (\d+) dropped"
                                  r"(?: \| check: K/V same in (\d+) of (\d+) catch-ups, drafts same (\d+) of (\d+))?", x)
                    if m:
                        rows, ups, ms, drop = rows + int(m[1]), ups + int(m[2]), ms + float(m[3]), drop + int(m[4])
                        if m[5] is not None:
                            kv_same, kv, dr_same, dr = kv_same + int(m[5]), kv + int(m[6]), dr_same + int(m[7]), dr + int(m[8])
                    if "mtp defer check" in x and "DIFFERENT" in x and len(diff) < 3:
                        diff.append(f"{f.stem}: {x.split('check: ', 1)[1]}")
            chk = f"   K/V same {kv_same}/{kv}, drafts same {dr_same}/{dr}" if kv or dr else ""
            print(f"  {arm:9} {n:8} {rows:6} rows {ups:4} catch-ups {ms:8.1f} ms {drop:6} dropped{chk}")
            for d in diff:
                print(f"      {d}")


def handovers(path: Path, first: int = 30) -> tuple[list, list, list]:
    """The MTP's tokens a round after each hand-over: its first `first` rounds of each run, split by whether the waiting
    rows' ring dropped rows before that run's catch-up (md > 0), and its rounds past them (the steady state)."""
    ok, dropped, steady = [], [], []
    md = 0
    for x in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        if not x.startswith("ST d="):
            continue
        f = dict(kv.split("=", 1) for kv in x.split()[1:] if "=" in kv)
        if f["d"] == "df":
            if int(f.get("mc", "0")) > 0:
                md = int(f.get("md", "0"))
            continue
        run, tok = int(f.get("run", "0")), int(f["tok"])
        if run <= first:
            (dropped if md > 0 else ok).append(tok)
        else:
            steady.append(tok)
    return ok, dropped, steady


def handover_table(trace: Path, names: list, arms: list, first: int = 30) -> None:
    """Whether the MTP drafts worse just after it takes over: its first rounds against its steady state, per arm and
    prompt, the waiting rows' arms split by whether their ring overflowed (drafts read stale cells there)."""
    print(f"\nthe MTP after a hand-over: tokens a round in its first {first} rounds (rounds) against past them")
    for arm in (x for x in arms if x in ("accept", "acceptp0", "acceptdq", "dqchk", "acceptpm")):
        for n in names:
            ok, dr, st = [], [], []
            for f in sorted(trace.glob(f"{arm}-*-{n}.txt")):
                a, b, c = handovers(f, first)
                ok, dr, st = ok + a, dr + b, st + c
            if not (ok or dr):
                continue
            m = lambda v: f"{statistics.fmean(v):5.2f} ({len(v):4})" if v else f"{'-':>5} ({0:4})"
            print(f"  {arm:9} {n:8} first, no drop {m(ok)}   first, dropped {m(dr)}   steady {m(st)}")


def calibration(trace: Path, names: list) -> None:
    """The shadow checked before it is trusted: its estimate of the MTP's rate against the MTP alone's rounds (within 5%
    on each prompt), and its own cost - DFlash 2's rounds with it (`shadow`) against the same config without it (`dfin`),
    stopped above 1.5%.  What holding both drafters costs (`dfin` against `df`) is shown apart, not counted against it."""
    import re
    print("\ncalibration    shadow est  mtp alone  est/real   mtp in  est/in   shadow    dfin  shadow cost    df  both loaded")
    for n in names:
        est = []
        for f in sorted(trace.glob(f"shadow-*-{n}.txt")):
            m = re.search(r"draft rule shadow: .*?shadow \d+ scored \(([\d.]+) tok/ms", f.read_text(encoding="utf-8"))
            if m and float(m.group(1)) > 0:
                est.append(float(m.group(1)))
        rates = {arm: [r for f in sorted(trace.glob(f"{arm}-*-{n}.txt")) if (r := rounds_rate(f)) is not None]
                 for arm in ("shadow", "mtp3p", "dfin", "df")}
        rates["mtpin"] = [r for f in sorted(trace.glob(f"mtpin-*-{n}.txt")) if (r := rounds_rate(f, True)) is not None]
        med = {k: statistics.median(v) for k, v in rates.items() if v}
        e = statistics.median(est) if est else None
        cell = lambda v: f"{v:9.4f}" if v is not None else f"{'-':>9}"
        ratio = f"{e / med['mtp3p']:9.3f}" if e and "mtp3p" in med else f"{'-':>9}"
        if e and "mtp3p" in med and abs(e / med["mtp3p"] - 1) > 0.05:
            ratio += " OUT"
        ratio_in = f"{e / med['mtpin']:7.3f}" if e and "mtpin" in med else f"{'-':>7}"
        if e and "mtpin" in med and abs(e / med["mtpin"] - 1) > 0.05:
            ratio_in += " OUT"
        cost = (1 - med["shadow"] / med["dfin"]) if "shadow" in med and "dfin" in med else None
        cost_s = f"{cost:+10.1%}" + (" STOP" if cost > 0.015 else "") if cost is not None else f"{'-':>10}"
        both = f"{1 - med['dfin'] / med['df']:+10.1%}" if "dfin" in med and "df" in med else f"{'-':>10}"
        print(f"{n:12} {cell(e)} {cell(med.get('mtp3p'))} {ratio} {cell(med.get('mtpin'))} {ratio_in}  {cell(med.get('shadow'))} {cell(med.get('dfin'))} "
              f"{cost_s}  {cell(med.get('df'))} {both}")


def same_text(res: dict, names: list) -> None:
    """Greedy answers are the same text whichever drafter drafts: each arm's against df's, cycle by cycle."""
    bad = []
    for n in names:
        if n in BASALT and BASALT[n][2] > 0:   # (sampled: they may differ)
            continue
        ref = {r["cycle"]: r.get("text_sha") for r in res.get(f"df|{n}", [])}
        for key, rs in res.items():
            arm, name = key.split("|")
            if name != n or arm == "df":
                continue
            bad += [f"{arm} {n} cycle {r['cycle']}" for r in rs if ref.get(r["cycle"]) and r.get("text_sha") != ref[r["cycle"]]]
    print("\nsame answers as df on greedy prompts:", "yes" if not bad else "NO: " + ", ".join(bad))


def verdict(res: dict, names: list, trace: Path | None = None) -> None:
    """The criterion fixed before the runs (2026-12-11): Drafting Auto by rates (`rate`) on every prompt within 5% of the
    faster drafter alone (target 3%), by the medians of the cycles - Auto never drops, the headline - and its mean over
    the prompts within 2% of DFlash 2 alone's, a guard only.  (The guard was "not below DFlash 2's mean" from the
    morning of 2026-12-11 until 15:25 UTC that day, before any held-out run: back to the first plan's wording, since the
    goal is no drop on any kind of text, not the mean - an Auto a little under on JSON and math and well up on chat and
    prose meets it and could miss the stricter guard.)  The previous Auto (`auto`), when measured, is shown beside it;
    with traces, each prompt's slowest 128-token stretch against the faster drafter's (a drop inside one answer)."""
    med = {}
    for key, rs in res.items():
        v = [r["tps"] for r in rs if r.get("tps")]
        if v:
            med[key] = (statistics.median(v), min(v), max(v))
    cand = next((c for c in ("accept", "rate") if all(f"{c}|{n}" in med for n in names)), None)
    if cand is None or not all(f"{arm}|{n}" in med for arm in ("df", "mtp3p") for n in names):
        print("\nverdict: needs accept or rate, df and mtp3p on every prompt")
        return
    print(f"\nDrafting Auto by {cand}: each prompt against the faster drafter alone (worst first), then DFlash 2's and the MTP's")
    rows = sorted(names, key=lambda n: med[f"{cand}|{n}"][0] / max(med[f"df|{n}"][0], med[f"mtp3p|{n}"][0]))
    for n in rows:
        d, m = med[f"df|{n}"][0], med[f"mtp3p|{n}"][0]
        best = max(d, m)
        print(f"  {n:9} {cand} {med[f'{cand}|{n}'][0] / best - 1:+6.1%}   df {d / best - 1:+6.1%}   mtp {m / best - 1:+6.1%}")
    print(f"\nprompt     {cand} (min-max)      df (min-max)        mtp (min-max)       best   {cand}/best  auto/best")
    worst, s_rate, s_df = 9.0, 0.0, 0.0
    for n in names:
        r, d, m = med[f"{cand}|{n}"], med[f"df|{n}"][0], med[f"mtp3p|{n}"][0]
        best = max(d, m)
        au = med.get(f"auto|{n}")
        aus = f"    {au[0] / best:6.3f}" if au else ""
        dd, mm = med[f"df|{n}"], med[f"mtp3p|{n}"]
        print(f"{n:9} {r[0]:6.1f} ({r[1]:5.1f}-{r[2]:5.1f}) {d:6.1f} ({dd[1]:5.1f}-{dd[2]:5.1f}) {m:6.1f} ({mm[1]:5.1f}-{mm[2]:5.1f}) "
              f"{best:6.1f}   {r[0] / best:6.3f}{aus}")
        worst = min(worst, r[0] / best)
        s_rate += r[0]
        s_df += d
    print(f"worst {worst:.3f} (pass at 0.950, target 0.970); mean {s_rate / len(names):.1f} against DFlash 2's "
          f"{s_df / len(names):.1f} (guard: within 2%)")
    if trace is not None:
        print(f"\nslowest 128-token stretch, tok/ms (median of the cycles): {cand}, the faster drafter alone, ratio")
        for n in names:
            fast = "df" if med[f"df|{n}"][0] >= med[f"mtp3p|{n}"][0] else "mtp3p"
            w = {arm: [x for f in sorted(trace.glob(f"{arm}-*-{n}.txt")) if (x := worst_stretch(f)) is not None]
                 for arm in (cand, fast)}
            if w[cand] and w[fast]:
                r, b = statistics.median(w[cand]), statistics.median(w[fast])
                print(f"{n:9} {r:8.4f} {b:8.4f} ({fast}) {r / b:6.3f}")
    # (the noise rule, from 2026-12-11 20:15 UTC, before any held-out run: paired ratios, since a min-max only widens as
    #  cycles are added and so can never settle.  Per kept cycle and prompt r = Auto / max(df, mtp3p) of that same cycle -
    #  ABBA puts them minutes apart, which cancels the machine's drift - and the verdict reads the median of r with a 90%
    #  bootstrap interval: PASS if its low end is at or above 0.95, FAIL if its high end is under, else INCONCLUSIVE.
    #  The mean guard the same way, Auto's mean over the prompts against df's in each cycle, at 0.98.)
    paired_verdict(res, names, cand)


def ci90(v: list, n: int = 10000) -> tuple:
    """The median of v and a 90% percentile bootstrap interval of it (seeded: the same run gives the same verdict)."""
    import random
    rnd = random.Random(0)
    meds = sorted(statistics.median(rnd.choices(v, k=len(v))) for _ in range(n))
    return statistics.median(v), meds[int(0.05 * n)], meds[int(0.95 * n) - 1]


def paired_verdict(res: dict, names: list, cand: str) -> dict:
    """The verdict on paired ratios (see verdict): each prompt's PASS, FAIL or INCONCLUSIVE, the guard's, and the whole."""
    tps = {key: {r["cycle"]: r["tps"] for r in rs if r.get("tps")} for key, rs in res.items()}
    def call(lo: float, hi: float, line: float) -> str:
        return "PASS" if lo >= line else "FAIL" if hi < line else "INCONCLUSIVE"
    out, per = {}, {}
    print(f"\npaired, per cycle: {cand} / max(df, mtp3p) of the same cycle; median and 90% bootstrap interval "
          "(PASS at a low end >= 0.95, FAIL at a high end < 0.95)")
    for n in names:
        a, d, m = tps.get(f"{cand}|{n}", {}), tps.get(f"df|{n}", {}), tps.get(f"mtp3p|{n}", {})
        per[n] = {c: a[c] / max(d[c], m[c]) for c in sorted(set(a) & set(d) & set(m))}
        if not per[n]:
            continue
        med, lo, hi = ci90(list(per[n].values()))
        out[n] = call(lo, hi, 0.95)
        print(f"  {n:9} {med:6.3f} [{lo:6.3f} - {hi:6.3f}]  {out[n]:12} " +
              " ".join(f"c{c} {r:.3f}" for c, r in per[n].items()))
    cyc = sorted(set.intersection(*(set(tps.get(f"{arm}|{n}", {})) for arm in (cand, "df") for n in names)))
    g = [statistics.mean(tps[f"{cand}|{n}"][c] for n in names) / statistics.mean(tps[f"df|{n}"][c] for n in names)
         for c in cyc]
    if g:
        med, lo, hi = ci90(g)
        out["mean"] = call(lo, hi, 0.98)
        print(f"  {'mean/df':9} {med:6.3f} [{lo:6.3f} - {hi:6.3f}]  {out['mean']:12} " +
              " ".join(f"c{c} {r:.3f}" for c, r in zip(cyc, g)))
    calls = [out.get(n, "INCONCLUSIVE") for n in names] + [out.get("mean", "INCONCLUSIVE")]
    whole = "FAIL" if "FAIL" in calls else "PASS" if all(x == "PASS" for x in calls) else "INCONCLUSIVE"
    open_ = [n for n in names if out.get(n) != "PASS"] + ([] if out.get("mean") == "PASS" else ["the mean"])
    print("VERDICT:", whole, f"({', '.join(k for k in out if out[k] == 'FAIL')} under the line)" if whole == "FAIL" else
          f"(not settled: {', '.join(open_)} - add cycles to those prompts)" if whole == "INCONCLUSIVE" else "")
    out["verdict"] = whole
    return out

if __name__ == "__main__":
    main()
