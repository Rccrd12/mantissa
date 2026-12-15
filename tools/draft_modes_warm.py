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

ARMS = {"auto": "auto", "df": "dflash2", "mtp3p": "mtp", "off": "none"}   # results.json's names -> the app's settings
CHAT = ("code", "chat", "math")
# text that changes kind inside one answer, as an agent's does: prose, then code, then JSON (greedy, 768 tokens) - where
# Drafting Auto's switching within an answer can beat either drafter alone
MIXED = ("Explain in two short paragraphs what an LRU cache is and when to use one. Then write a Python class "
         "LRUCache with get and put in O(1), with type hints. Then give a JSON object with the keys \"get\" and "
         "\"put\", each with its time and space complexity.")
PRIME = ["Explain how a hash map handles collisions, with a short example in C.",
         "Write a friendly email to a colleague asking to move a meeting to Thursday afternoon.",
         "List the main differences between TCP and UDP, then say when you would pick each one."]
WARM_LINES = ("warm-up: one short answer", "expert cache: starts from the experts the last runs used")


def arm_config(base: dict, setting: str) -> dict:
    """The setup config with Drafting set to `setting` (auto, dflash2, mtp, none) as the Models page sets it."""
    from serve import models
    s = models.settings_of(base)
    s["draft"] = setting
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
        body.update(max_tokens=768 if name == "mixed" else 384, temperature=0, top_k=1)
    return body


def stream(port: int, body: dict) -> dict:
    t0 = time.time()
    t1 = t2 = None
    n, usage = 0, {}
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
                    n += 1
                    t2 = time.time()
                    t1 = t1 or t2
    ct = usage.get("completion_tokens") or n
    r = {"tokens": ct, "prompt_tokens": usage.get("prompt_tokens"), "wall_s": round(time.time() - t0, 2)}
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
    keep = ("ST ", "mantissa decode timing", "mantissa serve: draft switch")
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

    def __init__(self, a, cfg_path: Path, log: Path):
        self.log = log
        self.f = open(log, "w", encoding="utf-8")
        engine = [] if a.mock else ["--engine", "mantissa", "--config", str(cfg_path)]
        # --parent-pipe: closing its stdin stops it as the app does (the engine gets QUIT and writes the learned
        # experts); a terminate() on Windows is TerminateProcess, which would leave the engine holding the GPU
        self.p = subprocess.Popen([a.python, str(ROOT / "serve" / "server.py"), *engine, "--port", str(a.port),
                                   "--parent-pipe"], stdin=subprocess.PIPE, stdout=self.f, stderr=subprocess.STDOUT,
                                  cwd=str(cfg_path.parent), env=dict(os.environ, PYTHONUNBUFFERED="1"))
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
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(a.config).resolve()
    base = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    learned = Path(a.learned) if a.learned else cfg_path.with_name(cfg_path.stem + ".experts-learned.bin")
    arms = [x for x in a.arms.split(",") if x]
    names = [x for x in a.prompts.split(",") if x]
    bad = [x for x in arms if x not in ARMS] + [x for x in names if x not in CHAT and x not in BASALT and x != "mixed"]
    if bad:
        ap.error("unknown: " + ", ".join(bad))
    paths = {}
    for arm in arms:
        p = cfg_path.with_name(f"{cfg_path.stem}.warm-{arm}.json")
        cfg = dict(base) if a.mock else arm_config(base, ARMS[arm])
        p.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        mine = p.with_name(p.stem + ".experts-learned.bin")
        if learned.exists() and not mine.exists():
            shutil.copyfile(learned, mine)
        paths[arm] = p
    meta = {"config": str(cfg_path), "arms": {k: ARMS[k] for k in arms},
            "arm_configs": {k: str(v) for k, v in paths.items()}, "prompts": names, "cycles": a.cycles,
            "learned_from": str(learned) if learned.exists() else None, "started": time.strftime("%Y-%m-%d %H:%M"),
            "cold_starts": []}
    if a.trace:
        os.environ["MANTISSA_SWITCH_TRACE"] = "1"
        os.environ["MANTISSA_DECODE_TIMING"] = "1"
        (out / "trace").mkdir(exist_ok=True)
    texts: dict = {}
    print("priming:", ", ".join(arms), flush=True)
    for arm in arms:
        s = Server(a, paths[arm], out / f"{arm}-prime.log")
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
        texts.setdefault(name, MIXED if name == "mixed" else PROMPTS.get(name, ""))
    res: dict = {}
    for cyc in range(a.cycles):
        order = arms if cyc % 2 == 0 else arms[::-1]
        for arm in order:
            s = Server(a, paths[arm], out / f"{arm}-{cyc}.log")
            try:
                warm = a.mock or s.warm()
                if not warm:
                    meta["cold_starts"].append(f"{arm} cycle {cyc}")
                    print(f"cycle {cyc} {arm}: NOT a warm start (see {s.log.name}): left out", flush=True)
                    continue
                log = engine_log(json.loads(paths[arm].read_text(encoding="utf-8")), paths[arm]) if a.trace else None
                for name in names:
                    off = log.stat().st_size if log and log.exists() else 0
                    r = stream(a.port, request(name, texts[name]))   # (the same text for every arm: same answers)
                    if log and log.exists():
                        lines, _ = trace_lines(log, off)
                        (out / "trace" / f"{arm}-{cyc}-{name}.txt").write_text("\n".join(lines) + "\n",
                                                                              encoding="utf-8")
                        r["rounds"] = sum(1 for x in lines if x.startswith("ST d="))
                    r["cycle"] = cyc
                    res.setdefault(f"{arm}|{name}", []).append(r)
                    print(f"cycle {cyc} {arm:5} {name:7} {r.get('tps')} tok/s  {r['tokens']} tokens", flush=True)
            finally:
                s.stop()
        (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    meta["ended"] = time.strftime("%Y-%m-%d %H:%M")
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("\narm    prompt   median tok/s (runs)")
    for key, rs in res.items():
        arm, name = key.split("|")
        v = [r["tps"] for r in rs if r.get("tps")]
        print(f"{arm:6} {name:8} {statistics.median(v):7.1f} ({', '.join(f'{x:.1f}' for x in v)})" if v else
              f"{arm:6} {name:8} -")
    if meta["cold_starts"]:
        print("cold starts left out:", ", ".join(meta["cold_starts"]))


if __name__ == "__main__":
    main()
