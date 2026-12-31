#!/usr/bin/env python3
"""tools/card_arms.py - one installed model, a few engine settings taking turns on this card: same answers? how fast?

    python tools/card_arms.py mantissa-mistral-5-nano.json --out runs/mistral --arm "today" --arm "graphs NEMO_STEP=1"

An arm is a one-word name and what it changes in the config: KEY=VALUE in the engine's environment, draft=none (or mtp,
dflash2, auto: the Models page's Drafting), --flag VALUE in its arguments.  The others are compared with the first.

Each round starts every arm's engine once, the order turned round every other round (a card slows as it warms), answers
four questions greedy, then reads a long prompt and goes on from it.  An arm whose engine stops is reported with its
log's last lines, and the others go on.

The answers: where the engine scores a text (its PPL command: mantissa-nemochonk, mantissa-gemma4) each run scores
serve/arch_check.txt, on mantissa-gemma4 as the answer to a question (a model trained only on chats, Gemma 4, scores a
plain text at random; Mistral 5 Nano, which starts every answer thinking, scores this one at random there), and a
perplexity more than 2% from the first arm's, outside what its own runs give, says the setting is broken on this card.
For every engine: how many tokens an arm writes before it leaves the first arm's answer, beside how far the first
arm's own runs agree (with a drafter two runs of one engine can differ too). The answers are kept in answers.md, to be
read.

--llama LLAMA_SERVER adds llama.cpp on the same file, with its own cache of experts in VRAM sized by itself: a
reference, once, after the rounds.

It writes DIR/summary.md and DIR/runs.json.  .github/gpu-older-cards.sh runs it on the cards Mantissa was never tuned on.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = [
    "Write a Python function that parses a CSV file into a list of dictionaries, with type hints and a docstring.",
    "Explain how photosynthesis works, step by step, for a high-school student.",
    "Spiega in tre paragrafi come è nata la stampa in Europa.",
    "Write a JSON array of 12 products, each with id, name, price, currency, stock and a list of three tags.",
]
FASTER = 1.03                   # an arm is ahead, or behind, past this in every round
PPL_OFF = 1.02                  # ... and its perplexity off past this, and outside the first arm's own runs
PPL_ASK = "Write a text."       # (bench/kld.md's question)
PPL_SKIP = 32
PPL_ENGINES = ("nemochonk", "gemma4")   # (mantissa-ik2 leaves a command it doesn't know unanswered)
LLAMA_FLAGS = ("-c", "32768", "-ngl", "99", "-cmoe", "--moe-cache-fit", "-fitt", "512", "-fa", "on", "-np", "1", "--jinja")
LLAMA_PORT = 18291
START_S, REPLY_S = 900, 600     # the longest a start and one answer may take


def parse_arm(text: str) -> dict:
    """"name KEY=VALUE draft=none --flag VALUE" -> {"name", "env", "draft", "flags"}."""
    words = text.split()
    if not words or "=" in words[0] or words[0].startswith("-"):
        raise ValueError(f"an arm starts with its name: {text!r}")
    arm = {"name": words[0], "env": {}, "draft": None, "flags": []}
    rest = words[1:]
    while rest:
        w = rest.pop(0)
        if w.startswith("--"):
            if not rest:
                raise ValueError(f"{w} has no value: {text!r}")
            arm["flags"].append((w, rest.pop(0)))
        elif w.startswith("draft="):
            arm["draft"] = w[6:]
        elif "=" in w:
            k, v = w.split("=", 1)
            arm["env"][k] = v
        else:
            raise ValueError(f"{w!r} is neither KEY=VALUE nor --flag VALUE: {text!r}")
    return arm


def arm_config(cfg: dict, arm: dict) -> dict:
    """The config with the arm's changes, as the Models page would write its Drafting."""
    from serve import models
    out = json.loads(json.dumps(cfg))
    if arm["draft"]:
        out = models.apply(out, {**models.settings_of(out), "draft": arm["draft"]})
    for name, value in arm["flags"]:
        out["args"] = models.set_flag(out["args"], name, value)
    out["env"] = {**(out.get("env") or {}), **arm["env"]}
    return out


class Engine:
    """The engine as the server starts it, one request at a time."""

    def __init__(self, cfg: dict, log: Path):
        import mantissa
        import serve.server as SV
        self.M, self.log, self.multi, self.info = mantissa, log, False, ""
        self.err = open(log, "w", encoding="utf-8")
        t0 = time.time()
        self.p = subprocess.Popen([cfg["exe"], "--serve"] + SV.engine_args(cfg), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.err, text=True, encoding="utf-8", errors="replace", env=SV.child_env(cfg),
                                  cwd=cfg.get("cwd") or str(ROOT), bufsize=1)
        for line in self.lines(START_S):
            if line.startswith("INFO"):
                self.info = line.strip()
            if line.startswith("READY"):
                self.multi = any(w.startswith("multi=") for w in line.split())
                break
        self.load_s = time.time() - t0

    def lines(self, limit_s: float):
        """Its output, line by line; past limit_s it is stopped, and that ends the run as a crash does."""
        late = threading.Timer(limit_s, self.p.kill)
        late.start()
        try:
            while True:
                line = self.p.stdout.readline()
                if not line:
                    raise RuntimeError(f"the engine stopped (exit {self.p.wait()})")
                yield line
        finally:
            late.cancel()

    def gen(self, ids: list, n: int) -> tuple[list, list]:
        self.p.stdin.write(self.M.bench_gen_line(n, ids, self.multi))
        self.p.stdin.flush()
        toks = []
        for line in self.lines(REPLY_S):
            f = line.split()
            if f[:1] == ["T"]:
                toks.append(int(f[2 if self.multi else 1]))
            done = self.M.bench_reply(line, self.multi)
            if done is not None:
                if done[0] == "ERR":
                    raise RuntimeError("the engine refused a request: " + " ".join(done[1:]))
                return toks, done

    def ppl(self, skip: int, ids: list) -> float | None:
        """The perplexity of `ids` past the first `skip`, None where the engine has no PPL command."""
        if not any(f"engine_kind={k}" in self.info for k in PPL_ENGINES):
            return None
        self.p.stdin.write(f"PPL {skip} {','.join(map(str, ids))}\n")
        self.p.stdin.flush()
        for line in self.lines(REPLY_S):
            f = line.split()
            if f[:1] == ["PPL"]:
                nll = float(f[1])
                return math.exp(min(50.0, nll)) if math.isfinite(nll) else math.inf
            if f[:1] == ["ERR"]:
                return None

    def close(self) -> None:
        if self.p.poll() is None:
            try:
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
                self.p.wait(timeout=60)
            except (OSError, subprocess.TimeoutExpired):
                self.p.kill()
                self.p.wait()
        self.p.stdout.close()
        self.err.close()


def tok_s(n: int, ms: str) -> float:
    return n / float(ms) * 1000.0 if float(ms) > 0 else 0.0


def measure(cfg: dict, log: Path, tok, fmt, doc: list, max_new: int, long_n: int, turn: int, text: str) -> dict:
    """One start of one arm: its answers' tokens and speeds, the long prompt's, `text`'s perplexity."""
    import cpu_limit
    e, out = None, {}
    try:
        e = Engine(cfg, log)
        t0 = cpu_limit.stopped_s()
        out.update(load_s=round(e.load_s, 1), info=e.info, answers=[])
        ask = lambda q: tok.encode(fmt(q), parse_special=True)   # noqa: E731
        e.gen(ask("Say hello in five languages."), 64)           # (the first answer after a start is slower)
        for q in QUESTIONS:
            toks, f = e.gen(ask(q), max_new)
            out["answers"].append({"tokens": toks, "tok_s": tok_s(int(f[1]), f[4])})
        out["stopped_s"] = round(cpu_limit.stopped_s() - t0, 2)
        if long_n:                                               # (each run its own opening: nothing read from a cache)
            ids = doc[turn * 97:turn * 97 + long_n]
            _, f = e.gen(ids, 64)
            out.update(read_tok_s=tok_s(len(ids), f[3]), after_tok_s=tok_s(int(f[1]), f[4]))
        before = ask(PPL_ASK) if "engine_kind=gemma4" in e.info else []
        out["ppl"] = e.ppl(len(before) + PPL_SKIP, before + tok.encode(text))
    except (RuntimeError, OSError, ValueError, IndexError) as x:
        out["error"] = str(x)
    finally:
        if e is not None:
            e.close()
    if "error" in out and log.is_file():
        out["log"] = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-6:]
    return out


def llama_speed(exe: str, gguf: str, log: Path, max_new: int) -> str:
    """llama.cpp's line under the table: the same questions, greedy, thinking off, after a warm-up.  Its threads are a core
    each, less one under a limit, as the engines': by itself it counts the whole computer in a container."""
    import cpu_limit
    cores, cpus = cpu_limit.cores(cpu_limit.allowed()), cpu_limit.cpus()
    flags = (*LLAMA_FLAGS, "-t", str(max(1, min(cores, cpus - 1) if cores else cpus)))

    def post(path: str, body: dict | None = None, timeout: float = REPLY_S):
        req = urllib.request.Request(f"http://127.0.0.1:{LLAMA_PORT}{path}", None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    with open(log, "w", encoding="utf-8") as err:
        p = subprocess.Popen([exe, "-m", gguf, *flags, "--port", str(LLAMA_PORT)], stdout=err, stderr=err)
        try:
            end = time.time() + START_S
            while True:
                try:
                    post("/health", timeout=5)
                    break
                except OSError:                                  # (not listening yet, or loading: 503)
                    if p.poll() is not None or time.time() > end:
                        return f"llama.cpp did not start ({log.name})."
                    time.sleep(1)
            got = []
            for q, n in [("Say hello in five languages.", 64), *((q, max_new) for q in QUESTIONS)]:
                r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": q}], "max_tokens": n, "temperature": 0,
                                                  "chat_template_kwargs": {"enable_thinking": False}})
                got.append(r["timings"]["predicted_per_second"])
            return f"llama.cpp on the same file, `{' '.join(flags)}`: writes {statistics.mean(got[1:]):.1f} tok/s."
        except (OSError, KeyError, ValueError) as x:
            return f"llama.cpp stopped or refused: {x} ({log.name})."
        finally:
            p.kill()
            p.wait()


def same_until(a: list, b: list) -> int:
    """How many tokens two answers share from the start."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def write_speed(run: dict) -> float:
    return statistics.mean(x["tok_s"] for x in run["answers"])


def judge(arms: list[dict], runs: dict) -> list[dict]:
    """Each arm against the first: its speeds, its answers, and what they say."""
    base = arms[0]["name"]
    good = {n: [r for r in rs if "error" not in r] for n, rs in runs.items()}
    ref = good[base]
    own = [same_until(x["tokens"], y["tokens"]) for r in ref[1:] for x, y in zip(ref[0]["answers"], r["answers"])]
    out, ppls = [], {base: []}
    for arm in arms:
        n, rs = arm["name"], good[arm["name"]]
        row = {"name": n, "failed": len(runs[n]) - len(rs), "own": statistics.mean(own) if own else None}
        out.append(row)
        if not rs:
            row["says"] = "did not run"
            continue
        row["write"] = statistics.mean(map(write_speed, rs))
        for k, key in (("read", "read_tok_s"), ("after", "after_tok_s")):
            xs = [r[key] for r in rs if r.get(key)]
            row[k] = statistics.mean(xs) if xs else None
        ppls[n] = [r["ppl"] for r in rs if r.get("ppl")]
        row["ppl"] = statistics.mean(ppls[n]) if ppls[n] else None
        if not ref or n == base:
            row["says"] = "the reference"
            continue
        row["same"] = statistics.mean(same_until(x["tokens"], y["tokens"]) for x, y in zip(ref[0]["answers"], rs[0]["answers"]))
        pairs = [write_speed(b) / write_speed(a) for a, b in zip(runs[base], runs[n]) if "error" not in a and "error" not in b]
        row["ratio"] = pairs
        mine, first = ppls[n], ppls[base]
        if mine and first and (min(mine) > max(first) or max(mine) < min(first)) and \
                not 1 / PPL_OFF < statistics.mean(mine) / statistics.mean(first) < PPL_OFF:
            row["says"] = "WRONG ANSWERS: leave it off"
        elif row["failed"]:
            row["says"] = "STOPPED in a run: leave it off"
        elif pairs and min(pairs) > FASTER:
            row["says"] = "faster in every round"
        elif pairs and max(pairs) < 1 / FASTER:
            row["says"] = "slower in every round"
        else:
            row["says"] = "no clear difference"
    return out


def table(title: str, rows: list[dict], runs: dict) -> str:
    num = lambda v, d=1: "" if v is None else f"{v:.{d}f}"   # noqa: E731
    span = lambda v: f" ({min(v):.3f}-{max(v):.3f})" if len(v) > 1 else ""   # noqa: E731
    out = [f"### {title}", "",
           "| arm | writes, tok/s | against the first | after the long prompt | reads, tok/s | perplexity | same tokens | |",
           "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        x = r.get("ratio") or []
        against = f"x{statistics.mean(x):.2f} ({min(x):.2f}-{max(x):.2f})" if x else ""
        same = num(r.get("same"), 0) if "same" in r else f"{num(r['own'], 0)} (its own runs)" if r["own"] is not None else ""
        out.append(f"| {r['name']} | {num(r.get('write'))} | {against} | {num(r.get('after'))} | {num(r.get('read'), 0)} | "
                   f"{num(r.get('ppl'), 3)}{span([x['ppl'] for x in runs[r['name']] if x.get('ppl')])} | {same} | {r['says']} |")
    held = {n: [r["stopped_s"] for r in rs if r.get("stopped_s", 0) > 0.5] for n, rs in runs.items()}
    if any(held.values()):                                       # (seconds of thread time, over an arm's answers)
        out += ["", "Threads stopped by the container's CPU limit, a run each: " +
                "; ".join(f"{n} {', '.join(f'{x:.0f} s' for x in xs)}" for n, xs in held.items() if xs) + "."]
    for name, rs in runs.items():
        bad = next((r for r in rs if "error" in r), None)
        if bad:
            out += ["", f"{name}: {bad['error']}", "```", *bad.get("log", []), "```"]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--arm", action="append", required=True, help="a name, then KEY=VALUE, draft=NAME or --flag VALUE")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--long", type=int, default=4000, help="the long prompt's tokens (0: none)")
    ap.add_argument("--llama", metavar="LLAMA_SERVER", help="llama.cpp's server, for a reference on the same file")
    a = ap.parse_args(argv)
    for p in (ROOT, ROOT / "tools"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import mantissa
    import serve.arch_check as AC
    import strata_tokenizer as ST
    try:
        arms = [parse_arm(x) for x in a.arm]
    except ValueError as x:
        ap.error(str(x))
    if len({x["name"] for x in arms}) < len(arms):
        ap.error("two arms have the same name")
    cfg = json.loads(a.config.read_text(encoding="utf-8-sig"))
    args = cfg.get("args") or []
    tdir = Path(cfg.get("tokenizer") or Path(args[args.index("--pack") + 1]) / "tokenizer")
    tok, fmt = ST.Tokenizer.from_dir(tdir), mantissa.bench_chat(mantissa.config_family(cfg), tdir)
    text = "\n\n".join(p.read_text(encoding="utf-8") for p in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))])
    doc = tok.encode(text)
    a.out.mkdir(parents=True, exist_ok=True)
    runs: dict = {x["name"]: [] for x in arms}
    for r in range(a.rounds):
        for x in arms if r % 2 == 0 else arms[::-1]:
            try:
                acfg = arm_config(cfg, x)
            except ValueError as why:                          # (a drafter this config doesn't have)
                runs[x["name"]].append({"error": str(why)})
                continue
            done = sum(map(len, runs.values()))
            got = measure(acfg, a.out / f"{x['name']}-{r + 1}.log", tok, fmt, doc, a.max_new, a.long, done, AC.text())
            runs[x["name"]].append(got)
            print(f"  round {r + 1}  {x['name']}: " + (got["error"] if "error" in got else f"{write_speed(got):.1f} tok/s"), flush=True)
            (a.out / "runs.json").write_text(json.dumps({"config": a.config.name, "arms": arms, "runs": runs}, indent=1), encoding="utf-8")
    rows = judge(arms, runs)
    summary = table(f"{a.config.stem}: {a.rounds} rounds, answers of {a.max_new} tokens", rows, runs)
    gguf = next((args[args.index(f) + 1] for f in ("--model", "--gguf") if f in args[:-1]), None)
    if a.llama and gguf:
        summary += "\n" + llama_speed(a.llama, gguf, a.out / "llama.log", a.max_new) + "\n"
    (a.out / "summary.md").write_text(summary, encoding="utf-8")
    kept = [f"## {n}\n\n" + "\n\n".join(f"**{q}**\n\n{tok.decode(x['tokens'])}" for q, x in zip(QUESTIONS, rs[0]["answers"]))
            for n, rs in runs.items() if rs and "error" not in rs[0]]
    (a.out / "answers.md").write_text("\n\n".join(kept) + "\n", encoding="utf-8")
    print("\n" + summary)
    return 1 if any(r["says"].startswith(("WRONG", "STOPPED", "did not")) for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
