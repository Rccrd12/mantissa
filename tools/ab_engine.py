#!/usr/bin/env python3
"""tools/ab_engine.py - one engine, one installed config: the tokens it writes, greedy, and how fast.

    python tools/ab_engine.py --config mantissa-qwen4-35b.json --out a1.json [--exe build/mantissa] [--max-new 256]
    python tools/ab_engine.py --compare a1.json b1.json [a2.json b2.json ...]

The first form starts the engine the way --bench does (the config's arguments and environment, serve/server.py's
engine_args and child_env), answers --bench's three questions and two more (code and prose) greedy, thinking off,
and writes each answer's token ids and its decode tokens a second.  --exe runs another build with the same config:
that is the A/B of an engine change, everything else held still.

--extra adds engine arguments: '--mtp-max-t 1' turns drafting off, which makes a run deterministic (with drafting the
verify windows round differently from run to run, so even one engine's two runs differ).

--extra adds engine arguments: '--mtp-max-t 1' turns drafting off, which makes a run deterministic (with drafting the
verify windows round differently from run to run, so even one engine's two runs differ).

--long-text FILE --lengths 2535,6668,21052 adds, after the five answers, one prompt of each length cut from FILE
(any long text: wikitext, a book), each opening with a line of its own so no prompt is read from a cache, and a
short greedy answer (--long-new tokens): the prompt reading speed warm, as the app reads a long paste.  Measured by
the engine itself (the DONE line's prompt tokens and milliseconds).

--compare takes runs in pairs (A then B, as interleaved on the GPU): whether every answer has the same tokens in
every run, the first token where two differ, and the decode speed of each side (mean over the answers, then the
mean and spread over the runs); with long prompts, also their answers' tokens and the prompt reading speed of each
length.  It exits 1 when the tokens differ between A and B while the A runs agree.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PROMPTS = [
    "Write a Python function that parses a CSV file into a list of dictionaries, with type hints and a docstring.",
    "Explain how photosynthesis works, step by step, for a high-school student.",
    "Write a complete HTML page with a canvas that draws a bouncing ball animation in JavaScript.",
    "Write a C function that reverses a singly linked list in place, and explain its complexity.",
    "Describe the history of the printing press in Europe in three paragraphs.",
]


def chat(q: str) -> str:
    """Qwen's chat format with the think block closed, as --bench sends it (mantissa.py bench_chat)."""
    return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def long_prompts(tok, text: str, lengths: list[int], tag: str) -> list[tuple[int, list[int]]]:
    """One prompt of each length (in tokens, the chat format's included): a line of its own, then the start of `text`."""
    body = tok.encode(text, parse_special=False)
    out = []
    for i, n in enumerate(lengths):
        head = tok.encode(f"<|im_start|>user\n[{tag} {i + 1}] Summarize the text below in two sentences.\n\n", parse_special=True)
        tail = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True)
        k = max(0, n - len(head) - len(tail))
        if k > len(body):
            raise SystemExit(f"--long-text has {len(body)} tokens, a {n}-token prompt needs {k}")
        out.append((n, head + body[:k] + tail))
    return out


def run(cfg_path: Path, out: Path, exe: str | None, max_new: int, extra: list[str] | None = None,
        long_text: Path | None = None, lengths: list[int] | None = None, long_new: int = 32) -> int:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    import serve.server as SV                      # the server's own engine command and environment
    import strata_tokenizer as ST
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    args = cfg.get("args") or []
    pack = Path(args[args.index("--pack") + 1]) if "--pack" in args[:-1] else None
    tp = Path(cfg.get("tokenizer") or (pack / "tokenizer" if pack else ""))
    tok = ST.Tokenizer.from_dir(tp)
    exe = exe or cfg["exe"]
    log_path = out.with_suffix(".log")
    t0 = time.time()
    res = {"exe": str(exe), "config": str(cfg_path), "extra": list(extra or []), "answers": []}
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen([exe, "--serve"] + SV.engine_args(cfg) + list(extra or []), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=log, text=True, env=SV.child_env(cfg), cwd=cfg.get("cwd") or str(ROOT), bufsize=1)
        multi = False

        def gen(ids, n_new):
            p.stdin.write(f"GEN {n_new} temperature=0{' rid=0' if multi else ''} " + ",".join(map(str, ids)) + "\n")
            p.stdin.flush()
            toks = []
            while True:
                line = p.stdout.readline()
                if not line:
                    raise SystemExit(f"the engine stopped (its log: {log_path})")
                f = line.split()
                if not f:
                    continue
                if multi and len(f) > 1 and f[0] in ("T", "DONE", "ERR") and f[1].isdigit():
                    if f[1] != "0":
                        continue
                    f = f[:1] + f[2:]
                if f[0] == "T" and len(f) > 1:
                    toks.append(int(f[1]))
                elif f[0] in ("DONE", "ERR"):
                    return toks, f

        while True:
            line = p.stdout.readline()
            if not line:
                raise SystemExit(f"the engine stopped while loading (its log: {log_path})")
            if line.startswith("READY"):
                multi = any(w.startswith("multi=") for w in line.split())
                break
        res["load_s"] = round(time.time() - t0, 1)
        gen(tok.encode(chat("Say hello in five languages."), parse_special=True), 64)   # warm-up
        for q in PROMPTS:
            toks, f = gen(tok.encode(chat(q), parse_special=True), max_new)
            a = {"prompt": q, "tokens": toks, "done": f}
            if f[0] == "DONE" and len(f) > 4 and float(f[4]) > 0:
                a["decode_tps"] = int(f[1]) / float(f[4]) * 1000.0
            res["answers"].append(a)
            print(f"  {a.get('decode_tps', 0):6.1f} tok/s  {len(toks):4d} tokens  {q[:60]}", flush=True)
        if long_text is not None and lengths:
            res["long"] = []
            tag = f"{out.stem} {time.time_ns()}"
            for n, ids in long_prompts(tok, long_text.read_text(encoding="utf-8", errors="replace"), lengths, tag):
                toks, f = gen(ids, long_new)
                a = {"length": n, "tokens": toks, "done": f}
                # DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <accepted> <offered> <reused> ...
                if f[0] == "DONE" and len(f) > 8 and float(f[3]) > 0:
                    a["prompt_tps"] = (int(f[2]) - int(f[8])) / float(f[3]) * 1000.0
                    a["reused"] = int(f[8])
                if f[0] == "DONE" and len(f) > 4 and float(f[4]) > 0:
                    a["decode_tps"] = int(f[1]) / float(f[4]) * 1000.0
                res["long"].append(a)
                print(f"  {a.get('prompt_tps', 0):7.1f} tok/s reading {n} tokens, then {a.get('decode_tps', 0):.1f} tok/s",
                      flush=True)
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


def mean_tps(r: dict) -> float:
    xs = [a["decode_tps"] for a in r["answers"] if "decode_tps" in a]
    return sum(xs) / len(xs) if xs else 0.0


def first_diff(x: list, y: list) -> int:
    for i, (a, b) in enumerate(zip(x, y)):
        if a != b:
            return i
    return -1 if len(x) == len(y) else min(len(x), len(y))


def compare(paths: list[Path]) -> int:
    if len(paths) < 2 or len(paths) % 2:
        raise SystemExit("--compare takes runs in pairs: A B [A B ...]")
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    A, B = runs[0::2], runs[1::2]
    lines = []

    def same(rs, label):
        ok = True
        for i in range(len(PROMPTS)):
            base = rs[0]["answers"][i]["tokens"]
            for k, r in enumerate(rs[1:], 1):
                d = first_diff(base, r["answers"][i]["tokens"])
                if d >= 0:
                    ok = False
                    lines.append(f"  {label}: answer {i + 1} differs between run 1 and run {k + 1} at token {d}")
        return ok

    a_same = same(A, "A") if len(A) > 1 else True
    ab_same = True
    for i in range(len(PROMPTS)):
        d = first_diff(A[0]["answers"][i]["tokens"], B[0]["answers"][i]["tokens"])
        if d >= 0:
            ab_same = False
            lines.append(f"  A vs B: answer {i + 1} differs at token {d}")
    ta, tb = [mean_tps(r) for r in A], [mean_tps(r) for r in B]

    def stat(xs):
        return f"{statistics.mean(xs):.1f} tok/s" + (f" (spread {min(xs):.1f}-{max(xs):.1f} over {len(xs)} runs)"
                                                     if len(xs) > 1 else "")

    print(f"tokens: A and B {'identical' if ab_same else 'DIFFERENT'} on all {len(PROMPTS)} answers"
          + ("" if len(A) < 2 else f"; A's own runs {'agree' if a_same else 'DISAGREE'}"))
    for x in lines:
        print(x)
    print(f"decode A: {stat(ta)}")
    print(f"decode B: {stat(tb)}")
    if ta and statistics.mean(ta) > 0:
        print(f"B vs A: {100.0 * (statistics.mean(tb) / statistics.mean(ta) - 1.0):+.1f}%")
    if all(r.get("long") for r in runs):
        n_long = min(len(r["long"]) for r in runs)
        la_same = all(first_diff(A[0]["long"][i]["tokens"], r["long"][i]["tokens"]) < 0 for r in A[1:] for i in range(n_long))
        lab_same = all(first_diff(A[0]["long"][i]["tokens"], B[0]["long"][i]["tokens"]) < 0 for i in range(n_long))
        print(f"long prompts' answers: A and B {'identical' if lab_same else 'DIFFERENT'}"
              + ("" if len(A) < 2 else f"; A's own runs {'agree' if la_same else 'DISAGREE'}"))
        for i in range(n_long):
            d = first_diff(A[0]["long"][i]["tokens"], B[0]["long"][i]["tokens"])
            pa = [r["long"][i].get("prompt_tps", 0.0) for r in A]
            pb = [r["long"][i].get("prompt_tps", 0.0) for r in B]
            print(f"prompt {A[0]['long'][i]['length']} tokens: A {stat(pa)}, B {stat(pb)}, B vs A "
                  f"{100.0 * (statistics.mean(pb) / max(statistics.mean(pa), 1e-9) - 1.0):+.1f}%"
                  + ("" if d < 0 else f" (answers differ at token {d})"))
            da = [r["long"][i]["decode_tps"] for r in A if "decode_tps" in r["long"][i]]
            db = [r["long"][i]["decode_tps"] for r in B if "decode_tps" in r["long"][i]]
            if da and db:
                print(f"  decode after it: A {stat(da)}, B {stat(db)}, B vs A "
                      f"{100.0 * (statistics.mean(db) / max(statistics.mean(da), 1e-9) - 1.0):+.1f}%")
        a_same, ab_same = a_same and la_same, ab_same and lab_same
    return 1 if (a_same and not ab_same) else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--exe")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--extra", default="", help="more engine arguments, e.g. '--mtp-max-t 1' (no drafting: a "
                                                "deterministic run, the one a token-for-token comparison needs)")
    ap.add_argument("--compare", type=Path, nargs="+")
    ap.add_argument("--long-text", type=Path, help="a long text the long prompts are cut from")
    ap.add_argument("--lengths", default="2535,6668,21052", help="the long prompts' lengths in tokens")
    ap.add_argument("--long-new", type=int, default=32, help="tokens answered to each long prompt")
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare)
    if not a.config or not a.out:
        ap.error("--config and --out (or --compare)")
    lengths = [int(x) for x in a.lengths.split(",") if x.strip()] if a.long_text else None
    return run(a.config, a.out, a.exe, a.max_new, a.extra.split(), a.long_text, lengths, a.long_new)


if __name__ == "__main__":
    sys.exit(main())
