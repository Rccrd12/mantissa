"""Qwen4-35B-A3B: today's drafting (MTP --spec 2) against the DFlash 2 block drafter (--dflash2), on the CLI.

    python tools/dflash2_bench.py --exe build\\mantissa.exe --cmd-file base_cmd.txt --mtp <pack>\\mtp \\
        --dflash2 <dir> --config <setup config .json> --out dflash2_round

Or --config <setup config .json> without --cmd-file: the config's own args, its drafting flags left out.
base_cmd.txt: the CLI args one per line (the setup's own: weights, expert cache, prefill chunk, KV...), WITHOUT the
exe, --spec, --mtp, --dflash2, --tokens/--tokens-file, --max-new.  Lines are read as they are, so a path with spaces
stays one argument.  --dflash2 DIR is downloaded from Hugging Face (RadixArk/Qwen4-35B-A3B-Dflash2: config.json and
model.safetensors, ~0.8 GB) when DIR has no model.safetensors yet.

Arms, each prompt (code, math, chat) in turn: base (--mtp --spec 2), df (--dflash2, the cost-aware window up to 8),
df8 (--dflash2 --dflash2-t 8: every window 8 rows), mtp3, mtp4, mtp5 and mtp8 (base at --spec 3, 4, 5 and 8: 2, 3, 4
and 7 drafts a round - with the MTP drafter built from Qwen's updated MTP layer, 2.0.1's default is --spec 3), mtp3p
(mtp3 with --spec-min-p 0.3, 2.0.1's setup), off (the app's Drafting: Off: mtp3p with --mtp-max-t 1), auto (Drafting Auto: --draft-switch, both drafters, DFlash 2's windows up
to --spec and the MTP's at 3 with min-p 0.3), dfbf (df with --dflash2-weights bf16), dfbf8 (df8 likewise).
Prints a table and writes results.json beside the logs.  The app's four Drafting modes, for the README's chart
(tools/draft_modes_chart.py): --arms auto,df,mtp3p,off.

--prompts bconv,bstruct,bprose runs basalt-bench's three decode prompts (bench/basalt-fixtures: its token ids as they
are, its lengths - 1,200 / up to 8,192 / 1,200 tokens - and its sampling: temperature 0.6, top-p 0.95, top-k 20 for
bconv and bprose, greedy for bstruct), stopping at the end of the turn as basalt-bench does, so the tok/s compare with
its "Conversation", "Structured output" and "Prose" on the same PC.  --max-new does not apply to them.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROMPTS = {
    "code": "Write a Python class LRUCache with get and put in O(1) using a dict and a doubly linked list, "
            "with type hints, docstrings and five unittest test cases.",
    "math": "Solve step by step: a train leaves at 9:40 at 84 km/h, a second train leaves the same station at 10:15 "
            "at 112 km/h on the same track. When and how far from the station does the second catch the first? "
            "Show every calculation.",
    "async": "Write a complete, production-ready Python implementation of an asynchronous LRU cache with per-key TTL "
             "expiration, thread/task safety using asyncio.Lock, optional max memory size limit in bytes, hit/miss "
             "statistics tracking, and a decorator wrapper @async_lru_cache(maxsize=128, ttl=60.0).\n\nRequirements:\n"
             "1. Support both sync and async eviction callbacks when an item expires or is evicted due to capacity.\n"
             "2. Prevent cache stampede (thundering herd) so that concurrent awaits for the same missing key only compute "
             "the value once and share the result or exception.\n"
             "3. Include a clean background cleanup task that can be started and stopped via an async context manager "
             "(__aenter__ / __aexit__).\n"
             "4. Add full type annotations, docstrings, and a self-contained unittest / asyncio test suite at the bottom "
             "covering expiration, LRU order, stampede prevention, and memory limits.",
    "chat": "I am planning a weekend in Florence in March with a friend who does not like museums. "
            "What would you suggest we do, eat and see? Keep it friendly and practical.",
}
# basalt-bench's decode prompts (bench/basalt-fixtures/README.md): file, max new tokens, temperature (0: greedy)
BASALT = {
    "bconv": ("conv.ids", 1200, 0.6),
    "bstruct": ("struct.ids", 8192, 0.0),
    "bprose": ("prose.ids", 1200, 0.6),
}
BASALT_DIR = Path(__file__).resolve().parent.parent / "bench" / "basalt-fixtures"
HF = "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/"


def fetch(dir_: Path) -> None:
    dir_.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "model.safetensors"):
        dst = dir_ / name
        if dst.exists() and dst.stat().st_size > 0:
            continue
        tmp = dst.with_suffix(dst.suffix + ".part")
        print(f"downloading {name} ...", flush=True)
        with urllib.request.urlopen(HF + name) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b)
                got += len(b)
                if total:
                    print(f"\r  {got / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
        print()
        tmp.replace(dst)


def chat_ids(tok, text):
    # Qwen4-35B-A3B's own template with thinking off (serve/fixtures/qwen4_35b/chat_template.jinja, as the server
    # renders reasoning_effort "none"): a system turn naming the effort, then an empty think block with no newlines.
    # (Rounds 1-4 used Qwen3's "<think>\n\n</think>\n\n" without the system turn: Qwen4 then answered in reasoning
    # prose instead of code, and the drafters were measured on that prose.)
    return tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                      f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think></think>",
                      parse_special=True)


def load_tokenizer(tdir: Path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import strata_tokenizer as ST   # noqa
    vocab = json.loads((tdir / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    return ST.Tokenizer(toks, (tdir / "merges.txt").read_text(encoding="utf-8").split("\n"),
                        json.loads((tdir / "token_type.json").read_text()))


def grab(pat, text, conv=str):
    m = re.search(pat, text, re.M)
    return conv(m.group(1)) if m else None


ENV = dict(os.environ)
# the setup config's flags this bench sets itself (each arm's drafting) or the CLI does not take, with their value count
NOT_FROM_CONFIG = {"--spec": 1, "--mtp": 1, "--dflash2": 1, "--dflash2-vocab": 1, "--dflash2-t": 1, "--dflash2-weights": 1,
                   "--draft-switch": 0, "--spec-min-p": 1, "--mtp-max-t": 1, "--vision": 0, "--prompt-cache": 1,
                   "--prompt-cache-every": 1, "--decode-cache-every": 1, "--short-read": 1, "--parallel": 1,
                   "--tokens": 1, "--tokens-file": 1, "--max-new": 1, "--turn-token": 1}


def config_args(args: list) -> list:
    """A setup config's engine args without the ones each arm sets (its drafting) and the server's own."""
    out, i = [], 0
    while i < len(args):
        if args[i] in NOT_FROM_CONFIG:
            i += 1 + NOT_FROM_CONFIG[args[i]]
            continue
        out.append(str(args[i]))
        i += 1
    return out


def run(cmd, log: Path, env=None):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=dict(ENV, **(env or {})))
    log.write_text("CMD " + " ".join(cmd) + "\n\nSTDOUT\n" + p.stdout + "\n\nSTDERR\n" + p.stderr, encoding="utf-8")
    out = p.stdout
    r = {"rc": p.returncode, "wall_s": round(time.time() - t, 1)}
    m = re.search(r"^decode\s+(\d+) tokens in ([\d.]+) ms\s+->\s+([\d.]+) tok/s", out, re.M)
    if m:
        r.update(tokens=int(m.group(1)), ms=float(m.group(2)), tps=float(m.group(3)))
    m = re.search(r"^speculation\s+(\d+) rounds of (\d+), drafts accepted (\d+) of (\d+) \(([\d.]+)\), ([\d.]+) tokens per round",
                  out, re.M)
    if m:
        r.update(rounds=int(m.group(1)), accept=float(m.group(5)), tok_round=float(m.group(6)))
        if r.get("ms"):
            r["ms_round"] = round(r["ms"] / r["rounds"], 2)
    m = re.search(r"^output\s*:(.*)$", out, re.M)
    if m:   # the generated ids, to check that two arms (MANTISSA_PDL=0 and on) wrote the same tokens
        import hashlib
        r["out_sha"] = hashlib.sha256(m.group(1).strip().encode()).hexdigest()[:12]
    for key, pat in (("windows", r"^window sizes\s+(.*)$"), ("dflash2", r"^dflash2\s+(.*)$"),
                     ("switch", r"^draft switch\s+(.*)$"),
                     ("costs", r"^window costs \(ms\)\s+(.*)$"), ("verify", r"^verify window\s+(.*)$"),
                     ("accepted", r"^accepted per round\s+(.*)$"), ("pool", r"^pool multi\s+(.*)$"),
                     ("pcie", r"^pcie experts\s+(.*)$"), ("dispatch", r"^dispatch\s+(.*)$"),
                     ("stages", r"^verify stages\s+(.*)$"), ("dflash2_gpu", r"^dflash2 gpu\s+(.*)$"),
                     ("fast", r"^fast routing\s+(.*)$")):
        v = grab(pat, out)
        if v:
            r[key] = v.strip()
    loaded = re.findall(r"^mantissa dflash2: .*$", p.stderr, re.M)
    if loaded:
        r["load"] = loaded
    probe = grab(r"(PCIe probe: .*)$", p.stderr)
    if probe:
        r["probe"] = probe.strip()
    cache = grab(r"expert cache (\d+) slots", p.stderr, int)
    if cache is not None:
        r["cache_slots"] = cache
    if p.returncode != 0:
        r["tail"] = p.stderr.strip().splitlines()[-3:]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--cmd-file", help="the CLI args one per line; without it, the --config's own (its drafting flags left out)")
    ap.add_argument("--mtp", required=True)
    ap.add_argument("--dflash2", required=True)
    ap.add_argument("--config", help="the setup's config .json (for 'tokenizer')")
    ap.add_argument("--tokenizer")
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--spec", type=int, default=8)
    ap.add_argument("--arms", default="base,df,df8")
    ap.add_argument("--prompts", default="code,math,chat")
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--out", default="dflash2_round")
    ap.add_argument("--env", action="append", default=[], help="NAME=VALUE for every run (e.g. MANTISSA_CPU_WARM=1)")
    ap.add_argument("--profile", action="store_true",
                    help="time the window's GPU stages and the drafter's (MANTISSA_VERIFY_PROFILE, MANTISSA_DFLASH2_PROF): "
                         "where a round's fixed cost goes; the stamps cost a little, so compare speeds without it")
    ap.add_argument("--pdl-ab", action="store_true",
                    help="every arm twice in turn, the first with MANTISSA_PDL=1, the second with MANTISSA_PDL=0 "
                         "(name-pdl0), with the generated ids compared")
    ap.add_argument("--ab", metavar="NAME=VALUE[,NAME=VALUE...]",
                    help="every arm twice in turn, the second with NAME=VALUE in its environment (name-b), in ABBA "
                         "order, with the generated ids compared (e.g. MANTISSA_POOL_FUSED=0)")
    ap.add_argument("--seed", type=int, default=1, help="the sampling seed of bconv and bprose (each run the same)")
    ap.add_argument("--extra", default="", help="more CLI args for every run, split on spaces (e.g. '--pcie-frac 0.7')")
    a = ap.parse_args()
    if a.profile:
        ENV["MANTISSA_VERIFY_PROFILE"] = "1"
        ENV["MANTISSA_DFLASH2_PROF"] = "1"
    for kv in a.env:
        k, _, v = kv.partition("=")
        ENV[k] = v
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fetch(Path(a.dflash2))
    if a.cmd_file:
        base = [a.exe] + [l.strip() for l in Path(a.cmd_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    elif a.config:
        base = [a.exe] + config_args(json.loads(Path(a.config).read_text(encoding="utf-8-sig"))["args"])
    else:
        ap.error("--cmd-file or --config")
    names = [n for n in a.prompts.split(",") if n]
    unknown = [n for n in names if n not in PROMPTS and n not in BASALT]
    if unknown:
        ap.error(f"unknown prompts {', '.join(unknown)} (known: {', '.join(list(PROMPTS) + list(BASALT))})")
    files, gen = {}, {}
    tok = None
    for n in names:
        if n in BASALT:   # basalt-bench's ids as they are, its length and sampling, stopping at the end of the turn
            fname, max_new, temp = BASALT[n]
            files[n] = BASALT_DIR / fname
            gen[n] = ["--max-new", str(max_new), "--stop-eos"] + (
                ["--seed", str(a.seed), "--temperature", str(temp), "--top-p", "0.95", "--top-k", "20"] if temp > 0
                else ["--greedy"])
            continue
        if tok is None:
            tdir = a.tokenizer or json.loads(Path(a.config).read_text(encoding="utf-8"))["tokenizer"]
            tok = load_tokenizer(Path(tdir))
        f = out / f"{n}.ids"
        f.write_text(" ".join(str(i) for i in chat_ids(tok, PROMPTS[n])), encoding="utf-8")
        files[n] = f
        gen[n] = ["--max-new", str(a.max_new), "--greedy"]
    common = a.extra.split()
    spec = str(a.spec)
    all_arms = {
        "base": ["--mtp", a.mtp, "--spec", "2"],
        "mtp3": ["--mtp", a.mtp, "--spec", "3"],
        "mtp3p": ["--mtp", a.mtp, "--spec", "3", "--spec-min-p", "0.3"],
        # (drafting off, as the app's Drafting: Off writes it - the MTP loaded, its windows capped at 1 token)
        "off": ["--mtp", a.mtp, "--spec", "3", "--spec-min-p", "0.3", "--mtp-max-t", "1"],
        # (Drafting Auto: both drafters, each round drafted by the one paying on the text - the MTP's rounds as mtp3p's)
        "auto": ["--mtp", a.mtp, "--dflash2", a.dflash2, "--spec", spec, "--mtp-max-t", "3", "--spec-min-p", "0.3",
                 "--draft-switch"],
        "mtp4": ["--mtp", a.mtp, "--spec", "4"],
        "mtp5": ["--mtp", a.mtp, "--spec", "5"],
        "mtp8": ["--mtp", a.mtp, "--spec", "8"],
        "df": ["--mtp", a.mtp, "--dflash2", a.dflash2, "--spec", spec],
        "df8": ["--mtp", a.mtp, "--dflash2", a.dflash2, "--spec", spec, "--dflash2-t", spec],
        "dfbf": ["--mtp", a.mtp, "--dflash2", a.dflash2, "--spec", spec, "--dflash2-weights", "bf16"],
        "dfbf8": ["--mtp", a.mtp, "--dflash2", a.dflash2, "--spec", spec, "--dflash2-t", spec, "--dflash2-weights", "bf16"],
    }
    arms = [(k, all_arms[k]) for k in a.arms.split(",") if k in all_arms]
    res = {}
    for cyc in range(a.cycles):
        for n in names:
            runs = [(nm, ex, None) for nm, ex in arms]
            if a.pdl_ab or a.ab:
                # --ab NAME=VALUE[,NAME=VALUE...]: every pair in the second arm's environment
                benv = dict(kv.split("=", 1) for kv in a.ab.split(",")) if a.ab else {"MANTISSA_PDL": "0"}
                first = {"MANTISSA_PDL": "1"} if a.pdl_ab else None
                runs = [x for nm, ex in arms for x in ((nm, ex, first), (nm + ("-pdl0" if a.pdl_ab else "-b"), ex, benv))]
                if cyc % 2:   # ABBA: the order alternates between cycles
                    runs = [x for i in range(0, len(runs), 2) for x in (runs[i + 1], runs[i])]
            for name, extra, env in runs:
                r = run(base + ["--tokens-file", str(files[n])] + extra + gen[n] + common, out / f"{n}-{name}-{cyc}.log",
                        env)
                res.setdefault(f"{name}|{n}", []).append(r)
                print(f"cycle {cyc} {name:5} {n:7} {r.get('tps', 'FAIL')} tok/s  {r.get('tokens', '-')} tokens  "
                      f"{r.get('tok_round', '-')} tok/round  {r.get('ms_round', '-')} ms/round  out {r.get('out_sha', '-')}  "
                      f"{r.get('windows', '')}", flush=True)
                if r["rc"] != 0:
                    print("   ", " | ".join(r.get("tail", [])), flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.pdl_ab or a.ab:   # greedy fixtures must write the same ids in both arms
        sfx, what = ("-pdl0", "with and without PDL") if a.pdl_ab else ("-b", "with and without " + a.ab)
        for key, rs in list(res.items()):
            name, n = key.split("|")
            if name.endswith(sfx) or f"{name}{sfx}|{n}" not in res:
                continue
            on = {r.get("out_sha") for r in rs}
            off = {r.get("out_sha") for r in res[f"{name}{sfx}|{n}"]}
            print(f"same tokens {what}, {name} {n}: {'yes' if on == off and len(on) == 1 else 'NO'} "
                  f"({', '.join(sorted(map(str, on)))} / {', '.join(sorted(map(str, off)))})")
    med = lambda v: f"{statistics.median(v):.2f}" if v else "-"
    print("\narm   prompt  tok/s  tok/round  ms/round  accept")
    for key, rs in res.items():
        name, n = key.split("|")
        pick = lambda k: [r[k] for r in rs if k in r]
        print(f"{name:5} {n:6} {med(pick('tps')):>6} {med(pick('tok_round')):>9} {med(pick('ms_round')):>9} "
              f"{med(pick('accept')):>7}")
        last = rs[-1]
        for k in ("switch", "dflash2", "dflash2_gpu", "costs", "windows", "accepted", "verify", "stages", "pool", "pcie", "dispatch",
                  "fast", "probe", "cache_slots"):
            if k in last:
                print(f"      {k}: {last[k]}")


if __name__ == "__main__":
    main()
