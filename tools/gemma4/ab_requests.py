#!/usr/bin/env python3
"""Compare ways of running a decode pass's experts in one mantissa-gemma4 process, a request at a time.

    python tools/gemma4/ab_requests.py --exe build/mantissa-gemma4.exe --gguf MODEL.gguf --prompts prompts.json --out DIR
                                       [--mtp MTP.gguf] [--arms base,split33,split33+ahead2] [--rounds 3] [--gen 200]

An arm is request keys joined by +: base (every expert off the card on the CPU), split1 or splitP
(MANTISSA_G4_SPLIT), aheadN (MANTISSA_G4_AHEAD), nomtp.  The arms take turns on every prompt in one
process, so they share its cache, clocks and temperature, and a round's order is the last one's rotated.  prompts.json: {"warmup": [ids], name: [ids], ...}.
DIR/results.jsonl keeps every answer with what the engine counted (MANTISSA_G4_STATS); a summary is printed at the end,
and at any time from the file with --summary.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path


def keys_of(arm):
    """An arm's request keys: everything the engine's switches turned on, but what the arm names."""
    if arm == "plain":   # (no keys: an engine as it ships)
        return {}
    k = {"split": 0, "ahead": 0, "kernel": 0, "rest": 0, "head2": 0, "more": 0, "lane1": 0, "join": 0, "pdl": 0, "chain": 0, "lend": 0, "later": 0}
    for part in arm.split("+"):
        if part in ("base", ""):
            continue
        if part == "nomtp":
            k["mtp"] = 0
        elif part in ("head2", "more", "lane1", "join", "pdl", "chain", "lend", "later"):
            k[part] = 1
        elif part == "oldrows":
            k["oldrows"] = 1
        elif part == "speed":   # (what costs no speed anywhere, together)
            k.update(lane1=1, join=1, head2=1, more=1, pdl=1, rest=1, lend=1)
        elif part in ("nopdl", "nolend"):
            k[part[2:]] = 0
        elif m := re.fullmatch(r"(split|ahead|kernel|rest|threads|admit)(\d+)", part):
            k[m[1]] = int(m[2])
        else:
            sys.exit(f"unknown arm part {part!r} in {arm!r}")
    return k


class Engine:
    def __init__(self, exe, args, env, log):
        self.stats = []
        self.log = open(log, "w", encoding="utf-8", errors="replace")
        # (an end-of-text id no token has: every answer is as long as asked)
        self.p = subprocess.Popen([str(exe), *args, "--serve", "--eos", "999999999"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
                                  cwd=str(exe.parent), env={**os.environ, **env})
        self.err = threading.Thread(target=self.read_err, daemon=True)
        self.err.start()
        self.until("READY")

    def read_err(self):
        for line in self.p.stderr:
            self.log.write(line)
            self.log.flush()
            if "gemma4: stats" in line:
                self.stats.append({k: float(v) for k, v in re.findall(r"(\w+)=([-\d.e+]+)", line)})

    def until(self, word):
        ids = []
        for line in self.p.stdout:
            if line.startswith("T "):
                ids.append(int(line.split()[1]))
            elif line.startswith("ERR"):
                raise RuntimeError(line.strip())
            elif line.startswith(word):
                return line.split(), ids
        raise RuntimeError(f"the engine stopped, see {self.log.name}")

    def run(self, ids, n, keys):
        seen = len(self.stats)
        extra = " ".join(f"{k}={v}" for k, v in keys.items())
        self.p.stdin.write(f"GEN {n} temperature=0 {extra} {','.join(map(str, ids))}\n")
        self.p.stdin.flush()
        d, out = self.until("DONE")
        for _ in range(200):
            if len(self.stats) > seen:
                break
            time.sleep(0.005)
        return {"prompt_ms": float(d[3]), "gen_ms": float(d[4]), "gen_n": int(d[1]), "ids": out,
                "stats": self.stats[-1] if len(self.stats) > seen else {}}

    def score(self, ids, skip, keys):
        """The given text read in passes of an answer's size: the same tokens and passes whatever the arm."""
        seen = len(self.stats)
        extra = " ".join(f"{k}={v}" for k, v in keys.items() if k != "mtp")
        self.p.stdin.write(f"PPL {skip} {extra} {','.join(map(str, ids))}\n")
        self.p.stdin.flush()
        d, _ = self.until("PPL")
        for _ in range(200):
            if len(self.stats) > seen:
                break
            time.sleep(0.005)
        st = self.stats[-1]
        return {"prompt_ms": 0.0, "gen_ms": st["ms"], "gen_n": int(d[3]), "ids": [], "nll": float(d[1]), "hits": int(d[2]), "stats": st}

    def close(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
                self.p.wait(60)
            except (OSError, subprocess.TimeoutExpired):
                self.p.kill()
        self.p.wait(60)
        self.log.close()


def summary(rows):
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    prompts = list(dict.fromkeys(r["prompt"] for r in rows))

    def med(v):
        return statistics.median(v) if v else float("nan")
    print("\ntokens a second: median (min-max); against the first arm, the median of each round's ratio")
    for arm in arms:
        cells, ratio = [], []
        for p in prompts:
            v = {r["round"]: r["gen_n"] / r["gen_ms"] * 1e3 for r in rows if r["arm"] == arm and r["prompt"] == p}
            b = {r["round"]: r["gen_n"] / r["gen_ms"] * 1e3 for r in rows if r["arm"] == arms[0] and r["prompt"] == p}
            ratio += [v[k] / b[k] for k in v if k in b]
            cells.append(f"{p} {med(list(v.values())):.1f} ({min(v.values()):.1f}-{max(v.values()):.1f})")
        print(f"  {arm:22s} {100 * (med(ratio) - 1):+5.1f}%  " + "  ".join(cells))
    print("\na pass: ms, tokens; of its experts in VRAM; the CPU's layers and ms; copied while it ran: guesses asked for, landed in "
          "time, waited for, the layer's own, the wait's millions of clocks; a burst of copies: experts, ms, GB/s")
    for arm in arms:
        s, ms, n = {}, 0.0, 0
        for r in rows:
            if r["arm"] == arm and r["stats"]:
                ms += r["gen_ms"]
                n += r["gen_n"]
                for k, v in r["stats"].items():
                    s[k] = s.get(k, 0) + v
        if not s.get("passes"):
            continue
        n_arm = sum(r["arm"] == arm for r in rows)
        q, mb = s["passes"], next(r["stats"]["mb"] for r in rows if r["stats"])
        print(f"  {arm:22s} {ms / q:6.2f} ms, {n / q:.2f} tokens; {100 * s['gpu'] / max(1, s['gpu'] + s['cpu']):4.1f}% in VRAM; "
              f"{s['cpu'] / q:.0f} not; launched after {s['learn_ms'] / q:.2f} + {s['host_ms'] / q:.2f} ms; CPU {s['rings'] / q:.1f} layers, {s['cpu_ms'] / q:5.2f} ms"
              + (f"; {s['split'] / q:.0f} over PCIe; own work {s['own_us'] / n_arm:.0f} us, {s['kern_per'] / n_arm:.1f} us a MB" if s["split"] else "")
              + (f"; {statistics.median(r['stats']['cpu_at'] for r in rows if r['arm'] == arm):.0f} us + "
                 f"{statistics.median(r['stats']['cpu_per'] for r in rows if r['arm'] == arm):.1f} a MB on the CPU, "
                 f"{statistics.median(r['stats']['copy_at'] for r in rows if r['arm'] == arm):.0f} + "
                 f"{statistics.median(r['stats']['copy_per'] for r in rows if r['arm'] == arm):.1f} over PCIe; copied {s['copied'] / q:.1f} / {s['landed'] / q:.1f} / {s['flying'] / q:.1f} / {s['split'] / q:.1f} / "
                 f"{s['wait_kc'] / q / 1e3:.1f} (dropped {s['late'] / q:.1f}, given up {s['gave_up']:.0f}); a burst "
                 f"{s['moves'] / s['bursts']:.1f}, {s['move_us'] / s['bursts'] / 1e3:.3f} (calls {s['call_us'] / s['bursts'] / 1e3:.3f}), "
                 f"{s['moves'] * mb / s['move_us'] * 1e3:.1f}" if s.get("bursts") else ""))
    if any("nll" in r for r in rows):
        print("\nthe text's mean -log p, and how many tokens were the model's first choice: median")
        for arm in arms:
            print(f"  {arm:22s} " + "  ".join(
                f"{p} {med([r['nll'] for r in rows if r['arm'] == arm and r['prompt'] == p]):.5f} "
                f"{med([r['hits'] for r in rows if r['arm'] == arm and r['prompt'] == p]):.0f}" for p in prompts))
        return
    print("\nfirst token that differs from the first arm's, by round (- none)")
    for arm in arms[1:]:
        cells = []
        for p in prompts:
            a = {r["round"]: r["ids"] for r in rows if r["arm"] == arms[0] and r["prompt"] == p}
            b = {r["round"]: r["ids"] for r in rows if r["arm"] == arm and r["prompt"] == p}
            d = [next((i for i, (x, y) in enumerate(zip(a[k], b[k])) if x != y), "-") for k in b if k in a]
            cells.append(f"{p} " + ",".join(map(str, d)))
        print(f"  {arm:22s} " + "  ".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", type=Path)
    ap.add_argument("--gguf", type=Path)
    ap.add_argument("--mtp", type=Path)
    ap.add_argument("--prompts", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--arms", default="base,split33,ahead2,split33+ahead2")
    ap.add_argument("--only", help="these prompts, by name")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--env", action="append", default=[], help="NAME=VALUE for the engine")
    ap.add_argument("--lib", action="append", default=[], help="a folder for its PATH")
    ap.add_argument("--arg", action="append", default=[])
    ap.add_argument("--score", action="store_true", help="read one answer to each prompt again in every arm, in passes of "
                    "an answer's size, instead of writing one: the same tokens for all, and how likely each arm finds them")
    ap.add_argument("--summary", action="store_true", help="only print what DIR/results.jsonl holds")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = a.out / "results.jsonl"
    if a.summary:
        return summary([json.loads(x) for x in res.read_text(encoding="utf-8").splitlines()])
    prompts = json.loads(a.prompts.read_text(encoding="utf-8"))
    warm = prompts.pop("warmup", None) or next(iter(prompts.values()))
    if a.only:
        prompts = {p: prompts[p] for p in a.only.split(",")}
    arms = a.arms.split(",")
    keys = {arm: keys_of(arm) for arm in arms}
    env = {"MANTISSA_G4_STATS": "1", "MANTISSA_G4_HEAD2": "2", "MANTISSA_G4_JOIN": "2", "MANTISSA_G4_SPLIT": str(max(k["split"] for k in keys.values())),
           "MANTISSA_G4_AHEAD": str(max(k["ahead"] for k in keys.values())), **dict(x.split("=", 1) for x in a.env)}
    if any(k["more"] for k in keys.values()):
        env.setdefault("MANTISSA_G4_VRAM_KEEP_MB", "200")
    env["PATH"] = os.pathsep.join([*a.lib, os.environ.get("PATH", "")])
    args = ["--model", str(a.gguf.resolve()), "--max-context", str(a.context), *a.arg]
    if a.mtp:
        args += ["--mtp", str(a.mtp.resolve())]
    if a.threads is not None:
        args += ["--cpu-threads", str(a.threads)]
    t0 = time.time()
    eng = Engine(a.exe.resolve(), args, env, a.out / "engine.log")
    print(f"ready in {time.time() - t0:.0f} s", flush=True)
    rows = []
    try:
        eng.run(warm, 64, keys[arms[0]])
        texts = {}
        for p, ids in prompts.items():   # (every prompt once first: the cache starts the first round as it starts the others)
            texts[p] = ids + eng.run(ids, a.gen if a.score else 32, keys[arms[0]])["ids"]
        for arm in arms[1:]:   # (an arm's first passes also build its graphs)
            eng.run(warm, 48, keys[arm])
        with open(res, "a", encoding="utf-8") as f:
            for rnd in range(a.rounds):
                k = rnd % len(arms)
                for arm in arms[k:] + arms[:k]:
                    for p, ids in prompts.items():
                        got = eng.score(texts[p], len(ids), keys[arm]) if a.score else eng.run(ids, a.gen, keys[arm])
                        r = {"round": rnd + 1, "arm": arm, "prompt": p, **got}
                        rows.append(r)
                        f.write(json.dumps(r) + "\n")
                        f.flush()
                    print(f"round {rnd + 1} {arm:22s} " + "  ".join(
                        f"{r['prompt']} {r['gen_n'] / r['gen_ms'] * 1e3:.1f}" for r in rows[-len(prompts):]), flush=True)
    finally:
        eng.close()
    summary(rows)


if __name__ == "__main__":
    main()
