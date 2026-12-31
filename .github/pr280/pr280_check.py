#!/usr/bin/env python3
"""PR 280: Mistral 5 Nano goes on from the right place, with the same answers.  Run from a checkout of the repo:

    python3 pr280_check.py --config CFG.json --main MAIN/mantissa-nemochonk --pr PR/mantissa-nemochonk --out OUTDIR

--config: the run config Mantissa starts this Mistral with (its arguments and environment).  --main, --pr: the engine
built from main and from the PR.  pr280_chat.json (beside this file, or --chat) holds the prompts: a made-up chat over
Mantissa's own docs.  Three servers one after the other (main; the PR; main with NEMO_CKPT=0, which reads every prompt
from its start: the reference), then --check-ckpt three times.  Writes OUTDIR/pr280.md and pr280.json.
Exit code: 0 good, 1 wrong, 2 to look at (the answers part from the reference sooner than main's do)."""
import argparse, json, os, re, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--main", required=True)
ap.add_argument("--pr", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--chat", default=str(HERE / "pr280_chat.json"))
ap.add_argument("--repo", default=".")
ap.add_argument("--quiet-min", type=float, default=8, help="an engine silent this many minutes is stopped")
a = ap.parse_args()
sys.path.insert(0, str(Path(a.repo).resolve()))
import serve.server as SV

cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
chat = json.loads(Path(a.chat).read_text())
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
# where the PR must go on from (tokens), and how many tokens before the end it must still agree with a fresh read
FROM = {"after the loop guard": 22023, "next question": 22743, "the answer goes on": 23643, "changed far back": 12434, "new chat": 2858}


def environment(extra):
    env = {**SV.child_env(cfg), **extra}
    env.pop("NEMO_PICKS", None)             # (every run starts with the same experts on the card)
    return env


def watch(p):
    last = [time.time()]

    def loop():
        while p.poll() is None:
            if time.time() - last[0] > a.quiet_min * 60:
                print("silent for too long: stopped", flush=True)
                p.kill()
                return
            time.sleep(2)
    threading.Thread(target=loop, daemon=True).start()
    return last


def serve(tag, exe, extra=None, only_checks=False):
    log = open(out / f"{tag}.log", "w")
    p = subprocess.Popen([exe, "--serve"] + [x for x in SV.engine_args(cfg) if x != "--serve"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=log, text=True, env=environment(extra or {}),
                         cwd=cfg.get("cwd") or None, bufsize=1)
    last, res = watch(p), []

    def line():
        s = p.stdout.readline()
        last[0] = time.time()
        if not s:
            raise RuntimeError(f"{tag}: the engine stopped (see {tag}.log)")
        return s.split()

    def gen(name, ids, new):
        p.stdin.write(f"GEN {new} temperature=0 " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        toks, start = [], None
        while True:
            f = line()
            if not f:
                continue
            if f[0] == "PP" and len(f) > 5:
                start = int(f[5])
            elif f[0] == "T":
                toks.append(int(f[1]))
            elif f[0] == "ERR":
                raise RuntimeError(f"{tag}, {name}: {' '.join(f)}")
            elif f[0] == "DONE":
                r = {"name": name, "prompt": len(ids), "from": start, "ms": float(f[3]), "why": f[5], "tokens": toks}
                print(f"{tag}: {name}: {len(ids)} tokens from {start}, {r['ms'] / 1e3:.1f} s", flush=True)
                res.append(r)
                return toks

    try:
        while line()[:1] != ["READY"]:
            pass
        for s in chat["steps"]:
            if only_checks and not s["check"]:
                continue
            ids = list(s["ids"])
            toks = gen(s["name"], ids, s["new"])
            for k in range(0 if only_checks else s["go_on"]):
                ids = ids + [t for t in toks if t != chat["eos"]] + chat["note"]
                toks = gen(f"{s['name']}, goes on {k + 1}", ids, s["new"])
    finally:
        try:
            p.stdin.write("QUIT\n")
            p.stdin.flush()
            p.wait(60)
        except Exception:
            p.kill()
        log.close()
    return res


def check_ckpt(tag, exe, d):
    ids = out / "flat.txt"
    ids.write_text(",".join(map(str, chat["flat"])))
    args, given = [], [x for x in SV.engine_args(cfg) if x not in ("--serve", "--vision")]
    while given:
        x = given.pop(0)
        if x == "--mtp":
            given.pop(0)
        else:
            args.append(x)
    r = subprocess.run([exe] + args + ["--tokens", f"@{ids}", "--check-ckpt", str(d)], capture_output=True, text=True,
                       env=environment({"NEMO_BATCH": "4096"}), cwd=cfg.get("cwd") or None, timeout=1200)
    got = [x for x in r.stdout.splitlines() if x.startswith("check-ckpt")]
    if not got:
        (out / f"check-{tag}-{d}.log").write_text(r.stdout + r.stderr)
        raise RuntimeError(f"{tag} --check-ckpt {d}: nothing printed, exit {r.returncode} (see check-{tag}-{d}.log)")
    print(f"{tag}: {got[0]}", flush=True)
    m = re.search(r"checkpoint at (\d+).*difference\| ([\d.e+-]+), mean ([\d.e+-]+), .*?(\d+) of (\d+) greedy", got[0])
    return {"d": d, "from": int(m[1]), "max": float(m[2]), "mean": float(m[3]), "same": int(m[4]), "of": int(m[5]), "line": got[0]}


def same(x, y):
    n = 0
    while n < min(len(x), len(y)) and x[n] == y[n]:
        n += 1
    return n


wrong, look, R, C = [], [], {}, {}
try:
    R["main"] = serve("main", a.main)
    R["pr"] = serve("pr", a.pr)
    R["fresh"] = serve("fresh", a.main, {"NEMO_CKPT": "0"}, True)
    C["main 1000"] = check_ckpt("main", a.main, 1000)
    C["pr 1000"] = check_ckpt("pr", a.pr, 1000)
    C["pr 12000"] = check_ckpt("pr", a.pr, 12000)
except Exception as e:                      # (what was measured before it stays in the report)
    wrong.append(str(e))
md = ["# PR 280: where Mistral goes on from, and its answers", ""]
if "pr" in R:
    md += ["| step | prompt | main goes on from | the PR from | main reads | the PR reads | main, s | the PR, s | answers alike, main / PR |", "|---|---|---|---|---|---|---|---|---|"]
    for m, p in zip(R["main"], R["pr"]):
        md.append(f"| {p['name']} | {p['prompt']} | {m['from']} | {p['from']} | {m['prompt'] - m['from']} | {p['prompt'] - p['from']} | "
                  f"{m['ms'] / 1e3:.1f} | {p['ms'] / 1e3:.1f} | {same(m['tokens'], p['tokens'])} of {len(m['tokens'])} |")
        if p["name"] in FROM and p["from"] != FROM[p["name"]]:
            wrong.append(f"{p['name']}: the PR goes on from {p['from']}, not {FROM[p['name']]}")
if "fresh" in R:
    md += ["", "Against main reading the whole prompt from its start (NEMO_CKPT=0): the first tokens alike.", "", "| step | main | the PR |", "|---|---|---|"]
    by = {t: {r["name"]: r["tokens"] for r in R[t]} for t in ("main", "pr")}
    for f in R["fresh"]:
        n = len(f["tokens"])
        x, y = same(by["main"][f["name"]], f["tokens"]), same(by["pr"][f["name"]], f["tokens"])
        md.append(f"| {f['name']} | {x} of {n} | {y} of {n} |")
        if f["from"] != 0:
            wrong.append(f"{f['name']}: the reference went on from {f['from']}, not 0")
        if y < x:
            look.append(f"{f['name']}: the PR's answer parts from the reference at token {y}, main's at {x}")
if C:
    md += ["", "--check-ckpt (a checkpoint's logits against a fresh read's):", ""] + [f"- {k.split()[0]}: {v['line']}" for k, v in C.items()]
    if "pr 12000" in C:
        if C["pr 12000"]["from"] == 0:
            look.append("--check-ckpt 12000: the PR found no checkpoint, so that run says nothing")
        for k in ("pr 1000", "pr 12000"):
            if C[k]["max"] > 3 * max(C["main 1000"]["max"], 1e-3):
                look.append(f"--check-ckpt, {k}: the logits differ by {C[k]['max']}, main's by {C['main 1000']['max']}")
md += ["", "**" + ("WRONG" if wrong else "TO LOOK AT" if look else "GOOD") + "**"] + [f"- {x}" for x in wrong + look]
(out / "pr280.md").write_text("\n".join(md) + "\n")
(out / "pr280.json").write_text(json.dumps({"runs": R, "check": C, "wrong": wrong, "look": look}))
print("\n".join(md))
sys.exit(1 if wrong else 2 if look else 0)
