"""PR 280's chat, an engine against itself: its answers when it goes on from a checkpoint, beside those when it reads the
same prompt from its first token (NEMO_CKPT=0).  Main's engine and the new one, without the CPU lane and the MTP, where an
engine repeats its tokens; then the new one as set up.  The engines, the config and the chat are those .github/gpu-resume.sh
left in ~/pr280.      python3 self.py OUT_DIR"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

W, OUT = Path.home() / "pr280", Path(sys.argv[1])
cfg, chat = json.loads((W / "config.json").read_text()), json.loads((W / "pr280_chat.json").read_text())
END = time.time() + 1300


def args_of(exact: bool) -> list:
    out, given = [], [x for x in cfg["args"] if x not in ("--serve", "--vision")]
    while given:
        x = given.pop(0)
        if exact and x in ("--mtp", "--cpu-threads"):
            given.pop(0)
        else:
            out.append(x)
    return out                                  # (main's engine takes the CPU lane's threads from its environment alone)


def serve(tag: str, exe: str, fresh: bool, exact: bool = True) -> dict:
    env = {**os.environ, **cfg.get("env", {}), **({"NEMO_CPU_THREADS": "0"} if exact else {}), **({"NEMO_CKPT": "0"} if fresh else {})}
    p = subprocess.Popen([str(W / exe), "--serve"] + args_of(exact), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                         stderr=open(OUT / f"{tag}.log", "w"), env=env, cwd=str(W), bufsize=1)
    late = threading.Timer(max(1, min(400, END - time.time())), p.kill)
    late.start()
    got, t0 = {}, time.time()

    def line() -> list:
        s = p.stdout.readline()
        if not s:
            raise RuntimeError(f"{tag}: the engine stopped: " + (OUT / f"{tag}.log").read_text()[-300:])
        return s.split()

    def gen(name: str, ids: list, n: int) -> list:
        p.stdin.write(f"GEN {n} temperature=0 " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        r = {"from": None, "tokens": []}
        while True:
            f = line()
            if f[:1] == ["PP"]:
                r["from"] = int(f[5])
            elif f[:1] == ["T"]:
                r["tokens"].append(int(f[1]))
            elif f[:1] == ["ERR"]:
                raise RuntimeError(f"{tag}: {' '.join(f)}")
            elif f[:1] == ["DONE"]:
                got[name] = r
                return r["tokens"]

    try:
        while line()[:1] != ["READY"]:
            pass
        for s in chat["steps"]:
            if fresh and not s["check"]:
                continue
            ids = list(s["ids"])
            toks = gen(s["name"], ids, s["new"])
            for k in range(0 if fresh else s["go_on"]):
                ids = ids + [t for t in toks if t != chat["eos"]] + chat["note"]
                toks = gen(f"{s['name']}, goes on {k + 1}", ids, s["new"])
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(30)
    except Exception as x:
        print(x, flush=True)
    finally:
        late.cancel()
        p.kill()
    print(f"{tag}: {len(got)} prompts, {time.time() - t0:.0f} s", flush=True)
    return got


def same(x: list, y: list) -> int:
    return next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))


R, steps = {}, [s["name"] for s in chat["steps"] if s["check"]]
RUNS = [("new", "new", False, True), ("new fresh", "new", True, True), ("main", "main", False, True), ("main fresh", "main", True, True),
        ("new fresh 2", "new", True, True), ("new as set up", "new", False, False), ("new as set up, fresh", "new", True, False),
        ("new as set up, fresh 2", "new", True, False)]
PAIRS = [("main", "main fresh"), ("new", "new fresh"), ("new fresh", "new fresh 2"), ("new as set up", "new as set up, fresh"),
         ("new as set up, fresh", "new as set up, fresh 2")]
ONLY = os.environ.get("VARIANTS")
for tag, exe, fresh, exact in RUNS:
    if ONLY and tag not in ONLY.split("|"):
        continue
    if time.time() > END:
        break
    R[tag] = serve(tag.replace(" ", "-").replace(",", ""), exe, fresh, exact)
    (OUT / "self.json").write_text(json.dumps(R))
    md = ["# PR 280: an engine against itself", "", "The first tokens alike, of 64.", "",
          "| step | " + " | ".join(f"{a} / {b}" for a, b in PAIRS) + " |", "|---|" + "---:|" * len(PAIRS)]
    for s in steps:
        cell = [same(R[a][s]["tokens"], R[b][s]["tokens"]) if s in R.get(a, {}) and s in R.get(b, {}) else "" for a, b in PAIRS]
        md.append(f"| {s} | " + " | ".join(map(str, cell)) + " |")
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
