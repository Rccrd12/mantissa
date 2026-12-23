#!/usr/bin/env python3
"""ab_motore.py - one installed Mantissa config, several versions of its engine or of its environment, measured in turn.

    python ab_motore.py --config CONFIG.json --mantissa DIR --out DIR --arm base --arm f32:IK2_LANE_I16=0
           [--arm new:exe=C:\\path\\mantissa-ik2.exe] [--rounds 4] [--prompts chat,code,prosa,long] [--nsys nsys.exe]

An arm is NAME[:KEY=VALUE]...: exe=PATH runs another build, args=A B adds engine arguments, any other key is an environment
variable of the engine.  A prompt named tN is a message of about N tokens with a 48-token answer: t40, t250, t1000...
Each round starts every arm afresh in rotating order, throws a warm-up answer away and asks the prompts, greedy, thinking
off, every prompt opened by a line of its own.  An arm runs a copy of the config in OUT, with a copy of what the installed
expert cache learned, so the installed one is not written.  It prints medians and each arm against the first, pairing the
rounds; OUT/results.jsonl keeps every answer.  With --nsys every arm is started once more under Nsight Systems, for
--nsys-seconds of a long answer: OUT/ARM.nsys-rep, which pause_gpu.py reads.  It stops nothing it did not start.
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

PORT = 8399
TEXTS = {
    "chat": ("I am planning a weekend in Florence in March with a friend who does not like museums. What would you suggest "
             "we do, eat and see? Keep it friendly and practical, with a short plan for each day.", 300),
    "code": ("Write a Python class LRUCache with get and put in O(1) using a dict and a doubly linked list, with type hints, "
             "docstrings and five unittest test cases.", 300),
    "prosa": ("Scrivi un racconto breve ambientato in un piccolo porto della Liguria, con una pescatrice anziana, una lettera "
              "mai spedita e un finale aperto.", 300),
}


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def engines_running():
    if os.name != "nt":
        return []
    return sorted({m for m in re.findall(r'^"([^"]+)"', run(["tasklist", "/fo", "csv", "/nh"]), re.M)
                   if re.match(r"(mantissa|llama-|strata)", m, re.I)})


def gpu_state():
    v = run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,clocks.sm,pcie.link.gen.current",
             "--format=csv,noheader,nounits"]).split(",")
    return dict(zip(("vram_mb", "gpu_c", "sm_mhz", "pcie_gen"), (x.strip() for x in v))) if len(v) == 4 else {}


def parse_arm(text):
    name, *rest = re.split(r":(?=[A-Za-z_][A-Za-z0-9_]*=)", text)
    if not re.fullmatch(r"[\w.-]+", name):
        sys.exit(f"--arm {text}: the name takes letters, digits, '.', '-' and '_'")
    kv = dict(x.split("=", 1) for x in rest)
    return name, kv.pop("exe", None), kv.pop("args", "").split(), kv


def arm_config(src, root, out, name, exe, args, env):
    cfg = json.loads(src.read_text(encoding="utf-8-sig"))
    cfg["cwd"] = cfg.get("cwd") or str(root)
    cfg["log"] = str(out / f"{name}-engine.log")
    for k in ("api_key", "mcp_servers"):
        cfg.pop(k, None)
    if exe:
        cfg["exe"] = exe
    cfg["args"] = [*(cfg.get("args") or []), *args]
    cfg["env"] = {**(cfg.get("env") or {}), **env}
    d = out / f"cfg-{name}"
    d.mkdir(exist_ok=True)
    dst = d / src.name
    dst.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    learned = src.with_name(src.stem + ".experts-learned.bin")
    if learned.is_file():
        shutil.copyfile(learned, d / learned.name)
    return dst


class Server:
    def __init__(self, cmd, cwd, log):
        self.f = open(log, "w", encoding="utf-8", errors="replace")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=self.f, stderr=subprocess.STDOUT, cwd=str(cwd),
                                  env=dict(os.environ, PYTHONUNBUFFERED="1"))
        end = time.time() + 600
        while True:
            if self.p.poll() is not None:
                self.f.close()
                raise RuntimeError(f"the server exited with {self.p.returncode}, see {log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                    if json.loads(r.read() or b"{}").get("status", "ok") in ("ok", "ready"):
                        return
            except (OSError, ValueError):
                pass
            if time.time() > end:
                self.close()
                raise RuntimeError(f"not ready after 10 minutes, see {log}")
            time.sleep(1)

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()   # (--parent-pipe: the engine gets QUIT and frees the GPU)
            try:
                self.p.wait(300)   # (under Nsight the report is written here)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait(30)
        self.f.close()


def ask(text, n):
    body = {"model": "m", "messages": [{"role": "user", "content": f"Request {uuid.uuid4().hex[:8]}.\n{text}"}],
            "max_tokens": n, "temperature": 0, "top_k": 1, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0, t1, t2, usage, out = time.perf_counter(), None, None, {}, []
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            j = json.loads(line[5:])
            if j.get("error"):
                raise RuntimeError(str(j["error"]))
            usage = j.get("usage") or usage
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                if s := d.get("content") or d.get("reasoning_content"):
                    out.append(s)
                    t2 = time.perf_counter()
                    t1 = t1 or t2
    if t1 is None:
        raise RuntimeError("an empty answer")
    pt, ct = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or len(out)
    return {"prompt_n": pt, "gen_n": ct, "prompt_tps": pt / (t1 - t0),
            "gen_tps": (ct - 1) / (t2 - t1) if ct > 32 and t2 > t1 else None, "text": "".join(out)}


def summary(rows, arms, prompts):
    base = arms[0]
    for what, label in (("gen_tps", "generation, tok/s"), ("prompt_tps", "prompt, tok/s")):
        names = [p for p in prompts if (what == "gen_tps") != bool(re.fullmatch(r"t\d+", p)) or p == "long"]
        if not names:
            continue
        print(f"\n{label}: median (min-max), then each round against {base}")
        for p in names:
            of = {a: {r["round"]: r[what] for r in rows if r["arm"] == a and r["prompt"] == p and r.get(what)} for a in arms}
            for a in arms:
                v = list(of[a].values())
                if not v:
                    print(f"  {p:6s} {a:14s} -")
                    continue
                both = [100 * (of[a][k] / of[base][k] - 1) for k in of[a] if k in of[base]] if a != base else []
                print(f"  {p:6s} {a:14s} {statistics.median(v):7.1f} ({min(v):.1f}-{max(v):.1f})"
                      + (f"   {statistics.median(both):+.1f}%  [{', '.join(f'{x:+.1f}' for x in both)}]" if both else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--mantissa", required=True, type=Path, help="Mantissa's folder (serve/server.py)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--arm", required=True, action="append")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--prompts", default="chat,code,prosa,long")
    ap.add_argument("--long-chars", type=int, default=22000, help="how much of docs/SETTINGS.md the long prompt holds")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--nsys", help="Nsight Systems' nsys")
    ap.add_argument("--nsys-seconds", type=int, default=8)
    a = ap.parse_args()
    if busy := engines_running():
        sys.exit("already running: " + ", ".join(busy) + ". Close it first.")
    root = a.mantissa.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out.resolve()
    arms = [parse_arm(x) for x in a.arm]
    names = [n for n, *_ in arms]
    if len(set(names)) != len(names):
        sys.exit("two arms have the same name")
    texts = dict(TEXTS)
    texts["long"] = ((root / "docs" / "SETTINGS.md").read_text(encoding="utf-8")[:a.long_chars]
                     + "\n\nExplain every setting in the text above, one paragraph each, with an example.", 200)
    prompts = a.prompts.split(",")
    doc = (root / "docs" / "SETTINGS.md").read_text(encoding="utf-8")
    for p in prompts:   # (each size from a place of its own: no two share a start)
        if m := re.fullmatch(r"t(\d+)", p):
            n = max(0, int(m[1]) - 30) * 4
            at = (int(m[1]) * 37) % max(1, len(doc) - n)
            texts[p] = (doc[at:at + n] + "\n\nWhat is this text about? Two sentences.", 48)
    if bad := [p for p in prompts if p not in texts]:
        sys.exit("no such prompt: " + ", ".join(bad))
    cfgs = {n: arm_config(a.config.resolve(), root, out, n, exe, args, env) for n, exe, args, env in arms}

    def start(name, log, before=()):
        return Server([*before, a.python, str(root / "serve" / "server.py"), "--engine", "mantissa", "--config",
                       str(cfgs[name]), "--port", str(PORT), "--parent-pipe"], root, log)

    rows = []
    with open(out / "results.jsonl", "a", encoding="utf-8") as res:
        for rnd in range(a.rounds):
            k = rnd % len(names)
            for name in names[k:] + names[:k]:
                print(f"round {rnd + 1}: {name}", flush=True)
                s = None
                try:
                    s = start(name, out / f"{rnd + 1}-{name}.log")
                    ask(TEXTS["chat"][0], 64)
                    for p in prompts:
                        r = {"round": rnd + 1, "arm": name, "prompt": p, **ask(*texts[p]), **gpu_state()}
                        rows.append(r)
                        res.write(json.dumps(r, ensure_ascii=False) + "\n")
                        res.flush()
                        print(f"  {p}: {r['gen_n']} tokens at {r['gen_tps'] or 0:.1f} tok/s, read {r['prompt_n']} at "
                              f"{r['prompt_tps']:.0f}", flush=True)
                except (RuntimeError, OSError, ValueError) as e:
                    print(f"  FAILED: {e}", flush=True)
                    res.write(json.dumps({"round": rnd + 1, "arm": name, "error": str(e)}) + "\n")
                finally:
                    if s is not None:
                        s.close()
                time.sleep(3)
        if a.nsys:
            for name in names:
                # (the whole server tree, from its start: the capture is cut to the answer by pause_gpu.py --last)
                rep = out / f"{name}.nsys-rep"
                print(f"nsight: {name} -> {rep}", flush=True)
                s = None
                try:
                    s = start(name, out / f"nsys-{name}.log",
                              [a.nsys, "profile", "--trace=cuda", "--cuda-graph-trace=node", "--sample=none",
                               "--force-overwrite=true", "-o", str(rep)])
                    ask(TEXTS["chat"][0], 64)
                    t = time.perf_counter()
                    while time.perf_counter() - t < a.nsys_seconds:
                        ask(TEXTS["code"][0], 200)
                except (RuntimeError, OSError, ValueError) as e:
                    print(f"  FAILED: {e}", flush=True)
                finally:
                    if s is not None:
                        s.close()
    summary(rows, names, prompts)


if __name__ == "__main__":
    main()
