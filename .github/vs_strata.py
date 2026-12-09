"""Mantissa against Strata's GGUF engine (q4_lite build) on the GPU runner: the same GSQ-RCO IQ3_XXS file, the same token
files, each engine's CLI one run at a time, A B A B.  Prompt reading with each engine's per-phase GPU timing
(*_PREFILL_TIMING=1: the phase names are the same in both), and a plain decode (no drafter).

    python vs_strata.py --mantissa-config CFG [--mantissa-config-b CFG2] --strata-exe EXE --strata-args "..." --repo R --out DIR

Measurement only.  Writes DIR/results.json, one log per run, and a markdown summary on stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

DROP_FLAG = {"--vision", "--serve", "--draft-switch"}
DROP_WITH_VALUE = {"--prefill", "--tokens", "--tokens-file", "--max-new", "--dflash2", "--mtp-max-t", "--spec"}


def base_args(args: list[str]) -> list[str]:
    out, it = [], iter(args)
    for a in it:
        if a in DROP_FLAG:
            continue
        if a in DROP_WITH_VALUE:
            next(it, None)
            continue
        out.append(a)
    return out


def load_tokenizer(repo: Path, tdir: Path):
    sys.path.insert(0, str(repo / "tools"))
    import strata_tokenizer as ST  # noqa
    vocab = json.loads((tdir / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    return ST.Tokenizer(toks, (tdir / "merges.txt").read_text(encoding="utf-8").split("\n"),
                        json.loads((tdir / "token_type.json").read_text()))


def corpus(repo: Path, chars: int) -> str:
    parts, n = [], 0
    files = sorted(repo.glob("docs/**/*.md")) + sorted(repo.glob("src/**/*.cpp")) + sorted(repo.glob("serve/*.py"))
    for f in files:
        t = f.read_text(encoding="utf-8", errors="replace")
        parts.append(t)
        n += len(t)
        if n >= chars:
            break
    return "\n\n".join(parts)


def parse(stdout: str, stderr: str) -> dict:
    r: dict = {}
    m = re.search(r"^prefill\s+(\d+) tokens in ([\d.]+) ms\s+->\s+([\d.]+) tok/s", stdout, re.M)
    if m:
        r["prefill_tps"] = float(m[3])
    m = re.search(r"^decode\s+(\d+) tokens in ([\d.]+) ms\s+->\s+([\d.]+) tok/s", stdout, re.M)
    if m:
        r.update(decode_tokens=int(m[1]), decode_tps=float(m[3]))
    m = re.search(r"GPU timeline ([\d.]+) ms, wall ([\d.]+) ms[^:]*:(.*)", stderr)
    if m:
        r.update(gpu_ms=float(m[1]), wall_ms=float(m[2]))
        r["phases"] = {k.strip(): float(v) for k, v, _ in re.findall(r" ([a-z+/:() ]+?) (\d+) \(([\d.]+)%\)", m[3])}
    m = re.search(r"prefill (\d+) tokens in (\d+) chunks, ([\d.]+) ms \(([\d.]+) tok/s\); experts streamed (\d+)", stderr)
    if m:
        r.update(chunks=int(m[2]), streamed=int(m[5]))
    for pat, key in ((r"PCIe probe: ([\d.]+) GB/s", "pcie_gbps"), (r"pcie_frac ([\d.]+)", "pcie_frac"),
                     (r"([\d.]+)% hit", "hit_pct"), (r"hit rate ([\d.]+)", "hit_rate")):
        mm = re.findall(pat, stderr)
        if mm:
            r[key] = float(mm[-1])
    return r


def run(name: str, cmd: list[str], env: dict, log: Path, timeout: int = 1800) -> dict:
    t = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env, timeout=timeout)
        out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out, err, rc = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), \
                       (e.stderr or b"").decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or ""), -9
    log.write_text("CMD " + shlex.join(cmd) + "\n\nSTDOUT\n" + out + "\n\nSTDERR\n" + err, encoding="utf-8")
    r = {"rc": rc, "wall_s": round(time.time() - t, 1), **parse(out, err)}
    print(f"  {name:34s} rc {rc:3d}  {r.get('prefill_tps', '-')!s:>8} prefill tok/s  {r.get('decode_tps', '-')!s:>7} decode tok/s"
          f"  ({r['wall_s']} s)", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mantissa-config", action="append", required=True, help="label=path of a Mantissa config (repeat)")
    ap.add_argument("--strata-exe", default="")
    ap.add_argument("--strata-args", default="")
    ap.add_argument("--strata-env", default="", help="extra env for every Strata run, NAME=V,NAME=V")
    ap.add_argument("--strata-variants", default="", help="|-separated env sets for extra Strata arms (NAME=V,NAME=V)")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="4096,16384")
    ap.add_argument("--chunk", default="", help="--prefill for both engines (empty: each engine's own: the Mantissa config's, "
                    "the --prefill in --strata-args)")
    ap.add_argument("--mantissa-exe", default="", help="run this engine binary with the (first) Mantissa config's args")
    ap.add_argument("--mantissa-variants", default="", help="|-separated env sets for extra arms of the first Mantissa config")
    ap.add_argument("--mantissa-extra", default="", help="arguments added to every Mantissa run (replacing the same flags)")
    ap.add_argument("--decode-prompt", type=int, default=400)
    ap.add_argument("--decode-new", type=int, default=256)
    ap.add_argument("--cycles", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    repo = Path(a.repo)
    cfgs = []
    for spec in a.mantissa_config:
        label, path = spec.split("=", 1)
        cfgs.append((label, json.loads(Path(path).read_text(encoding="utf-8"))))
    tok = load_tokenizer(repo, Path(cfgs[0][1]["tokenizer"]))
    lengths = [int(x) for x in a.lengths.split(",") if x]
    need = max(lengths + [a.decode_prompt]) + 1
    ids = tok.encode(corpus(repo, need * 5))
    if len(ids) < need:
        sys.exit(f"corpus too short: {len(ids)} tokens")
    files = {}
    for n in sorted(set(lengths)):
        f = out / f"p{n}.ids"
        f.write_text(",".join(str(i) for i in ids[:n + 1]), encoding="utf-8")
        files[n] = f
    # the decode prompt: a request for code, so the answer is long and the routing is a decode's
    q = tok.encode("<|im_start|>user\nWrite a Python module that parses a CSV file of transactions, groups them by month "
                   "and category, and prints a table of totals. Include error handling and type hints.<|im_end|>\n"
                   "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    fdec = out / "decode.ids"
    fdec.write_text(",".join(str(i) for i in q), encoding="utf-8")

    arms = []   # (label, cmd_base, env)
    for label, cfg in cfgs:
        own = cfg["args"][cfg["args"].index("--prefill") + 1] if "--prefill" in cfg["args"] else "4096"
        cmd = [a.mantissa_exe or cfg["exe"]] + base_args(cfg["args"]) + ["--spec", "2"] + ([] if a.chunk else ["--prefill", own])
        if "--mtp" in cmd:
            cmd += ["--mtp-max-t", "1"]
        for x in shlex.split(a.mantissa_extra)[::2]:   # (flag value pairs: the config's own value of the flag goes)
            if x in cmd:
                i = cmd.index(x)
                del cmd[i:i + 2]
        cmd += shlex.split(a.mantissa_extra)
        menv = dict(os.environ, MANTISSA_PREFILL_TIMING="1")
        arms.append((label, cmd, menv))
        if label == cfgs[0][0]:
            for var in filter(None, a.mantissa_variants.split("|")):
                e = dict(menv)
                for kv in filter(None, var.split(",")):
                    k, v = kv.split("=", 1)
                    e[k] = v
                arms.append((f"{label}[{var}]", cmd, e))
    if a.strata_exe:
        senv = dict(os.environ, STRATA_PREFILL_TIMING="1")
        for kv in filter(None, a.strata_env.split(",")):
            k, v = kv.split("=", 1)
            senv[k] = v
        arms.append(("strata", [a.strata_exe] + shlex.split(a.strata_args), senv))
        for i, var in enumerate(filter(None, a.strata_variants.split("|"))):
            e = dict(senv)
            for kv in filter(None, var.split(",")):
                k, v = kv.split("=", 1)
                e[k] = v
            arms.append((f"strata[{var}]", [a.strata_exe] + shlex.split(a.strata_args), e))

    res: dict = {}
    for cyc in range(a.cycles):
        print(f"cycle {cyc}", flush=True)
        for label, cmd, env in arms:
            for n in lengths:
                name = f"{label} prefill {n}"
                r = run(name, cmd + ["--tokens-file", str(files[n])] + (["--prefill", a.chunk] if a.chunk else []) + ["--max-new", "2", "--greedy"], env,
                        out / f"{re.sub(r'[^A-Za-z0-9]+', '_', name)}-{cyc}.log")
                res.setdefault(name, []).append(r)
            name = f"{label} decode"
            r = run(name, cmd + ["--tokens-file", str(fdec)] + (["--prefill", a.chunk] if a.chunk else []) + ["--max-new", str(a.decode_new), "--greedy"],
                    env, out / f"{re.sub(r'[^A-Za-z0-9]+', '_', name)}-{cyc}.log")
            res.setdefault(name, []).append(r)
            (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    print("\n| arm | tok/s (median) | runs |\n|---|---:|---|")
    for name, rs in res.items():
        key = "decode_tps" if name.endswith("decode") else "prefill_tps"
        vals = [r[key] for r in rs if key in r]
        print(f"| {name} | {med(vals)} | {', '.join(str(v) for v in vals)} |")
    phase_names = []
    for name, rs in res.items():
        for k in rs[-1].get("phases", {}):
            if k not in phase_names:
                phase_names.append(k)
    pf = [n for n in res if "prefill" in n]
    if pf:
        print("\nPhases, ms of GPU time (last cycle):\n")
        print("| phase | " + " | ".join(pf) + " |")
        print("|---|" + "---:|" * len(pf))
        for k in phase_names:
            print(f"| {k} | " + " | ".join(str(res[n][-1].get("phases", {}).get(k, "")) for n in pf) + " |")
        print("| (GPU total) | " + " | ".join(str(res[n][-1].get("gpu_ms", "")) for n in pf) + " |")
    for name, rs in res.items():
        r = rs[-1]
        extra = {k: r[k] for k in ("pcie_gbps", "pcie_frac", "hit_pct", "hit_rate", "chunks", "streamed") if k in r}
        if extra:
            print(f"- {name}: {extra}")


if __name__ == "__main__":
    main()
