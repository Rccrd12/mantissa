"""draft_modes_warm.py's tables again on a finished run, twice: every answer, then with each engine start's first
measured answer set apart (what a fresh start leaves cold lands there).  Usage: draft_rescore.py OUT [OUT ...].
draft_rescore.py --merge OUT OUT [...]: the paired verdict on the kept cycles of several runs of the same build together
(each run's cycles numbered after the last one's), for extra cycles added to a run as the noise rule asks."""
import json
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draft_modes_warm as d   # noqa: E402


def first_of(meta: dict, cyc: int) -> str:
    names = meta["prompts"]
    k = cyc % len(names) if meta.get("settle") else 0
    return (names[k:] + names[:k])[0]


def tables(res: dict, names: list, arms: list, trace: Path | None) -> None:
    print("arm      prompt   median tok/s (runs)")
    for key, rs in res.items():
        v = [r["tps"] for r in rs if r.get("tps")]
        print(f"{key:24} {statistics.median(v):7.1f} ({', '.join(f'{x:.1f}' for x in v)})" if v else f"{key:24} -")
    if trace is not None:
        d.cost_table(trace, names, arms)
    d.verdict(res, names, trace)


def kept(out: Path) -> tuple:
    """A run's meta and results, its warm-up cycle left out."""
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    if meta.get("warmup") or (out / "trace" / "warmup").exists():
        res = {k: [r for r in v if r["cycle"] > 0] for k, v in res.items()}
    return meta, res


def merge(outs: list) -> None:
    both, names, base = {}, None, 0
    for out in outs:
        meta, res = kept(out)
        names = [n for n in meta["prompts"] if names is None or n in names]
        top = 0
        for key, rs in res.items():
            for r in rs:
                both.setdefault(key, []).append({**r, "cycle": r["cycle"] + base, "run": out.name})
                top = max(top, r["cycle"])
        print(f"{out.name}: cycles {', '.join(str(c + base) for c in sorted({r['cycle'] for rs in res.values() for r in rs}))}")
        base += top
    cand = next((c for c in ("accept", "rate") if any(k.startswith(c + "|") for k in both)), None)
    for n in list(names):   # (a prompt left out of an extra run keeps the cycles it has)
        if not all(f"{arm}|{n}" in both for arm in (cand, "df", "mtp3p")):
            names.remove(n)
    d.paired_verdict(both, names, cand)


def main() -> None:
    if sys.argv[1:2] == ["--merge"]:
        merge(list(map(Path, sys.argv[2:])))
        return
    for out in map(Path, sys.argv[1:]):
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        res = json.loads((out / "results.json").read_text(encoding="utf-8"))
        # (a --warmup run keeps cycle 0 in results.json: left out here as the bench's tables leave it out; a run from
        # before meta["warmup"] is recognised by its trace/warmup folder)
        if meta.get("warmup") or (out / "trace" / "warmup").exists():
            res = {k: [r for r in v if r["cycle"] > 0] for k, v in res.items()}
        names, arms = meta["prompts"], list(meta["arms"])
        trace = out / "trace" if (out / "trace").exists() else None
        for key, rs in res.items():   # (a run before --settle: its order fixed, the first prompt first every time)
            for r in rs:
                if "first" not in r:
                    r["first"] = key.split("|")[1] == first_of(meta, r["cycle"])
        c0 = 1 if meta.get("warmup") or (out / "trace" / "warmup").exists() else 0
        firsts = sorted({first_of(meta, c) for c in range(c0, meta.get("cycles", 1))})
        print(f"\n===== {out.name}: every answer (first after each start: {', '.join(firsts)}) =====")
        tables(res, names, arms, trace)
        rest = {k: [r for r in v if not r["first"]] for k, v in res.items()}
        print(f"\n===== {out.name}: each start's first answer set apart =====")
        with tempfile.TemporaryDirectory() as tmp:
            t2 = None
            if trace is not None:
                t2 = Path(tmp)
                for key, rs in res.items():
                    arm, name = key.split("|")
                    for r in rs:
                        f = trace / f"{arm}-{r['cycle']}-{name}.txt"
                        if not r["first"] and f.exists():
                            shutil.copy(f, t2 / f.name)
            tables(rest, names, arms, t2)
        print(f"\n{out.name}: the first answers alone, tok/s against the arm's median without them")
        for key, rs in res.items():
            v = [r["tps"] for r in rs if not r["first"] and r.get("tps")]
            m = statistics.median(v) if v else None
            for r in rs:
                if r["first"] and r.get("tps"):
                    print(f"  {key:24} c{r['cycle']} {r['tps']:7.1f}" + (f"  {r['tps'] / m - 1:+6.1%}" if m else ""))


if __name__ == "__main__":
    main()
