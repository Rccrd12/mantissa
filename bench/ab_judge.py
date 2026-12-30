#!/usr/bin/env python3
"""bench/ab_judge.py - is a speed change a real gain, or the PC's own noise?  Reads runs already made; starts nothing.

    python bench/ab_judge.py runs.jsonl --base main --new pr272 --goal modifica,documento
    python bench/ab_judge.py a1.json b1.json a2.json b2.json ...            (tools/ab_engine.py's files, A B A B)
    python bench/ab_judge.py ... --history gains.jsonl --name "PR 272"      an accepted gain is added to the history
    python bench/ab_judge.py --history gains.jsonl                          the gains accepted so far
    python bench/ab_judge.py --plan 4 [--noise 8.7]                         the pairs it takes to see a gain of 4%

runs.jsonl has a line for each answer: {"round": 1, "arm": "main", "prompt": "code", "gen_tps": 126.9, ...}.  A pair is
the two arms in one round; round 0 is a warm-up and is left out.  The arm that goes first must change from round to round.

The rule.  Of each measure only the change inside a pair counts, never the two averages: what slows the PC down slows both.
From the pairs come the middle change and the range it can have by chance (Wilcoxon's signed ranks, 5% on each side).
  gain        the goal's whole range is above zero, its middle is at least --min-gain, and nothing else got worse
  worse       the whole range of the goal is below zero, or of anything else below -max-loss
  no gain     the whole range of the goal is below --min-gain
  can't tell  anything else: more pairs are needed, and it says about how many
With 5 pairs, the fewest it takes, the goal passes only if every pair gains.  With more, a few small losses are allowed, at
the same 5% risk of taking noise for a gain.  Decide the number of pairs before starting: adding some after a look raises
that risk (5 pairs, then 10: 6.5%).  The goal is the average of its texts, so more texts mean less noise.
Something else that is not shown worse may still be: "at least" is the loss these pairs don't rule out.  With five or six
other texts one is called worse by chance alone in about one series of ten: look at its pairs, then run a new series.
It judges speed only, not whether the answers are still right (tools/ab_engine.py --compare, tools/kld_vs_llama.py).

The idea (pairs in turn, the rest protected, a history of accepted gains) is from gpu-lab's `perf check`
(https://github.com/Dyluhn/gpu-lab, Apache-2.0); no code is taken.  Its rule wants every pair to pass, with 1% for everything
else.  On an RTX 5070 Laptop one version moves by 4-9% from pair to pair, and that rule refuses even a gain of 15%."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

FEWEST = 5                                           # (with 4 pairs chance alone makes all of them gain once in 16)
RISK = 0.05
CODES = {"gain": 0, "no gain": 1, "worse": 1, "can't tell": 3}


def allowed(n: int) -> int:
    """How many of the pairs' averages, from the lowest, may be under the true change within RISK (-1: too few pairs)."""
    ways = [1]                                       # ways[s]: the subsets of the ranks 1..n whose sum is s
    for rank in range(1, n + 1):
        ways = [(ways[s] if s < len(ways) else 0) + (ways[s - rank] if s >= rank else 0) for s in range(len(ways) + rank)]
    k, seen = -1, 0
    while (seen + ways[k + 1]) / 2 ** n <= RISK:
        k += 1
        seen += ways[k]
    return k


def spread(changes: list[float]) -> tuple[float, float, float]:
    """(lowest, middle, highest) change, in %, from the pairs' log ratios (above zero: better)."""
    n = len(changes)
    avg = sorted((changes[i] + changes[j]) / 2 for i in range(n) for j in range(i, n))
    k = allowed(n)
    ends = (avg[k], avg[-1 - k]) if k >= 0 else (-math.inf, math.inf)
    return tuple(100 * math.expm1(x) if math.isfinite(x) else x for x in (ends[0], statistics.median(avg), ends[1]))


def pairs_for(gain_pct: float, noise_pct: float) -> int:
    """The pairs that show a true gain 4 times in 5, when the change of one pair moves by noise_pct (standard deviation)."""
    return max(FEWEST, math.ceil((2.487 * noise_pct / (100 * math.log1p(gain_pct / 100))) ** 2 / 0.955))


def lower_is_better(measure: str) -> bool:
    return measure.startswith("ms_") or measure.endswith(("_ms", "_s"))


def read_rounds(path: Path, base: str, new: str):
    """({round: {arm: {text: row}}}, notes) of a file with a line for each answer."""
    rounds, notes, twice = {}, [], 0
    for at, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        r = json.loads(line) if line.strip() else {}
        if r.get("arm") not in (base, new) or not r.get("round") or "prompt" not in r:
            continue
        mine = rounds.setdefault(r["round"], {}).setdefault(r["arm"], {})
        twice += r["prompt"] in mine
        mine[r["prompt"]] = {**r, "at": at}
    if twice:
        notes.append(f"{twice} answers are in the file twice: the last one counts")
    for arm in (base, new):
        if not any(arm in x for x in rounds.values()):
            raise SystemExit(f"{path}: no answers of the arm {arm!r}")
    return rounds, notes


def read_files(paths: list[Path]):
    """The same from tools/ab_engine.py's files, A B A B."""
    if len(paths) % 2:
        raise SystemExit("tools/ab_engine.py's files go in pairs: A B A B ...")
    rounds = {}
    for i, p in enumerate(paths):
        r = json.loads(p.read_text(encoding="utf-8"))
        mine = {}
        for k, a in enumerate(r["answers"], 1):
            mine[str(k)] = {"gen_tps": a.get("decode_tps")}
        for a in r.get("long") or []:
            mine[f"long{a['length']}"] = {"gen_tps": a.get("decode_tps"), "prompt_tps": a.get("prompt_tps")}
        rounds.setdefault(i // 2 + 1, {})["AB"[i % 2]] = mine
    return rounds, []


def changes(rounds: dict, base: str, new: str, texts: list[str], measure: str) -> list[float]:
    """For each pair, the average log ratio of new to base over the texts; a pair without one of them is left out."""
    out = []
    for _, r in sorted(rounds.items()):
        v = [(r.get(base, {}).get(t, {}).get(measure), r.get(new, {}).get(t, {}).get(measure)) for t in texts]
        if all(a and b and a > 0 and b > 0 for a, b in v):
            sign = -1 if lower_is_better(measure) else 1
            out.append(sign * statistics.mean(math.log(b / a) for a, b in v))
    return out


def judge(rounds: dict, base: str, new: str, goal: list[str], measure: str = "gen_tps", also: list[str] = (),
          min_gain: float = 1.0, max_loss: float = 1.0) -> dict:
    texts = list(dict.fromkeys(t for _, r in sorted(rounds.items()) for arm in r.values() for t in arm))
    goal = goal or texts
    if missing := [t for t in goal if t not in texts]:
        raise SystemExit(f"no answers to {', '.join(missing)}; there are {', '.join(texts)}")
    others = [t for t in texts if t not in goal]
    notes = []

    def row(what, ts, m, is_goal=False):
        c = changes(rounds, base, new, ts, m)
        low, mid, high = spread(c) if c else (-math.inf, 0.0, math.inf)
        return {"what": what, "measure": m, "pairs": len(c), "low": low, "mid": mid, "high": high, "goal": is_goal,
                "worse": high < (0 if is_goal else -max_loss), "changes": [round(100 * math.expm1(x), 1) for x in c],
                "noise": 100 * statistics.stdev(c) if len(c) > 1 else None}
    top = row(" + ".join(goal), goal, measure, True)
    rest = [row(t, [t], measure) for t in goal] if len(goal) > 1 else []
    if len(others) > 1:
        rest.append(row("the other texts together", others, measure))
    rest += [row(t, [t], measure) for t in others]
    rest += [x for m in also if (x := row("all texts", texts, m))["pairs"]]

    # a new version that stops half way must not pass on the rounds it finished
    lost = [n for n, r in sorted(rounds.items()) if base in r and any(not r.get(new, {}).get(t, {}).get(measure) for t in r[base])]
    if lost:
        notes.append(f"{new} has no speed for some text in round {', '.join(map(str, lost))}: did it stop?")
    first = [min((r["at"], arm) for arm in (base, new) for r in x[arm].values())[1] for x in rounds.values()
             if x.get(base) and x.get(new) and all("at" in r for arm in (base, new) for r in x[arm].values())]
    if len(first) >= FEWEST and min(first.count(base), first.count(new)) < len(first) // 3:
        notes.append(f"{base} went first in {first.count(base)} rounds of {len(first)}: a PC that warms up counts as a change")

    if bad := [x for x in [top, *rest] if x["worse"]]:
        verdict, why = "worse", "; ".join(f"{x['what']}, {x['measure']}: {x['mid']:+.1f}%" for x in bad)
    elif top["pairs"] < FEWEST:
        verdict, why = "can't tell", f"{top['pairs']} pairs, {FEWEST} are the fewest"
    elif top["high"] < min_gain:
        verdict, why = "no gain", f"at most {top['high']:+.1f}%"
    elif lost:
        verdict, why = "can't tell", "rounds are missing"
    elif top["low"] > 0 and top["mid"] >= min_gain:
        verdict, why = "gain", f"{top['mid']:+.1f}%, at least {top['low']:+.1f}%"
    else:
        aim = max(top["mid"], min_gain, 0.5)
        verdict, why = "can't tell", (f"from {top['low']:+.1f}% to {top['high']:+.1f}%; a true {aim:+.1f}% takes about "
                                      f"{pairs_for(aim, top['noise'])} pairs at this noise")
    return {"verdict": verdict, "why": why, "base": base, "new": new, "goal": top, "rest": rest, "notes": notes}


def show(j: dict) -> str:
    pct = lambda x: f"{round(x, 1) + 0.0:+.1f}%" if math.isfinite(x) else "-"
    g = j["goal"]
    out = [f"{j['new']} against {j['base']}, {g['pairs']} pairs", "",
           "| | measure | change | at least | at most | pair by pair, % |", "|---|---|---:|---:|---:|---|"]
    for x in [g, *j["rest"]]:
        out.append(f"| {'GOAL: ' if x['goal'] else ''}{x['what']} | {x['measure']} | {pct(x['mid'])} | {pct(x['low'])} | "
                   f"{pct(x['high'])} | {' '.join('%+.1f' % (c + 0.0) for c in x['changes'])} |")
    if g["noise"] is not None:
        out += ["", f"The goal's change moves by {g['noise']:.1f}% from pair to pair."]
    out += [f"Note: {n}." if not n.endswith("?") else f"Note: {n}" for n in j["notes"]]
    out += ["", f"{j['verdict'].upper()}: {j['why']}"]
    if j["verdict"] == "gain" and (risk := at_risk(j)):
        out.append(f"Not ruled out by these pairs: {risk['what']}, {risk['measure']}, down to {pct(risk['low'])}.")
    return "\n".join(out)


def at_risk(j: dict) -> dict | None:
    """The measure outside the goal that could have lost the most, if that is over 1%."""
    x = min((x for x in j["rest"] if x["what"] not in j["goal"]["what"].split(" + ")), key=lambda x: x["low"], default=None)
    return x if x and x["low"] < -1 else None


def add(history: Path, name: str, j: dict, sha: str, note: str) -> str:
    """One line for an accepted gain; the same runs are never counted twice."""
    old = [json.loads(x) for x in history.read_text(encoding="utf-8").splitlines() if x.strip()] if history.is_file() else []
    if any(x["runs_sha256"] == sha for x in old):
        return f"{history}: these runs are there already, nothing added"
    g, risk = j["goal"], at_risk(j)
    line = {"date": time.strftime("%Y-%m-%d"), "name": name, "base": j["base"], "new": j["new"], "goal": g["what"],
            "measure": g["measure"], "pairs": g["pairs"], "gain_pct": round(g["mid"], 1), "at_least_pct": round(g["low"], 1),
            "not_ruled_out": risk and {"what": risk["what"], "measure": risk["measure"],
                                       "pct": round(risk["low"], 1) if math.isfinite(risk["low"]) else None},
            "note": note, "runs_sha256": sha}
    with open(history, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return f"{history}: added, gain number {len(old) + 1}"


def show_history(history: Path) -> str:
    rows = [json.loads(x) for x in history.read_text(encoding="utf-8").splitlines() if x.strip()] if history.is_file() else []
    out = ["| Date | Change | Goal | Gain | At least | Pairs | Loss not ruled out | Note |", "|---|---|---|---:|---:|---:|---|---|"]
    for r in rows:
        k = r["not_ruled_out"]
        out.append(f"| {r['date']} | {r['name']} | {r['goal']}, {r['measure']} | {r['gain_pct']:+.1f}% | {r['at_least_pct']:+.1f}% | "
                   f"{r['pairs']} | {k['what'] + ', ' + k['measure'] + (' %+.1f%%' % k['pct'] if k['pct'] is not None else '') if k else ''} | {r['note']} |")
    return "\n".join(out) if rows else f"{history}: no gain accepted yet"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="*")
    ap.add_argument("--base", help="the arm of today's version")
    ap.add_argument("--new", help="the arm of the change")
    ap.add_argument("--goal", default="", help="the texts it should speed up, comma-separated (default: all)")
    ap.add_argument("--measure", default="gen_tps", help="the goal's measure (gen_tps, ms_round, prompt_ms, ...)")
    ap.add_argument("--also", default="prompt_ms,prompt_tps,ram_low_gb", help="other measures to protect, when the runs have them")
    ap.add_argument("--min-gain", type=float, default=1.0, help="the smallest gain worth having, %%")
    ap.add_argument("--max-loss", type=float, default=1.0, help="the loss allowed to everything else, %%")
    ap.add_argument("--history", type=Path)
    ap.add_argument("--name", help="the change's name in the history, e.g. 'PR 272'")
    ap.add_argument("--note", default="", help="for the history: model, quant, PC, commits")
    ap.add_argument("--plan", type=float, metavar="GAIN", help="the pairs it takes to see a gain of GAIN %%")
    ap.add_argument("--noise", type=float, default=8.7, help="--plan: how much the goal's change moves from pair to pair, %% "
                    "(tok/s on an RTX 5070 Laptop: 8.7 for one text, about 7 for the average of two)")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.plan:
        print(f"about {pairs_for(a.plan, a.noise)} pairs to see a true gain of {a.plan:g}% 4 times in 5")
        return 0
    if not a.runs:
        if not a.history:
            ap.error("give the runs, --history or --plan")
        print(show_history(a.history))
        return 0
    if a.history and not a.name:
        ap.error("--history needs --name")
    if a.runs[0].suffix == ".jsonl":
        if len(a.runs) > 1 or not a.base or not a.new:
            ap.error("one .jsonl file, with --base and --new")
        rounds, notes = read_rounds(a.runs[0], a.base, a.new)
    else:
        a.base, a.new = "A", "B"
        rounds, notes = read_files(a.runs)
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()]
    j = judge(rounds, a.base, a.new, split(a.goal), a.measure, [m for m in split(a.also) if m != a.measure], a.min_gain, a.max_loss)
    j["notes"] = notes + j["notes"]
    print(show(j))
    if a.history and j["verdict"] == "gain":
        sha = hashlib.sha256(b"".join(p.read_bytes() for p in a.runs)).hexdigest()
        print(add(a.history, a.name, j, sha, a.note))
    return CODES[j["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
