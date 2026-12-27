"""turno.py - a turn of measurements on the laptop, one command: builds, picks Gyro's kernels, then tries many settings at once.

    python -B turno.py tutto [--minuti 43]             the turn, in order, no new run after that many minutes
    python -B turno.py prove --quant gyro --scelte CPU_REST=23+LINK=1,HEAD2=1,FETCH=6 [--minuti 20] [--compila]
                                                       two to four settings (one can be several together), 8 or 16 runs
    python -B turno.py leggi                           the tables again, from what is measured
    python -B turno.py conferma --quant gyro --arm CPU_REST=23+HEAD2=1 [--giri 5] [--minuti 10]
    python -B turno.py risposte --quant gyro --arm ...   the same greedy answers, today and with the arm

Run in the folder that holds sorgenti-mantissa and misura_qwen.py, after prova_notte.py is there.

An answer's speed changes by about 5% from one run to the next, so one run a setting says nothing about a 2% one.  Here
every run carries half of the settings: 16 runs, 8 settings, each on in 8 runs and off in the other 8, no setting's
effect mixed with another's or with a pair's (a 2^(8-4) design).  A setting whose trial run stops or writes nonsense is left
out, and a blank one takes its place: what that seems to do is noise."""
import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path.cwd()
OUT, BIN, SRC = HERE / "misure", HERE / "bin" / "notte", HERE / "sorgenti-mantissa"
TQ = {"condivisa-1": 1, "condivisa-2": 2, "condivisa-4": 4, "condivisa-8": 8, "condivisa-1-scambio": 11, "condivisa-4-scambio": 14}
T0 = time.time()


def say(text):
    line = f"[{(time.time() - T0) / 60:5.1f} min] {text}"
    print(line, flush=True)
    with open(OUT / "turno.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(args, log, seconds=900):
    with open(OUT / log, "a", encoding="utf-8") as f:
        try:
            return subprocess.run([str(x) for x in args], cwd=HERE, stdout=f, stderr=subprocess.STDOUT, timeout=seconds).returncode
        except subprocess.TimeoutExpired:
            say(f"nessuna risposta in {seconds} s, chiudo il motore di prova")
            if sys.platform == "win32":                  # (this folder's engine alone, never the installed one)
                subprocess.run(["powershell", "-NoProfile", "-Command", "Get-Process mantissa -ErrorAction SilentlyContinue | "
                                f"Where-Object {{ $_.Path -like '{BIN}*' }} | Stop-Process -Force"])
            return 0


def factors(quant):
    f = OUT / f"scelte-{quant}.json"
    if not f.is_file():
        own = "GFNI=1" if quant == "iq3" else f"TQ={best_tq()}"
        want = ["CPU_REST=23", "PDL=1", "HEAD2=1", "LINK=1+LINK_GBPS=21", "POOL_PIN=3", "POOL_QOS=eco", own, "FETCH=6"]
        f.write_text(json.dumps([x if works(quant, x) else f"NIENTE={i}" for i, x in enumerate(want)]), encoding="utf-8")
    return json.loads(f.read_text(encoding="utf-8"))


def works(quant, arm):
    """One short answer with the setting alone: it comes, and is not one word over and over."""
    if arm.startswith(("CPU_REST", "POOL_", "LINK")):   # (they change no number the model computes)
        return True
    name = f"funziona-{quant}"
    potenza(quant, arm, name, 1, gen=120, prompts="prosa")
    r = next((x for x in reversed(rows_of(name)) if x["arm"].endswith("-" + label(arm))), None)
    good = r is not None and len(r["ids"]) >= 60 and len(set(r["ids"])) > 0.3 * len(r["ids"])
    say(f"{quant} {arm}: {'funziona' if good else 'NON FUNZIONA, lasciata fuori'}. " + (r["text"][:220].replace(chr(10), " ") if r else ""))
    return good


def design(quant):
    f, runs = factors(quant), []
    for n in range(16):
        a, b, c, d = (n >> 0 & 1, n >> 1 & 1, n >> 2 & 1, n >> 3 & 1)
        runs.append((a, b, c, d, (b + c + d) % 2, (a + c + d) % 2, (a + b + c) % 2, (a + b + d) % 2))
    random.Random(27).shuffle(runs)
    return [("+".join(x for x, on in zip(f, r) if on) or "oggi", r) for r in runs]


def best_tq():
    rows = [json.loads(x) for x in (OUT / "tq_banco.jsonl").read_text(encoding="utf-8").splitlines() if x.startswith("{")]
    rows = [r for r in rows if r.get("tipo") == 144 and "variante" in r]
    cost = {}
    for name in [*TQ, "oggi"]:
        mine = [r for r in rows if r["variante"] == name]
        if mine and all(r["stessi_bit"] for r in mine):
            cost[name] = sum(r["us"] for r in mine)      # (gate+up and down, a prose layer, one with drafts, one of code)
    good = min((n for n in cost if n in TQ), key=cost.get)
    return TQ[good]


def potenza(quant, arm, name, rounds, gen=500, prompts="prosa,code"):
    bad = run([sys.executable, "-B", "misura_qwen.py", "potenza", "--bin", BIN, "--out", OUT, "--src", SRC, "--config", f"{quant}.json",
                "--arms", arm, "--name", name, "--rounds", rounds, "--gen", gen, "--prompts", prompts, "--pause", 3], f"{name}.txt", 100 + 60 * rounds * (arm.count(",") + 1))
    if bad:                                              # (a run whose engine stops is only left out; this is the program itself)
        tail = (OUT / f"{name}.txt").read_text(encoding="utf-8", errors="replace").splitlines()[-6:]
        sys.exit("\n".join([f"misura_qwen.py stopped ({arm})", *tail]))


def rows_of(name):
    f = OUT / f"{name}.jsonl"
    return [r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if r["round"] > 0] if f.is_file() else []


def label(arm):
    return "+".join("".join(x.split("=", 1)) for x in arm.split("+"))


def solve(m, v):
    n = len(v)
    m = [r[:] + [x] for r, x in zip(m, v)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(m[k][i]))
        m[i], m[p] = m[p], m[i]
        for k in range(n):
            if k != i:
                q = m[k][i] / m[i][i]
                m[k] = [x - q * y for x, y in zip(m[k], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit(rows, y, xs):
    """Least squares; the coefficients and their standard errors."""
    k = len(xs[0]) if xs else 0
    if len(rows) <= k + 1:
        return None
    xx = [[sum(x[i] * x[j] for x in xs) for j in range(k)] for i in range(k)]
    b = solve(xx, [sum(x[i] * v for x, v in zip(xs, y)) for i in range(k)])
    s2 = sum((v - sum(p * q for p, q in zip(b, x))) ** 2 for x, v in zip(xs, y)) / (len(rows) - k)
    return b, [math.sqrt(s2 * solve(xx, [float(i == j) for j in range(k)])[i]) for i in range(k)]


def small_design(facs):
    """Two to four settings: 8 runs with every one on in 4 (four settings: half of the 16 cases, the other half after)."""
    k = len(facs)
    runs = [tuple(n >> i & 1 for i in range(4)) for n in range(16)]
    halves = [[r for r in runs if sum(r) % 2 == h] for h in (0, 1)]
    if k < 4:
        halves = [[r for r in runs if r[3] == h] for h in (0, 1)]
    for h, half in enumerate(halves):
        random.Random(h).shuffle(half)
    return [("+".join(x for x, on in zip(facs, r) if on) or "oggi", r[:k]) for r in halves[0] + halves[1]]


def table(title, rows, facs, runs):
    plan = {label(a): r for a, r in runs}
    rows = [(r, on) for r in rows for on in [plan.get(r["arm"].rsplit("-", 1)[-1])] if on is not None]
    print(f"\n## {title}: {len(rows)} misure. Effetto di ogni scelta, % (errore standard); negativo sui ms = piu' veloce")
    print("| Scelta | ms a giro, prosa | codice | token/s, prosa | codice | CPU ms, prosa | codice | GPU W, prosa | codice |\n" + "|---" * 9 + "|")
    cells = {}
    for key, cov in (("ms_round", True), ("gen_tps", False), ("cpu_ms", True), ("watt", False)):
        for text in ("prosa", "code"):
            got = [(r, on) for r, on in rows if r["prompt"] == text and r.get(key) and r.get("avg_t")]
            mean_t = sum(math.log(r["avg_t"]) for r, _ in got) / max(len(got), 1)
            cov = cov and len({r["avg_t"] for r, _ in got}) > 1
            xs = [[1.0, *map(float, on), *([math.log(r["avg_t"]) - mean_t] if cov else [])] for r, on in got]
            try:
                f = fit(got, [math.log(r[key]) for r, _ in got], xs)
            except ZeroDivisionError:              # (too few runs yet to tell the settings apart)
                f = None
            for i in range(len(facs)):
                cells[i, key, text] = f"{100 * (math.exp(f[0][i + 1]) - 1):+.1f} ({100 * f[1][i + 1]:.1f})" if f else "-"
    for i, fac in enumerate(facs):
        print(f"| {fac} | " + " | ".join(cells[i, k, t] for k in ("ms_round", "gen_tps", "cpu_ms", "watt") for t in ("prosa", "code")) + " |")
    print("\n| Misura | testo | tok/s | ms a giro | T | CPU ms | W | SM MHz | memoria | sveglia p99 | peggiore |\n" + "|---" * 11 + "|")
    for r, _ in rows:
        print(f"| {r['arm']} | {r['prompt']} | " + " | ".join(str(round(r[k], 2)) if r.get(k) is not None else "-" for k in (
            "gen_tps", "ms_round", "avg_t", "cpu_ms", "watt", "sm_mhz", "mem_mhz", "wake_p99", "wake_max")) + " |")


def leggi():
    for quant in ("gyro", "iq3"):
        rows = rows_of(f"fattori-{quant}")
        if rows:
            table(quant, rows, factors(quant), design(quant))
    for f in sorted(OUT.glob("prove-*.json")):
        facs = json.loads(f.read_text(encoding="utf-8"))
        table(f.stem, rows_of(f.stem), facs, small_design(facs))


def last_lines(name, *starts):
    for f in sorted(OUT.glob(f"{name}-*.log")):
        got = {}
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            for s in starts:
                if line.startswith(s):
                    got[s] = line
        for line in got.values():
            print(f"{f.stem}: {line}")


def head_stage():
    for r in rows_of("tappe-testa-gyro"):
        s = {**(r.get("stages_gdn") or {}), **(r.get("stages_qsa") or {})}
        if "head" in s:
            print(f"{r['arm']} {r['prompt']}: head {s['head']} ms, totale {r.get('stages_total')} ms a giro, T {r.get('avg_t')}")


def tutto(a):
    left = lambda: a.minuti - (time.time() - T0) / 60
    if not (BIN / "main" / "mantissa.exe").is_file() or a.compila:
        say("compilo")
        if run([sys.executable, "-B", "prova_notte.py"], "turno-compila.txt", 1500):
            say("la compilazione non e' riuscita: misure\\turno-compila.txt")
            sys.exit(1)
        say("compilato")
    if not (OUT / "tq_banco.jsonl").is_file():
        run([BIN / "tq_banco.exe"], "tq_banco.jsonl", 200)
    say(f"tq_banco: scelta TQ={best_tq()}")
    # what is counted, not timed: the guesses, and the words the two-pass head loses
    for q in ("gyro", "iq3"):
        potenza(q, "GUESS=1,HEAD2=2" if q == "gyro" else "GUESS=1", f"conta-{q}", 1)   # (the check of the head: one file, it takes 425 MB more)
        last_lines(f"conta-{q}", "mantissa guess before", "mantissa guess while", "mantissa head2")
        factors(q)
    potenza("gyro", "VERIFY_PROFILE=1,VERIFY_PROFILE=1+HEAD2=1", "tappe-testa-gyro", 1)
    head_stage()
    say("contatori letti, comincio le prove")
    for q in ("gyro", "iq3"):
        for n, (arm, _) in enumerate(design(q)):
            if left() < 1.2:
                say(f"tempo finito a {q}, prova {n} di 16")
                leggi()
                return
            potenza(q, arm, f"fattori-{q}", 1)
            for r in rows_of(f"fattori-{q}")[-2:]:
                say(f"{q} {n + 1}/16 {r['arm']} {r['prompt']}: {r['gen_tps'] or 0:.1f} tok/s, {r.get('ms_round')} ms a giro")
        last_lines(f"fattori-{q}", "mantissa anticipo", "mantissa link")
        leggi()


def compila(a):
    if a.compila:
        say("compilo")
        if run([sys.executable, "-B", "prova_notte.py", "--solo-motore"], "turno-compila.txt", 1500):
            say("la compilazione non e' riuscita: misure\\turno-compila.txt")
            sys.exit(1)
        say("compilato")


def prove(a):
    left = lambda: a.minuti - (time.time() - T0) / 60
    compila(a)
    want = a.scelte.split(",")
    facs = [x for x in want if all(works(a.quant, p) for p in ("+".join(q for q in x.split("+") if q.startswith(k)) for k in ("HEAD2", "FETCH", "PDL", "TQ", "GFNI")) if p)]
    if any("HEAD2=1" in x for x in facs) and not rows_of(f"testa-{a.quant}"):   # the words it loses, and its bits
        potenza(a.quant, "HEAD2=2", f"testa-{a.quant}", 1)
        last_lines(f"testa-{a.quant}", "mantissa head2")
    if not 2 <= len(facs) <= 4:
        sys.exit(f"prove: two to four settings, not {facs}")
    name = f"prove-{a.quant}-" + "-".join("".join(c for c in x if c.isalnum()) for x in facs)
    (OUT / f"{name}.json").write_text(json.dumps(facs), encoding="utf-8")
    runs = small_design(facs)
    for n in range(len(rows_of(name)) // 2, len(runs)):
        if left() < 1.2:
            break
        potenza(a.quant, runs[n][0], name, 1 if len(facs) == 4 else 1 + n // 8)   # (under four settings the second 8 repeat the first)
        for r in rows_of(name)[-2:]:
            say(f"{a.quant} {n + 1}/{len(runs)} {r['arm']} {r['prompt']}: {r['gen_tps'] or 0:.1f} tok/s, {r.get('ms_round')} ms a giro")
    last_lines(name, "mantissa anticipo", "mantissa link")
    table(name, rows_of(name), facs, runs)


def conferma(a):
    compila(a)
    name = f"conferma-{a.quant}-" + "".join(c if c.isalnum() else "_" for c in a.arm)
    for g in range(1, a.giri + 1):
        if a.minuti - (time.time() - T0) / 60 < 2.4:
            break
        potenza(a.quant, f"oggi,{a.arm}", name, g, prompts=a.testi)
    rows = rows_of(name)
    print("| Testo | giri | ms a giro oggi > scelta | tok/s | CPU ms | W | giro per giro, ms % |\n" + "|---" * 7 + "|")
    for text in a.testi.split(","):
        now = {r["round"]: r for r in rows if r["prompt"] == text and r["arm"].endswith("-oggi")}
        new = {r["round"]: r for r in rows if r["prompt"] == text and not r["arm"].endswith("-oggi")}
        both = sorted(now.keys() & new.keys())
        if not both:
            continue
        m = lambda d, k: sum(d[i][k] for i in both) / len(both)
        d = [100 * (new[i]["ms_round"] / now[i]["ms_round"] - 1) for i in both]
        print(f"| {text} | {len(both)} | " + " | ".join(f"{m(now, k):.2f} > {m(new, k):.2f}" for k in ("ms_round", "gen_tps", "cpu_ms", "watt"))
              + " | " + " ".join(f"{x:+.1f}" for x in d) + " |")


def risposte(a):
    name = f"risposte-{a.quant}-" + "".join(c if c.isalnum() else "_" for c in a.arm)
    potenza(a.quant, f"oggi,{a.arm}", name, 1, prompts=a.testi)
    rows = rows_of(name)
    for text in a.testi.split(","):
        r = [x for x in rows if x["prompt"] == text][:2]
        if len(r) == 2:
            n = next((i for i, (x, y) in enumerate(zip(r[0]["ids"], r[1]["ids"])) if x != y), min(len(x["ids"]) for x in r))
            print(f"{text}: uguali per {n} token su {len(r[0]['ids'])}")
            for x in r:
                print(f"--- {x['arm']}\n{x['text'][:1500]}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("che", choices=("tutto", "prove", "leggi", "conferma", "risposte"))
    p.add_argument("--minuti", type=float, default=43)
    p.add_argument("--compila", action="store_true")
    p.add_argument("--quant", default="gyro", choices=("gyro", "iq3", "q4"))
    p.add_argument("--arm")
    p.add_argument("--scelte", default="HEAD2=1,FETCH=6")
    p.add_argument("--giri", type=int, default=5)
    p.add_argument("--testi", default="prosa,code")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(exist_ok=True)
    {"tutto": lambda: tutto(a), "prove": lambda: prove(a), "leggi": leggi, "conferma": lambda: conferma(a), "risposte": lambda: risposte(a)}[a.che]()


if __name__ == "__main__":
    main()
