"""finale.py - the version for main against main: two engines, rounds in turn, one command each.

    python -B finale.py costruisci --commit HASH         builds it into bin/nuovo and runs its checks on the card
    python -B finale.py confronta [--quant gyro,iq3] [--bracci oggi,nuovo,nuovo:LINK=0] [--giri 5] [--testi prosa,code]
                                  [--minuti 15] [--nome finale] [--chat]   (--chat: the app's temperature 1)
    python -B finale.py traccia [--quant gyro] [--bracci prova:COPY=0,prova]    rounds by size while the answer copies a file
    python -B finale.py voci                             every number of the engine's, by arm and text
    python -B finale.py leggi                            the tables again: each arm against the first

Run in the folder that holds sorgenti-mantissa and misura_qwen.py, after prova_notte.py was there once.  bin/main/mantissa.exe is
main as built on the evening of 26 December; nothing is installed."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path.cwd()
sys.path.insert(0, str(HERE))
SRC, OUT, BIN = HERE / "sorgenti-mantissa", HERE / "misure", HERE / "bin"
BRANCH = "claude/project-thread-qu6f41"
CHECKS = {"nuovo": ("head2_parity", "gyro_experts_parity", "dense_tc_parity"), "prova": ("sampler_parity",)}
T0 = time.time()


def git(*args):
    return subprocess.run(["git", "-C", str(SRC), *args], check=True, capture_output=True, text=True).stdout.strip()


def costruisci(a):
    steps = (SRC / "costruisci-misure.bat").read_text(encoding="utf-8")
    if steps.count("--target mantissa ") != 2 or "-DSTRATA_BUILD_TESTS=OFF" not in steps:
        sys.exit("costruisci-misure.bat doesn't build the engine alone, as expected")
    steps = steps.replace("-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_BUILD_TESTS=ON")   # (the checks; only more programs)
    git("fetch", "-q", "origin", f"+{BRANCH}:refs/remotes/origin/{BRANCH}")
    git("checkout", "-q", "--force", "--detach", a.commit)
    mine = SRC / "costruisci-finale.bat"
    mine.write_text(steps.replace("--target mantissa ", f"--target mantissa {' '.join(CHECKS[a.dove])} "), encoding="utf-8")
    try:
        if subprocess.run(["cmd", "/c", str(mine)], cwd=SRC).returncode:
            sys.exit("the build stopped")
    finally:
        mine.unlink(missing_ok=True)
    to = BIN / a.dove
    to.mkdir(parents=True, exist_ok=True)
    for n in ("mantissa", *CHECKS[a.dove]):
        shutil.copy2(next(p for p in (SRC / "build").rglob(n + ".exe") if p.is_file()), to / (n + ".exe"))
    (to / "commit.txt").write_text(git("rev-parse", "HEAD") + "\n", encoding="utf-8")
    print(f"ready in {to}: {git('rev-parse', '--short', 'HEAD')}, {time.time() - T0:.0f} s", flush=True)
    for n in CHECKS[a.dove]:
        r = subprocess.run([str(to / (n + ".exe"))], cwd=SRC, capture_output=True, text=True, errors="replace")
        lines = r.stdout.splitlines()
        print("\n".join([f"## {n}: exit {r.returncode}", *(x for x in lines if "FAIL" in x or "drawn drafts" in x), *lines[-1:], *r.stderr.splitlines()[-3:]]), flush=True)


def arms_of(text, ext):
    """oggi: bin/main; nuovo, prova: the folders of that name, with MANTISSA_X=1 for nuovo:X=1+..."""
    arms = []
    for w in text.split(","):
        which, _, env = w.partition(":")
        env = {f"MANTISSA_{k}": v for k, v in (x.split("=", 1) for x in env.split("+") if x)}
        arms.append((w.replace(":", "-").replace("=", ""), BIN / {"oggi": "main"}.get(which, which) / f"mantissa{ext}", env))
    return arms


def traccia(a):
    import copy
    import misura_qwen as m
    a.out, a.src, a.bin, a.pause = OUT, SRC, BIN, 3
    m.free_gpu()
    for q in a.quant.split(","):
        s = m.Setup((HERE / f"{q}.json").resolve(), SRC)
        ids = m.prompts_of(s, OUT)
        if "modifica" not in ids:                        # (a file to write again with one word changed)
            f = (SRC / "tools" / "check_pdl.py").read_text(encoding="utf-8")
            ids["modifica"] = s.encode("```python\n" + f + "\n```\n\nRiscrivi il file per intero, uguale, con la variabile `name` "
                                       "chiamata `nome` dappertutto. Solo il codice.")
            (OUT / f"prompts-{s.name}.json").write_text(json.dumps(ids), encoding="utf-8")
        plan = [(f"{q}-{n}", s, exe, True, {"MANTISSA_WINDOW_TRACE": "1", **env}, f"{s.name}-mtp") for n, exe, env in arms_of(a.bracci, m.EXT)]
        rows = m.campaign(copy.copy(a), plan, f"traccia-{q}", ["modifica"], a.giri, 1500)
        for arm in dict.fromkeys(r["arm"] for r in rows):
            mine = [r for r in rows if r["arm"] == arm]
            print(f"\n## {arm}: {[r['gen_tps'] for r in mine]} token/s, {[r['gen_n'] for r in mine]} token, draft {[r.get('draft_ms') for r in mine]} ms\n"
                  "| copia | T | giri | ms | accettati |\n|---|---|---|---|---|")
            by = {}
            for r in mine:
                for _, t, kept, ms, sfx, _ in r.get("windows") or ():
                    by.setdefault((sfx, t), []).append((ms, kept))
            for (sfx, t), v in sorted(by.items()):
                ms = sorted(x for x, _ in v)
                print(f"| {'si' if sfx else 'no'} | {t} | {len(v)} | {ms[len(ms) // 2]:.1f} | {sum(k for _, k in v) / len(v):.2f} |")


def confronta(a):
    import copy
    import misura_qwen as m
    a.out, a.src, a.bin, a.pause = OUT, SRC, BIN, 3
    m.free_gpu()
    setups = {q: m.Setup((HERE / f"{q}.json").resolve(), SRC) for q in a.quant.split(",")}
    arms = arms_of(a.bracci, m.EXT)
    if a.chat:
        m.q4.Engine.ask.__defaults__ = ("temperature=1 top_p=0.95 top_k=20",)
    texts = a.testi.split(",")
    for giro in range(1, a.giri + 1):
        for q, s in setups.items():
            if a.minuti - (time.time() - T0) / 60 < len(arms) * (0.2 + 0.12 * len(texts)):
                print("time is up", flush=True)
                return leggi(a)
            plan = [(f"{q}-{n}", s, exe, True, env, f"{s.name}-mtp") for n, exe, env in arms]
            m.campaign(copy.copy(a), plan, f"{a.nome}-{q}", texts, giro, a.gen)
    leggi(a)


def same(x, y):
    return next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))


def leggi(a):
    for f in sorted(OUT.glob("finale*.jsonl")):
        rows = [r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if r["round"] > 0]
        print(f"\n## {f.stem}\n| Testo | Braccio | giri | token/s | ms a giro | giro per giro, ms % | % media | righe | parole a giro | bozza ms | attesa ms | esperti in VRAM % | CPU ms | W | MHz | lettura ms "
              "| prima parola uguale fino a |\n" + "|---" * 17 + "|")
        arms = list(dict.fromkeys(r["arm"] for r in sorted(rows, key=lambda r: r["round"])))
        arms.sort(key=lambda x: (not x.endswith("-oggi"), not x.endswith("0"), x))
        for text in dict.fromkeys(r["prompt"] for r in rows):
            by = {x: {r["round"]: r for r in rows if r["prompt"] == text and r["arm"] == x} for x in arms}
            first = by[arms[0]]
            for x in arms:
                both = sorted(first.keys() & by[x].keys())
                if not both:
                    continue
                mean = lambda k: sum(by[x][i].get(k) or 0 for i in both) / len(both)
                d = [100 * (by[x][i]["ms_round"] / first[i]["ms_round"] - 1) for i in both]
                # (the first arm against itself: a round and the next one)
                eq = [same(first[i]["ids"], first[j]["ids"]) for i, j in zip(both, both[1:])] if x == arms[0] else \
                     [same(first[i]["ids"], by[x][i]["ids"]) for i in both]
                print(f"| {text} | {x} | {len(both)} | {mean('gen_tps'):.1f} | {mean('ms_round'):.2f} | "
                      + " ".join(f"{v:+.1f}" for v in d) + f" | {sum(d) / len(d):+.1f} | {mean('avg_t'):.2f} | {mean('tokens_round'):.3f} | {mean('draft_ms'):.2f} | {mean('wait_ms'):.2f} | {mean('vram_pct'):.1f} | {mean('cpu_ms'):.2f} | {mean('watt'):.0f} | "
                      f"{mean('sm_mhz'):.0f} | {mean('prompt_ms'):.0f} | {eq} |")


def voci(a):
    """Every number the engine gives, its mean by arm and text."""
    for f in sorted(OUT.glob("finale*.jsonl")):
        rows = [r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if r["round"] > 0]
        for key in dict.fromkeys((r["prompt"], r["arm"]) for r in rows):
            mine = [r for r in rows if (r["prompt"], r["arm"]) == key]
            names = [k for k, v in mine[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            print(f"{f.stem} {key[0]} {key[1]}: " + ", ".join(f"{k} {sum(r.get(k) or 0 for r in mine) / len(mine):.3g}" for k in names))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("che", choices=("costruisci", "confronta", "traccia", "leggi", "voci"))
    p.add_argument("--commit")
    p.add_argument("--dove", default="nuovo")
    p.add_argument("--quant", default="gyro,iq3")
    p.add_argument("--giri", type=int, default=5)
    p.add_argument("--testi", default="prosa,code")
    p.add_argument("--minuti", type=float, default=15)
    p.add_argument("--bracci", default="oggi,nuovo,nuovo:LINK=0")
    p.add_argument("--nome", default="finale")
    p.add_argument("--gen", type=int, default=500)
    p.add_argument("--chat", action="store_true")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"costruisci": costruisci, "confronta": confronta, "traccia": traccia, "voci": voci, "leggi": leggi}[a.che](a)


if __name__ == "__main__":
    main()
