"""finale.py - the version for main against main: two engines, rounds in turn, one command each.

    python -B finale.py costruisci --commit HASH         builds it into bin/nuovo and runs its checks on the card
    python -B finale.py confronta [--quant gyro,iq3] [--giri 5] [--testi prosa,code] [--minuti 15] [--env LINK=0]
    python -B finale.py leggi                            the tables again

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
CHECKS = ("head2_parity", "gyro_experts_parity", "dense_tc_parity")
T0 = time.time()


def git(*args):
    return subprocess.run(["git", "-C", str(SRC), *args], check=True, capture_output=True, text=True).stdout.strip()


def costruisci(a):
    steps = (SRC / "costruisci-misure.bat").read_text(encoding="utf-8")
    if steps.count("--target mantissa ") != 2:
        sys.exit("costruisci-misure.bat doesn't build the engine alone, as expected")
    git("fetch", "-q", "origin", f"+{BRANCH}:refs/remotes/origin/{BRANCH}")
    git("checkout", "-q", "--force", "--detach", a.commit)
    mine = SRC / "costruisci-finale.bat"
    mine.write_text(steps.replace("--target mantissa ", f"--target mantissa {' '.join(CHECKS)} "), encoding="utf-8")
    try:
        if subprocess.run(["cmd", "/c", str(mine)], cwd=SRC).returncode:
            sys.exit("the build stopped")
    finally:
        mine.unlink(missing_ok=True)
    to = BIN / "nuovo"
    to.mkdir(parents=True, exist_ok=True)
    for n in ("mantissa", *CHECKS):
        shutil.copy2(next(p for p in (SRC / "build").rglob(n + ".exe") if p.is_file()), to / (n + ".exe"))
    (to / "commit.txt").write_text(git("rev-parse", "HEAD") + "\n", encoding="utf-8")
    print(f"ready in {to}: {git('rev-parse', '--short', 'HEAD')}, {time.time() - T0:.0f} s", flush=True)
    for n in CHECKS:
        r = subprocess.run([str(to / (n + ".exe"))], cwd=SRC, capture_output=True, text=True, errors="replace")
        lines = r.stdout.splitlines()
        print("\n".join([f"## {n}: exit {r.returncode}", *(x for x in lines if "FAIL" in x), *lines[-3:], *r.stderr.splitlines()[-3:]]), flush=True)


def tag(a):
    return "finale" + ("-" + "".join(c for c in a.env if c.isalnum()) if a.env else "")


def confronta(a):
    import copy
    import misura_qwen as m
    env = {f"MANTISSA_{k}": v for k, v in (x.split("=", 1) for x in a.env.split("+"))} if a.env else {}
    a.out, a.src, a.bin, a.pause = OUT, SRC, BIN, 3
    m.free_gpu()
    setups = {q: m.Setup((HERE / f"{q}.json").resolve(), SRC) for q in a.quant.split(",")}
    for giro in range(1, a.giri + 1):
        for q, s in setups.items():
            if a.minuti - (time.time() - T0) / 60 < 0.45 * (1 + a.testi.count(",")) + 0.5:
                print("time is up", flush=True)
                return leggi(a)
            plan = [(f"{q}-oggi", s, BIN / "main" / f"mantissa{m.EXT}", True, {}, f"{s.name}-mtp"),
                    (f"{q}-nuovo", s, BIN / "nuovo" / f"mantissa{m.EXT}", True, env, f"{s.name}-mtp")]
            b = copy.copy(a)
            m.campaign(b, plan, f"{tag(a)}-{q}", a.testi.split(","), giro, 500)
    leggi(a)


def same(x, y):
    return next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))


def leggi(a):
    for f in sorted(OUT.glob("finale*.jsonl")):
        rows = [r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if r["round"] > 0]
        print(f"\n## {f.stem}\n| Testo | giri | token/s oggi | nuovo | ms a giro oggi | nuovo | CPU ms | W | MHz | sveglia p99 | giro per giro, ms % "
              "| parole uguali: oggi con oggi | oggi con nuovo |\n" + "|---" * 13 + "|")
        for text in dict.fromkeys(r["prompt"] for r in rows):
            now, new = ({r["round"]: r for r in rows if r["prompt"] == text and r["arm"].endswith(x)} for x in ("-oggi", "-nuovo"))
            both = sorted(now.keys() & new.keys())
            if not both:
                continue
            mean = lambda d, k: sum(d[i].get(k) or 0 for i in both) / len(both)
            pair = lambda k, n=1: f"{mean(now, k):.{n}f} > {mean(new, k):.{n}f}"
            d = [100 * (new[i]["ms_round"] / now[i]["ms_round"] - 1) for i in both]
            own = [same(now[i]["ids"], now[j]["ids"]) for i, j in zip(both, both[1:])]
            print(f"| {text} | {len(both)} | {mean(now, 'gen_tps'):.1f} | {mean(new, 'gen_tps'):.1f} | {mean(now, 'ms_round'):.2f} | "
                  f"{mean(new, 'ms_round'):.2f} | {pair('cpu_ms', 2)} | {pair('watt', 0)} | {pair('sm_mhz', 0)} | {pair('wake_p99', 2)} | "
                  + " ".join(f"{x:+.1f}" for x in d) + f" | {own} | {[same(now[i]['ids'], new[i]['ids']) for i in both]} |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("che", choices=("costruisci", "confronta", "leggi"))
    p.add_argument("--commit")
    p.add_argument("--quant", default="gyro,iq3")
    p.add_argument("--giri", type=int, default=5)
    p.add_argument("--testi", default="prosa,code")
    p.add_argument("--minuti", type=float, default=15)
    p.add_argument("--env", default="")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"costruisci": costruisci, "confronta": confronta, "leggi": leggi}[a.che](a)


if __name__ == "__main__":
    main()
