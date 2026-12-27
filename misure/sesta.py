"""The sixth draft's half hour (27 December, from 17:00): the release branch's engine (bozza6) and the one with this work on top (pulito),
against the one before (nuovo): two builds, then the same scores, the speed at the app's context, the memory that grows, with no pause
between.  Everything goes to misure/sesta.txt as well.  Run from qwen-serata:
    python -B sesta.py RELEASE_COMMIT COMMIT [--da N]    (--da: from step N on)"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path.cwd()
release, commit = sys.argv[1:3]
start = int(sys.argv[sys.argv.index("--da") + 1]) if "--da" in sys.argv else 1
FIXED = "PREFILL_CPU=0+LINK=0@adapt-swaps=0"
APP = ["--nome", "sesta", "--contesto", "131072", "--bracci", "nuovo,bozza6,pulito"]
STEPS = [
    ("costruzione e prove, la release", ["costruisci", "--commit", release, "--dove", "bozza6"]),
    ("costruzione e prove, con questo lavoro", ["costruisci", "--commit", commit, "--dove", "pulito"]),
    ("stessi punteggi, Gyro", ["rumore", "--giri", "1", "--quant", "gyro", "--bracci", f"nuovo:{FIXED},bozza6:{FIXED},pulito:{FIXED}"]),
    ("gli stessi letti tutti insieme, come un messaggio lungo", ["rumore", "--giri", "1", "--quant", "gyro", "--bracci", ",".join(f"{x}:{FIXED}+prefill-until=1000000" for x in ("nuovo", "bozza6", "pulito"))]),
    ("velocita' a 128K, Gyro", ["confronta", *APP, "--quant", "gyro", "--giri", "3", "--testi", "prosa,code,long", "--minuti", "8"]),
    ("memoria che cresce", ["cresce", "--quant", "gyro", "--registro", "--gen", "400", "--bracci", "pulito:KV_GROW=0,pulito"]),
    ("stessi punteggi, IQ3", ["rumore", "--giri", "1", "--quant", "iq3", "--bracci", f"nuovo:{FIXED},bozza6:{FIXED},pulito:{FIXED}"]),
    ("velocita' a 128K, IQ3", ["confronta", *APP, "--quant", "iq3", "--giri", "2", "--testi", "prosa,code", "--minuti", "5"]),
]
t0 = time.time()
with open(HERE / "misure" / "sesta.txt", "a", encoding="utf-8") as out:
    def say(x):
        print(x, flush=True)
        out.write(x + "\n")
        out.flush()
    say(f"\n# {time.strftime('%H:%M:%S')} release {release}, commit {commit}")
    for i, (what, args) in enumerate(STEPS, 1):
        if i < start:
            continue
        say(f"\n### {i}. {what}: {time.strftime('%H:%M:%S')}")
        p = subprocess.Popen([sys.executable, "-B", "finale.py", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            say(line.rstrip("\n"))
        if p.wait():
            say(f"### {i} stopped: exit {p.returncode}")
            if i <= 2:
                break
    say(f"\n# {time.strftime('%H:%M:%S')}, {(time.time() - t0) / 60:.1f} minutes")
