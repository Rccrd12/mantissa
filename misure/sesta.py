"""The sixth draft's half hour (27 December, 17:00-17:30): one build, then the same scores, the memory that grows, the speed at the app's
context, one after the other with no pause between.  Everything goes to misure/sesta.txt as well.  Run from qwen-serata:
    python -B sesta.py COMMIT [--da N]    (--da: from step N on)"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path.cwd()
commit = sys.argv[1]
start = int(sys.argv[sys.argv.index("--da") + 1]) if "--da" in sys.argv else 1
FIXED = "PREFILL_CPU=0+LINK=0@adapt-swaps=0"
STEPS = [
    ("costruzione e prove", ["costruisci", "--commit", commit, "--dove", "pulito"]),
    ("stessi punteggi, Gyro e IQ3", ["rumore", "--giri", "1", "--quant", "gyro,iq3", "--bracci", f"nuovo:{FIXED},pulito:{FIXED}"]),
    ("memoria che cresce", ["cresce", "--quant", "gyro", "--registro", "--gen", "400", "--bracci", "pulito:KV_GROW=0,pulito"]),
    ("velocita' a 128K", ["confronta", "--nome", "sesta", "--contesto", "131072", "--quant", "gyro", "--giri", "4", "--testi", "prosa,code,chat",
                          "--bracci", "nuovo,pulito", "--minuti", "9"]),
    ("velocita' a 128K, IQ3", ["confronta", "--nome", "sesta", "--contesto", "131072", "--quant", "iq3", "--giri", "3", "--testi", "prosa,code",
                               "--bracci", "nuovo,pulito", "--minuti", "5"]),
]
t0 = time.time()
with open(HERE / "misure" / "sesta.txt", "a", encoding="utf-8") as out:
    def say(x):
        print(x, flush=True)
        out.write(x + "\n")
        out.flush()
    say(f"\n# {time.strftime('%H:%M:%S')} commit {commit}")
    for i, (what, args) in enumerate(STEPS, 1):
        if i < start:
            continue
        say(f"\n### {i}. {what}: {time.strftime('%H:%M:%S')}")
        p = subprocess.Popen([sys.executable, "-B", "finale.py", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            say(line.rstrip("\n"))
        if p.wait():
            say(f"### {i} stopped: exit {p.returncode}")
            if i == 1:
                break
    say(f"\n# {time.strftime('%H:%M:%S')}, {(time.time() - t0) / 60:.1f} minutes")
