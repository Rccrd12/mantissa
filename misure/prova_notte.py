"""prova_notte.py - the engine of this branch and the measuring programs, for the nights of trials on one laptop.

    python -B prova_notte.py [--solo-motore]

Run in the folder that holds sorgenti-mantissa (a clone made for these measurements) and misura_qwen.py.  Checks out the branch
there, builds with the batch file costruisci.py left, and copies to bin/notte: main/mantissa.exe, tq_banco.exe, cpu_esperti.exe.
Nothing is installed.  Then misura_qwen.py's `potenza` takes settings as arms, in the order given:

    --arms oggi,CPU_REST=7,CPU_REST=7+POOL_PIN=3     (MANTISSA_CPU_REST=7, MANTISSA_POOL_PIN=3 ...)

and says how late an ordinary thread wakes meanwhile (sveglia.py)."""
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path.cwd()
SRC = HERE / "sorgenti-mantissa"
BRANCH = "claude/project-thread-qu6f41"
MARK = "# ---- misure (not part of the engine) ----"
MISURA = [
    ("        for name, workers, env in POWER:\n"
     "            if name not in (a.arms.split(\",\") if a.arms else [x[0] for x in POWER[:6]]):\n"
     "                continue\n",
     "        for name, workers, env in arms_of(a.arms):\n"),
    ("def potenza(a):\n",
     "def arms_of(text):\n"
     "    known, out = {x[0]: x for x in POWER}, []\n"
     "    for w in text.split(\",\") if text else list(known)[:6]:\n"
     "        if \"=\" not in w:\n"
     "            out.append(known[w])\n"
     "            continue\n"
     "        kv = [x.split(\"=\", 1) for x in w.split(\"+\")]\n"
     "        out.append((\"+\".join(k + v for k, v in kv), None, {f\"MANTISSA_{k}\": v for k, v in kv}))\n"
     "    return out\n\n\n"
     "def potenza(a):\n"),
    ("        self.got, self.end, self.cpu = [], threading.Event(), cpu_times()\n",
     "        self.got, self.end, self.cpu = [], threading.Event(), cpu_times()\n"
     "        self.wake = subprocess.Popen([sys.executable, \"-B\", str(Path(__file__).resolve().parent / \"sveglia.py\")],\n"
     "                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)\n"),
    ("        a, b = self.cpu, cpu_times()\n",
     "        a, b = self.cpu, cpu_times()\n"
     "        wake = json.loads(self.wake.communicate(timeout=10)[0] or \"{}\")\n"),
    ("\"limit_w\": mid(5), \"cpu_pct\": busy}", "\"limit_w\": mid(5), \"cpu_pct\": busy, **wake}"),
    ("memoria MHz | processore occupato |\", \"|---\" * 11 + \"|\"]",
     "memoria MHz | sveglia p99 ms | sveglia peggiore ms | processore occupato |\", \"|---\" * 13 + \"|\"]"),
    ("                (\"mem_mhz\", 0), (\"cpu_pct\", 0))) + \"% |\")",
     "                (\"mem_mhz\", 0), (\"wake_p99\", 1), (\"wake_max\", 1), (\"cpu_pct\", 0))) + \"% |\")"),
]


def edited(path, edits):
    raw = path.read_bytes().decode("utf-8")
    text = raw.replace("\r\n", "\n")
    for old, new in edits:
        if text.count(old) != 1:
            sys.exit(f"{path.name}: this text is there {text.count(old)} times, not once: {old[:60]!r}. Nothing changed.")
        text = text.replace(old, new)
    return (text.replace("\n", "\r\n") if "\r\n" in raw else text).encode("utf-8")


def git(*args):
    return subprocess.run(["git", "-C", str(SRC), *args], check=True, capture_output=True, text=True).stdout.strip()


def main():
    t0 = time.time()
    bat = SRC / "costruisci-misure.bat"                 # (what costruisci.py ran last: the engine alone)
    steps = bat.read_text(encoding="utf-8")
    if steps.count("--target mantissa ") != 2:
        sys.exit(f"{bat.name} doesn't build the engine alone, as expected:\n{steps}")
    extra = (SRC / "CMakeLists.txt").read_text(encoding="utf-8")
    extra = extra[extra.index(MARK):] if MARK in extra else ""
    other = [x for x in git("status", "--porcelain", "--untracked-files=no").splitlines() if not x.endswith("CMakeLists.txt")]
    if other:
        sys.exit("sorgenti-mantissa holds changes that are not from here, left alone:\n" + "\n".join(other))
    git("fetch", "-q", "origin", f"+{BRANCH}:refs/remotes/origin/{BRANCH}")
    git("checkout", "-q", "--force", "--detach", f"origin/{BRANCH}")
    if extra:
        with open(SRC / "CMakeLists.txt", "a", encoding="utf-8") as f:
            f.write("\n" + extra)
    m = HERE / "misura_qwen.py"
    if "def arms_of" not in m.read_text(encoding="utf-8"):
        m.write_bytes(edited(m, MISURA))
    shutil.copyfile(SRC / "misure" / "sveglia.py", HERE / "sveglia.py")
    names = ["mantissa"] if "--solo-motore" in sys.argv else ["mantissa", "tq_banco", *(["cpu_esperti"] if extra else [])]
    mine = SRC / "costruisci-notte.bat"
    mine.write_text(steps.replace("--target mantissa ", f"--target {' '.join(names)} "), encoding="utf-8")
    try:
        if subprocess.run(["cmd", "/c", str(mine)], cwd=SRC).returncode:
            sys.exit("the build stopped")
    finally:
        mine.unlink(missing_ok=True)
    to = HERE / "bin" / "notte"
    (to / "main").mkdir(parents=True, exist_ok=True)
    for n in names:
        found = [p for p in (SRC / "build").rglob(n + ".exe") if p.is_file()]
        shutil.copy2(found[0], (to / "main" if n == "mantissa" else to) / (n + ".exe"))
    shutil.copy2(HERE / "bin" / "costruito.json", to / "costruito.json")
    if b"MANTISSA_CPU_REST" not in (to / "main" / "mantissa.exe").read_bytes():
        sys.exit("the engine is not this branch's")
    print(f"ready in {to}: {git('rev-parse', '--short', 'HEAD')}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
