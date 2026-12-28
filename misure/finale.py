"""finale.py - the version for main against main: two engines, rounds in turn, one command each.

    python -B finale.py costruisci --commit HASH         builds it into bin/nuovo and runs its checks on the card
    python -B finale.py confronta [--quant gyro,iq3] [--bracci oggi,nuovo,nuovo:LINK=0] [--giri 5] [--testi prosa,code]
                                  [--minuti 15] [--nome finale] [--chat]   (--chat: the app's temperature 1)
    python -B finale.py traccia [--quant gyro] [--bracci prova:COPY=0,prova]    rounds by size while the answer copies a file
    python -B finale.py prove [--quant gyro]             the trials in bin/prova all at once: 16 runs, each trial on in 8 of them
    python -B finale.py banco                            Gyro's experts alone: other kernels against the engine's (bin/prova)
    python -B finale.py cache                            the engine's kernels with their weights in VRAM and in the card's L2 (bin/prova)
    python -B finale.py nsight [--quant gyro] [--bracci nuovo,prova]    a prose round kernel by kernel, and where the card stands still
    python -B finale.py attese [--quant gyro] [--bracci nuovo,prova]    those recordings again, no card: what the engine does while the
                                                         card stands still between two graphs
    python -B finale.py strada [--quant gyro] [--bracci nuovo,prova]    those recordings again, no card: how long each kernel holds the round up
    python -B finale.py risposte [--quant gyro] [--bracci oggi,oggi,nuovo]    the same text read word by word by each engine: how far the
                                                         chances of the next word are from the first's (oggi twice: its own spread)
    python -B finale.py rumore [--quant gyro] [--bracci oggi,oggi@prefill-until=0,oggi:DENSE_TC=0]    each engine reads the same words
                                                         twice: how far it is from itself, and from which word on
    python -B finale.py lingua [--quant gyro,iq3] [--bracci pulito] [--giri 6]    Italian answers at temperature 1: the foreign words in a thousand
    python -B finale.py cresce [--bracci prova:KV_GROW=0,prova] [--pieno]    the context's memory that grows, at the app's 128K
    python -B finale.py voci                             every number of the engine's, by arm and text
    python -B finale.py leggi                            the tables again: each arm against the first

Run in the folder that holds sorgenti-mantissa and misura_qwen.py, after prova_notte.py was there once.  bin/main/mantissa.exe is
main as built on the evening of 26 December; nothing is installed."""
import argparse
import ast
import json
import math
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

HERE = Path.cwd()
sys.path.insert(0, str(HERE))
SRC, OUT, BIN = HERE / "sorgenti-mantissa", HERE / "misure", HERE / "bin"
BRANCH = "claude/project-thread-qu6f41"
CHECKS = {"nuovo": ("head2_parity", "gyro_experts_parity", "dense_tc_parity"), "prova": ("sampler_parity", "resident_plan_parity", "head2_parity", "shared_short_parity", "dense_tc_parity", "fused_gr_q8_parity", "expert_cache_lend_test", "qsa_scores_multi_parity"),
          "pulito": ("sampler_parity", "resident_plan_parity", "head2_parity", "gyro_experts_parity", "dense_tc_parity", "fused_gr_q8_parity", "expert_cache_lend_test", "qsa_scores_multi_parity", "tq_native_test")}
CHECKS["bozza"] = CHECKS["nuovo"]   # (the 2.2.0 draft's engine, PR 241)
CHECKS["hc6"] = CHECKS["scambi"] = ("fused_gr_q8_parity", "sampler_parity", "expert_cache_lend_test", "resident_plan_parity")   # (28 December: ab0e4d78, 97331931)
EXTRA = {"prova": ("tq_banco", "cache_banco", "cpu_banco", "pdl_banco", "cache_sim"), "hc6": ("fused_gr_bench",)}
T0 = time.time()


def git(*args):
    return subprocess.run(["git", "-C", str(SRC), *args], check=True, capture_output=True, text=True).stdout.strip()


def costruisci(a):
    kind = next((k for k in CHECKS if a.dove.startswith(k)), "prova")   # (prova-prima, nuovo-2: other folders of the same kind)
    steps = (SRC / "costruisci-misure.bat").read_text(encoding="utf-8")
    if steps.count("--target mantissa ") != 2 or "-DSTRATA_BUILD_TESTS=OFF" not in steps:
        sys.exit("costruisci-misure.bat doesn't build the engine alone, as expected")
    steps = steps.replace("-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_BUILD_TESTS=ON")   # (the checks; only more programs)
    for branch in (BRANCH, *(["claude/project-thread-w0irea"] if kind == "bozza" else [])):
        git("fetch", "-q", "origin", f"+{branch}:refs/remotes/origin/{branch}")
    git("checkout", "-q", "--force", "--detach", a.commit)
    mine = SRC / "costruisci-finale.bat"
    mine.write_text(steps.replace("--target mantissa ", f"--target mantissa {' '.join(CHECKS[kind] + EXTRA.get(kind, ()))} "), encoding="utf-8")
    try:
        if subprocess.run(["cmd", "/c", str(mine)], cwd=SRC).returncode:
            sys.exit("the build stopped")
    finally:
        mine.unlink(missing_ok=True)
    to = BIN / a.dove
    to.mkdir(parents=True, exist_ok=True)
    for n in ("mantissa", *CHECKS[kind], *EXTRA.get(kind, ())):
        shutil.copy2(next(p for p in (SRC / "build").rglob(n + ".exe") if p.is_file()), to / (n + ".exe"))
    (to / "commit.txt").write_text(git("rev-parse", "HEAD") + "\n", encoding="utf-8")
    print(f"ready in {to}: {git('rev-parse', '--short', 'HEAD')}, {time.time() - T0:.0f} s", flush=True)
    for n in CHECKS[kind]:
        r = subprocess.run([str(to / (n + ".exe"))], cwd=SRC, env={**os.environ, "MANTISSA_PDL": "1"}, capture_output=True, text=True, errors="replace")
        lines = r.stdout.splitlines()
        print("\n".join([f"## {n}: exit {r.returncode}", *(x for x in lines if "FAIL" in x or "drawn drafts" in x), *lines[-1:], *r.stderr.splitlines()[-3:]]), flush=True)


def arms_of(text, ext):
    """oggi: bin/main; nuovo, prova: the folders of that name, with MANTISSA_X=1 for nuovo:X=1+...; nuovo@pool-workers=13:
    with that engine option too (with_options, confronta alone)"""
    arms = []
    for w in text.split(","):
        which, _, env = w.partition(":")
        env = {f"MANTISSA_{k}": v.replace("_", ",") for k, v in (x.split("=", 1) for x in env.split("+") if x)}   # (TIER=0.99_0.75_0.5)
        arms.append((w.replace(":", "-").replace("=", ""), BIN / {"oggi": "main"}.get(which, which).partition("@")[0] / f"mantissa{ext}", env))
    return arms


def traccia(a):
    import copy
    import misura_qwen as m
    a.out, a.src, a.bin, a.pause, a.fermo = OUT, SRC, BIN, 3, 0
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


class Spy:
    """A line a second on the PC while the engines run: the RAM left, the pages read back from the disk, the CPU's speed, and
    every 5 seconds the five programs with the most RAM.  Windows' own counters, by their English names."""

    COUNTERS = {"available MB": r"\Memory\Available MBytes", "pages in/s": r"\Memory\Pages Input/sec",
                "pages out/s": r"\Memory\Pages Output/sec", "standby MB": r"\Memory\Standby Cache Normal Priority Bytes",
                "modified MB": r"\Memory\Modified Page List Bytes",
                "CPU speed %": r"\Processor Information(_Total)\% Processor Performance",
                "CPU busy %": r"\Processor Information(_Total)\% Processor Time"}

    def __init__(self, path):
        import threading
        self.path, self.end = path, threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def __enter__(self):
        if os.name == "nt":
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.end.set()
        if self.thread.is_alive():
            self.thread.join(3)

    def run(self):
        import ctypes as c
        from ctypes import wintypes as w
        try:
            import psutil
        except ImportError:
            psutil = None

        class Value(c.Structure):   # PDH_FMT_COUNTERVALUE with its double
            _fields_ = [("status", w.DWORD), ("value", c.c_double)]
        pdh, query = c.WinDLL("pdh"), c.c_void_p()
        pdh.PdhOpenQueryW(None, c.c_size_t(0), c.byref(query))
        pdh.PdhAddEnglishCounterW.argtypes = [c.c_void_p, w.LPCWSTR, c.c_size_t, c.POINTER(c.c_void_p)]
        pdh.PdhGetFormattedCounterValue.argtypes = [c.c_void_p, w.DWORD, c.c_void_p, c.POINTER(Value)]
        pdh.PdhCollectQueryData.argtypes = pdh.PdhCloseQuery.argtypes = [c.c_void_p]
        have = {}
        for name, path in self.COUNTERS.items():
            h = c.c_void_p()
            if pdh.PdhAddEnglishCounterW(query, path, 0, c.byref(h)) & 0xFFFFFFFF == 0:
                have[name] = h
        pdh.PdhCollectQueryData(query)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write("time;" + ";".join(have) + ";programs\n")
            n = 0
            while not self.end.wait(1):
                pdh.PdhCollectQueryData(query)
                row = []
                for name, h in have.items():
                    v = Value()
                    ok = pdh.PdhGetFormattedCounterValue(h, 0x200 | 0x8000, None, c.byref(v)) & 0xFFFFFFFF == 0   # (double, over 100% too)
                    row.append(f"{v.value / (1048576 if name.split()[0] in ('standby', 'modified') else 1):.0f}" if ok else "")
                top = ""
                if psutil and n % 5 == 0:
                    size = {}
                    for x in psutil.process_iter(["name", "memory_info"]):
                        if x.info["memory_info"]:
                            size[x.info["name"]] = size.get(x.info["name"], 0) + x.info["memory_info"].rss
                    top = ", ".join(f"{k} {v >> 20}" for k, v in sorted(size.items(), key=lambda kv: -kv[1])[:5])
                f.write(time.strftime("%H:%M:%S;") + ";".join(row) + ";" + top + "\n")
                f.flush()
                n += 1
        pdh.PdhCloseQuery(query)


def confronta(a):
    if a.spia:
        with Spy(OUT / f"spia-{a.nome}.csv"):
            return confronta_(a)
    return confronta_(a)


def with_options(s, arm, a):
    """Setup `s` with the options an arm names after its "@": pool-workers=13, vram-reserve-mib=350; dflash2: that drafter
    (--dflash2 FOLDER) in place of the MTP."""
    import copy
    import misura_qwen as m
    t = copy.copy(s)
    for x in filter(None, arm.partition(":")[0].partition("@")[2].split("@")):
        k, _, v = x.partition("=")
        if k == "dflash2":
            if not (Path(a.dflash2) / "model.safetensors").is_file():
                sys.exit(f"--dflash2 {a.dflash2}: no model.safetensors")
            t.args = t.args + ["--dflash2", str(Path(a.dflash2).resolve())]
        else:
            t.args = m.q4.put(t.args, "--" + k, v)
    return t


def confronta_(a):
    import copy
    import misura_qwen as m
    a.out, a.src, a.bin, a.pause, a.fermo = OUT, SRC, BIN, 3, 0
    m.free_gpu()
    setups = {q: m.Setup((HERE / f"{q}.json").resolve(), SRC) for q in a.quant.split(",")}
    arms = arms_of(a.bracci, m.EXT)
    if "agente" in a.testi.split(","):   # (a coding agent's request: some 25,000 tokens of source, a short answer)
        for s in setups.values():
            ids = m.prompts_of(s, OUT)
            if "agente" not in ids:
                code = s.encode((SRC / "serve" / "server.py").read_text(encoding="utf-8")[:140000])[:25000]
                ids["agente"] = code + s.encode("\n\nWrite a function that returns the server's uptime and its number of open requests as JSON, "
                                                "in the style of the code above, and the test that checks it. Code only.")
                (OUT / f"prompts-{s.name}.json").write_text(json.dumps(ids), encoding="utf-8")
    if a.chat:
        m.q4.Engine.ask.__defaults__ = ("temperature=1 top_p=0.95 top_k=20",)
    if a.sveglia:   # (beside each answer: how late an ordinary thread wakes)
        plain = m.answer

        def answer(eng, ids, n):
            p = subprocess.Popen([sys.executable, str(HERE / "sveglia.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            try:
                r = plain(eng, ids, n)
            finally:
                said = p.communicate(timeout=20)[0]
            return {**r, **json.loads(said or "{}")}
        m.answer = answer
    texts = a.testi.split(",")
    for giro in range(1, a.giri + 1):
        for q, s in (list(setups.items()) if giro % 2 else list(setups.items())[::-1]):   # (the files in turn, too)
            if a.minuti - (time.time() - T0) / 60 < len(arms) * (0.2 + 0.12 * len(texts)):
                print("time is up", flush=True)
                return leggi(a)
            plan = [(f"{q}-{n}", with_options(s, w, a), exe, True, env, f"{s.name}-mtp") for w, (n, exe, env) in zip(a.bracci.split(","), arms)]
            m.campaign(copy.copy(a), plan, f"{a.nome}-{q}", texts, giro, a.gen)
    leggi(a)


def same(x, y):
    return next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))


ODD = re.compile(r"[^\x00-\u024f\u2000-\u2bff\ufe0f\U0001f000-\U0001faff]+")


def broken(r):
    """Why an answer looks broken, or "": letters of other alphabets; code that stops being Python before its cut end.
    Only an alarm: the bits are what `rumore` compares."""
    odd = ODD.findall(r["text"])
    if odd:
        return f"letters: {odd[:3]}"
    if r["prompt"] != "code":
        return ""
    lines = re.sub(r"^```python\n", "", r["text"]).split("\n```")[0].split("\n")
    for n in range(len(lines), 0, -1):
        for end in ("", "\n    pass", "\n        pass", "\n            pass", '\n"""', '\n    """', '\n        """'):
            try:
                ast.parse("\n".join(lines[:n]) + end)
                return "" if len(lines) - n <= 3 else f"Python up to line {n} of {len(lines)}, then {lines[n:n + 2]}"
            except (SyntaxError, ValueError):
                pass
    return "no Python"


def leggi(a):
    for f in sorted(OUT.glob(f"{a.nome}*.jsonl")):
        rows = [r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if r["round"] > 0]
        print(f"\n## {f.stem}\n| Testo | Braccio | giri | token/s | ms a giro | giro per giro, ms % | % media | righe | parole a giro | bozza ms | attesa ms | esperti in VRAM % | CPU ms | W | MHz | lettura ms "
              "| prima parola uguale fino a |\n" + "|---" * 17 + "|")
        arms = list(dict.fromkeys(r["arm"] for r in sorted(rows, key=lambda r: r["round"])))
        order = [n for n, _, _ in arms_of(a.bracci, "")]   # (the first of --bracci is the one the others are compared with)
        arms.sort(key=lambda x: (next((i for i, n in enumerate(order) if x.endswith("-" + n)), 99), not x.endswith("-oggi"), not x.endswith("0"), x))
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
        if any("wake_p99" in r for r in rows):
            print("\n| Testo | Braccio | sveglia p50 ms | p99, giro per giro | la peggiore |\n|---|---|---|---|---|")
            for text in dict.fromkeys(r["prompt"] for r in rows):
                for x in arms:
                    v = [r for r in rows if r["prompt"] == text and r["arm"] == x and "wake_p99" in r]
                    if v:
                        print(f"| {text} | {x} | {sum(r['wake_p50'] for r in v) / len(v):.2f} | {' '.join(str(r['wake_p99']) for r in v)} | {max(r['wake_max'] for r in v)} |")
        print("\n".join(["", *(f"BROKEN? {r['arm']}, {r['prompt']}, round {r['round']}: {w}" for r in rows if (w := broken(r)))]))


# 2^(8-4): every trial on in 8 runs and off in 8, none's effect mixed with another's or with a pair's (with IQ3 the first and the
# fifth, Gyro's alone, show the noise)
TRIALS = ("esperti Gyro decodificati una volta", "regola nuova degli esperti", "memoria della conversazione che cresce",
          "parti ferme rifatte da chi e' libero", "core piccoli senza gather", "mixer finale una volta sola", "senza attendere che i lavoratori si fermino", "10 lavoratori invece di 8")


def design(gu, down):
    runs = []
    for n in range(16):
        a, b, c, d = (n >> i & 1 for i in range(4))
        on = (a, b, c, d, (b + c + d) % 2, (a + c + d) % 2, (a + b + c) % 2, (a + b + d) % 2)
        env = {"TQ_GU": on[0] * gu, "TQ_DOWN": on[0] * down, "TIER": "0.99,0.75,0.5" if on[1] else "0.97,2,1.5", "KV_GROW": on[2], "POOL_RESCUE": 30 * on[3], "TQ_LOADS": on[4], "HEAD_ROWS": on[5], "POOL_PARK_WAIT": 1 - on[6], "POOL_WORKERS": 10 if on[7] else 0}
        runs.append(("".join(map(str, on)), {f"MANTISSA_{k}": str(v) for k, v in env.items()}, on))
    random.Random(27).shuffle(runs)
    return runs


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


def fit(xs, y):
    k = len(xs[0])
    if len(y) <= k:
        return None
    xx = [[sum(x[i] * x[j] for x in xs) for j in range(k)] for i in range(k)]
    b = solve(xx, [sum(x[i] * v for x, v in zip(xs, y)) for i in range(k)])
    s2 = sum((v - sum(p * q for p, q in zip(b, x))) ** 2 for x, v in zip(xs, y)) / (len(y) - k)
    return b, [math.sqrt(s2 * solve(xx, [float(i == j) for j in range(k)])[i]) for i in range(k)]


def prove(a):
    import copy
    import misura_qwen as m
    a.out, a.src, a.bin, a.pause, a.fermo = OUT, SRC, BIN, 3, 0
    m.free_gpu()
    texts = ("prosa", "code")
    for q in a.quant.split(","):
        s = m.Setup((HERE / f"{q}.json").resolve(), SRC)
        for n, (name, env, _) in enumerate(design(*map(int, a.tq.split(",")))):
            if (time.time() - T0) / 60 > a.minuti:
                print("time is up", flush=True)
                break
            m.campaign(copy.copy(a), [(f"{q}-{name}", s, BIN / "prova" / f"mantissa{m.EXT}", True, env, f"{s.name}-mtp")], f"prove4-{q}", list(texts), 1, a.gen)
        rows = [r for r in map(json.loads, (OUT / f"prove4-{q}.jsonl").read_text(encoding="utf-8").splitlines()) if r["round"] > 0]
        cells = {}
        for text in texts:
            got = [r for r in rows if r["prompt"] == text and r.get("ms_round") and r.get("avg_t")]
            mean = sum(math.log(r["avg_t"]) for r in got) / max(len(got), 1)
            for key in ("ms_round", "gen_tps"):
                xs = [[1.0, *(float(c) for c in r["arm"].rsplit("-", 1)[-1])] + ([math.log(r["avg_t"]) - mean] if key == "ms_round" and len({r["avg_t"] for r in got}) > 1 else []) for r in got]
                try:
                    f = fit(xs, [math.log(r[key]) for r in got])
                except ZeroDivisionError:
                    f = None
                for i in range(len(TRIALS)):
                    cells[i, key, text] = f"{100 * (math.exp(f[0][i + 1]) - 1):+.1f} ({100 * f[1][i + 1]:.1f})" if f else "-"
        print(f"\n## {q}: effetto di ogni prova, % (errore); sui ms il meno vuol dire piu' veloce\n| Prova | ms a giro, prosa | codice | token/s, prosa | codice |\n|---|---|---|---|---|")
        for i, name in enumerate(TRIALS):
            print(f"| {name} | " + " | ".join(cells[i, k, t] for k in ("ms_round", "gen_tps") for t in texts) + " |")
        print("\n| Misura | testo | token/s | ms a giro | righe | CPU ms | attesa ms | bozza ms | W |\n" + "|---" * 9 + "|")
        for r in rows:
            print(f"| {r['arm']} | {r['prompt']} | " + " | ".join(str(round(r[k], 2)) if r.get(k) is not None else "-" for k in (
                "gen_tps", "ms_round", "avg_t", "cpu_ms", "wait_ms", "draft_ms", "watt")) + " |")


def banco(a):
    text = subprocess.run([str(BIN / "prova" / "tq_banco.exe")], cwd=HERE, capture_output=True, text=True, errors="replace")
    (OUT / "tq_banco-tenute.jsonl").write_text(text.stdout, encoding="utf-8")
    rows = [r for r in map(json.loads, (x for x in text.stdout.splitlines() if x.startswith("{"))) if "variante" in r]
    cases = list(dict.fromkeys((r["parte"], r["esperti"]) for r in rows if r["tipo"] == 144))
    print(text.stderr[-300:], "| Versione | stessi bit | " + " | ".join(f"{p} {n}" for p, n in cases) + " | somma us |\n" + "|---" * (len(cases) + 3) + "|", sep="\n")
    for v in dict.fromkeys(r["variante"] for r in rows if r["tipo"] == 144):
        mine = {(r["parte"], r["esperti"]): r for r in rows if r["tipo"] == 144 and r["variante"] == v}
        print(f"| {v} | {all(r['stessi_bit'] for r in mine.values())} | " + " | ".join(f"{mine[c]['us']:.1f} ({mine[c]['GBs']:.0f} GB/s)" if c in mine else "" for c in cases) + f" | {sum(r['us'] for r in mine.values()):.1f} |")


def pdl(a):
    """pdl_banco: whether a kernel may let the next one in before its own wait."""
    r = subprocess.run([str(BIN / "prova" / "pdl_banco.exe")], cwd=HERE, capture_output=True, text=True, errors="replace")
    print(r.stdout, r.stderr[-300:])


def cache(a):
    text = subprocess.run([str(BIN / "prova" / "cache_banco.exe")], cwd=HERE, capture_output=True, text=True, errors="replace")
    (OUT / "cache_banco.jsonl").write_text(text.stdout, encoding="utf-8")
    rows = [json.loads(x) for x in text.stdout.splitlines() if x.startswith("{")]
    for r in rows:
        if "vram_us" not in r:
            print(", ".join(f"{k} {v}" for k, v in r.items()))
    keys = ("vram_us", "l2_dopo_0MB_us", "l2_dopo_8MB_us", "l2_dopo_16MB_us", "l2_dopo_24MB_us", "chiesti_0us_prima", "chiesti_20us_prima", "chiesti_60us_prima")
    print(text.stderr[-300:], "| Kernel | parole | MB | dalla VRAM, us | dalla L2, us | dopo altri 8 MB | 16 MB | 24 MB | chiesti subito prima | 20 us prima | 60 us prima | guadagno |\n" + "|---" * 12 + "|", sep="\n")
    for r in (r for r in rows if "vram_us" in r):
        print(f"| {r['kernel']} | {r['parole']} | {r['MB']} | " + " | ".join(f"{r[k]:.1f}" for k in keys) + f" | {r['vram_us'] / r['l2_dopo_0MB_us']:.1f}x |")


def processore(a):
    for how in ("rest", "spin"):
        text = subprocess.run([str(BIN / "prova" / "cpu_banco.exe"), how], cwd=HERE, capture_output=True, text=True, errors="replace")
        (OUT / f"cpu_banco-{how}.txt").write_text(text.stdout + text.stderr, encoding="utf-8")
        print(f"## {how}", text.stdout, text.stderr[-300:], sep="\n")


def esperti(a):
    """The experts each answer's rounds picked (bin/prova, MANTISSA_EXPERT_TRACE), then cache_sim: what other rules for the card's
    experts would have missed.  The bytes of a trace: 1.4 KB a token."""
    import copy
    import misura_qwen as m
    a.out, a.src, a.bin, a.pause, a.fermo = OUT, SRC, BIN, 3, 0
    m.free_gpu()
    for q in a.quant.split(","):
        s = m.Setup((HERE / f"{q}.json").resolve(), SRC)
        to = OUT / f"esperti-{q}.xtr"
        print("texts:", ", ".join(m.prompts_of(s, OUT)))
        rows = m.campaign(copy.copy(a), [(f"{q}-esperti", s, BIN / "prova" / f"mantissa{m.EXT}", True, {"MANTISSA_EXPERT_TRACE": str(to)}, f"{s.name}-mtp")],
                          f"esperti-{q}", a.testi.split(","), 1, a.gen)
        print("the engine's own count:", [(r["prompt"], round(r.get("vram_pct") or 0, 1), r.get("gen_tps")) for r in rows if r["round"] > 0], to.stat().st_size, "bytes")
        simula(q)


def simula(q, *more):
    r = subprocess.run([str(BIN / "prova" / "cache_sim.exe"), str(OUT / f"esperti-{q}.xtr"), *more], cwd=HERE, capture_output=True, text=True, errors="replace")
    (OUT / f"esperti-{q}.txt").write_text(r.stdout, encoding="utf-8")
    print(r.stdout, r.stderr[-300:])


def nsight(a):
    import misura_qwen as m
    m.free_gpu()
    nsys = m.find_nsys(None) or sys.exit("Nsight Systems (nsys) not found")
    for q in a.quant.split(","):
        s = m.Setup((HERE / f"{q}.json").resolve(), SRC)
        ids = m.prompts_of(s, OUT)
        for name, exe, env in arms_of(a.bracci, m.EXT):
            tag = OUT / f"nsight-{q}-{name}"
            db, said, eng = Path(f"{tag}.sqlite"), Path(f"{tag}.json"), None
            if not db.is_file():
                cmd, e, cwd = s.command(exe, True, env, OUT, f"{s.name}-mtp")
                look = [nsys, "profile", "--trace=cuda", "--cuda-graph-trace=node", "--sample=none", "--force-overwrite=true", "-o", f"{tag}.nsys-rep"]
                try:
                    eng = m.Bridged(look, cmd, e, cwd, Path(f"{tag}.log"))
                    eng.ask(ids["warmup"], 64)
                    time.sleep(2)   # (its last lines come through the bridge late, and were taken for the answer's)
                    said.write_text(json.dumps(m.answer(eng, ids["prosa"], 300)), encoding="utf-8")
                finally:
                    if eng is not None:
                        m.quit_slowly(eng)
                        eng.close()
                subprocess.run([nsys, "export", "--type", "sqlite", "--force-overwrite=true", "-o", str(db), f"{tag}.nsys-rep"], check=True)
            r = json.loads(said.read_text(encoding="utf-8"))
            print("\n".join([f"\n## {q}, {name}, prosa", "", *m.kernels(db, r), "", *buchi(db, r)]), flush=True)


def buchi(db, r, last=2.5):
    """Where the card has no kernel: the gaps by length, and the long ones by the kernels on their two sides."""
    con = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    end = con.execute("SELECT MAX(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    k = con.execute("SELECT start, end, shortName, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? ORDER BY start", (end - int(last * 1e9),)).fetchall()
    con.close()
    rounds = (end - k[0][0]) / 1e6 / r["ms_round"]
    gaps, at, who, both = [], k[0][1], k[0][2], 0
    for x, y, n, _ in k[1:]:
        if x > at:
            gaps.append(((x - at) / 1e3, names.get(who, "?"), names.get(n, "?")))
        else:
            both += min(y, at) - x
        if y > at:
            at, who = y, n
    out = [f"Kernel sovrapposti {both / 1e6 / rounds:.2f} ms a giro; stream {len({v[3] for v in k})}.", "", "| Vuoto, us | a giro | ms a giro |", "|---|---|---|"]
    for lo, hi in ((0, 1), (1, 2), (2, 5), (5, 20), (20, 100), (100, 1e9)):
        v = [g for g, _, _ in gaps if lo <= g < hi]
        out.append(f"| {lo}-{hi:g} | {len(v) / rounds:.1f} | {sum(v) / 1e3 / rounds:.2f} |")
    by = {}
    for g, a, b in gaps:
        if g >= 5:
            by.setdefault((a, b), []).append(g)
    out += ["", "| Vuoti da 5 us in su: dopo | prima di | a giro | mediana us | ms a giro |", "|---|---|---|---|---|"]
    for (a, b), v in sorted(by.items(), key=lambda g: -sum(g[1]))[:15]:
        out.append(f"| {a} | {b} | {len(v) / rounds:.1f} | {sorted(v)[len(v) // 2]:.0f} | {sum(v) / 1e3 / rounds:.2f} |")
    return out


def attese(a, last=2.5):
    """In a recording of `nsight`: every gap of 60 us or more between kernels, with the calls the engine made in it."""
    for q in a.quant.split(","):
        for name, _, _ in arms_of(a.bracci, ""):
            db = OUT / f"nsight-{q}-{name}.sqlite"
            if not db.is_file():
                continue
            con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
            names = dict(con.execute("SELECT id, value FROM StringIds"))
            end = con.execute("SELECT MAX(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
            since = end - int(last * 1e9)
            k = con.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? ORDER BY start", (since,)).fetchall()
            calls = con.execute("SELECT start, end, nameId, globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE end >= ? ORDER BY start", (since,)).fetchall()
            con.close()
            launches = [c for c in calls if "GraphLaunch" in names.get(c[2], "")]
            main = max(set(c[3] for c in launches), key=[c[3] for c in launches].count)
            calls = [c for c in calls if c[3] == main]
            gaps, at, who = [], k[0][1], k[0][2]
            for x, y, n in k[1:]:
                if x - at >= 60000:
                    gaps.append((at, x, names.get(who, "?"), names.get(n, "?")))
                if y > at:
                    at, who = y, n
            print(f"\n## {q}, {name}: {len(gaps)} gaps of 60 us or more in {last} s\n| Dopo | prima di | vuoti | us | la chiamata che aspetta torna dopo us | poi il motore pensa us "
                  "| il lancio dura us | dal lancio al primo kernel us | altre chiamate nel vuoto |\n" + "|---" * 9 + "|")
            by, i = {}, 0
            for lo, hi, a0, b0 in gaps:
                while i < len(calls) and calls[i][1] < lo:
                    i += 1
                inside = []
                for c in calls[i:]:
                    if c[0] > hi:
                        break
                    inside.append(c)
                go = next((c for c in inside if "GraphLaunch" in names.get(c[2], "") and c[0] >= lo - 5e6), None)
                before = [c for c in inside if go and c[1] <= go[0]]
                seen = max((c[1] for c in before if "Synchronize" in names.get(c[2], "")), default=None)   # (the wait that saw the end)
                by.setdefault((a0, b0, bool(go and go[0] >= lo)), []).append((
                    (hi - lo) / 1e3, (seen - lo) / 1e3 if seen else None, (go[0] - seen) / 1e3 if go and seen else None,
                    (go[1] - go[0]) / 1e3 if go else None, (hi - go[0]) / 1e3 if go else None,
                    [f"{names.get(c[2], '?').split('_v')[0]} {(c[1] - c[0]) / 1e3:.0f}" for c in inside if c is not go and "Query" not in names.get(c[2], "")]))
            mid = lambda v: f"{sorted(v)[len(v) // 2]:.0f}" if (v := [x for x in v if x is not None]) else "-"
            for (a0, b0, late), v in sorted(by.items(), key=lambda g: -sum(x[0] for x in g[1]))[:14]:
                most = max(v, key=lambda x: sum(1 for y in v if [c.split()[0] for c in y[5]] == [c.split()[0] for c in x[5]]))
                print(f"| {a0} | {b0}{'' if late else ' (lanciato prima)'} | {len(v)} | " + " | ".join(mid([x[j] for x in v]) for j in range(5)) + f" | {', '.join(most[5][:12])} |")


def strada(a, last=2.5):
    """In a recording of `nsight`: the time each kernel holds the round up, from the end of the one before to its own end (kernels
    overlap with programmatic launches, so their own lengths count time twice); summed they are the round without the gaps."""
    import statistics
    for q in a.quant.split(","):
        for name, _, _ in arms_of(a.bracci, ""):
            db = OUT / f"nsight-{q}-{name}.sqlite"
            if not db.is_file():
                continue
            con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
            names = dict(con.execute("SELECT id, value FROM StringIds"))
            end = con.execute("SELECT MAX(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
            k = con.execute("SELECT start, end, shortName, gridX * gridY * gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? ORDER BY end, start",
                            (end - int(last * 1e9),)).fetchall()
            con.close()
            rounds = max(1, round(sum(names.get(x[2], "").startswith("doorbell_publish") for x in k) / 40))   # (one a layer)
            at, idle, by, prev = k[0][0], 0, {}, "-"
            for x, y, n, grid in k:
                n = names.get(n, "?").replace("_kernel", "")
                if x > at:
                    idle += x - at
                    at = x
                key = (n, grid)
                by.setdefault(key, []).append((y - at, prev))
                at, prev = y, n
            span = (k[-1][1] - k[0][0]) / 1e6 / rounds
            print(f"\n## {q}, {name}: {rounds} rounds, {span:.2f} ms each, the card still {idle / 1e6 / rounds:.2f}\n| Kernel | griglia | a giro | us, mediana | us, minimo | ms a giro | dopo di |\n" + "|---" * 7 + "|")
            rest = 0
            for (n, grid), v in sorted(by.items(), key=lambda g: -sum(x[0] for x in g[1])):
                ms, us = sum(x[0] for x in v) / 1e6 / rounds, sorted(x[0] / 1e3 for x in v)
                if ms < 0.04:
                    rest += ms
                    continue
                print(f"| {n} | {grid} | {len(v) / rounds:.1f} | {us[len(us) // 2]:.1f} | {us[len(us) // 20]:.1f} | {ms:.2f} | {statistics.mode(x[1] for x in v)} |")
            print(f"| (gli altri) | | | | | {rest:.2f} | |")


def risposte(a):
    """Every engine reads the same words through its decode path (nothing is chosen); its scores against the first arm's."""
    sys.path.insert(0, str(SRC / "tools"))
    import kld_vs_llama as k
    import misura_qwen as m
    m.free_gpu()
    k.MANTISSA_KV = "config"
    every = 4
    for q in a.quant.split(","):
        s = m.Setup((HERE / f"{q}.json").resolve(), SRC)
        said = next((json.loads(x)["ids"] for f in sorted(OUT.glob(f"finale-{q}.jsonl")) for x in f.read_text(encoding="utf-8").splitlines()
                     if json.loads(x)["prompt"] == "prosa" and json.loads(x)["round"] > 0), [])
        text = lambda f, at, n: s.encode((SRC / f).read_text(encoding="utf-8")[at:at + 12000])[:n]
        ids = text("docs/SETTINGS.md", 0, 1500) + text("serve/server.py", 100000, 1500) + m.prompts_of(s, OUT)["prosa"] + said
        first = min(512, len(ids) // 4)
        words = OUT / f"risposte-{q}.txt"
        words.write_text(",".join(map(str, ids)), encoding="utf-8")
        at = k.kept_positions(len(ids), every)
        print(f"\n## {q}: {len(ids)} words, the scores of {len(at)}; from word {first} on through the decode path\n"
              "| Motore | distanza media (KL) | ± | KL p99 | stessa prima scelta % | perplessita' | s |\n|---|---|---|---|---|---|---|", flush=True)
        base = None
        for n, (name, exe, env) in enumerate(arms_of(a.bracci, m.EXT)):
            dump, log = OUT / f"risposte-{q}-{n}.bin", OUT / f"risposte-{q}-{n}-{name}.log"
            cfg = {"exe": str(exe), "args": s.args}
            _, e, cwd = s.command(exe, False, env, OUT, f"{s.name}-mtp")
            t0 = time.time()
            with open(log, "w", encoding="utf-8") as f:
                r = subprocess.run(k.mantissa_cmd(cfg, words, dump, len(ids), every, first), env=e, cwd=cwd, stdout=f, stderr=f, timeout=240)
            if r.returncode:
                print(f"| {name} | exit {r.returncode}: " + " / ".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]) + " |", flush=True)
                continue
            took = time.time() - t0
            rows = k.read_dump(dump)[1]
            if base is None:
                base = rows
            x = k.score_pair(base, rows, at, ids)
            v = k.summarize(x, __import__("numpy").asarray(at) >= first)
            print(f"| {name} | {v['kld_mean']:.5f} | {v['kld_se']:.5f} | {v['kld_p99']:.4f} | {100 * v['top1_same']:.2f} | {v['ppl_b']:.4f} | {took:.0f} |", flush=True)
            del rows
            if n:
                dump.unlink(missing_ok=True)
        base = None
        (OUT / f"risposte-{q}-0.bin").unlink(missing_ok=True)


def rumore(a):
    """Each arm reads the same words twice and is compared with itself, stretch by stretch, then with the first arm.
    An arm is ARM[:X=1+Y=2][@option=value+option=value], the options the engine's own."""
    sys.path.insert(0, str(SRC / "tools"))
    import kld_vs_llama as k
    import misura_qwen as m
    import numpy as np
    m.free_gpu()
    k.MANTISSA_KV = "config"
    every, first = 4, 512
    for q in a.quant.split(","):
        s = m.Setup((HERE / f"{q}.json").resolve(), SRC)
        words = OUT / f"risposte-{q}.txt"               # (the words of `risposte`)
        if not words.is_file():
            text = lambda f, at, n: s.encode((SRC / f).read_text(encoding="utf-8")[at:at + 12000])[:n]
            words.write_text(",".join(map(str, text("docs/SETTINGS.md", 0, 1500) + text("serve/server.py", 100000, 1500) + m.prompts_of(s, OUT)["prosa"])), encoding="utf-8")
        ids = [int(x) for x in words.read_text(encoding="utf-8").split(",")]
        at = k.kept_positions(len(ids), every)
        pos = np.asarray(at)
        edges = [0, *range(first, len(ids), 512), len(ids)]
        if len(edges) > 2 and edges[-1] - edges[-2] < 256:
            del edges[-2]

        def read(tag, exe, env, options):
            dump, log = OUT / f"rumore-{q}-{tag}.bin", OUT / f"rumore-{q}-{tag}.log"
            cmd = k.mantissa_cmd({"exe": str(exe), "args": s.args}, words, dump, len(ids), every, first)
            for o, v in options:
                cmd = m.q4.put(cmd, "--" + o, v)
            _, e, cwd = s.command(exe, False, env, OUT, f"{s.name}-mtp")
            with open(log, "w", encoding="utf-8") as f:
                r = subprocess.run(cmd, env=e, cwd=cwd, stdout=f, stderr=f, timeout=240)
            if r.returncode:
                print(f"| {tag} | exit {r.returncode}: " + " / ".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]) + " |", flush=True)
                return None
            return k.read_dump(dump)[1]

        def line(name, x, y):
            v = k.score_pair(x, y, at, ids)
            t, kl = k.summarize(v), v["kld"]
            start = lambda lim: next((int(p) for p, d in zip(pos, kl) if d > lim), "mai")
            print(f"| {name} | {t['kld_mean']:.4f} | {t['kld_median']:.5f} | {t['kld_p99']:.2f} | {100 * t['top1_same']:.1f} | {t['ppl_a']:.2f} / {t['ppl_b']:.2f} | {start(1e-9)} | {start(0.05)} | "
                  + " ".join(f"{kl[(pos >= lo) & (pos < hi)].mean():.3f}" for lo, hi in zip(edges, edges[1:])) + " |", flush=True)

        print(f"\n## {q}: {len(ids)} words, stretches from word {' '.join(map(str, edges[:-1]))}\n| Confronto | KL media | mediana | p99 | stessa prima scelta % | perplessita' | prima parola diversa | prima oltre 0,05 "
              "| KL per tratto |\n" + "|---" * 9 + "|", flush=True)
        base = None
        for n, w in enumerate(a.bracci.split(",")):
            w, _, options = w.partition("@")
            (name, exe, env), = arms_of(w, m.EXT)
            options = [tuple(x.split("=", 1)) for x in options.split("+") if x]
            name += "".join(f"@{o}={v}" for o, v in options)
            x = read(f"{n}a", exe, env, options)
            y = x if a.giri == 1 else read(f"{n}b", exe, env, options)   # (--giri 1: once, against the first arm alone)
            if x is not None and y is not None:
                if a.giri != 1:
                    line(f"{name} con se stesso", x, y)
                if base is None:
                    base = x
                    if a.giri == 1:
                        line(f"{name}", x, x)
                else:
                    line(f"{name} con il primo", base, x)
            x = y = None
            for c in "ab":
                if n or c == "b":
                    (OUT / f"rumore-{q}-{n}{c}.bin").unlink(missing_ok=True)
        base = None
        (OUT / f"rumore-{q}-0a.bin").unlink(missing_ok=True)


def lati(a):
    """Which side is off, the card or the processor: the standard texts of tools/kld_vs_llama.py read with every expert on the
    card (the prompt's path), nearly all on the processor (the answer's path, a small cache) and as they divide them today.
    The perplexity judges: a side that computes worse reads worse.  --gen: the words of each text."""
    sys.path.insert(0, str(SRC / "tools"))
    import kld_vs_llama as k
    import misura_qwen as m
    import numpy as np
    m.free_gpu()
    k.MANTISSA_KV = "config"
    n, every, first = a.gen if a.gen != 500 else 2048, 2, 512
    texts = k.make_texts(OUT / "kld")
    names = [x for x in a.testi.split(",") if x in texts] or ["wiki", "code"]
    ways = [("scheda", n, []), ("divisi", first, []), ("divisi, meta' cache", first, [("expert-cache", "1500")]),
            ("processore", first, [("expert-cache", "256")]), ("divisi, due parole alla volta", first, [("spec", "2")])]
    fixed = [("adapt-swaps", "0")]
    for q in a.quant.split(","):
        s = m.Setup((HERE / f"{q}.json").resolve(), SRC)
        for text in names:
            ids = s.encode(texts[text].read_text(encoding="utf-8")[:n * 8])[:n]
            words = OUT / f"lati-{q}-{text}.txt"
            words.write_text(",".join(map(str, ids)), encoding="utf-8")
            at = k.kept_positions(len(ids), every)
            mask = np.asarray(at) >= first
            print(f"\n## {q}, {text}: {len(ids)} words, scores from word {first}\n| Braccio | esperti | perplessita' | distanza dalla scheda (KL) | mediana | p99 | "
                  "stessa prima scelta % | distanza da divisi | s |\n" + "|---" * 9 + "|", flush=True)
            for name, exe, env in arms_of(a.bracci, m.EXT):
                got = {}
                for i, (way, until, options) in enumerate(ways):
                    dump, log = OUT / f"lati-{q}-{text}-{i}.bin", OUT / f"lati-{q}-{text}-{name.replace(':', '_')}-{i}.log"
                    cmd = k.mantissa_cmd({"exe": str(exe), "args": s.args}, words, dump, len(ids), every, until)
                    for o, v in fixed + options:
                        cmd = m.q4.put(cmd, "--" + o, v)
                    _, e, cwd = s.command(exe, False, {**env, "MANTISSA_PREFILL_CPU": "0"}, OUT, f"{s.name}-mtp")
                    t0 = time.time()
                    with open(log, "w", encoding="utf-8") as f:
                        r = subprocess.run(cmd, env=e, cwd=cwd, stdout=f, stderr=f, timeout=420)
                    if r.returncode:
                        print(f"| {name} | {way} | exit {r.returncode}: " + " / ".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]) + " |", flush=True)
                        continue
                    got[i] = k.read_dump(dump)[1]
                    took = time.time() - t0
                    v = k.score_pair(got.get(0, got[i]), got[i], at, ids)
                    np.savez_compressed(OUT / f"lati-{q}-{text}-{name.replace(':', '_')}-{i}.npz", at=at, **v)
                    x = k.summarize(v, mask)
                    y = f"{k.summarize(k.score_pair(got[1], got[i], at, ids), mask)['kld_mean']:.4f}" if i > 1 and 1 in got else ""
                    print(f"| {name} | {way} | {x['ppl_b']:.3f} | {x['kld_mean']:.4f} | {x['kld_median']:.5f} | {x['kld_p99']:.3f} | {100 * x['top1_same']:.1f} | {y} | {took:.0f} |", flush=True)
                    if i:   # the words that move most: near one another, or at one place of the window, it isn't chance
                        far = sorted(np.nonzero(mask)[0], key=lambda j: -v["kld"][j])[:12]
                        print("  le piu' lontane, parola:KL: " + " ".join(f"{at[j]}:{v['kld'][j]:.2f}" for j in sorted(far)), flush=True)
                got.clear()
                for i in range(len(ways)):
                    (OUT / f"lati-{q}-{text}-{i}.bin").unlink(missing_ok=True)


def cresce(a):
    """The context's memory that grows, at the app's context: a short chat, a long prompt, an answer that crosses the first cells'
    end, a short chat again.  Each arm's speed, the card's free memory and where its texts part from the first arm's."""
    import misura_qwen as m
    m.free_gpu()
    m.q4.CTX = a.contesto or 131072
    s = m.Setup((HERE / f"{a.quant.split(',')[0]}.json").resolve(), SRC)
    docs = "\n\n".join(f.read_text(encoding="utf-8") for f in sorted((SRC / "docs").glob("*.md")))
    if a.pieno:   # (a prompt that fills the context: the docs aren't enough)
        docs += "\n\n" + "\n\n".join((SRC / f).read_text(encoding="utf-8") for f in ("serve/server.py", "mantissa.py"))
        docs = docs[:600000]
    ids = m.prompts_of(s, OUT)

    def cut(n, ask):   # (a prompt of about n tokens)
        lo, hi = 0, len(docs)
        while hi - lo > 200:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if len(s.encode(docs[:mid] + ask)) <= n else (lo, mid)
        return s.encode(docs[:lo] + ask)

    if not a.pieno:
        steps = [("prosa", ids["prosa"], a.gen), ("lungo 40K", cut(40000, "\n\nSummarize the text above in ten points."), a.gen),
                 ("a cavallo di 7K", cut(6100, "\n\nExplain every setting in the text above, one paragraph each."), 1600),
                 ("prosa dopo", ids["prosa"], a.gen), ("codice", ids["code"], a.gen)]
    else:
        n = m.q4.CTX - a.gen - 200
        steps = [("prosa", ids["prosa"], a.gen), (f"lungo {n // 1000}K", cut(n, "\n\nSummarize the text above in ten points."), a.gen),
                 ("prosa dopo", ids["prosa"], a.gen), (f"di nuovo {n // 1000}K", cut(n - 300, "\n\nList the ten most important settings in the text above."), a.gen),
                 ("codice", ids["code"], a.gen)]
    smi = lambda: subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    print("| Braccio | testo | parole lette | lettura, token/s | token/s | ms a giro | esperti in VRAM % | CPU ms | attesa ms | MiB liberi | diverso dal primo braccio da | sembra rotto |\n" + "|---" * 12 + "|", flush=True)
    first = {}
    for n, (name, exe, env) in enumerate(arms_of(a.bracci, m.EXT)):
        log = OUT / f"cresce-{n}.log"
        eng = m.q4.Engine(*s.command(exe, True, {**env, "MANTISSA_TRACE": "1"} if a.registro else env, OUT, f"{s.name}-mtp"), log)
        try:
            eng.ask(ids["warmup"], 64)
            for what, prompt, gen in steps:
                r = eng.ask(prompt, gen)
                r.update(text=s.decode(r["ids"]), prompt="code" if what == "codice" else what)
                base = first.setdefault(what, r["ids"])
                print(f"| {name} | {what} | {r['prompt_n']} | {(r['prompt_n'] - r['reused']) / max(r['prompt_ms'], 1) * 1e3:.0f} | {r['gen_tps']} | {r.get('ms_round')} | {r.get('vram_pct')} | {r.get('cpu_ms')} | {r.get('wait_ms')} | {smi()} | "
                      f"{same(base, r['ids'])} di {len(base)} | {broken(r)} |", flush=True)
                (OUT / f"cresce-{n}-{what.replace(' ', '-')}.txt").write_text(r["text"], encoding="utf-8")
        except (RuntimeError, OSError) as e:
            print(f"| {name} | FAILED: {e} |", flush=True)
        finally:
            eng.close()
        said = log.read_text(encoding="utf-8", errors="replace").splitlines()
        print("\n".join(x for x in said if re.search(r"K/V|expert cache auto|expert cache \d+ slots|loads after the cache|MiB free after|prompt chunk", x))[-6000:], flush=True)
        time.sleep(3)


ENGLISH = set("""about above across actually after again against almost along already although always among and another any anything around ask
asked away back bad be became because become been before behind being below beside between beyond big both bring brought but
called came can't cannot child children closed could couldn't day days didn't don't during each every everyone everything eye
eyes face fact feel felt few finally find first for found from gave give given goes gone good got great had hand hands has have
having he's hear heard held her here hers high him his house how however i'd i'll i'm i've into is isn't it's just keep kept
kind knew know known later learn learned leave left letter letters like little lived long look looked loved low made make makes
man many maybe might most much must my near need needed never next night nobody not nothing now of off old once only onto other
our ours out over own people perhaps quickly quite rather reading really remember remembered right said same saw say says sea
seem seemed seen shall she she's short should shown simply since sky slowly small some someone something soon started still
stopped such suddenly take taken tell than that that's the their theirs them then there there's these they thing things think
this those though thought through times to today told tomorrow took toward towards tried turn turned twice under until use used
uses using very voice wait waited waiting want wanted was wasn't water way ways we went were what when where which which's while
who whom whose why will with within without woman women word words worked works world would written wrote year years yesterday
yet you young your yours""".split())   # (English words that Italian and its technical texts don't use)
STORIES = ("Scrivi un racconto breve ambientato in un piccolo porto della Liguria, con una pescatrice anziana, una lettera mai spedita e un finale aperto.",
           "Racconta la giornata di un orologiaio di Torino che ripara un orologio che va all'indietro.",
           "Spiega a uno studente come funziona la memoria cache di un processore, con un paragone della vita di tutti i giorni.",
           "Scrivi una lettera a un vecchio amico in cui racconti un viaggio in treno attraverso l'Appennino in inverno.")


def lingua(a):
    """Italian answers at the app's temperature, --giri of each request an arm, the arms in turn: the words that are not Italian
    (letters of other alphabets, English words) in a thousand, with the spread that chance alone gives them."""
    import misura_qwen as m
    m.free_gpu()
    m.q4.CTX = a.contesto or 131072
    setups = {q: m.Setup((HERE / f"{q}.json").resolve(), SRC) for q in a.quant.split(",")}
    arms = [(f"{q} {n}", s, exe, env) for q, s in setups.items() for n, exe, env in arms_of(a.bracci, m.EXT)]
    said = {n: [] for n, *_ in arms}
    half = max(1, a.giri // 2)
    for block in range(2):   # (each arm twice, in opposite orders)
        for name, s, exe, env in arms if block == 0 else arms[::-1]:
            ask = [s.encode(t) for t in STORIES]
            eng = m.q4.Engine(*s.command(exe, True, env, OUT, f"{s.name}-mtp"), OUT / f"lingua-{name.replace(' ', '-').replace(':', '_')}-{block}.log")
            try:
                eng.ask(m.prompts_of(s, OUT)["warmup"], 64)
                for _ in range(half):
                    for n, q in enumerate(ask):
                        r = eng.ask(q, a.gen, "temperature=1 top_p=0.95 top_k=20")
                        said[name].append((n, s.decode(r["ids"]), r["gen_tps"]))
            finally:
                eng.close()
            time.sleep(3)
    print(f"| Braccio | risposte | parole | con lettere di altri alfabeti | inglesi | estranee ogni mille | risposte con almeno una | token/s | esempi |\n" + "|---" * 9 + "|")
    for name, rows in said.items():
        words = letters = english = bad = 0
        found = []
        for _, text, _ in rows:
            w = re.findall(r"(?:[^\W\d_]|\ufffd)+(?:'(?:[^\W\d_]|\ufffd)+)?", text)
            x = [v for v in w if ODD.search(v) or "\ufffd" in v]
            y = [v for v in w if v.lower() in ENGLISH]
            words, letters, english, bad = words + len(w), letters + len(x), english + len(y), bad + bool(x or y)
            found += (x + y)[:2]
        n = letters + english
        print(f"| {name} | {len(rows)} | {words} | {letters} | {english} | {1e3 * n / max(words, 1):.2f} +- {1e3 * max(n, 1) ** 0.5 / max(words, 1):.2f} | {bad} | "
              f"{sum(r[2] or 0 for r in rows) / max(len(rows), 1):.1f} | {' '.join(found[:12])} |")
    (OUT / f"lingua-{a.nome}.json").write_text(json.dumps(said, ensure_ascii=False), encoding="utf-8")


class LlamaServer:
    """llama.cpp's server, started with the command given and stopped with it; asked by token ids."""

    def __init__(self, command, log):
        if not command:
            sys.exit('--llama: the command that starts llama-server, "...llama-server.exe -m ... --port 8099"')
        self.args = [x.strip('"') for x in re.findall(r'"[^"]*"|\S+', command)]
        self.url = "http://127.0.0.1:" + (self.args[self.args.index("--port") + 1] if "--port" in self.args else "8080")
        self.log = log

    def __enter__(self):
        import urllib.request
        self.out = open(self.log, "w", encoding="utf-8")
        self.proc = subprocess.Popen(self.args, stdout=self.out, stderr=self.out)
        for _ in range(600):
            if self.proc.poll() is not None:
                sys.exit(f"llama-server ended with {self.proc.returncode}: {self.log}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return self
            except OSError:
                time.sleep(0.5)
        self.__exit__()
        sys.exit("llama-server did not start in 5 minutes")

    def ask(self, ids, n, how):
        import urllib.request
        body = {"top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,   # (what `how` leaves out is off, as in Mantissa)
                **{k: float(v) if "." in v else int(v) for k, v in (x.split("=", 1) for x in how.split())},
                "prompt": ids, "n_predict": n, "cache_prompt": True, "return_tokens": True, "samplers": ["top_k", "top_p", "min_p", "temperature"]}
        req = urllib.request.Request(self.url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.loads(r.read())
        return d["tokens"], (d.get("timings") or {}).get("predicted_per_second")

    def __exit__(self, *_):
        self.proc.terminate()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.out.close()


def poesia(a):
    """One short Italian request asked --giri times of each engine, the engines in turn: how many answers leave Italian.  An arm
    with ~semi sends a seed, a new one each time and the same for every engine: the guesses are then not drawn."""
    import misura_qwen as m
    m.free_gpu()
    m.q4.CTX = a.contesto or 131072
    s = m.Setup((HERE / f"{a.quant.split(',')[0]}.json").resolve(), SRC)
    from frontend import ChatTemplate   # (the folders are on the path now)
    from strata_tokenizer import Tokenizer
    cfg = json.loads((HERE / f"{a.quant.split(',')[0]}.json").read_text(encoding="utf-8"))
    folder = Path(cfg.get("tokenizer") or Path(cfg["args"][cfg["args"].index("--pack") + 1]) / "tokenizer")
    folder = folder if folder.is_absolute() else Path(cfg.get("cwd") or SRC) / folder
    own = folder / "chat_template.jinja"
    tok, template = Tokenizer.from_dir(folder), ChatTemplate(own if own.exists() else SRC / "serve" / "chat_template.jinja")
    ask = [{"role": "user", "content": a.chiedi}]
    if a.app:   # (the app's own start: its instructions, its tools and the thinking it was asked with)
        app = json.loads(Path(a.app).read_text(encoding="utf-8"))
        lead = app["system"] if isinstance(app["system"], list) else [{"role": "system", "content": app["system"]}]
        ask, more = lead + ask, dict(app.get("kwargs") or {}, tools=app.get("tools") or None)
        a.pensa = more.get("enable_thinking", True) is not False
    else:
        more = {"enable_thinking": a.pensa}
    q = tok.encode(template.render(ask, **more), parse_special=True)
    print(f"the prompt: {len(q)} tokens", flush=True)
    how = "temperature=1 top_p=0.95 top_k=20" if a.pensa else "temperature=0.7 top_p=0.8 top_k=20 penalty_present=1.5 penalty_last_n=64"
    how = a.come.replace("+", " ") or how
    names = a.bracci.split(",")
    exes = {w: arms_of(w.replace("~semi", ""), m.EXT)[0] for w in names}
    said = {w: [] for w in names}
    half = max(1, a.giri // 2)
    for block in range(2):
        for w in names if block == 0 else names[::-1]:
            if w == "llama":   # (the same words asked of llama.cpp's server)
                with LlamaServer(a.llama, OUT / f"poesia-llama-{block}.log") as srv:
                    srv.ask(q, 64, "temperature=0")
                    said[w] += [(lambda r: (tok.decode(r[0], errors="replace"), r[1]))(srv.ask(q, a.gen, how)) for _ in range(half)]
                time.sleep(3)
                continue
            _, exe, env = exes[w]
            eng = m.q4.Engine(*s.command(exe, True, env, OUT, f"{s.name}-mtp"), OUT / f"poesia-{re.sub(r'[^A-Za-z0-9]+', '-', w)}-{block}.log")
            try:
                eng.ask(m.prompts_of(s, OUT)["warmup"], 64)
                for i in range(half):
                    r = eng.ask(q, a.gen, how + (f" seed={1000 + block * half + i}" if w.endswith("~semi") else ""))
                    said[w].append((tok.decode(r["ids"], errors="replace"), r["gen_tps"]))
            finally:
                eng.close()
            time.sleep(3)
    print(f"\n{a.chiedi} ({'thinking' if a.pensa else 'no thinking'}, {how})\n| Braccio | risposte | finite | parole | estranee | con almeno una | con 5 o piu' | token/s |\n" + "|---" * 8 + "|")
    for w, rows in said.items():
        words = odd = one = many = done = 0
        for text, _ in rows:
            answer = text.split("</think>")[-1] if a.pensa else text
            done += "</think>" in text or not a.pensa
            v = re.findall(r"(?:[^\W\d_]|\ufffd)+(?:'(?:[^\W\d_]|\ufffd)+)?", answer if "</think>" in text or not a.pensa else "")
            n = sum(bool(ODD.search(x) or "\ufffd" in x or x.lower() in ENGLISH) for x in v)
            words, odd, one, many = words + len(v), odd + n, one + (n > 0), many + (n >= 5)
        print(f"| {w} | {len(rows)} | {done} | {words} | {odd} | {one} | {many} | {sum(t or 0 for _, t in rows) / max(1, len(rows)):.1f} |")
    (OUT / f"poesia-{a.nome}.json").write_text(json.dumps(said, ensure_ascii=False, indent=1), encoding="utf-8")
    # the answers alone, numbered, to be read
    (OUT / f"poesia-{a.nome}.txt").write_text("\n".join(
        f"=== {w} {i + 1}{'' if '</think>' in t or not a.pensa else ' NOT FINISHED'}\n{t.split('</think>')[-1].strip() if '</think>' in t or not a.pensa else ''}\n"
        for w, rows in said.items() for i, (t, _) in enumerate(rows)), encoding="utf-8")


def ppl(a):
    """The perplexity of plain texts and of `rumore`'s own words, part by part: is a high number the text's, the chat format's or the
    engine's?  The three plain texts are the ones of the quality test (--ids: its folder of token ids)."""
    sys.path.insert(0, str(SRC / "tools"))
    import kld_vs_llama as k
    import misura_qwen as m
    import numpy as np
    m.free_gpu()
    k.MANTISSA_KV = "config"
    print("| File | motore | testo | parte | parole contate | perplessita' | mediana di -log p | indovinate % | s |\n" + "|---" * 9 + "|", flush=True)
    for q in a.quant.split(","):
        s = m.Setup((HERE / f"{q}.json").resolve(), SRC)
        x, y = s.encode("Alfa"), s.encode("Zeta zero")
        head = next(i for i, (u, v) in enumerate(zip(x, y)) if u != v)   # (the chat format's words before the text)
        raw = lambda f, at: s.encode((SRC / f).read_text(encoding="utf-8")[at:at + 12000])[head:head + 1500]
        doc, code = raw("docs/SETTINGS.md", 0), raw("serve/server.py", 100000)
        mine = [int(v) for v in (OUT / f"risposte-{q}.txt").read_text(encoding="utf-8").split(",")]
        ask = 3000 + len(m.prompts_of(s, OUT)["prosa"])
        jobs = {"rumore": (mine, 4, 512, {"documento": (0, 1500), "codice": (1500, 3000), "domanda": (3000, ask), "risposta sua": (ask, len(mine))}),
                "senza formato chat": (doc + code, 4, 512, {"documento": (0, 1500), "codice": (1500, 3000)})}
        for seg, _text, _first, n, every, until in k.SEGMENTS:
            f = Path(a.ids) / f"{seg}.txt" if a.ids else None
            if f and f.is_file() and seg in a.testi.split(","):
                ids = [int(v) for v in f.read_text(encoding="utf-8").replace(",", " ").split()][:n]
                jobs = {seg: (ids, every, until, {"prima meta'": (0, n // 2), "seconda meta'": (n // 2, n)}), **jobs}   # (first)
        for name, exe, env in arms_of(a.bracci, m.EXT):
            for text, (ids, every, until, parts) in jobs.items():
                words, dump, log = OUT / f"ppl-{q}.txt", OUT / f"ppl-{q}.bin", OUT / f"ppl-{q}-{text.replace(' ', '-')}.log"
                words.write_text(",".join(map(str, ids)), encoding="utf-8")
                _, e, cwd = s.command(exe, False, env, OUT, f"{s.name}-mtp")
                t0 = time.time()
                with open(log, "w", encoding="utf-8") as f:
                    r = subprocess.run(k.mantissa_cmd({"exe": str(exe), "args": s.args}, words, dump, len(ids), every, until), env=e, cwd=cwd,
                                       stdout=f, stderr=f, timeout=240)
                if r.returncode:
                    print(f"| {q} | {name} | {text} | exit {r.returncode}: " + " / ".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]) + " |", flush=True)
                    continue
                took = time.time() - t0
                rows, at = k.read_dump(dump)[1], k.kept_positions(len(ids), every)
                nll, top = [], []
                for r0 in range(0, len(at), 32):
                    lp = k.log_softmax(np.asarray(rows[r0:r0 + 32]))
                    for row, p in zip(lp, at[r0:r0 + 32]):
                        nll.append(-row[ids[p + 1]] if p + 1 < len(ids) else np.nan)
                        top.append(p + 1 < len(ids) and int(row.argmax()) == ids[p + 1])
                nll, top, at = np.asarray(nll), np.asarray(top), np.asarray(at)
                for part, (lo, hi) in {"insieme": (0, len(ids)), **parts}.items():
                    here = (at >= lo) & (at + 1 < hi) & ~np.isnan(nll)
                    print(f"| {q} | {name} | {text} | {part} | {here.sum()} | {math.exp(nll[here].mean()):.2f} | {np.median(nll[here]):.2f} | {100 * top[here].mean():.0f} | {took:.0f} |", flush=True)
                del rows
                dump.unlink(missing_ok=True)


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
    p.add_argument("che", choices=("costruisci", "confronta", "traccia", "prove", "banco", "cache", "pdl", "processore", "esperti", "nsight", "attese", "strada", "risposte", "rumore", "leggi", "voci", "cresce", "lati", "lingua", "ppl", "poesia"))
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
    p.add_argument("--sveglia", action="store_true")     # confronta: how late an ordinary thread wakes beside each answer (sveglia.py)
    p.add_argument("--dflash2", default="")              # confronta: that drafter's folder, for the arms with @dflash2
    p.add_argument("--spia", action="store_true")        # confronta: the PC's RAM and CPU a second at a time, in misure/spia-<nome>.csv
    p.add_argument("--registro", action="store_true")    # cresce: MANTISSA_TRACE=1, the free memory at each step of the start
    p.add_argument("--pieno", action="store_true")       # cresce: a prompt that fills the context, twice, with short chats around it
    p.add_argument("--ids", default="")                  # ppl: the quality test's folder of token ids
    p.add_argument("--chiedi", default="Scrivi una poesia di otto versi sul mare.")   # poesia: the request
    p.add_argument("--pensa", action="store_true")       # poesia: with Thinking
    p.add_argument("--app", default="")                  # poesia: the installed app's .chat-start.json, read before the request
    p.add_argument("--llama", default="")                # poesia: the command that starts llama-server, for the arm "llama"
    p.add_argument("--come", default="")                 # poesia: the sampling, temperature=0.6+top_p=0.9
    p.add_argument("--contesto", type=int, default=0)    # --max-context (the app's: 131072); 0: misura_qwen's own, 32768
    p.add_argument("--tq", default="4,8")    # prove: MANTISSA_TQ_GU, MANTISSA_TQ_DOWN (the best of banco's)
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.contesto:
        import misura_qwen
        misura_qwen.q4.CTX = a.contesto
    {"costruisci": costruisci, "confronta": confronta, "traccia": traccia, "prove": prove, "banco": banco, "cache": cache, "pdl": pdl, "processore": processore, "esperti": esperti, "nsight": nsight, "attese": attese, "strada": strada, "risposte": risposte, "rumore": rumore, "voci": voci, "leggi": leggi, "cresce": cresce, "lati": lati, "lingua": lingua, "ppl": ppl, "poesia": poesia}[a.che](a)


if __name__ == "__main__":
    main()
