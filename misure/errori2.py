"""errori2.py - the second test on the files Qwen4 breaks when it writes them again: many requests, each read by both engines.

Run in qwen-serata beside errori.py, with Mantissa's Python (-B) and Mantissa closed.
    python -B errori2.py coppie --dump <llm_logits_dump.exe>     12 requests, each read by Mantissa and by llama.cpp (same IQ3 file)
    python -B errori2.py q4     --dump <llm_logits_dump.exe>     3 of them, UD-Q4_K_XL read by llama.cpp (from the disk)
    python -B errori2.py pezzi                                   the stretch with the break, written with and without drafts
    python -B errori2.py leggi                                   the tables, no GPU
Requests: check_pdl.py with `name` renamed, asked in 6 ways; 6 other files to copy as they are.  Everything is appended to
misure/errori2-*.jsonl: a step that is there is not run again."""
import argparse
import collections
import json
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import errori as e

HERE, OUT, SRC, BIN = e.HERE, e.OUT, e.SRC, e.BIN
ASKS = [("", "Riscrivi il file per intero, uguale, con la variabile `name` chiamata `nome` dappertutto. Solo il codice."),
        ("Questo file controlla i kernel.\n\n", "Riscrivilo per intero, uguale, ma chiama `nome` la variabile `name`. Solo il codice."),
        ("Ecco uno script Python del progetto.\n\n", "Rinomina la variabile `name` in `nome` in tutto il file e riscrivilo per intero. Solo il codice."),
        ("", "Rewrite the whole file, unchanged, with the variable `name` renamed to `nome` everywhere. Code only."),
        ("Here is a script of ours.\n\n", "Rename the variable `name` to `nome` in all of it and give me the full file. Code only."),
        ("Buongiorno, mi serve una modifica.\n\n", "La variabile `name` deve chiamarsi `nome`. Scrivi il file completo, senza altre modifiche. Solo il codice.")]
FILES = ["serve/test_chat_sync.py", "packaging/windows/sandbox/smoke.py", "chat.py", "serve/fake_multi_engine.py", "tools/ram_hog.py", "tools/needle_bench.py"]
SPOT = re.compile(r"head = src\[m\.end\(\):lp\]\n( *)(\w+) = re\.findall")
POINT, FROM = 753, 480


def cases(m):
    """[(its name, the request's tokens, the right answer's tokens)]"""
    ids, ref, right = e.text_of(m)
    s = m.Setup((HERE / "iq3.json").resolve(), SRC)
    from strata_tokenizer import Tokenizer
    cfg = json.loads(s.path.read_text(encoding="utf-8-sig"))
    folder = Path(cfg.get("tokenizer") or Path(cfg["args"][cfg["args"].index("--pack") + 1]) / "tokenizer")
    tok = Tokenizer.from_dir(folder if folder.is_absolute() else Path(cfg.get("cwd") or s.path.parent) / folder)
    asked = s.decode(ids)
    f = asked[asked.index("```python\n") + 10:asked.index("\n```\n\nRiscrivi")]
    out = [(f"nome {i + 1}", s.encode(f"{lead}```python\n{f}\n```\n\n{ask}"), ref) for i, (lead, ask) in enumerate(ASKS)]
    for path in FILES:
        text = (SRC / path).read_text(encoding="utf-8").replace("\r\n", "\n")
        out.append((path, s.encode(f"```python\n{text}\n```\n\nRiscrivi il file per intero, uguale. Solo il codice."),
                    tok.encode("```python\n" + text.rstrip("\n") + "\n```")))
    return out


def read(m, s, who, how, ids, ref, a):
    """One request read once: for each right token the chance that the app's draw gives another one."""
    import kld_vs_llama as k
    import numpy as np
    words, tokens, dump = [*ids, *ref], OUT / "errori2.txt", OUT / "errori2.bin"
    tokens.write_text(" ".join(map(str, words)), encoding="utf-8")
    exe = BIN / a.motore / f"mantissa{m.EXT}"
    _, env, cwd = s.command(exe, False, {}, OUT, f"{s.name}-mtp")
    k.MANTISSA_KV = "config"
    cmd = k.mantissa_cmd({"exe": str(exe), "args": s.args}, tokens, dump, len(words), 1, len(ids)) if how == "mantissa" else \
        k.llama_cmd(Path(a.dump), s.gguf, tokens, dump, len(words), 1, "f16", True)
    log, t0 = OUT / f"errori2-{re.sub(r'[^a-z0-9]+', '-', who)}.log", time.time()
    with open(log, "w", encoding="utf-8") as o:
        r = subprocess.run(cmd, env=env, cwd=cwd, stdout=o, stderr=o, timeout=900)
    if r.returncode:
        print(f"  {who}: exit {r.returncode}: " + " / ".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]), flush=True)
        return None
    rows = k.read_dump(dump)[1]
    if len(rows) != len(words):
        print(f"  {who}: {len(rows)} rows for {len(words)} tokens", flush=True)
        return None
    wrong, top = [], {}
    for r0 in range(0, len(ref), 32):
        n = min(32, len(ref) - r0)
        for i, row in enumerate(k.log_softmax(np.asarray(rows[len(ids) - 1 + r0:len(ids) - 1 + r0 + n]))):
            d = e.drawn(row)
            wrong.append(round(1 - d.get(ref[r0 + i], 0.0), 5))
            if wrong[-1] > 0.02:
                top[r0 + i] = [[s.decode([t]), round(x, 3)] for t, x in list(d.items())[:3]]
    del rows
    dump.unlink(missing_ok=True)
    return {"wrong": wrong, "top": top, "s": round(time.time() - t0)}


def run_reads(a, name, quant, engines, which):
    import misura_qwen as m
    m.free_gpu()
    f = OUT / f"errori2-{name}.jsonl"
    done = {(r["case"], r["engine"]) for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())} if f.is_file() else set()
    s = m.Setup((HERE / f"{quant}.json").resolve(), SRC)
    t0 = time.time()
    todo = [c for i, c in enumerate(cases(m)) if which is None or i in which]
    for n, (case, ids, ref) in enumerate(todo):
        for engine in engines if n % 2 == 0 else engines[::-1]:
            if (case, engine) in done:
                continue
            if (time.time() - t0) / 60 > a.minuti:
                print("time is up", flush=True)
                return table()
            r = read(m, s, f"{quant}-{case}-{engine}", engine, ids, ref, a)
            if r is None:
                continue
            with open(f, "a", encoding="utf-8") as o:
                o.write(json.dumps({"case": case, "engine": engine, "quant": quant, "ref": len(ref), "indent": indents(m, s, ref), **r}, ensure_ascii=False) + "\n")
            print(f"{quant} {case}, {engine}: {r['s']} s, wrong a file {sum(r['wrong']):.2f}" + (f", at {POINT} {100 * r['wrong'][POINT]:.1f}%" if case.startswith("nome") else ""), flush=True)
    table()


def indents(m, s, ref):
    """The tokens that are only spaces after a new line: a wrong one moves the line to another block."""
    said = [s.decode([t]) for t in ref]
    return [i for i, t in enumerate(said) if t.strip(" ") == "" and i and said[i - 1].endswith("\n")]


def pezzi(a):
    """From token 480 on, 300 tokens: the lines before the break are written too, so each answer comes to it its own way."""
    import misura_qwen as m
    m.free_gpu()
    m.q4.CTX = a.contesto
    f = OUT / "errori2-pezzi.jsonl"
    done = {(r["way"], r["block"], r["case"], r["n"]) for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())} if f.is_file() else set()
    s = m.Setup((HERE / "iq3.json").resolve(), SRC)
    asks, t0 = [c for c in cases(m) if c[0].startswith("nome")], time.time()
    for block, way in enumerate(["app", "nudo", "nudo", "app"]):
        jobs = [(c, n) for n in range(a.giri) for c in asks if (way, block, c[0], n) not in done]
        if not jobs:
            continue
        eng = e.start(m, s, way, a, f"pezzi-{block}")
        try:
            eng.ask(m.prompts_of(s, OUT)["warmup"], 64, e.APP)
            for (case, ids, ref), n in jobs:
                if (time.time() - t0) / 60 > a.minuti * (block + 1) / 4:
                    print("time is up for this start", flush=True)
                    break
                g = eng.ask([*ids, *ref[:FROM]], 300, e.APP)
                hit = SPOT.search(s.decode(g["ids"]))
                with open(f, "a", encoding="utf-8") as o:
                    o.write(json.dumps({"way": way, "block": block, "case": case, "n": n, "spaces": len(hit[1]) if hit else None, "called": hit[2] if hit else None, "ids": g["ids"]}) + "\n")
        finally:
            eng.close()
        print(f"{way}, start {block}: {(time.time() - t0) / 60:.1f} min", flush=True)
        time.sleep(3)
    table()


def rows_of(name):
    f = OUT / f"errori2-{name}.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.is_file() else []


def paired(v):
    """mean difference +- 2 standard errors"""
    return f"{statistics.mean(v):+.2f} +- {2 * statistics.stdev(v) / math.sqrt(len(v)):.2f}" if len(v) > 1 else "-"


def table():
    by = collections.defaultdict(dict)
    for name in ("coppie", "q4"):
        for r in rows_of(name):
            by[r["case"]][f"{r['quant']} {r['engine']}"] = r
    who = list(dict.fromkeys(w for v in by.values() for w in v))
    at = lambda r, case: 100 * r["wrong"][POINT] if case.startswith("nome") else None
    ind = lambda r: sum(r["wrong"][i] for i in r["indent"])
    print(f"\n## Read by both: the chance of the wrong indent at token {POINT} (%), wrong indents a file, wrong tokens a file\n| request | "
          + " | ".join(f"{w} {x}" for x in ("%", "indents", "tokens") for w in who) + " |\n" + "|---" * (3 * len(who) + 1) + "|")
    for case, v in by.items():
        cell = lambda g, d: [f"{g(v[w]):.{d}f}" if w in v and g(v[w]) is not None else "-" for w in who]
        print(f"| {case} | " + " | ".join(cell(lambda r: at(r, case), 1) + cell(ind, 3) + cell(lambda r: sum(r["wrong"]), 2)) + " |")
    pair = [(c, v["iq3 mantissa"], v["iq3 llama"]) for c, v in by.items() if "iq3 mantissa" in v and "iq3 llama" in v]
    if pair:
        print(f"\nMantissa less llama.cpp, same IQ3 file, by request ({len(pair)}):\n- wrong indent at {POINT}, points: "
              + paired([at(x, c) - at(y, c) for c, x, y in pair if c.startswith("nome")]) + "\n- wrong indents a file: " + paired([ind(x) - ind(y) for _, x, y in pair])
              + "\n- wrong tokens a file, copies as they are: " + paired([sum(x["wrong"]) - sum(y["wrong"]) for c, x, y in pair if not c.startswith("nome")]))
    print("\n## The worst places (over 5% for someone)\n| request | token | " + " | ".join(who) + " | what they would write |\n" + "|---" * (len(who) + 3) + "|")
    for case, v in by.items():
        n = min(len(r["wrong"]) for r in v.values())
        for i in range(n):
            if max(r["wrong"][i] for r in v.values()) > 0.05:
                print(f"| {case} | {i}{' indent' if i in next(iter(v.values()))['indent'] else ''} | " + " | ".join(f"{100 * v[w]['wrong'][i]:.1f}" if w in v else "-" for w in who) + " | "
                      + "; ".join(f"{t!r} {x}" for t, x in next((r["top"][str(i)] for r in v.values() if str(i) in r["top"]), [])).replace("|", "\\|") + " |")
    got = collections.defaultdict(list)
    for r in rows_of("pezzi"):
        got[r["way"], r["block"]].append(r["spaces"])
    if got:
        print("\n## The stretch with the break, written\n| way | start | written | 8 spaces | 12 spaces, broken | other |\n|---|---|---|---|---|---|")
        for (way, block), v in got.items():
            print(f"| {way} | {block} | {len(v)} | {v.count(8)} | {v.count(12)} | {len(v) - v.count(8) - v.count(12)} |")
        for way in ("app", "nudo"):
            v = [x for (w, _), y in got.items() if w == way for x in y]
            if v:
                print(f"- {way}: {v.count(12)} broken of {len(v)}, {100 * v.count(12) / len(v):.0f}%")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cosa", choices=["coppie", "q4", "pezzi", "leggi"])
    p.add_argument("--dump", default="")
    p.add_argument("--motore", default="copie-prima")
    p.add_argument("--giri", type=int, default=4)            # pezzi: answers to each request, a start
    p.add_argument("--minuti", type=float, default=12)
    p.add_argument("--contesto", type=int, default=131072)
    a = p.parse_args()
    if a.cosa == "coppie":
        run_reads(a, "coppie", "iq3", ["mantissa", "llama"], None)
    elif a.cosa == "q4":
        run_reads(a, "q4", "q4", ["llama"], (0, 3, 6))
    elif a.cosa == "pezzi":
        pezzi(a)
    else:
        table()


if __name__ == "__main__":
    main()
