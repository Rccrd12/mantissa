"""errori.py - why a Python file written again by Qwen4 comes out broken: the model, the quant, the drafter or our engine?

Run in qwen-serata, beside misura_qwen.py and prova_q4.py, with Mantissa's Python (-B) and Mantissa closed.

    python -B errori.py leggi-p  --quant iq3,q4 --dump <llm_logits_dump.exe>   the chance each engine gives every right token
    python -B errori.py estrai   --punti 740,752 --secondi 60                  many draws just before those tokens, four ways
    python -B errori.py interi   --giri 12                                     whole files, with and without drafts, then at temperature 0
    python -B errori.py leggi                                                  the tables again, no GPU

The right file is the text asked for with `name` renamed; its tokens are numbered from 0 at "```python".  Everything is appended to
misure/errori-*.jsonl: a step that is there is not run again."""
import argparse
import ast
import collections
import copy
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path.cwd()
sys.path.insert(0, str(HERE))
OUT, SRC, BIN = HERE / "misure", HERE / "sorgenti-mantissa", HERE / "bin"
sys.path.insert(0, str(SRC / "tools"))
APP = "temperature=1 top_p=0.95 top_k=20"
WAYS = {"app": (True, True, {}), "senza copie": (True, False, {}), "senza MTP": (False, True, {}), "nudo": (False, False, {}),   # (MTP, copies)
        "testa intera": (True, True, {"MANTISSA_HEAD2": "0"})}                                # (the word chosen in one pass, not two)


def text_of(m):
    """(the request's tokens, the right answer's tokens, the right answer), by the IQ3 file's config: the same tokens for every file"""
    s = m.Setup((HERE / "iq3.json").resolve(), SRC)
    from strata_tokenizer import Tokenizer
    cfg = json.loads(s.path.read_text(encoding="utf-8-sig"))
    folder = Path(cfg.get("tokenizer") or Path(cfg["args"][cfg["args"].index("--pack") + 1]) / "tokenizer")
    folder = folder if folder.is_absolute() else Path(cfg.get("cwd") or s.path.parent) / folder
    ids = m.prompts_of(s, OUT)["modifica"]
    asked = s.decode(ids)
    f = asked[asked.index("```python\n") + 10:asked.index("\n```\n\nRiscrivi")]
    right = "```python\n" + re.sub(r"\bname\b", "nome", f).rstrip("\n") + "\n```"
    return ids, Tokenizer.from_dir(folder).encode(right), right


def shape(text):
    """The code as Python sees it, without docstrings and with `name` and `nome` the same; None when it is not Python."""
    code = re.sub(r"^\s*```(?:python)?\n", "", text).split("\n```")[0]
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
            n.body = n.body[1:] or [ast.Pass()]
    return re.sub(r"\bname\b", "nome", ast.dump(tree))


def drawn(lp):
    """The app's own draw from a row of log-probabilities: top-k 20, then top-p 0.95, temperature 1 -> {token: chance}"""
    import numpy as np
    top = np.argpartition(lp, -20)[-20:]
    top = top[np.argsort(lp[top])[::-1]]
    p = np.exp(lp[top])
    p /= p.sum()
    keep = int(np.searchsorted(np.cumsum(p), 0.95)) + 1
    p = p[:keep] / p[:keep].sum()
    return {int(t): float(x) for t, x in zip(top[:keep], p)}


def leggi_p(a):
    import kld_vs_llama as k
    import misura_qwen as m
    import numpy as np
    m.free_gpu()
    k.MANTISSA_KV = "config"
    f = OUT / "errori-p.jsonl"
    done = {json.loads(x)["who"] for x in f.read_text(encoding="utf-8").splitlines()} if f.is_file() else set()
    for q in a.quant.split(","):
        s = m.Setup((HERE / f"{q}.json").resolve(), SRC)
        ids, ref, _ = text_of(m)
        words = [*ids, *ref]
        tokens, dump = OUT / f"errori-{q}.txt", OUT / "errori.bin"
        tokens.write_text(" ".join(map(str, words)), encoding="utf-8")   # (llama.cpp reads only spaces)
        runs = [(f"{q} mantissa", "decode")]
        if q in a.llama.split(","):
            runs += [(f"{q} mantissa, letto come prompt", "prefill"), (f"{q} mantissa, cache q4_0", "kv")]
        if a.dump and q in a.llama.split(","):
            runs += [(f"{q} llama.cpp", "f16"), (f"{q} llama.cpp, cache a 4 bit", "q4_0")]
        for who, how in runs:
            if who in done:
                continue
            _, env, cwd = s.command(BIN / a.motore / f"mantissa{m.EXT}", False, {}, OUT, f"{s.name}-mtp")
            k.MANTISSA_KV = "q4_0" if how == "kv" else "config"
            if how in ("decode", "prefill", "kv"):
                cmd = k.mantissa_cmd({"exe": str(BIN / a.motore / f"mantissa{m.EXT}"), "args": s.args}, tokens, dump, len(words), 1,
                                     len(words) if how == "prefill" else len(ids))
            else:
                cmd = k.llama_cmd(Path(a.dump), s.gguf, tokens, dump, len(words), 1, how, True)
            log, t0 = OUT / f"errori-{re.sub(r'[^a-z0-9]+', '-', who)}.log", time.time()
            print(f"{who} ...", flush=True)
            with open(log, "w", encoding="utf-8") as o:
                r = subprocess.run(cmd, env=env, cwd=cwd, stdout=o, stderr=o, timeout=600)
            if r.returncode:
                print(f"  exit {r.returncode}: " + " / ".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]), flush=True)
                continue
            rows, risky, right = k.read_dump(dump)[1], {}, []
            at = k.kept_positions(len(words), 1)
            if len(rows) != len(at):
                print(f"  {len(rows)} rows for {len(at)} tokens", flush=True)
                continue
            for r0 in range(0, len(ref), 32):
                n = min(32, len(ref) - r0)
                lp = k.log_softmax(np.asarray(rows[len(ids) - 1 + r0:len(ids) - 1 + r0 + n]))
                for i, row in enumerate(lp):
                    d, want = drawn(row), ref[r0 + i]
                    right.append(round(d.get(want, 0.0), 5))
                    if right[-1] < 0.995:
                        risky[r0 + i] = [round(math.exp(row[want]), 4), *([t, s.decode([t]), round(x, 4)] for t, x in list(d.items())[:4])]
            with open(f, "a", encoding="utf-8") as o:
                o.write(json.dumps({"who": who, "quant": q, "s": round(time.time() - t0), "right": right, "risky": risky}, ensure_ascii=False) + "\n")
            print(f"  {time.time() - t0:.0f} s, wrong choices expected in a file {sum(1 - x for x in right):.2f}", flush=True)
            del rows
            dump.unlink(missing_ok=True)
    table_p(m)


def table_p(m):
    f = OUT / "errori-p.jsonl"
    if not f.is_file():
        return
    runs = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
    s = m.Setup((HERE / "iq3.json").resolve(), SRC)
    _, ref, _ = text_of(m)
    print("\n## The chance of not writing the right token, with the app's draw (%)\n| token | after | right | " + " | ".join(r["who"] for r in runs) + " | instead (first engine) |\n" + "|---" * (len(runs) + 4) + "|")
    worst = sorted(range(len(ref)), key=lambda i: -max(1 - r["right"][i] for r in runs))[:30]
    worst = [i for i in worst if max(1 - r["right"][i] for r in runs) > 0.005]
    for i in sorted(worst):
        first = runs[0]["risky"].get(str(i), [])
        other = [f"{t!r} {100 * x:.1f}" for _, t, x in first[1:] if t != s.decode([ref[i]])]
        print(f"| {i} | {s.decode(ref[max(0, i - 5):i])!r} | {s.decode([ref[i]])!r} | " + " | ".join(f"{100 * (1 - r['right'][i]):.1f}" for r in runs) + f" | {', '.join(other)} |")
    print("| all | | | " + " | ".join(f"{sum(1 - x for x in r['right']):.2f} a file" for r in runs) + " | |")


def setup_for(m, s, copies):
    t = copy.copy(s)
    if not copies:
        t.args = m.q4.put(t.args, "--suffix-draft", 0)
    return t


def start(m, s, way, a, tag):
    mtp, copies, env = WAYS[way]
    return m.q4.Engine(*setup_for(m, s, copies).command(BIN / a.motore / f"mantissa{m.EXT}", mtp, env, OUT, f"{s.name}-mtp"),
                       OUT / f"errori-{tag}-{way.replace(' ', '-')}.log")


def estrai(a):
    """Before each point, from 1 to 8 tokens earlier: the token is then drawn in every place of a round's window."""
    import misura_qwen as m
    m.free_gpu()
    m.q4.CTX = a.contesto
    f = OUT / "errori-estratti.jsonl"
    done = {(r["quant"], r["way"], r["at"]) for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())} if f.is_file() else set()
    for q in a.quant.split(","):
        s = m.Setup((HERE / f"{q}.json").resolve(), SRC)
        ids, ref, _ = text_of(m)
        for way in a.modi.split(","):
            todo = [p for p in map(int, a.punti.split(",")) if (q, way, p) not in done]
            if not todo:
                continue
            eng = start(m, s, way, a, f"estrai-{q}")
            try:
                eng.ask(m.prompts_of(m.Setup((HERE / "iq3.json").resolve(), SRC), OUT)["warmup"], 64, APP)
                eng.ask(ids, 400, APP)                              # (the experts a rewrite uses, and the lookup's costs)
                for p in todo:
                    said, lost, asked, t0 = collections.Counter(), 0, 0, time.time()
                    for back in range(1, 9):
                        n = 0
                        while time.time() - t0 < a.secondi * back / 8 and n < a.massimo // 8:
                            got = eng.ask([*ids, *ref[:p - back]], back + 2, APP)["ids"]
                            n, asked = n + 1, asked + 1
                            if got[:back] == ref[p - back:p] and len(got) > back:
                                said[got[back]] += 1
                            else:
                                lost += 1                           # (it left the right text before the point)
                    r = {"quant": q, "way": way, "at": p, "right": said[ref[p]], "n": sum(said.values()), "lost": lost, "s": round(time.time() - t0),
                         "said": {str(t): [s.decode([t]), c] for t, c in said.most_common(8)}}
                    with open(f, "a", encoding="utf-8") as o:
                        o.write(json.dumps(r, ensure_ascii=False) + "\n")
                    print(f"{q} {way}, token {p}: wrong {r['n'] - r['right']} of {r['n']}, lost {lost}, {asked} asked in {r['s']} s, {r['said']}", flush=True)
            finally:
                eng.close()
            time.sleep(3)
    table_estratti()


def table_estratti():
    f = OUT / "errori-estratti.jsonl"
    if not f.is_file():
        return
    print("\n## Drawn just before the point\n| quant | way | token | draws | wrong | % | +- | first choices |\n" + "|---" * 8 + "|")
    for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
        p = 1 - r["right"] / max(r["n"], 1)
        print(f"| {r['quant']} | {r['way']} | {r['at']} | {r['n']} | {r['n'] - r['right']} | {100 * p:.1f} | {196 * math.sqrt(max(p * (1 - p), 1e-4) / max(r['n'], 1)):.1f} | "
              + ", ".join(f"{t!r} {c}" for t, c in r["said"].values()) + " |")


def interi(a):
    import misura_qwen as m
    m.free_gpu()
    m.q4.CTX = a.contesto
    f = OUT / "errori-interi.jsonl"
    done = {(r["quant"], r["way"], r["how"], r["n"]) for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())} if f.is_file() else set()
    t0 = time.time()
    for q in a.quant.split(","):
        s = m.Setup((HERE / f"{q}.json").resolve(), SRC)
        ids, ref, right = text_of(m)
        want = shape(right)
        for block in range(a.blocchi):
            ways = a.modi.split(",")
            for way in ways if block % 2 == 0 else ways[::-1]:
                jobs = [(APP, block * a.giri + i) for i in range(a.giri)] + ([("temperature=0", i) for i in range(2)] if block == 0 else [])
                jobs = [j for j in jobs if (q, way, *j) not in done]
                if not jobs or (time.time() - t0) / 60 > a.minuti:
                    continue
                eng = start(m, s, way, a, f"interi-{q}-{block}")
                try:
                    eng.ask(m.prompts_of(m.Setup((HERE / "iq3.json").resolve(), SRC), OUT)["warmup"], 64, APP)
                    for how, n in jobs:
                        if (time.time() - t0) / 60 > a.minuti:
                            print("time is up", flush=True)
                            break
                        g = eng.ask(ids, 1800, how)
                        text = s.decode(g["ids"])
                        got = shape(text)
                        first = next((i for i, (x, y) in enumerate(zip(ref, g["ids"])) if x != y), None)
                        r = {"quant": q, "way": way, "how": how, "n": n, "tokens": len(g["ids"]), "gen_tps": g["gen_tps"], "works": got == want,
                             "python": got is not None, "same": text.strip() == right.strip(), "first": first, "ids": g["ids"]}
                        with open(f, "a", encoding="utf-8") as o:
                            o.write(json.dumps(r) + "\n")
                        print(f"{q} {way} {how.split()[0]} {n}: {'works' if r['works'] else 'BROKEN'}, first difference {first}, {g['gen_tps']} tok/s", flush=True)
                finally:
                    eng.close()
                time.sleep(3)
    table_interi(m)


def table_interi(m):
    import difflib
    f = OUT / "errori-interi.jsonl"
    if not f.is_file():
        return
    by = collections.defaultdict(list)
    for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
        by[r["quant"], r["way"], r["how"].split()[0]].append(r)
    print("\n## Whole files\n| quant | way | | files | broken | not Python | the same as asked | tok/s |\n" + "|---" * 8 + "|")
    for (q, way, how), v in by.items():
        print(f"| {q} | {way} | {how} | {len(v)} | {sum(not r['works'] for r in v)} | {sum(not r['python'] for r in v)} | {sum(r['same'] for r in v)} | "
              f"{sum(r['gen_tps'] or 0 for r in v) / len(v):.0f} |")
    s = m.Setup((HERE / "iq3.json").resolve(), SRC)
    _, ref, _ = text_of(m)
    print("\n## Where the broken ones leave the right file")
    for (q, way, how), v in by.items():
        for r in v:
            if not r["works"]:
                ops = [(i1, s.decode(ref[i1:i2][:8]), s.decode(r["ids"][j1:j2][:8])) for op, i1, i2, j1, j2 in
                       difflib.SequenceMatcher(None, ref, r["ids"], autojunk=False).get_opcodes() if op != "equal"]
                print(f"- {q} {way} {how} {r['n']}: {ops[:6]}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cosa", choices=["leggi-p", "estrai", "interi", "leggi"])
    p.add_argument("--quant", default="iq3")
    p.add_argument("--llama", default="iq3")              # leggi-p: the files llama.cpp reads too
    p.add_argument("--dump", default="")
    p.add_argument("--motore", default="copie-prima")
    p.add_argument("--punti", default="")
    p.add_argument("--modi", default="app,nudo")
    p.add_argument("--secondi", type=float, default=60)   # estrai: for each point
    p.add_argument("--massimo", type=int, default=400)
    p.add_argument("--giri", type=int, default=6)         # interi: files a block
    p.add_argument("--blocchi", type=int, default=2)
    p.add_argument("--minuti", type=float, default=10)
    p.add_argument("--contesto", type=int, default=131072)
    a = p.parse_args()
    if a.cosa == "leggi":
        import misura_qwen as m
        table_p(m)
        table_estratti()
        table_interi(m)
    else:
        {"leggi-p": leggi_p, "estrai": estrai, "interi": interi}[a.cosa](a)


if __name__ == "__main__":
    main()
