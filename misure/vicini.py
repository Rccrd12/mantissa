"""vicini.py - is an engine that computes a little differently still right?  Each arm reads the same plain text through its decode
path (nothing is chosen); its perplexity, and its distance from the first arm beside the distance a harmless change makes (the
first engine with fewer experts on the card).

    python -B vicini.py --quant iq4 --ids FOLDER --testi wiki --bracci "pulito@expert-cache=1600,hc6@expert-cache=1600,pulito@expert-cache=1500"

Run in qwen-serata beside finale.py and misura_qwen.py.  FOLDER: the quality test's token ids (wiki.txt, it.txt, code.txt)."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path.cwd()
sys.path.insert(0, str(HERE))
OUT, SRC, BIN = HERE / "misure", HERE / "sorgenti-mantissa", HERE / "bin"
sys.path.insert(0, str(SRC / "tools"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quant", default="iq4")
    p.add_argument("--ids", required=True, type=Path)
    p.add_argument("--testi", default="wiki")
    p.add_argument("--bracci", required=True)
    p.add_argument("--parole", type=int, default=2048)
    a = p.parse_args()
    import kld_vs_llama as k
    import misura_qwen as m
    import numpy as np
    m.free_gpu()
    k.MANTISSA_KV = "config"
    every, first = 2, 512
    s = m.Setup((HERE / f"{a.quant}.json").resolve(), SRC)
    for text in a.testi.split(","):
        ids = [int(v) for v in (a.ids / f"{text}.txt").read_text(encoding="utf-8").replace(",", " ").split()][:a.parole]
        words = OUT / f"vicini-{a.quant}-{text}.txt"
        words.write_text(",".join(map(str, ids)), encoding="utf-8")
        at = k.kept_positions(len(ids), every)
        mask = np.asarray(at) >= first
        print(f"\n## {a.quant}, {text}: {len(ids)} words, scores from word {first} on\n| Braccio | perplessita' | KL dal primo | mediana | p99 | stessa prima scelta % | s |\n" + "|---" * 7 + "|", flush=True)
        base = None
        for n, arm in enumerate(a.bracci.split(",")):
            which, _, options = arm.partition("@")
            dump, log = OUT / f"vicini-{n}.bin", OUT / f"vicini-{a.quant}-{text}-{n}.log"
            exe = BIN / which / f"mantissa{m.EXT}"
            cmd = k.mantissa_cmd({"exe": str(exe), "args": s.args}, words, dump, len(ids), every, first)
            for x in ["adapt-swaps=0", *filter(None, options.split("+"))]:
                cmd = m.q4.put(cmd, "--" + x.split("=")[0], x.split("=")[1])
            _, env, cwd = s.command(exe, False, {"MANTISSA_PREFILL_CPU": "0", "MANTISSA_LINK": "0"}, OUT, f"{s.name}-mtp")
            t0 = time.time()
            with open(log, "w", encoding="utf-8") as f:
                r = subprocess.run(cmd, env=env, cwd=cwd, stdout=f, stderr=f, timeout=300)
            if r.returncode:
                print(f"| {arm} | exit {r.returncode}: " + " / ".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]) + " |", flush=True)
                continue
            took, rows = time.time() - t0, k.read_dump(dump)[1]
            base = rows if base is None else base
            v = k.summarize(k.score_pair(base, rows, at, ids), mask)
            print(f"| {arm} | {v['ppl_b']:.3f} | {v['kld_mean']:.4f} | {v['kld_median']:.5f} | {v['kld_p99']:.3f} | {100 * v['top1_same']:.1f} | {took:.0f} |", flush=True)
            del rows
        base = None
        for f in OUT.glob("vicini-*.bin"):
            f.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
