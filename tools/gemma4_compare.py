"""tools/gemma4_compare.py - mantissa-gemma4's dumps (--dump DIR) against llama.cpp's logits or ref/gemma4.py.

    python tools/gemma4_compare.py llama PREFIX DIR      # PREFIX.logits from tools/gemma4/llama_logits, same tokens
    python tools/gemma4_compare.py ref MODEL.gguf DIR    # ref/gemma4.py over DIR/tokens.txt: every layer, then logits

Prints, for the logits, the largest |log p| difference, the largest and mean KL(other || engine) and how often the top
tokens agree; for ref, each layer's output's relative error first (the first layer that goes wrong is the bug).
Exits 1 when the top tokens agree less than --top1 (0.95) of the time or a KL passes --kl (0.05).
"""
import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def lsm(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def compare_logits(other, mine):
    n = min(other.shape[0], mine.shape[0])
    a, b = lsm(other[:n].astype(np.float64)), lsm(mine[:n].astype(np.float64))
    kl = (np.exp(a) * (a - b)).sum(-1)
    return {"rows": n, "max_dlogp": float(np.abs(a - b).max()), "max_kl": float(kl.max()), "mean_kl": float(kl.mean()),
            "top1": float((a.argmax(-1) == b.argmax(-1)).mean())}


def fmt(r):
    return " ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["llama", "ref"])
    ap.add_argument("src")
    ap.add_argument("dir")
    ap.add_argument("--top1", type=float, default=0.95)
    ap.add_argument("--kl", type=float, default=0.05)
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    mine = np.fromfile(d / "logits.f32", dtype=np.float32)
    if a.mode == "llama":
        other = np.fromfile(a.src + ".logits", dtype=np.float32)
        lines = pathlib.Path(a.src + ".tokens").read_text().split("\n")
        n_tok = sum(len(x.split()) for x in lines)
        n_vocab = other.size // n_tok if other.size % n_tok == 0 else None
        if n_vocab is None:
            sys.exit(f"{a.src}.logits: {other.size} floats are not a whole number of rows of {n_tok} tokens")
        other = other.reshape(-1, n_vocab)
        mine = mine.reshape(-1, n_vocab)
    else:
        from ref.gemma4 import Ref
        toks = [int(t) for t in (d / "tokens.txt").read_text().split()]
        dump = {}
        r = Ref(a.src, dump)
        other = r.forward(toks)
        mine = mine.reshape(-1, other.shape[1])
        E = r.c.n_embd
        for L in range(r.c.n_layers):
            f = d / f"blk.{L}.out.f32"
            if not f.exists():
                continue
            m = np.fromfile(f, dtype=np.float32).reshape(-1, E)
            ref = dump[f"blk.{L}.out"][: m.shape[0]].astype(np.float64)
            err = np.abs(m - ref).max() / (np.abs(ref).max() + 1e-30)
            print(f"blk.{L}.out: rel err {err:.3g}")
    res = compare_logits(other, mine)
    print("logits:", fmt(res))
    sys.exit(0 if res["top1"] >= a.top1 and res["max_kl"] < a.kl else 1)


if __name__ == "__main__":
    main()
