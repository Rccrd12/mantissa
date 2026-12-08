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


def nll(logits, toks, start):
    """the mean -log p of the token that came next, over rows start .. (the text the model wrote: a measure of
    how well each implementation predicts it, which near-ties between two tokens do not move)"""
    n = min(logits.shape[0], len(toks) - 1)
    lp = lsm(logits[:n].astype(np.float64))
    idx = np.arange(start, n)
    return float(-lp[idx, np.asarray(toks[1:n + 1])[idx]].mean()) if len(idx) else float("nan")


def worst_rows(other, mine, k=6):
    """the rows where the two disagree most: (row, KL, the other's top token, mine)"""
    n = min(other.shape[0], mine.shape[0])
    a, b = lsm(other[:n].astype(np.float64)), lsm(mine[:n].astype(np.float64))
    kl = (np.exp(a) * (a - b)).sum(-1)
    return [(int(i), float(kl[i]), int(a[i].argmax()), int(b[i].argmax())) for i in np.argsort(-kl)[:k]]


def read_llama(prefix):
    other = np.fromfile(prefix + ".logits", dtype=np.float32)
    lines = pathlib.Path(prefix + ".tokens").read_text().split("\n")
    n_tok = sum(len(x.split()) for x in lines)
    if other.size % n_tok:
        sys.exit(f"{prefix}.logits: {other.size} floats are not a whole number of rows of {n_tok} tokens")
    return other.reshape(n_tok, -1)


def fmt(r):
    return " ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["llama", "ref"])
    ap.add_argument("src")
    ap.add_argument("dir")
    ap.add_argument("--top1", type=float, default=0.95)
    ap.add_argument("--kl", type=float, default=0.05)
    ap.add_argument("--llama", default="", help="ref mode: llama_logits' PREFIX, its logits compared with both")
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    mine = np.fromfile(d / "logits.f32", dtype=np.float32)
    if a.mode == "llama":
        other = read_llama(a.src)
        mine = mine.reshape(-1, other.shape[1])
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
        if a.llama:
            ll = read_llama(a.llama)
            print("ref vs llama.cpp:", fmt(compare_logits(ll, other)))
            print("engine vs llama.cpp:", fmt(compare_logits(ll, mine)))
    toks = [int(t) for t in (d / "tokens.txt").read_text().split()] if (d / "tokens.txt").exists() else []
    if a.mode == "llama":
        lines = pathlib.Path(a.src + ".tokens").read_text().strip().split("\n")
        toks = [int(t) for line in lines for t in line.split()]
    if toks:
        n_prompt = len(pathlib.Path(a.src + ".tokens").read_text().split("\n")[0].split()) if a.mode == "llama" else \
            (len(pathlib.Path(a.llama + ".tokens").read_text().split("\n")[0].split()) if a.llama else 0)
        print(f"-log p of the next token over the written text (rows {n_prompt}..): theirs {nll(other, toks, n_prompt):.4f} "
              f"mine {nll(mine, toks, n_prompt):.4f}" + (f" llama.cpp {nll(ll, toks, n_prompt):.4f}" if a.mode == "ref" and a.llama else ""))
    res = compare_logits(other, mine)
    print("worst rows (row, KL, theirs, mine):", " ".join(f"({r} {k:.3g} {x} {y})" for r, k, x, y in worst_rows(other, mine)))
    print("logits:", fmt(res))
    sys.exit(0 if res["top1"] >= a.top1 and res["max_kl"] < a.kl else 1)


if __name__ == "__main__":
    main()
