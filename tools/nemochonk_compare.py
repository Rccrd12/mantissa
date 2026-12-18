"""tools/nemochonk_compare.py - mantissa-nemochonk's logits (--dump DIR) against ref/nemochonk.py's for the same tokens,
or against llama.cpp's (tools/gemma4/llama_logits' PREFIX.logits).

    python tools/nemochonk_compare.py MODEL.gguf ENGINE_DUMP_DIR [--llama PREFIX] [--rows N]

The reference runs teacher-forced over DIR/tokens.txt (the prompt, then what the engine generated); each row of
logits is compared: the largest |log p| difference, the largest KL(reference || engine), and how often the two agree
on the best token.  --rows N compares the first N rows only (the reference in float64 over 95B parameters is slow:
a few seconds a token on a fast PC, more when the experts come from the SSD).  Exits 1 when the best tokens agree
less than 90% of the time or a KL passes 0.1: the engine quantizes each product's input to Q8_1, as llama.cpp does,
which the float64 reference does not, so the two differ by more than llama.cpp and the reference do.
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))


def lsm(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def compare(a, b):
    a, b = lsm(a.astype(np.float64)), lsm(b.astype(np.float64))
    kl = (np.exp(a) * (a - b)).sum(-1)
    return {"rows": a.shape[0], "max_dlogp": float(np.abs(a - b).max()), "max_kl": float(kl.max()),
            "mean_kl": float(kl.mean()), "top1": float((a.argmax(-1) == b.argmax(-1)).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("dump")
    ap.add_argument("--llama", default="", help="llama_logits' PREFIX instead of the reference")
    ap.add_argument("--rows", type=int, default=0)
    a = ap.parse_args()
    d = pathlib.Path(a.dump)
    toks = [int(t) for t in (d / "tokens.txt").read_text().split()]
    eng = np.fromfile(d / "logits.f32", dtype=np.float32)
    if a.llama:
        ref = np.fromfile(a.llama + ".logits", dtype=np.float32)
        ll_toks = [int(t) for t in pathlib.Path(a.llama + ".tokens").read_text().split()]
        n_vocab = ref.size // len(ll_toks)
        ref = ref.reshape(-1, n_vocab)
        eng = eng.reshape(-1, n_vocab)
        if ll_toks[:min(len(ll_toks), len(toks))] != toks[:min(len(ll_toks), len(toks))]:
            print("the two runs read different tokens: compare only up to where they part")
        n = min(ref.shape[0], eng.shape[0])
    else:
        from ref.nemochonk import Ref
        r = Ref(a.gguf)
        n = len(toks) if a.rows <= 0 else min(a.rows, len(toks))
        ref = r.forward(toks[:n])
        eng = eng.reshape(-1, ref.shape[1])
        n = min(n, eng.shape[0])
    if a.rows > 0:
        n = min(n, a.rows)
    res = compare(ref[:n], eng[:n])
    print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in res.items()))
    sys.exit(0 if res["top1"] >= 0.9 and res["max_kl"] < 0.1 else 1)


if __name__ == "__main__":
    main()
