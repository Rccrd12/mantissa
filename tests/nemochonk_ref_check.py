"""tests/nemochonk_ref_check.py - ref/nemochonk.py against llama.cpp's own logits for the same tokens.

    python tests/nemochonk_ref_check.py PREFIX MODEL.gguf

PREFIX is tools/gemma4/llama_logits' output (PREFIX.tokens, PREFIX.logits): the reference runs teacher-forced over
the prompt and the generated tokens, and each row of logits is compared with llama.cpp's: the largest |log p|
difference, the largest KL(llama.cpp || ref), and how often the two agree on the top token. Exits 1 when the top
tokens agree less than 95% of the time or a KL passes 0.05 (llama.cpp's F16 KV cache and its F32 state, against
float64, stay far under both). tests/nemochonk_ref_test.py runs it on a tiny random model; the GPU runner on the real
95B-A7B.
"""
import sys
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from ref.nemochonk import Ref  # noqa: E402


def lsm(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def check(prefix, gguf, verbose=True):
    lines = pathlib.Path(prefix + ".tokens").read_text().strip().split("\n")
    toks = [int(t) for line in lines for t in line.split()]
    r = Ref(gguf)
    lr = r.forward(toks)
    ll = np.fromfile(prefix + ".logits", dtype=np.float32).reshape(-1, lr.shape[1])
    n = min(ll.shape[0], lr.shape[0])
    a, b = lsm(ll[:n].astype(np.float64)), lsm(lr[:n])
    kl = (np.exp(a) * (a - b)).sum(-1)
    top1 = float((a.argmax(-1) == b.argmax(-1)).mean())
    res = {"rows": n, "max_dlogp": float(np.abs(a - b).max()), "max_kl": float(kl.max()),
           "mean_kl": float(kl.mean()), "top1": top1}
    if verbose:
        print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in res.items()))
    return res


if __name__ == "__main__":
    r = check(sys.argv[1], sys.argv[2])
    sys.exit(0 if r["top1"] >= 0.95 and r["max_kl"] < 0.05 else 1)
