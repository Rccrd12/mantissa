"""tools/gemma4/dump_ab.py - two mantissa-gemma4 dumps (--dump DIR) of the same tokens against each other: the KL of B
from A over every position, how often their top tokens agree, and the same for each layer's output's relative error.

    python tools/gemma4/dump_ab.py A_DIR B_DIR [--vocab 262144]

The check for a change of the engine's arithmetic (MANTISSA_G4_MMQ=0 MANTISSA_G4_ATTN_TC=0 for A, the default for B).
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from gemma4_compare import compare_logits  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--vocab", type=int, default=262144)
    args = ap.parse_args()
    a, b = pathlib.Path(args.a), pathlib.Path(args.b)
    la = np.fromfile(a / "logits.f32", dtype=np.float32).reshape(-1, args.vocab)
    lb = np.fromfile(b / "logits.f32", dtype=np.float32).reshape(-1, args.vocab)
    r = compare_logits(la, lb)
    print(f"logits: {r['rows']} rows, mean KL {r['mean_kl']:.5f}, max KL {r['max_kl']:.4f}, "
          f"top-1 agree {100 * r['top1']:.2f}%, max |dlogp| {r['max_dlogp']:.3f}")
    worst = 0.0
    for fa in sorted(a.glob("blk.*.out.f32"), key=lambda p: int(p.name.split(".")[1])):
        fb = b / fa.name
        if not fb.exists():
            continue
        xa, xb = np.fromfile(fa, dtype=np.float32), np.fromfile(fb, dtype=np.float32)
        n = min(xa.size, xb.size)
        rel = float(np.linalg.norm(xa[:n] - xb[:n]) / max(np.linalg.norm(xa[:n]), 1e-30))
        worst = max(worst, rel)
        print(f"  {fa.name}: relative error {rel:.2e}")
    print(f"layers: worst relative error {worst:.2e}")


if __name__ == "__main__":
    main()
