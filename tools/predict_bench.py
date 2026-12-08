"""tools/predict_bench.py - how well can layer l+1's experts be guessed while layer l runs? (proposal 2's go/no-go)

Reads a state dump written with MANTISSA_DUMP_STATES=PATH (src/program/generate.cpp, dump_states: one record per verify
window's layer, with the router's input rows, the routed ids and whether each was in VRAM) and the model's GGUF for
the routers, and measures, per window, on the UNION of the window's experts (what a prefetch would copy):

  * pregate:  layer l+1's router run on layer l's rows, top-k' per token (k' = k, 1.5k, 2k);
  * prev:     the experts layer l+1 used in the window before (temporal locality);
  * both:     the union of the two.

For each: the share of layer l+1's routed experts guessed (all of them, and those that were NOT in VRAM, the ones the
CPU computes today), and how many experts the guess holds that layer l+1 did not use (wasted copies). Also l+2 from l.

    python tools/predict_bench.py --dump states.bin --gguf <model>-00001-of-00002.gguf [--gguf <shard 2>]
"""
from __future__ import annotations

import argparse
import pathlib
import struct
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402

MAGIC = 0x3154534D


def read_records(path: pathlib.Path):
    with open(path, "rb") as fh:
        while True:
            head = fh.read(20)
            if len(head) < 20:
                return
            magic, layer, n_tok, k, n_embd = struct.unpack("<5i", head)
            if magic != MAGIC:
                raise SystemExit(f"{path}: not a state dump (magic {magic:#x})")
            ids = np.frombuffer(fh.read(4 * n_tok * k), dtype="<i4").reshape(n_tok, k)
            res = np.frombuffer(fh.read(n_tok * k), dtype=np.int8).reshape(n_tok, k)
            raw = fh.read(4 * n_tok * n_embd)
            if len(raw) < 4 * n_tok * n_embd:
                return
            x = np.frombuffer(raw, dtype="<f4").reshape(n_tok, n_embd)
            yield layer, ids, res, x


def load_routers(shards: list[pathlib.Path]) -> dict[int, np.ndarray]:
    """blk.<l>.ffn_gate_inp.weight as float32 (n_expert, n_embd)."""
    out: dict[int, np.ndarray] = {}
    for p in shards:
        g = GGUFFile(p)
        for t in g.tensors:
            if not (t.name.startswith("blk.") and t.name.endswith(".ffn_gate_inp.weight")):
                continue
            layer = int(t.name.split(".")[1])
            n_embd, n_exp = t.shape[0], t.shape[1]
            count = n_embd * n_exp
            with open(p, "rb") as fh:
                fh.seek(g.data_start + t.offset)
                if t.type_name == "F32":
                    w = np.frombuffer(fh.read(4 * count), dtype="<f4")
                elif t.type_name == "F16":
                    w = np.frombuffer(fh.read(2 * count), dtype="<f2").astype(np.float32)
                elif t.type_name == "BF16":
                    u = np.frombuffer(fh.read(2 * count), dtype="<u2").astype(np.uint32) << 16
                    w = u.view(np.float32)
                else:
                    raise SystemExit(f"{t.name}: router type {t.type_name} not handled")
            out[layer] = w.reshape(n_exp, n_embd).astype(np.float32)
    return out


def topk_union(logits: np.ndarray, kk: int) -> set[int]:
    idx = np.argpartition(-logits, kk - 1, axis=1)[:, :kk]
    return set(int(e) for e in idx.ravel())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True, type=pathlib.Path)
    ap.add_argument("--gguf", required=True, action="append", type=pathlib.Path)
    ap.add_argument("--max-windows", type=int, default=0, help="stop after this many windows (0: all)")
    a = ap.parse_args()

    routers = load_routers(a.gguf)
    if not routers:
        raise SystemExit("no ffn_gate_inp.weight in the GGUF files given")
    n_layers = max(routers) + 1

    # windows: records come layer 0..L-1 in order; a layer that does not follow the last one starts a new window
    windows: list[dict[int, tuple]] = []
    cur: dict[int, tuple] = {}
    last = -1
    for layer, ids, res, x in read_records(a.dump):
        if layer <= last and cur:
            windows.append(cur)
            cur = {}
            if a.max_windows and len(windows) >= a.max_windows:
                break
        cur[layer] = (ids, res, x)
        last = layer
    if cur and not (a.max_windows and len(windows) >= a.max_windows):
        windows.append(cur)
    print(f"{len(windows)} windows, {n_layers} layers")

    # stats[(predictor, ahead)][T] = [actual, guessed, actual_miss, guessed_miss, predicted, wasted]
    stats: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0] * 7))
    per_layer: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0] * 4))
    prev_used: dict[int, set[int]] = {}
    for w in windows:
        for l, (ids, res, x) in w.items():
            T, k = ids.shape
            for ahead in (1, 2):
                nl = l + ahead
                if nl not in w or nl not in routers:
                    continue
                ids2, res2, _ = w[nl]
                if ids2.shape[0] != T:
                    continue
                actual = set(int(e) for e in ids2.ravel())
                miss = set(int(e) for e, r in zip(ids2.ravel(), res2.ravel()) if r == 0)
                logits = x @ routers[nl].T
                guesses = {
                    "pregate k": topk_union(logits, k),
                    "pregate 1.5k": topk_union(logits, (3 * k) // 2),
                    "pregate 2k": topk_union(logits, 2 * k),
                }
                if ahead == 1 and nl in prev_used:
                    guesses["prev window"] = prev_used[nl]
                    guesses["pregate k + prev"] = guesses["pregate k"] | prev_used[nl]
                for name, P in guesses.items():
                    s = stats[(name, ahead)][T]
                    s[0] += len(actual); s[1] += len(P & actual)
                    s[2] += len(miss); s[3] += len(P & miss)
                    s[4] += len(P); s[5] += len(P - actual); s[6] += 1
                    if name == "pregate k" or name == "pregate k + prev":
                        pl = per_layer[(name, ahead)][nl]
                        pl[0] += len(miss); pl[1] += len(P & miss); pl[2] += len(actual); pl[3] += len(P & actual)
        for l, (ids, _, _) in w.items():
            prev_used[l] = set(int(e) for e in ids.ravel())

    def pct(a_, b_):
        return 100.0 * a_ / b_ if b_ else float("nan")

    print("\npredictor             ahead  window  routed/layer  guessed  CPU's/layer  guessed  guess size  not used")
    for (name, ahead), byT in sorted(stats.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        tot = [0.0] * 7
        for T in sorted(byT):
            tot = [p + q for p, q in zip(tot, byT[T])]
        for T in list(sorted(byT)) + ["all"]:
            s = tot if T == "all" else byT[T]
            n = max(1.0, s[6])
            print(f"{name:21s} {ahead:5d}  {str(T):>6}  {s[0] / n:12.1f}  {pct(s[1], s[0]):6.1f}%  {s[2] / n:11.1f}  "
                  f"{pct(s[3], s[2]):6.1f}%  {s[4] / n:10.1f}  {s[5] / n:8.1f}")
    print("\nper layer, ahead 1 (share of the CPU's experts guessed / of all routed guessed):")
    for name in ("pregate k", "pregate k + prev"):
        rows = per_layer.get((name, 1), {})
        if not rows:
            continue
        line = " ".join(f"{l}:{pct(v[1], v[0]):.0f}/{pct(v[3], v[2]):.0f}" for l, v in sorted(rows.items()))
        print(f"  {name}: {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
