"""tools/make_profile.py - the expert-cache profile (`expert-profile.bin` in a Qwen4 pack): every (layer, expert)
pair, ranked.

`--expert-cache auto` fills the VRAM slots it can afford with the profile's pairs in order, so the ranking decides
which experts start resident (the adaptive tier then swaps in what a conversation routes most).  A profile that
ranks fewer pairs than a card can hold caps the cache, so this tool always writes one that ranks every pair
(40 x 256 = 10,240 for Qwen4 35B-A3B).

The order: an optional base profile's ranking, then the pairs your routing traces used, most frequent first, then
every pair still missing, interleaved across the layers.  The base is only *appended to*, never reordered, so a
base that already ranks every pair hides the traces; `--reorder` ranks the traces first and lets the base fill the
rest.  The layer-split cost model reads this RANKING as if it were a frequency curve, and the coverage curve in
src/program/generate.cpp carries the measured hit rates that say how far off that goes.

    python tools/make_profile.py [TRACE ...] [--base PROFILE] [--reorder] [--equal] --out PATH

A routing trace comes from a one-shot engine run with `--dump-routing FILE` (a prompt typical of your use; the
routed experts of every layer and position are written).  Point the model config's `--expert-profile` at the
result.  `--equal` weighs every trace the same (each one's routes scaled to the same total) instead of summing
their counts, so one long session does not decide the order alone.
"""
import argparse
import struct
from collections import defaultdict
from pathlib import Path

N_LAYER, N_EXPERT = 40, 256           # Qwen4 35B-A3B: 40 decoder layers of 256 routed experts
MAGIC, VERSION = b"STRP", 1


def read_profile(path, n_expert=N_EXPERT, n_layer=N_LAYER):
    blob = Path(path).read_bytes()
    if blob[:4] != MAGIC:
        raise SystemExit(f"{path}: not a Strata profile")
    ver, nl, ne, slots, n = struct.unpack_from("<5I", blob, 4)
    if ver != VERSION:
        raise SystemExit(f"{path}: a version {ver} profile, this tool writes version {VERSION}")
    if (nl, ne) != (n_layer, n_expert):
        raise SystemExit(f"{path}: {nl}x{ne}, not {n_layer}x{n_expert}")
    return [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n)]


def read_trace(path, n_expert=N_EXPERT, n_layer=N_LAYER):
    """(layer, k, k expert ids, k weights) records, as `--dump-routing` writes them."""
    blob = Path(path).read_bytes()
    off, freq = 0, defaultdict(int)
    while off + 8 <= len(blob):
        layer, k = struct.unpack_from("<ii", blob, off)
        off += 8
        if k < 0 or off + 8 * k > len(blob):
            break                                       # a record cut short (the engine was stopped mid-write)
        for e in struct.unpack_from("<%di" % k, blob, off):
            if 0 <= layer < n_layer and 0 <= e < n_expert:
                freq[(layer, e)] += 1
        off += 8 * k                                    # the ids and the weights
    return freq


def write_profile(path, ranked, n_expert=N_EXPERT, n_layer=N_LAYER):
    table = [[-1] * n_expert for _ in range(n_layer)]
    for slot, (layer, e) in enumerate(ranked):
        table[layer][e] = slot
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<5I", VERSION, n_layer, n_expert, len(ranked), len(ranked)))
        for layer, e in ranked:
            f.write(struct.pack("<HH", layer, e))
        for layer in range(n_layer):
            f.write(struct.pack("<%di" % n_expert, *table[layer]))


def rank_profile(base_pairs, trace_freq, n_expert=N_EXPERT, no_base=False, reorder=False, n_layer=N_LAYER):
    """The ranked (layer, expert) list and the counts it was built from (`base`, `trace`, `fill`).

    Default: the base's order, then the traces' pairs most frequent first, then the fill.  With `reorder` (or
    `no_base`) the traces' pairs come first, so a base that already ranks every pair no longer hides them; the base
    (unless `no_base`) and then the fill follow.  A base is never reordered against itself - it only ever fills."""
    ranked, seen, counts = [], set(), defaultdict(int)

    def take(pairs, key):
        for p in pairs:
            p = (int(p[0]), int(p[1]))
            if p not in seen:
                seen.add(p)
                ranked.append(p)
                counts[key] += 1

    trace_pairs = [p for p, _ in sorted(trace_freq.items(), key=lambda kv: (-kv[1], kv[0]))]
    if no_base or reorder:
        take(trace_pairs, "trace")
    if not no_base:
        take(base_pairs, "base")
    if not (no_base or reorder):
        take(trace_pairs, "trace")
    take(((layer, e) for e in range(n_expert) for layer in range(n_layer)), "fill")
    return ranked, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traces", nargs="*", help="routing traces from --dump-routing")
    ap.add_argument("--base", default=None, help="a ranking to keep first (default: none)")
    ap.add_argument("--no-base", action="store_true", help="rank by the traces only (the default without --base)")
    ap.add_argument("--reorder", action="store_true",
                    help="rank the traces' pairs before the base's (the base, then the fill, follow); needed with a "
                         "base that already ranks every pair, where --base alone cannot change the order")
    ap.add_argument("--equal", action="store_true",
                    help="weigh every trace the same (its routes scaled to one total) instead of summing them")
    ap.add_argument("--out", required=True, help="the profile to write")
    ap.add_argument("--n-expert", type=int, default=N_EXPERT, help=f"experts per layer (default {N_EXPERT})")
    ap.add_argument("--n-layer", type=int, default=N_LAYER, help=f"layers (default {N_LAYER})")
    a = ap.parse_args()

    ne, nl = a.n_expert, a.n_layer
    no_base = a.no_base or not a.base
    freq = defaultdict(float)
    for t in a.traces:
        f = read_trace(t, ne, nl)
        total = sum(f.values())
        scale = 1.0 / total if a.equal and total > 0 else 1.0
        for p, c in f.items():
            freq[p] += c * scale
    base_pairs = [] if no_base else read_profile(a.base, ne, nl)
    ranked, counts = rank_profile(base_pairs, freq, ne, no_base=no_base, reorder=a.reorder, n_layer=nl)
    write_profile(a.out, ranked, ne, nl)
    assert read_profile(a.out, ne, nl) == ranked, "the profile did not survive the round trip"
    print(f"wrote {a.out}: {len(ranked)} ranked pairs ({counts['base']} from the base, {counts['trace']} from the "
          f"traces, {counts['fill']} filled in)")


if __name__ == "__main__":
    main()
