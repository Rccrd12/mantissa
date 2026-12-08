"""tools/gemma4/cache_sim.py - replay the experts a generation picked (mantissa-gemma4 --trace) under cache policies,
to see what a better policy would save before writing it in CUDA.

  cache_sim.py TRACE [TRACE ...] [--slots 862] [--layers 30] [--experts 128]

A trace is a record per forward pass: int32 pos0, int32 T, then [layer][T][n_used] uint8 expert ids.  The replay
counts, for the decode passes (T == 1) after the prompt, the experts that were not in the cache - each one a copy over
PCIe in the engine - per token, for each policy at the given number of slots (and at a few other sizes):

  lru       the engine's: one list over all layers, the least recently used out
  lfu       the most used stay: counts with a decay (x0.98 a token), the least counted out
  lru-l     LRU within each layer's equal share of the slots
  opt       Belady's: the one used again furthest in the future out (no policy can do better: the bound)
  static    the slots hold the experts most used over the whole trace, never replaced (what a learned warm start gets)

Every policy starts from the cache the prompt left (the prompt's passes go through it first).
"""
import argparse
import heapq
import pathlib
import struct
import sys
from collections import Counter, OrderedDict, defaultdict


def read(path, layers, n_used):
    """[(pos0, T, [[set of (layer, expert) for each token]]...)] - one entry per pass, its tokens' expert keys."""
    b = pathlib.Path(path).read_bytes()
    off, out = 0, []
    while off + 8 <= len(b):
        pos0, T = struct.unpack_from("<ii", b, off)
        off += 8
        n = layers * T * n_used
        ids = b[off:off + n]
        off += n
        # per pass: per layer, the union of its tokens' picks (the engine fetches each once for the pass)
        need = []
        for li in range(layers):
            s = set()
            for t in range(T):
                base = (li * T + t) * n_used
                s.update(ids[base:base + n_used])
            need.append([li * 256 + e for e in sorted(s)])
        out.append((pos0, T, need))
    return out


def requests(passes):
    """The flat request stream: (pass index, layer, key), in the order the engine asks."""
    for pi, (_, _, need) in enumerate(passes):
        for li, keys in enumerate(need):
            for k in keys:
                yield pi, li, k


def sim_lru(passes, slots, decode, per_layer=False, layers=30):
    caches = [OrderedDict() for _ in range(layers if per_layer else 1)]
    cap = [slots // layers] * layers if per_layer else [slots]
    miss = 0
    for pi, li, k in requests(passes):
        c = caches[li if per_layer else 0]
        if k in c:
            c.move_to_end(k)
            continue
        if decode[pi]:
            miss += 1
        c[k] = 1
        if len(c) > cap[li if per_layer else 0]:
            c.popitem(last=False)
    return miss


def sim_lfu(passes, slots, decode, decay=0.98):
    score = defaultdict(float)
    cache = set()
    miss = 0
    scale = 1.0                                   # (decay as a growing increment: no pass over all the counts)
    for pi, (_, _, need) in enumerate(passes):
        scale /= decay
        for keys in need:
            for k in keys:
                score[k] += scale
                if k in cache:
                    continue
                if decode[pi]:
                    miss += 1
                if len(cache) >= slots:
                    cur = set(keys)
                    victim = min((x for x in cache if x not in cur), key=score.__getitem__)
                    cache.discard(victim)
                cache.add(k)
    return miss


def sim_opt(passes, slots, decode):
    stream = list(requests(passes))
    nxt = [0] * len(stream)
    last = {}
    for i in range(len(stream) - 1, -1, -1):
        k = stream[i][2]
        nxt[i] = last.get(k, 1 << 60)
        last[k] = i
    cache = {}                                    # key -> next use
    heap = []                                     # (-next use, key), lazily cleaned
    miss = 0
    for i, (pi, _, k) in enumerate(stream):
        if k not in cache:
            if decode[pi]:
                miss += 1
            if len(cache) >= slots:
                while True:
                    nu, v = heapq.heappop(heap)
                    if cache.get(v) == -nu:
                        del cache[v]
                        break
        cache[k] = nxt[i]
        heapq.heappush(heap, (-nxt[i], k))
    return miss


def sim_static(passes, slots, decode):
    cnt = Counter(k for _, _, k in requests(passes))
    keep = {k for k, _ in cnt.most_common(slots)}
    return sum(1 for pi, _, k in requests(passes) if decode[pi] and k not in keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--slots", type=int, default=862)
    ap.add_argument("--layers", type=int, default=30)
    ap.add_argument("--used", type=int, default=8)
    ap.add_argument("--mb", type=float, default=4.6, help="MB an expert copies (Gemma 4 26B-A4B UD-Q4_K_XL: ~4.6)")
    ap.add_argument("--gbps", type=float, default=6.7, help="host to GPU GB/s")
    a = ap.parse_args()
    sizes = sorted({a.slots // 2, a.slots, int(a.slots * 1.5), a.slots * 2})
    for path in a.traces:
        passes = read(path, a.layers, a.used)
        decode = [T == 1 and i > 0 for i, (_, T, _) in enumerate(passes)]
        n_dec = sum(decode)
        req = sum(len(k) for i, (_, _, need) in enumerate(passes) if decode[i] for k in need)
        print(f"{pathlib.Path(path).name}: {len(passes)} passes, {n_dec} decoded tokens, "
              f"{req / max(n_dec, 1):.0f} experts a token")
        for slots in sizes:
            row = []
            for name, f in (("lru", lambda: sim_lru(passes, slots, decode)),
                            ("lru-l", lambda: sim_lru(passes, slots, decode, True, a.layers)),
                            ("lfu", lambda: sim_lfu(passes, slots, decode)),
                            ("static", lambda: sim_static(passes, slots, decode)),
                            ("opt", lambda: sim_opt(passes, slots, decode))):
                m = f() / max(n_dec, 1)
                row.append(f"{name} {m:5.1f} ({m * a.mb / a.gbps:4.1f} ms)")
            print(f"  {slots:5d} slots, misses a token: " + "  ".join(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
