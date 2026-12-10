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


def sim_lane(passes, slots, decode, decay=0.98, gain=1.5, cap=8, per_layer_cap=2, layer_share=False, layers=30,
             recent=False, best=False):
    """The engine's decode path (MANTISSA_G4_DEV_ROUTE): a decode pass computes its cached experts on the GPU and
    the rest on the CPU, and admits none of them during the pass; between passes up to per_layer_cap a layer and cap
    in all of the CPU's are copied in (landed by the next pass), each only when its decayed use is gain times the victim's (always into a free slot).  layer_share: each
    layer keeps slots // layers slots (the victim from its own).  recent: the score is the last pass that used it
    (LRU) instead of the decayed count.  best: the CPU's experts are taken most used first over all layers (else in
    the layers' order, as the engine did: with a cap the first layers took every copy).  The passes before the first decode one fill the cache as sim_lfu does.
    -> (CPU experts, copies) over the decode passes."""
    score = defaultdict(float)
    cache = set()
    by_layer = defaultdict(set)
    share = max(1, slots // layers)
    scale = 1.0
    cpu = adm = 0
    for pi, (_, _, need) in enumerate(passes):
        scale /= decay
        if not decode[pi]:
            for li, keys in enumerate(need):
                for k in keys:
                    score[k] = pi if recent else score[k] + scale
                    if k in cache:
                        continue
                    if len(cache) >= slots:
                        cur = set(keys)
                        pool = by_layer[li] if layer_share and len(by_layer[li]) >= share else cache
                        if not any(x not in cur for x in pool):
                            pool = cache
                        victim = min((x for x in pool if x not in cur), key=score.__getitem__)
                        cache.discard(victim)
                        by_layer[victim // 256].discard(victim)
                    cache.add(k)
                    by_layer[li].add(k)
            continue
        missed = []
        for li, keys in enumerate(need):
            for k in keys:
                score[k] = pi if recent else score[k] + scale
                if k not in cache:
                    cpu += 1
                    missed.append((li, k))
        n_all = 0
        n_layer = defaultdict(int)
        if best:
            missed.sort(key=lambda m: -score[m[1]])
        for li, k in missed:
            if n_all >= cap or n_layer[li] >= per_layer_cap:
                continue
            if layer_share:
                pool = by_layer[li] if len(by_layer[li]) >= share else None
            else:
                pool = cache if len(cache) >= slots else None
            if pool is not None:
                victim = min(pool, key=score.__getitem__)
                sv = score[victim]
                if not recent and score[k] < gain * sv:
                    continue
                cache.discard(victim)
                by_layer[victim // 256].discard(victim)
            cache.add(k)
            by_layer[li].add(k)
            n_all += 1
            n_layer[li] += 1
            adm += 1
    return cpu, adm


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
    ap.add_argument("--lane", action="store_true", help="also the decode path's lane: CPU experts and copies a token")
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

        if a.lane:
            print("  the decode path's lane: CPU experts a token / copies a token / hits, at --slots")
            configs = [("now: lfu g1.5 cap8 2/l", dict()),
                       ("lfu g1.0 cap8 2/l", dict(gain=1.0)),
                       ("lfu g1.2 cap16 4/l", dict(gain=1.2, cap=16, per_layer_cap=4)),
                       ("lfu g1.0 cap32 8/l", dict(gain=1.0, cap=32, per_layer_cap=8)),
                       ("lfu g1.5 cap32 8/l", dict(gain=1.5, cap=32, per_layer_cap=8)),
                       ("lfu .9 g1.5 cap8 2/l", dict(decay=0.9)),
                       ("lfu .9 g1.2 cap16 4/l", dict(decay=0.9, gain=1.2, cap=16, per_layer_cap=4)),
                       ("lfu .95 g1.2 cap16 4/l", dict(decay=0.95, gain=1.2, cap=16, per_layer_cap=4)),
                       ("lfu .99 g1.2 cap16 4/l", dict(decay=0.99, gain=1.2, cap=16, per_layer_cap=4)),
                       ("best g1.5 cap8 2/l", dict(best=True)),
                       ("best g1.2 cap8 2/l", dict(best=True, gain=1.2)),
                       ("best g1.5 cap16 2/l", dict(best=True, cap=16)),
                       ("best g1.2 cap16 4/l", dict(best=True, gain=1.2, cap=16, per_layer_cap=4)),
                       ("best g2 cap16 4/l", dict(best=True, gain=2.0, cap=16, per_layer_cap=4)),
                       ("best .99 g1.5 cap16 4/l", dict(best=True, decay=0.99, cap=16, per_layer_cap=4)),
                       ("lfu share g1.5 cap8 2/l", dict(layer_share=True)),
                       ("lfu share g1.2 cap16 4/l", dict(layer_share=True, gain=1.2, cap=16, per_layer_cap=4)),
                       ("lru all misses", dict(recent=True, cap=1 << 30, per_layer_cap=1 << 30)),
                       ("lru cap32 8/l", dict(recent=True, cap=32, per_layer_cap=8)),
                       ("lru share cap32 8/l", dict(recent=True, layer_share=True, cap=32, per_layer_cap=8))]
            req_tok = req / max(n_dec, 1)
            for slots in (a.slots, int(a.slots * 1.2), int(a.slots * 1.4)):
                for name, kw in configs:
                    cpu, adm = sim_lane(passes, slots, decode, layers=a.layers, **kw)
                    c, d = cpu / max(n_dec, 1), adm / max(n_dec, 1)
                    print(f"  {slots:5d} {name:26s} cpu {c:6.1f}  copies {d:5.1f}  hits {100 * (1 - c / req_tok):4.1f}%"
                          f"  cpu+copies {c + d:6.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
