#!/usr/bin/env python3
"""pause_gpu.py - where the GPU waits, from a Nsight Systems recording.

    nsys export --type sqlite -o run.sqlite run.nsys-rep
    python pause_gpu.py run.sqlite [--last 6] [--min-us 20] [--top 12]

Over the recording's last seconds of GPU work: how long at least one kernel ran, how long only copies did, how long
nothing did; the pauses longer than --min-us added up by the kernels before and after them (the pair says what the GPU was
waiting for); the kernels by time; the copies by direction with their speed; the CUDA calls by the time the CPU spends in
them.
"""
import argparse
import collections
import sqlite3

COPY = {1: "RAM to GPU", 2: "GPU to RAM", 8: "GPU to GPU", 10: "peer"}


def union(spans):
    """The total length of a list of (start, end), overlaps counted once, and the merged list."""
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return sum(b - a for a, b in merged), merged


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("db")
    ap.add_argument("--last", type=float, default=6.0, help="seconds before the last kernel to look at")
    ap.add_argument("--min-us", type=float, default=20.0)
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    db = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        raise SystemExit("the recording holds no kernels")
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    end = db.execute("SELECT MAX(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    t0 = end - int(a.last * 1e9)
    kern = [(s, e, names.get(n, "?")) for s, e, n in db.execute(
        "SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? ORDER BY start", (t0,))]
    copies = [] if "CUPTI_ACTIVITY_KIND_MEMCPY" not in tables else list(db.execute(
        "SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start >= ? AND end <= ?", (t0, end)))
    t0 = kern[0][0]
    span = end - t0
    busy, merged = union([(s, e) for s, e, _ in kern])
    both, _ = union([(s, e) for s, e, _ in kern] + [(s, e) for s, e, _, _ in copies if s >= t0])
    pct = lambda x: 100.0 * x / span   # noqa: E731
    print(f"{span / 1e9:.2f} s, {len(kern)} kernels: a kernel ran {pct(busy):.0f}% of the time, copies alone "
          f"{pct(both - busy):.0f}%, nothing {pct(span - both):.0f}%")

    first, last = {}, {}
    for s, e, n in kern:
        first.setdefault(s, n)
        last[e] = n
    gaps = collections.defaultdict(lambda: [0, 0])
    for (_, b), (c, _) in zip(merged, merged[1:]):
        if c - b >= a.min_us * 1e3:
            g = gaps[(last.get(b, "?"), first.get(c, "?"))]
            g[0] += c - b
            g[1] += 1
    print(f"\nPauses over {a.min_us:g} us, by the kernels around them:")
    for (x, y), (t, n) in sorted(gaps.items(), key=lambda g: -g[1][0])[:a.top]:
        print(f"  {pct(t):5.1f}%  {n:6d} x {t / n / 1e3:7.1f} us   {x} -> {y}")

    by = collections.defaultdict(lambda: [0, 0])
    for s, e, n in kern:
        by[n][0] += e - s
        by[n][1] += 1
    print("\nKernels:")
    for n, (t, c) in sorted(by.items(), key=lambda g: -g[1][0])[:a.top]:
        print(f"  {pct(t):5.1f}%  {c:6d} x {t / c / 1e3:7.1f} us   {n}")

    way = collections.defaultdict(lambda: [0, 0, 0])
    for s, e, k, b in copies:
        w = way[COPY.get(k, f"kind {k}")]
        w[0] += e - s
        w[1] += 1
        w[2] += b
    if way:
        print("\nCopies:")
    for k, (t, c, b) in sorted(way.items(), key=lambda g: -g[1][2]):
        print(f"  {k}: {c} of {b / c / 1e6:.2f} MB on average, {b / 1e6 / (span / 1e9):.0f} MB a second of recording, "
              f"{b / max(t, 1):.1f} GB/s while copying")

    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        print("\nCUDA calls, by the CPU's time in them:")
        for n, t, c in db.execute("SELECT nameId, SUM(end - start), COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start >= ?"
                                  " AND end <= ? GROUP BY nameId ORDER BY 2 DESC LIMIT ?", (t0, end, a.top)):
            print(f"  {pct(t):5.1f}%  {c:6d} x {t / c / 1e3:7.1f} us   {names.get(n, '?')}")


if __name__ == "__main__":
    main()
