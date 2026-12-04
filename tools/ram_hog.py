#!/usr/bin/env python3
"""Hold N GiB of RAM (every page written) until killed or for --seconds: the memory pressure of another program, to
measure how the engine behaves when this PC's RAM runs out (the arena's spill to the SSD, MANTISSA_SPILL).

  python tools/ram_hog.py 6              # take 6 GiB now
  python tools/ram_hog.py --leave 1.0    # take what leaves 1.0 GiB available (Windows / Linux)
  python tools/ram_hog.py 6 --ramp 30    # take it over 30 s, a step a second
"""
import argparse
import ctypes
import sys
import time

GIB = 1 << 30
STEP = 256 << 20


def available_bytes():
    if sys.platform == "win32":
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gib", nargs="?", type=float, default=None, help="GiB to hold")
    ap.add_argument("--leave", type=float, default=None, help="instead: take what leaves this many GiB available")
    ap.add_argument("--ramp", type=float, default=0.0, help="seconds to take it over (0: at once)")
    ap.add_argument("--seconds", type=float, default=0.0, help="hold this long, then exit (0: until killed)")
    a = ap.parse_args()
    if (a.gib is None) == (a.leave is None):
        ap.error("give GiB to hold or --leave")
    want = int(a.gib * GIB) if a.gib is not None else max(0, available_bytes() - int(a.leave * GIB))
    steps = max(1, (want + STEP - 1) // STEP)
    pause = a.ramp / steps if a.ramp > 0 else 0.0
    held = []
    got = 0
    while got < want:
        n = min(STEP, want - got)
        b = bytearray(n)
        for i in range(0, n, 4096):   # (written, so the pages are really taken)
            b[i] = 1
        held.append(b)
        got += n
        if pause:
            time.sleep(pause)
    print(f"ram_hog: holding {got / GIB:.2f} GiB; available now {available_bytes() / GIB:.2f} GiB", flush=True)
    try:
        if a.seconds > 0:
            time.sleep(a.seconds)
        else:
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
