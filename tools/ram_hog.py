#!/usr/bin/env python3
"""Hold N GiB of RAM (every page written) until killed or for --seconds: the memory pressure of another program, to
measure how the engine behaves when this PC's RAM runs out (the arena's spill to the SSD, MANTISSA_SPILL), or to
make a 32 GB PC act as a 16 GB one (tools/tier_bench.py --ram-gib).

  python tools/ram_hog.py 6              # take 6 GiB now
  python tools/ram_hog.py --leave 1.0    # take what leaves 1.0 GiB available (Windows / Linux)
  python tools/ram_hog.py 6 --ramp 30    # take it over 30 s, a step a second
  python tools/ram_hog.py 6 --no-lock    # pages the OS may move to the page file (the old behaviour)

The memory is locked in RAM (Windows: VirtualLock, after raising the working-set minimum; Linux: mlock, which needs
RLIMIT_MEMLOCK or CAP_IPC_LOCK). Written pages alone are not enough: on the 32 GB laptop Windows moved a written
15.4 GiB hog to the page file as soon as the engine mapped the model (1.9 GiB of it left in RAM, the page file at
14 GB), so the engine saw a 32 GB PC again. Where locking fails the hog says so and holds written pages instead.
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


def _lock_windows(want):
    """`want` bytes committed and locked in RAM, as (address, size) chunks; [] when Windows refuses."""
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    k32.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessWorkingSetSizeEx.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD]
    # VirtualLock keeps at most the working-set minimum less a few pages: raise it past what is locked
    margin = 256 << 20
    if not k32.SetProcessWorkingSetSizeEx(k32.GetCurrentProcess(), want + margin, want + 2 * margin, 0):
        print(f"ram_hog: SetProcessWorkingSetSizeEx refused ({ctypes.get_last_error()})", flush=True)
        return []
    chunks = []
    got = 0
    while got < want:
        n = min(STEP, want - got)
        p = k32.VirtualAlloc(None, n, 0x3000, 0x04)   # MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE
        if not p or not k32.VirtualLock(p, n):
            print(f"ram_hog: locking stopped at {got / GIB:.2f} GiB ({ctypes.get_last_error()})", flush=True)
            if p:
                k32.VirtualFree(p, 0, 0x8000)   # MEM_RELEASE
            for q, _ in chunks:
                k32.VirtualFree(q, 0, 0x8000)
            return []
        ctypes.memset(p, 1, n)
        chunks.append((p, n))
        got += n
    return chunks


def _lock_linux(held):
    """mlock every buffer in `held`; False when the limit refuses."""
    libc = ctypes.CDLL(None, use_errno=True)
    for b in held:
        addr = ctypes.addressof((ctypes.c_char * len(b)).from_buffer(b))
        if libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(len(b))) != 0:
            print(f"ram_hog: mlock refused (errno {ctypes.get_errno()}; raise RLIMIT_MEMLOCK): pages not locked",
                  flush=True)
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gib", nargs="?", type=float, default=None, help="GiB to hold")
    ap.add_argument("--leave", type=float, default=None, help="instead: take what leaves this many GiB available")
    ap.add_argument("--ramp", type=float, default=0.0, help="seconds to take it over (0: at once)")
    ap.add_argument("--seconds", type=float, default=0.0, help="hold this long, then exit (0: until killed)")
    ap.add_argument("--no-lock", action="store_true", help="written pages only: the OS may page them out")
    a = ap.parse_args()
    if (a.gib is None) == (a.leave is None):
        ap.error("give GiB to hold or --leave")
    want = int(a.gib * GIB) if a.gib is not None else max(0, available_bytes() - int(a.leave * GIB))
    steps = max(1, (want + STEP - 1) // STEP)
    pause = a.ramp / steps if a.ramp > 0 else 0.0
    held = []
    got = 0
    locked = False
    if not a.no_lock and sys.platform == "win32" and not pause:
        held = _lock_windows(want)
        locked = bool(held)
        got = want if locked else 0
    while got < want:
        n = min(STEP, want - got)
        b = bytearray(n)
        for i in range(0, n, 4096):   # (written, so the pages are really taken)
            b[i] = 1
        held.append(b)
        got += n
        if pause:
            time.sleep(pause)
    if not a.no_lock and sys.platform != "win32":
        locked = _lock_linux(held)
    print(f"ram_hog: holding {got / GIB:.2f} GiB{' locked' if locked else ''}; available now {available_bytes() / GIB:.2f} GiB", flush=True)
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
