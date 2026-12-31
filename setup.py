#!/usr/bin/env python3
"""The helpers Mantissa's installer (mantissa.py) uses, from Strata's setup (MIT): the PC checks (GPUs, CPU,
RAM, the page file), the Python packages, llama.cpp's source at the pinned commit, resumable downloads, the
engine's source hash, the shards check and the console messages.  Importing it runs nothing; ./setup.sh and
START-MANTISSA.bat start mantissa.py."""
from __future__ import annotations

import ctypes
import hashlib
import http.client
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WIN = os.name == "nt"
ARM = platform.machine().lower() in ("aarch64", "arm64")
PPC = platform.machine().lower() in ("ppc64le", "ppc64")   # AC922 POWER9: no AVX, ggml-cpu VSX
LLAMA_CPP_COMMIT = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
LLAMA_CPP_ZIP = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.zip"

PY_PACKAGES = ["numpy", "jinja2", "regex", "pyyaml", "tqdm", "requests", "cmake", "ninja", "pillow", "psutil", "jsonschema>=4.18,<5"]


# ------------------------------------------------------------------------------------------------ output
# A screen of the setup's own while it runs (Mantissa's tools/setup_tui.py): these functions hand it what they
# would print, ask and run.  Each of its methods returns something false when it did not take it (the screen has
# closed): then it is printed as without it.
UI = None


def say(msg=""):
    if UI is not None and UI.say(msg):
        return
    print(msg, flush=True)


def step(n, title):
    if UI is not None and UI.step(n, title):
        return
    say()
    say(f"=== Step {n}: {title} ===")


def model_named(name):
    """The model being set up (or started), once it is known: the setup's screen names it under its logo.  Nothing is
    printed without the screen."""
    if UI is not None and hasattr(UI, "model"):
        UI.model(name)


def ok(msg):
    if UI is not None and UI.ok(msg):
        return
    say(f"  [ok] {msg}")


def warn(msg):
    if UI is not None and UI.warn(msg):
        return
    say(f"  [!]  {msg}")


STOPPED = "Setup stopped. Fix the item above and run it again - everything already done is kept and skipped."


def tell_app_window(msg, hint=None) -> None:
    """Mantissa for Windows' window (packaging/windows/app: MANTISSA_APP_READY names its note) waits for a server that
    will not come: it says why (with the end of Mantissa's output: no console shows it).  Not while the setup runs in the
    window itself (tools/setup_web.py): its page says why, with Try again."""
    path = os.environ.get("MANTISSA_APP_READY")
    if not path or getattr(UI, "in_window", False):
        return
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"state": "failed", "why": str(msg), "hint": str(hint or "")}, f)
    except OSError:
        pass


def fail(msg, hint=None, end=STOPPED):
    tell_app_window(msg, hint)
    if UI is not None:
        UI.fail(msg, hint)             # shown until it is read; the setup ends there (the lines below follow it)
    say(f"\n  [X]  {msg}")
    if hint:
        say(f"       {hint}")
    if end:
        say("\n" + end)
    sys.exit(1)


def progress(msg=None, frac=None):
    """A line that rewrites itself (a download's progress; frac: the share done, when known); None ends it."""
    if UI is not None and UI.progress(msg, frac):
        return
    print("\n" if msg is None else f"\r  {msg}   ", end="", flush=True)


def ask(question, choices, default, yes):
    if yes:
        return default
    if UI is not None:
        answer = UI.ask(question, choices, default)
        if answer is not None:
            return answer
    while True:
        try:
            a = input(f"{question} [{default}]: ").strip()
        except EOFError:
            return default
        if not a:
            return default
        if a.lower() in [c.lower() for c in choices]:
            return next(c for c in choices if c.lower() == a.lower())
        say(f"  please answer one of: {', '.join(choices)}")


def run(cmd, cwd=None, env=None, check=True, quiet=False, echo=True):
    if echo:
        say("  > " + " ".join(str(c) for c in cmd))
    # the setup's screen shows the output as it comes (all of it: a quiet command's too) and returns no stdout
    r = UI.run([str(c) for c in cmd], cwd=cwd, env=env) if UI is not None else None
    if r is None:
        r = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env,
                           stdout=subprocess.PIPE if quiet else None, stderr=subprocess.STDOUT if quiet else None,
                           text=True)
    if check and r.returncode != 0:
        if quiet and r.stdout:
            say(r.stdout[-4000:])
        fail(f"command failed (exit {r.returncode}): {Path(str(cmd[0])).name}")
    return r


def out(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


_JOBS = []     # (Windows) the job objects of end_with_me: open while this process runs, closed by Windows when it ends


def end_with_me(proc) -> bool:
    """Windows: `proc` - and every process it starts (Mantissa's server: its engine, its vision encoder) - ends when this
    process ends, however it ends: Task Manager or taskkill /F, the console window closed, a crash.  A job object
    that kills its processes when its last handle - this process's, never closed here - closes.  Elsewhere nothing
    to do (POSIX: the server's --parent-pipe).  False when it could not be set up."""
    if not WIN:
        return False
    from ctypes import wintypes

    class Basic(ctypes.Structure):                          # JOBOBJECT_BASIC_LIMIT_INFORMATION
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):                       # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        job =k32.CreateJobObjectW(None, None)
        if not job:
            return False
        info = Extended()
        info.Basic.LimitFlags = 0x2000                      # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) or \
                not k32.AssignProcessToJobObject(job, int(proc._handle)):   # (9: JobObjectExtendedLimitInformation)
            k32.CloseHandle(job)
            return False
        _JOBS.append(job)
        return True
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def done(path: Path) -> bool:
    """A step's finish mark: <path>.done exists (written only after the step completed)."""
    return path.with_name(path.name + ".done").exists()


def mark(path: Path, text=""):
    path.with_name(path.name + ".done").write_text(text or time.strftime("%Y-%m-%d %H:%M"), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ the PC
def _memory_status():
    """Windows' GlobalMemoryStatusEx: RAM, and the commit limit (ullTotalPageFile = RAM + page file)."""
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m


def ram_gb():
    if WIN:
        return _memory_status().ullTotalPhys / 2**30
    if sys.platform == "darwin":
        return int(out(["sysctl", "-n", "hw.memsize"]).strip() or 0) / 2**30
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal"):
            return int(line.split()[1]) * 1024 / 2**30
    return 0.0


def page_file_gb():
    """The page file's current size (GB) on Windows, None elsewhere.  The graphics card's memory needs room there
    too: under Windows' driver model every allocation on the card is also charged to the commit (RAM + page file),
    so with the page file off or tiny the engine cannot use the free VRAM (issue #60)."""
    if not WIN:
        return None
    m = _memory_status()
    return max(0.0, (m.ullTotalPageFile - m.ullTotalPhys) / 2**30)


def arm_cpu_arch():
    """ggml-cpu's -march value for this ARM CPU (aarch64 Linux), from the kernel's HWCAP feature list: the GB10
    has dotprod, i8mm and bf16, which is armv8.6-a.  Empty when it cannot be read (ggml's own default is used)."""
    if not ARM:
        return ""
    try:
        txt = open("/proc/cpuinfo").read()
        m = re.search(r"^Features\s*:\s*(.*)$", txt, re.M)
        feats = set(m.group(1).split()) if m else set()
        if {"asimddp", "i8mm", "bf16"} <= feats:
            return "armv8.6-a+dotprod+i8mm+fp16"
        if "asimddp" in feats:
            return "armv8.2-a+dotprod+fp16"
    except OSError:
        pass
    return ""


def cuda_integrated_pci():
    """{PCI id (as sysfs names it): True if CUDA calls the device integrated (its memory is the system's)} for the
    NVIDIA GPUs the driver shows (cuDeviceGetAttribute CU_DEVICE_ATTRIBUTE_INTEGRATED, the attribute the engine asks
    too).  Empty when the driver cannot be asked (Windows, no libcuda, a failing init): the caller falls back."""
    res = {}
    if WIN or sys.platform == "darwin":
        return res
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        if cu.cuInit(0) != 0:
            return res
        n = ctypes.c_int(0)
        if cu.cuDeviceGetCount(ctypes.byref(n)) != 0:
            return res
        for i in range(n.value):
            dev, buf, integrated = ctypes.c_int(0), ctypes.create_string_buffer(32), ctypes.c_int(0)
            if cu.cuDeviceGet(ctypes.byref(dev), i) != 0 or cu.cuDeviceGetPCIBusId(buf, 32, dev) != 0:
                continue
            if cu.cuDeviceGetAttribute(ctypes.byref(integrated), 18, dev) != 0:     # 18 = INTEGRATED
                continue
            res[_pci_key(buf.value.decode("ascii", "replace"))] = bool(integrated.value)
    except (OSError, AttributeError, ValueError):
        return {}
    return res


def unified_memory_pci_ids():
    """PCI ids (as sysfs names them) of the GPUs that might have the system's RAM for memory (Grace/GB10, Jetson): the
    device has no memory BAR of its own (only a tiny register window), unlike a discrete card's prefetchable BAR.
    A candidate list only - a discrete card on a PC without Resizable BAR has a 256 MiB BAR1 too (issue #671); gpus()
    decides with what the driver says."""
    ids = set()
    if WIN:
        return ids
    try:
        for d in Path("/sys/bus/pci/devices").iterdir():
            try:
                if not (d / "class").read_text().strip().startswith("0x03"):
                    continue
                if (d / "vendor").read_text().strip() != "0x10de":
                    continue
                sizes = []
                for line in (d / "resource").read_text().splitlines():
                    parts = line.split()
                    if len(parts) >= 2:
                        sizes.append(int(parts[1], 16) - int(parts[0], 16) + 1)
                if not any(x >= 1 << 30 for x in sizes):
                    ids.add(d.name.lower())
            except OSError:
                continue
    except OSError:
        pass
    return ids


def _pci_key(bus_id: str) -> str:
    return bus_id.strip().lower()[-12:]


def cpu_info():
    """(name, avx2, avx512): avx512 means everything Strata's fast AVX-512 kernels use (F, BW, VL, VNNI, VBMI),
    the same test the engine makes (cpu_avx512_ok), not just AVX-512F."""
    name, avx2, avx512 = platform.processor() or "unknown CPU", False, False
    if PPC and not WIN:
        # POWER (ppc64le): /proc/cpuinfo has "cpu" / "facilities" and no "flags" line, so the x86 probe below
        # would raise AttributeError; the expert lane falls back to ggml-cpu's VSX/portable kernels
        try:
            txt = open("/proc/cpuinfo").read()
            m = re.search(r"^(?:cpu|model name|Processor|machine)\s*:\s*(.*)$", txt, re.M)
            name = (m.group(1).strip() if m else (platform.machine() or name))
        except OSError:
            name = platform.machine() or name
        return name, False, False
    if ARM and not WIN:
        try:
            txt = open("/proc/cpuinfo").read()
            m = re.search(r"^(?:model name|Hardware|Processor)\s*:\s*(.*)$", txt, re.M)
            if m:
                name = m.group(1).strip()
            else:
                part = re.search(r"^CPU part\s*:\s*(.*)$", txt, re.M)
                name = (f"ARM (CPU part {part.group(1).strip()})" if part else (platform.machine() or name))
        except OSError:
            name = platform.machine() or name
        return name, False, False
    if WIN:
        pf = ctypes.windll.kernel32.IsProcessorFeaturePresent
        avx2 = bool(pf(40)) or _cpuid_avx2()      # PF_AVX2_INSTRUCTIONS_AVAILABLE, else the CPU itself (#159)
        n = out(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]).strip()
        name = n or name
        avx512 = bool(pf(41)) and _cpuid_avx512_full()
    elif sys.platform == "darwin":
        name = out(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or name
    else:
        try:
            txt = open("/proc/cpuinfo").read()
            flags = set(re.search(r"^flags\s*:\s*(.*)$", txt, re.M).group(1).split())
            avx2 = "avx2" in flags
            avx512 = {"avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512vbmi"} <= flags
            m = re.search(r"^model name\s*:\s*(.*)$", txt, re.M)
            name = m.group(1) if m else name
        except OSError:
            pass
    return name, avx2, avx512


def _cpuid_avx512_full() -> bool:
    """Windows has no feature bit for VNNI / VBMI: ask the CPU (CPUID leaf 7) through a tiny machine-code stub."""
    try:
        code = bytes([0x53, 0x49, 0x89, 0xC8, 0xB8, 0x07, 0x00, 0x00, 0x00, 0x31, 0xC9, 0x0F, 0xA2,   # push rbx; r8=rcx; cpuid(7,0)
                      0x41, 0x89, 0x18, 0x41, 0x89, 0x48, 0x04, 0x5B, 0xC3])                   # [r8]=ebx,[r8+4]=ecx; pop rbx
        k32 = ctypes.windll.kernel32
        k32.VirtualAlloc.restype = ctypes.c_void_p
        buf = k32.VirtualAlloc(None, len(code), 0x3000, 0x40)
        if not buf:
            return False
        ctypes.memmove(buf, code, len(code))
        regs = (ctypes.c_uint32 * 2)()
        ctypes.CFUNCTYPE(None, ctypes.c_void_p)(buf)(ctypes.addressof(regs))
        ebx, ecx = regs[0], regs[1]
        need_ebx = (1 << 16) | (1 << 30) | (1 << 31)                   # F, BW, VL
        need_ecx = (1 << 1) | (1 << 11)                                # VBMI, VNNI
        return (ebx & need_ebx) == need_ebx and (ecx & need_ecx) == need_ecx
    except Exception:
        return False


def _run_stub(code: bytes, *args) -> None:
    """Runs a few bytes of x64 machine code (Windows calling convention: the arguments in rcx, rdx)."""
    k32 = ctypes.windll.kernel32
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualFree.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32)
    buf = k32.VirtualAlloc(None, len(code), 0x3000, 0x40)
    if not buf:
        raise OSError("VirtualAlloc failed")
    try:
        ctypes.memmove(buf, code, len(code))
        ctypes.CFUNCTYPE(None, *[ctypes.c_void_p] * len(args))(buf)(*args)
    finally:
        k32.VirtualFree(buf, 0, 0x8000)


def _cpuid_avx2() -> bool:
    """AVX2 asked from the CPU (CPUID leaf 7 EBX bit 5), with the OS saving the YMM registers (OSXSAVE + XCR0):
    Windows' IsProcessorFeaturePresent(PF_AVX2) says no on some PCs whose CPU has it (a Ryzen 9 3950X, #159)."""
    try:
        def cpuid(leaf):
            regs = (ctypes.c_uint32 * 4)()
            _run_stub(bytes([0x53, 0x49, 0x89, 0xC8, 0x89, 0xD0, 0x31, 0xC9, 0x0F, 0xA2,      # push rbx; r8=rcx; eax=edx; ecx=0; cpuid
                             0x41, 0x89, 0x00, 0x41, 0x89, 0x58, 0x04, 0x41, 0x89, 0x48, 0x08,  # [r8]=eax, [r8+4]=ebx, [r8+8]=ecx
                             0x41, 0x89, 0x50, 0x0C, 0x5B, 0xC3]),                             # [r8+12]=edx; pop rbx
                      ctypes.addressof(regs), leaf)
            return list(regs)
        if cpuid(0)[0] < 7:
            return False
        ecx1 = cpuid(1)[2]
        if not (ecx1 >> 27) & 1 or not (ecx1 >> 28) & 1:             # OSXSAVE, AVX
            return False
        xcr0 = (ctypes.c_uint32 * 2)()
        _run_stub(bytes([0x49, 0x89, 0xC8, 0x31, 0xC9, 0x0F, 0x01, 0xD0,                        # r8=rcx; ecx=0; xgetbv
                         0x41, 0x89, 0x00, 0x41, 0x89, 0x50, 0x04, 0xC3]), ctypes.addressof(xcr0))
        if xcr0[0] & 6 != 6:                                           # the OS saves XMM and YMM
            return False
        return bool((cpuid(7)[1] >> 5) & 1)
    except Exception:
        return False


def gpus():
    """Every NVIDIA GPU, numbered as nvidia-smi numbers them (by PCI bus, the order the engine is told to use)."""
    s = out(["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap,driver_version,pci.bus_id",
             "--format=csv,noheader,nounits"])
    umem = unified_memory_pci_ids()
    integrated = cuda_integrated_pci() if umem else {}     # (only a card that might be unified needs the question)
    found = []
    for line in s.strip().splitlines():
        try:
            idx, name, mem, cc, drv, bus = [x.strip() for x in line.split(",")]
            key = _pci_key(bus)
            try:
                vram, reported = float(mem) / 1024.0, True
            except ValueError:
                vram, reported = 0.0, False                # (a unified device: nvidia-smi says "[N/A]" or "Not Supported")
            # Unified memory: what CUDA says (integrated) when it can be asked, else a card with no big memory BAR
            # whose memory nvidia-smi cannot report.  A discrete card reports its VRAM - however small its BAR1 is
            # without Resizable BAR (an RTX A4000 with 256 MiB, issue #671).
            unified = integrated[key] if key in integrated else (key in umem and not reported)
            if not reported:
                vram = ram_gb() if unified else 0.0
            cap = os.environ.get("MANTISSA_TEST_VRAM_GB", "")   # (.github/gpu-job.sh's part pctune: a 16 GB card set
            if cap and not unified:                             #  up as an 8 GB one, the rest held by a ballast)
                try:
                    vram = min(vram, float(cap))
                except ValueError:
                    pass
            found.append({"index": int(idx), "name": name, "vram_gb": vram, "arch": cc.replace(".", ""),
                          "driver": drv, "pci": bus, "unified_memory": unified})
        except ValueError:
            continue
    return found


GPU_PICK = None                                         # --gpu N (issue #51); None: the card with the most VRAM
                                                        # prompt buffers too


def gpu_info(pick=None):
    """The GPU Strata runs on: `pick` (nvidia-smi's number) if given, else the one with the most VRAM (ties: the
    lower number).  None when there is no NVIDIA GPU.  The dict also says how many there are ("count")."""
    found = gpus()
    if not found:
        return None
    pick = GPU_PICK if pick is None else pick
    if pick is not None:
        g = next((x for x in found if x["index"] == pick), None)
        if g is None:
            fail(f"there is no GPU {pick}: " + ", ".join(f"{x['index']} = {x['name']}" for x in found))
    else:
        g = max(found, key=lambda x: (round(x["vram_gb"]), -x["index"]))
    return {**g, "count": len(found)}


VS2026_MIN_CUDA = (13, 2)       # NVIDIA's Windows install guide first lists VS 2026's toolset (MSVC 195x) in CUDA 13.2


def nvcc_version(nvcc):
    """(major, minor) from `nvcc --version` ('... release 13.2, V13.2.51'), or None when it cannot be run or read."""
    if not nvcc:
        return None
    m = re.search(r"release (\d+)\.(\d+)", out([str(nvcc), "--version"]))
    return (int(m.group(1)), int(m.group(2))) if m else None


def nvcc_takes_vs2026(nvcc):
    """True when that toolkit takes VS 2026's C++ toolset, so a 2026-only PC is usable with it.  NVIDIA's Windows
    install guide names the supported MSVC per release: MSVC 195x / Visual Studio 2026 appears from CUDA 13.2 on,
    while 13.1, 13.0 and every 12.x stop at 193x / VS 2022 - so the toolkit's own release says it."""
    v = nvcc_version(nvcc)
    return v is not None and v >= VS2026_MIN_CUDA    # unknown toolkit: False, the same requirement as CUDA 12.x


def find_vcvars(cuda=True, nvcc=None):
    """Visual Studio's vcvars64.bat for a build, newest first.
    CUDA (the default) asks for 2019/2022 only ([16,18)): a newer one (2026 = version 18) installed next to them
    must not be picked ("unsupported Microsoft Visual Studio version"), and with only a newer one there is none.
    Given `nvcc` of CUDA 13.2 or newer - the release whose install guide first supports VS 2026's toolset - 2026
    is taken as well, but an installed older VS stays the pick: such a PC often has a CUDA 12.x toolkit next to
    the 13.2+ one, and 12.x takes only the older VS - the older one fits every toolkit the PC has.
    cuda=False takes a newer one too, 2019/2022 first."""
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not vswhere.exists():
        return None
    ranges = [["-version", "[16.0,18.0)"]]
    if not cuda or nvcc_takes_vs2026(nvcc):
        ranges.append(["-version", "[18.0,)"])
    for versions in ranges:
        p = out([str(vswhere), "-latest", "-prerelease", "-products", "*", *versions, "-requires",
                 "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"]).strip()
        v = Path(p) / "VC/Auxiliary/Build/vcvars64.bat" if p else None
        if v and v.exists():
            return v
    return None


# ------------------------------------------------------------------------------------------------ downloads
def download(url, dst: Path, what=None, headers=None):
    """Resumable HTTP(S) download with a progress line; `file://` and plain paths are copied (tests, mirrors).
    A finished file gets a <name>.done mark, so a later run skips it without asking the server.  headers: sent to
    url's host only (a gated repo's token: not to the host it redirects to)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and done(dst):
        ok(f"{what or dst.name} already downloaded")
        return
    if not url.startswith(("http://", "https://")):
        src = Path(url[7:] if url.startswith("file://") else url)
        if not src.exists():
            fail(f"not found: {src}")
        shutil.copyfile(src, dst)
        mark(dst)
        ok(f"{what or dst.name} copied")
        return
    part = dst.with_name(dst.name + ".part")
    total = 0
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "mantissa-setup"})
            for k, v in (headers or {}).items():
                req.add_unredirected_header(k, v)
            total = int(urllib.request.urlopen(req, timeout=60).headers.get("Content-Length", 0))
            break
        except OSError as e:
            if attempt == 4:
                fail(f"cannot reach {url.split('/')[2]} ({e})", "check your internet connection and run it again")
            time.sleep(5)
    if dst.exists() and total and dst.stat().st_size == total:    # finished by an older setup (no mark yet)
        mark(dst)
        ok(f"{what or dst.name} already downloaded")
        return
    have = part.stat().st_size if part.exists() else 0
    for attempt in range(30):
        if total and have >= total:                    # killed between the last byte and the rename: no 416 loop
            break
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mantissa-setup", "Range": f"bytes={have}-"})
            for k, v in (headers or {}).items():
                req.add_unredirected_header(k, v)
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:                     # the server ignored the range: start over
                    f.seek(0)
                    f.truncate()
                    have = 0
                last = 0.0
                while True:
                    b = r.read(8 << 20)
                    if not b:
                        break
                    f.write(b)
                    have += len(b)
                    if time.time() - last > 2:
                        last = time.time()
                        size = f"{have / 1e9:6.2f} / {total / 1e9:.2f} GB ({100 * have / total:.0f}%)" if total \
                            else f"{have / 1e6:7.1f} MB"
                        progress(f"{what or dst.name}: {size}", have / total if total else None)
            progress()
            if not total or have >= total:
                break
        except (OSError, http.client.HTTPException) as e:     # IncompleteRead: the connection cut mid-body
            progress()
            warn(f"download interrupted ({e}); retrying in 10 s ...")
            time.sleep(10)
    if total and part.stat().st_size != total:
        fail(f"could not finish downloading {dst.name}: {part.stat().st_size:,} bytes on disk, the server says {total:,}",
             "check your internet connection and run it again (the download resumes where it stopped)")
    part.replace(dst)
    mark(dst)
    ok(f"{what or dst.name} downloaded")


def check_shards(shards):
    """Every shard present and whole, or setup stops naming the file and the numbers.  Whole means as long as
    its own tensor directory says (the header is read, the data is not): a truncated copy (--gguf-dir, a .part
    renamed by hand, a download finished by an older setup) otherwise passes as a model file and the engine
    fails much later, at the first tensor that runs past the end."""
    sys.path.insert(0, str(ROOT / "tools"))
    from gguf_reader import GGUFFile
    for s in shards:
        if not s.exists():
            fail(f"missing {s}")
        try:
            g = GGUFFile(s)
        except (ValueError, struct.error) as e:
            fail(f"{s.name} is not a whole GGUF shard ({e})", "delete it and run setup again")
        need = g.data_start + max((t.offset + (t.expected_bytes() or 0) for t in g.tensors), default=0)
        have = s.stat().st_size
        if have < need:
            fail(f"{s.name} is short: {have:,} of {need:,} bytes ({need - have:,} missing)",
                 "delete it and run setup again (or copy the whole file into --gguf-dir)")


def long_path(p: Path) -> Path:
    """p in Windows' extended form (two backslashes, a question mark, a backslash, then the drive), which a path longer
    than 260 characters needs; p itself on other systems."""
    if os.name != "nt":
        return p
    s = os.path.abspath(str(p))
    ext = "\\\\?\\"
    if s.startswith(ext):
        return Path(s)
    return Path(ext + "UNC" + s[1:] if s.startswith("\\\\") else ext + s)


def get_llama_cpp():
    """llama.cpp at the pinned commit (ggml for the build, gguf-py for the tools, mtmd for images), as a zip: no git."""
    llama = ROOT / "third_party" / "llama.cpp"
    if (llama / "ggml" / "CMakeLists.txt").exists() and (llama / "gguf-py").is_dir():
        return llama
    if (llama / ".git").exists():                       # someone's own checkout: never deleted
        fail(f"{llama} is a git checkout without ggml/CMakeLists.txt or gguf-py",
             f"check out llama.cpp {LLAMA_CPP_COMMIT[:7]} there, or move the folder away")
    z = ROOT / "third_party" / f"llama.cpp-{LLAMA_CPP_COMMIT[:7]}.zip"
    download(LLAMA_CPP_ZIP, z, "llama.cpp source")
    # Windows: llama.cpp's longest file name is 161 characters, and under third_party/_unpack/llama.cpp-<40 hex>/ the
    # whole path passes Windows' 260 from a folder as short as a 6-letter user's mantissa (FileNotFoundError in the
    # middle of the unpack).  The unpack, its move and its clean-up use Windows' extended form, which has no such limit.
    tmp = long_path(ROOT / "third_party" / "_unpack")
    llama_to = long_path(llama)
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        with zipfile.ZipFile(z) as f:
            f.extractall(tmp)
    except zipfile.BadZipFile:                          # cut short with no Content-Length: never mark it done
        z.unlink(missing_ok=True)
        z.with_name(z.name + ".done").unlink(missing_ok=True)
        fail(f"{z.name} is damaged (the download was cut short)", "run the setup again: it downloads it anew")
    top = next(tmp.iterdir())
    shutil.rmtree(llama_to, ignore_errors=True)
    # PR #63: on Windows a rename can fail with PermissionError while an antivirus scanner still holds a file of the
    # fresh unpack; shutil.move falls back to copy-and-delete, and a few retries let the scanner finish.  The target
    # is `llama` itself - moving into its parent would keep the zip's `llama.cpp-<sha>` folder name.
    for attempt in range(5):
        try:
            shutil.move(str(top), str(llama_to))
            break
        except PermissionError:
            if attempt == 4:
                raise
            shutil.rmtree(llama_to, ignore_errors=True)   # a partial copy from the failed attempt
            time.sleep(2)
    shutil.rmtree(tmp, ignore_errors=True)
    z.unlink(missing_ok=True)
    z.with_name(z.name + ".done").unlink(missing_ok=True)
    return llama


def pip_command(need, machine=None, system=None, which=None) -> list:
    """The install command for `need`: pip, as always - and uv in its place on Linux ppc64le (IBM POWER9, the AC922)
    only, when uv is on PATH: pip resolves and builds the packages there sdist by sdist, uv does the same work much
    faster.  Any other OS or CPU installs with pip even when uv is on PATH."""
    machine = (platform.machine() if machine is None else machine).lower()
    system = sys.platform if system is None else system
    uv = (which or shutil.which)("uv") if machine == "ppc64le" and system.startswith("linux") else None
    if uv:
        return [uv, "pip", "install", "--python", sys.executable, "--quiet", *need]
    return [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *need]


def pip_install(packages, what):
    """pip (uv on Linux ppc64le, pip_command) into .venv, skipped when the same list was installed before."""
    stamp = Path(sys.prefix) / ".strata-pip.json"
    try:
        have = json.loads(stamp.read_text()) if stamp.exists() else []
    except ValueError:                                  # half written (power loss): install again
        have = []
    need = [p for p in packages if p not in have]
    if not need:
        ok(f"{what} already installed")
        return
    say(f"  Installing {what} ...")
    run(pip_command(need))
    stamp.write_text(json.dumps(sorted(set(have) | set(need)), indent=0))
    ok(f"{what} installed")



# ------------------------------------------------------------------------------------------------ the engine
def driver_major(gpu):
    try:
        return int(gpu["driver"].split(".")[0])
    except (ValueError, KeyError):
        return 0


# (VERSION: the engines print it; third_party/strata_fused: compiled into mantissa)
ENGINE_SOURCES = ("VERSION", "CMakeLists.txt", "cmake", "src", "include", "third_party/ggml", "third_party/strata_fused")


def source_hash(parts) -> str:
    """A fingerprint of the files a compiled engine is built from, kept in engine/BUILD.json: when a `git pull`
    changes them, the engine is compiled again (issue #31)."""
    h = hashlib.sha256(LLAMA_CPP_COMMIT.encode())
    for part in parts:
        base = ROOT / part
        for f in [base] if base.is_file() else sorted(x for x in base.rglob("*") if x.is_file()):
            h.update(f.relative_to(ROOT).as_posix().encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def settings_path() -> Path:
    if WIN:
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Strata" / "settings.json"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "strata" / "settings.json"


def load_settings() -> dict:
    try:
        return json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(s: dict) -> None:
    try:
        settings_path().parent.mkdir(parents=True, exist_ok=True)
        settings_path().write_text(json.dumps(s, indent=1), encoding="utf-8")
    except OSError as e:
        warn(f"could not save {settings_path()} ({e})")


def is_wsl() -> bool:
    return sys.platform.startswith("linux") and "microsoft" in platform.uname().release.lower()


ONE_NAME_FAMILIES = ("qwen", "gemma4", "ik2")   # (their quants share a model_name; any other model's says its quant)


def _llama_drafts(cfg: dict) -> bool:
    """Whether llama.cpp can draft with this model, Drafting on or off."""
    sys.path.insert(0, str(ROOT / "tools"))
    import engine_choice as EC
    return EC.drafts_with(cfg) is not None


def hardware_key(cfg: dict) -> str:
    """What a calibration is valid for: this GPU, CPU and RAM, and the model with its quant, context and images setting
    (the context's KV cache and the image encoder take VRAM from the expert cache).  The quant because what is fastest
    depends on it: Gemma 4's CPU lane gains on UD-Q6_K and loses on UD-Q2_K_XL, and its quants share one model name."""
    sel = cfg.get("gpu")
    gl = [gpu_info(i) or {} for i in sel] if isinstance(sel, list) else [gpu_info(sel) or {}]
    g = {"name": " + ".join(x.get("name", "?") for x in gl), "vram_gb": sum(x.get("vram_gb", 0) for x in gl)}
    a = cfg.get("args", [])
    ctx = a[a.index("--max-context") + 1] if "--max-context" in a else "?"
    inst = cfg.get("installer") or {}
    quant = (inst.get("qwen_quant") or inst.get("quant")
             if (inst.get("own_family") or inst.get("family")) in ONE_NAME_FAMILIES else None)
    return "|".join([g.get("name", "?"), f"{g.get('vram_gb', 0):.0f}GB", cpu_info()[0], f"{ram_gb():.0f}GB",
                     cfg.get("model_name", "?"), ctx, "images" if "--vision" in a or
                     (cfg.get("vision") and inst.get("family") == "llama") else "text",
                     *([str(quant)] if quant else []),
                     *(["llama.cpp"] if inst.get("own_family") else []),    # (in place of its own engine: engine_choice)
                     *(["drafter"] if inst.get("family") == "llama" and _llama_drafts(cfg) else [])])


def calibrate_config(cfg_path: Path, on_progress=None, cancel=None, budget_s="default", drafters: bool = False) -> bool:
    """Measure the engine's hardware-dependent settings on this PC (tools/calibrate.py), write them into the run
    config and remember them per PC and model in the settings file, so an update or a reinstall keeps them.  The
    config keeps what this tuning found (installer.tuned: the speed before and after, what was tried and changed, or
    why it did not finish), for the Models page.  The config is read again at the end and only the tuning's own entries
    are written: a setting saved from the page meanwhile (the thinking budget, a new API key) stays.  When `cancel` is
    set, nothing is written to the config and False is returned.  `budget_s=None` runs every step without a time cutoff
    (the live tuning screen).  `drafters` (the Models page's Tune for this PC): Qwen4's other drafter measured too, and
    switched to when it is faster here (the setup measures the drafters in its own speed calibration)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import calibrate as CAL
    import engine_choice as EC
    own = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    cfg = EC.running(own)                              # (what is tuned: the engine the model runs on)
    say()
    say("  Tuning Mantissa for this PC: the output speed is measured with a few engine settings (the CPU threads, and")
    say("  for some models the CPU lane, the PCIe share or the drafter). The PC is busy meanwhile.")
    when = {"date": time.strftime("%Y-%m-%d"), "time": round(time.time()), "version": mantissa_version()}
    kw = {}
    if on_progress is not None:
        kw["on_progress"] = on_progress
    if cancel is not None:
        kw["cancel"] = cancel
    if budget_s != "default":
        kw["budget_s"] = budget_s
    if drafters:
        kw["drafters"] = True
    try:
        res = CAL.run(cfg, say=say, **kw)
    except CAL.Cancelled:
        say("  Tuning cancelled: your previous settings stay untouched.")
        return False
    except Exception as e:                             # never stops an install: the defaults stay
        warn(f"the tuning did not finish ({e}): the engine settings stay as they were")
        try:
            own = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            cfg = EC.running(own)
            cfg.setdefault("installer", {})["tuned"] = {**when, "failed": str(e)[:300]}
            write_config(cfg_path, EC.kept(own, cfg))
        except (OSError, ValueError):
            pass
        return False
    family = res.get("family", "qwen")
    key = hardware_key(cfg)                            # (what was measured: the context may have changed meanwhile)
    ran_on_llama = EC.on_llama(own)
    own = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    if EC.on_llama(own) != ran_on_llama:               # (the other engine was picked meanwhile: these are not its settings)
        warn("the model's engine changed during the tuning: its settings stay as they are")
        return False
    cfg = EC.running(own)
    before = CAL.tuning_of(cfg["args"], family)
    draft_change = []
    if res.get("draft"):                               # (the other drafter was faster: Drafting switched as the page does)
        from serve import models as M
        was = M.settings_of(cfg).get("draft")
        cfg = M.apply(cfg, {"draft": res["draft"]})
        draft_change = [{"flag": CAL.DRAFT_KEY, "label": "Drafting", "from": was, "to": res["draft"]}]
    cfg["args"] = CAL.apply(cfg["args"], res["settings"], family)
    after = CAL.tuning_of(cfg["args"], family)
    rep = res.get("report") or {}
    cfg.setdefault("installer", {})["tuned"] = {
        **when, "settings": res["settings"], "tok_s": rep.get("tok_s"), "default_tok_s": rep.get("default_tok_s"),
        "gain": rep.get("gain"), "tried": rep.get("tried") or [], "confirm": rep.get("confirm"),
        "out_of_time": bool(rep.get("out_of_time")), "seconds": rep.get("seconds"), "family": family,
        # what this tuning changed in the config: an earlier tuning's or the user's values put back to the defaults too
        "changed": draft_change + [{"flag": f, "label": CAL.LABELS.get(f, f), "from": before[f], "to": after[f]}
                                   for f in after if before[f] != after[f]],
        "drafter": rep.get("drafter")}
    if family == "llama":                              # (tuned by itself: again when the PC, context or images change)
        cfg["installer"]["tuned"].update(key=key, read_tok_s=rep.get("read_tok_s"),
                                         read_gain=rep.get("read_gain"))
        cfg["installer"].pop("no_auto_tune", None)
    write_config(cfg_path, EC.kept(own, cfg))
    st = load_settings()
    st.setdefault("calibration", {})[key] = {"settings": res["settings"], "tok_s": rep.get("tok_s"), "date": when["date"],
                                             "version": when["version"],
                                             **({"tuned": cfg["installer"]["tuned"], "model": cfg.get("model_name")}
                                                if family == "llama" else {})}
    save_settings(st)
    said = [f"{k} {v}" for k, v in res["settings"].items()]
    if res.get("draft"):
        said.insert(0, f"drafting {CAL.DRAFT_NAMES.get(res['draft'], res['draft'])}")
    if said:
        ok("tuned for this PC: " + ", ".join(said)
           + (f" ({rep['tok_s']} tok/s)" if rep.get("tok_s") else ""))
    else:
        ok("tuned for this PC: the default settings are already the fastest here"
           + (f" ({rep['tok_s']} tok/s)" if rep.get("tok_s") else ""))
    return True


def mantissa_version() -> str | None:
    """This Mantissa's release (the VERSION file): a tuning says which one it measured (server.py's _tuned)."""
    try:
        return (ROOT / "VERSION").read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def write_config(path: Path, cfg: dict) -> None:
    """A run config written whole or not at all (serve/models.py's write)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def untuned_args(cfg: dict) -> list[str]:
    """The config's engine arguments without the values its last tuning on this PC put in: they were measured on its
    quant and say nothing of another.  A value set by hand since stays."""
    sys.path.insert(0, str(ROOT / "tools"))
    import calibrate as CAL
    args = [str(x) for x in cfg.get("args") or []]
    if CAL.at_defaults(args, (cfg.get("installer") or {}).get("family") or "qwen"):
        return args                                    # (nothing a tuning sets: the PC is not asked)
    own = (cfg.get("installer") or {}).get("tuned") or {}      # (one that failed has none: the one before it is saved)
    for flag, v in ((own if "settings" in own else saved_calibration(cfg)) or {}).get("settings", {}).items():
        if CAL.arg_value(args, flag) == str(v):
            args = CAL.with_arg(args, flag, None)
    return args


def tuning_for_quant(old: dict, new: dict) -> dict:
    """`new`, the config `old` pointed at another quant, with that quant's own tuning on this PC (if it had one)
    in place of the old quant's."""
    kept = untuned_args(old)
    import calibrate as CAL
    out = json.loads(json.dumps(new))
    args = [str(x) for x in out.get("args") or []]
    for flag in CAL.tuning_of(args, (new.get("installer") or {}).get("family") or "qwen"):
        args = CAL.with_arg(args, flag, CAL.arg_value(kept, flag))
    for flag, v in ((saved_calibration(out) or {}).get("settings") or {}).items():
        if CAL.arg_value(args, flag) is None:          # (one set by hand stays)
            args = CAL.with_arg(args, flag, str(v))
    out["args"] = args
    (out.get("installer") or {}).pop("tuned", None)
    return out


def remember_calibration(cfg: dict, settings: dict) -> None:
    """The Models page's Undo this tuning: the settings put back remembered for this PC and model, as a tuning's are."""
    st = load_settings()
    st.setdefault("calibration", {})[hardware_key(cfg)] = {"settings": dict(settings), "tok_s": None,
                                                           "date": time.strftime("%Y-%m-%d")}
    save_settings(st)


def reuse_calibration(cfg_path: Path) -> bool:
    """A llama.cpp model set up again, or back at a context it was tuned with: what its tuning on this PC found, written
    into its config with no measuring.  True when it was.  Settings put in by hand, or reset, stay."""
    sys.path.insert(0, str(ROOT / "tools"))
    import calibrate as CAL
    import engine_choice as EC
    own = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    cfg = EC.running(own)
    inst = cfg.get("installer") or {}
    now = inst.get("tuned") or {}
    known = [c for c in (load_settings().get("calibration") or {}).values()
             if isinstance(c, dict) and c.get("tuned") and c.get("model") == cfg.get("model_name")]
    if not known or inst.get("no_auto_tune") or (not now and not CAL.at_defaults(cfg.get("args") or [], "llama")):
        return False
    key = hardware_key(cfg)                            # (asks the PC: only for a model tuned before)
    found = next((c["tuned"] for c in known if c["tuned"].get("key") == key), None)
    if found is None or now.get("key") == key:
        return False
    cfg["args"] = CAL.apply(cfg["args"], found.get("settings") or {}, "llama")
    cfg.setdefault("installer", {})["tuned"] = found
    cfg_path.write_text(json.dumps(EC.kept(own, cfg), indent=1), encoding="utf-8")
    return True


def forget_calibration(cfg: dict) -> bool:
    """The Models page's Reset to defaults: this PC and model's tuning forgotten, so a later setup does not apply it
    again.  True when there was one."""
    st = load_settings()
    if st.get("calibration", {}).pop(hardware_key(cfg), None) is None:
        return False
    save_settings(st)
    return True


def saved_calibration(cfg: dict) -> dict | None:
    """The settings an earlier calibration found for this PC and model, if any."""
    return (load_settings().get("calibration") or {}).get(hardware_key(cfg))
