"""Whether a model's file suits this PC, before it is downloaded: the RAM its experts want beside the GPU, the VRAM its
engine starts with, and the drive they are read from when the RAM is short.  The setup, the Models page and Add a model
say it in the same words (warning).

The sizes come from what was measured on one PC, 8 GB of VRAM and 32 GB of RAM: Mistral 5 Nano's 28.1 GB file fills it
to the last GB, Qwen4's UD-Q4_K_XL (19.9 GiB of experts) runs at full speed in it."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

RAM_SIZES = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)   # (GB, as PCs are sold)
SPARE_GIB = 4.7                 # of RAM beside the file: the system, the engine's buffers, the programs open
QWEN_SPARE_GIB = 9.0            # ... beside Qwen4's experts alone: its dense weights and conversations' memory too
INKLING_SPARE_GIB = 2.5         # (mantissa-ik2 doesn't load with less than this beside its experts)
INKLING_DENSE_GIB = 1.7         # of its file, that the VRAM holds
INKLING_WHOLE_VRAM_GB = 22      # (a card that holds every expert)
REF_VRAM_GB = 8.0               # what a bigger card holds beyond this one's stays out of the RAM
MISTRAL5_VRAM_GB = 7.0          # its dense weights alone are 3 GB, and a token needs 280 experts beside them


def ram_gib(family: str, gb: float, vram_gb: float, experts_gib: float | None = None) -> float:
    """The GiB of RAM a PC with this card needs for the file (GB, its experts' GiB where known) to be read from RAM."""
    beyond = max(0.0, vram_gb - REF_VRAM_GB)
    if family == "qwen":
        return (experts_gib or 0.0) + QWEN_SPARE_GIB - beyond if experts_gib else 0.0
    if family == "ik2":
        return 0.0 if vram_gb >= INKLING_WHOLE_VRAM_GB else gb * 1e9 / 2**30 - INKLING_DENSE_GIB + INKLING_SPARE_GIB
    return gb * 1e9 / 2**30 + SPARE_GIB - beyond


def warning(family: str, gb: float | None, ram: float, vram_gb: float, experts_gib: float | None = None,
            drive: str = "") -> str | None:
    """What the user must know before downloading a `gb` GB file of `family` on a PC with `ram` GiB and this VRAM, or None.
    `drive` (drive_kind's): where the models go."""
    if family == "mistral5" and 0 < vram_gb < MISTRAL5_VRAM_GB:
        return "It may not start: its engine needs 8 GB of VRAM."
    need = ram_gib(family, gb or 0.0, vram_gb, experts_gib) if gb or family == "qwen" else 0.0   # (Qwen4's: its experts)
    if ram <= 0 or vram_gb <= 0 or need <= ram:
        return None
    size = next((n for n in RAM_SIZES if n - 0.5 >= need), RAM_SIZES[-1])
    if family == "ik2":
        return f"It may not start: it needs {size} GB of RAM."
    if drive in ("hdd", "sata", "usb"):
        return f"Much slower on this PC: it needs {size} GB of RAM, or an NVMe SSD."
    return f"Slower on this PC: it needs {size} GB of RAM."


_drives: dict = {}


def drive_kind(path: Path) -> str:
    """What `path` is on, best effort: "hdd", "usb", "sata", "nvme", or "" when it can't be told.  Asked once a drive."""
    path = Path(path)
    while not path.exists() and path.parent != path:
        path = path.parent
    key = path.drive if sys.platform == "win32" else str(path)
    if key not in _drives:
        _drives[key] = _windows_drive(key) if sys.platform == "win32" else _linux_drive(path)
    return _drives[key]


def _out(cmd: list) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _windows_drive(drive: str) -> str:
    if not drive[:1].isalpha():                        # (a network share)
        return ""
    return _kind(*(_out(["powershell", "-NoProfile", "-Command",
                         "Get-PhysicalDisk | Where-Object DeviceId -eq "
                         f"(Get-Partition -DriveLetter {drive[0]}).DiskNumber | "
                         "ForEach-Object { \"$($_.MediaType) $($_.BusType)\" }"]).split() + ["", ""])[:2])


def _linux_drive(path: Path) -> str:
    src = _out(["findmnt", "-no", "SOURCE", "--target", str(path)]).strip().split("[")[0]
    if not src.startswith("/dev/"):
        return ""
    # (a partition or a mapped volume: what it is on, the last line, names the bus)
    rows = [r.split() for r in _out(["lsblk", "-snro", "ROTA,TRAN", src]).splitlines() if r.strip()]
    if not rows:
        return ""
    return _kind("HDD" if rows[0][0] == "1" else "SSD", next((r[1] for r in reversed(rows) if len(r) > 1), ""))


def _kind(media: str, bus: str) -> str:
    bus = bus.lower()
    if bus == "usb":
        return "usb"
    if media.upper() == "HDD":
        return "hdd"
    return {"nvme": "nvme", "sata": "sata", "ata": "sata"}.get(bus, "")
