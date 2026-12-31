"""The CPUs this process may use where they are fewer than the computer's: a container with a share of the CPU's time (a
cgroup quota) or with some of its processors (the affinity).  os.cpu_count() counts the whole computer there.  Linux
only.  The engines count the same way (include/strata/platform/cpu_limit.hpp)."""
from __future__ import annotations

import os
from pathlib import Path


def quota(mount: str = "/sys/fs/cgroup", groups: str = "/proc/self/cgroup") -> int:
    """The CPUs' worth of time this process's cgroup and the ones above it leave it, rounded down (at least 1); 0: no quota."""
    def first(path: str) -> list:
        try:
            return Path(path).read_text().split()
        except OSError:
            return []
    least = 0.0
    try:
        lines = Path(groups).read_text().splitlines()
    except OSError:
        return 0
    for line in lines:                                 # ("0::/a/b": v2; "4:cpu,cpuacct:/a/b": v1)
        _, names, group = (line.split(":", 2) + ["", ""])[:3]
        if names and "cpu" not in names.split(","):
            continue
        while True:                                    # (a path of the host's isn't there: the mount's root is)
            at = mount + ("/cpu" if names else "") + group
            v = (first(at + "/cpu.cfs_quota_us")[:1] + first(at + "/cpu.cfs_period_us")[:1]) if names else first(at + "/cpu.max")
            if len(v) == 2 and v[0].isdigit() and int(v[0]) > 0 and v[1].isdigit() and int(v[1]) > 0:   # ("max", -1: none)
                n = int(v[0]) / int(v[1])
                least = min(least or n, n)
            if "/" not in group:
                break
            group = group.rpartition("/")[0]
    return max(1, int(least)) if least else 0


def stopped_s(mount: str = "/sys/fs/cgroup") -> float:
    """How long the quota has kept this container's threads stopped so far, summed over the processors, in seconds."""
    for at, key, unit in ((f"{mount}/cpu.stat", "throttled_usec", 1e6), (f"{mount}/cpu/cpu.stat", "throttled_time", 1e9)):
        try:
            return next(int(x.split()[1]) / unit for x in Path(at).read_text().splitlines() if x.startswith(key + " "))
        except (OSError, StopIteration, ValueError):
            pass
    return 0.0


def allowed() -> list:
    """The processors this process may run on; [] where the system doesn't say (Windows)."""
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return []


def cpus() -> int:
    """The CPUs there are for this process."""
    n = len(allowed())
    return min(n, quota() or n) if n else os.cpu_count() or 1


def cores(processors: list) -> int:
    """The cores these processors are of; one each where the system doesn't say."""
    def of(cpu: int):
        d = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        return (d / "physical_package_id").read_text(), (d / "core_id").read_text()
    try:
        return len({of(c) for c in processors})
    except OSError:
        return len(processors)


def threads() -> int | None:
    """The most threads to compute with under a limit, as the engines count them: a thread a core, and one CPU less than
    there are.  None: no limit, a program's own choice is right."""
    n = cpus()
    return max(1, min(cores(allowed()), n - 1)) if n < (os.cpu_count() or 1) else None
