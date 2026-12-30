// include/strata/platform/cpu_limit.hpp - the CPUs this process may use where they are fewer than the computer's: a
// container with a share of the CPU's time (docker --cpus, a rented cloud machine: a cgroup quota) or with some of its
// processors (--cpuset-cpus, taskset: the affinity).  std::thread::hardware_concurrency() counts the whole computer
// there: with 16 CPUs of a larger machine Gemma 4 started 30 lane threads and wrote code at 46 tok/s, 312 with 15
// (news.sulat.com, 2026-12-30: RTX 5090, 2.2.0).  Linux only; on Windows, and on a PC with no limit, nothing changes.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace strata::platform {

/// The CPUs' worth of time the process's cgroup and the ones above it leave it, the smallest, rounded down (at least 1);
/// 0: no quota.  cgroup v2 (cpu.max) and v1 (cpu.cfs_quota_us).
inline int cgroup_cpus(const std::string& mount = "/sys/fs/cgroup", const std::string& groups = "/proc/self/cgroup") {
    double least = 0;
    const auto first = [](const std::string& path) {   // the file's first two words
        std::ifstream f(path);
        std::pair<std::string, std::string> w;
        f >> w.first >> w.second;
        return w;
    };
    std::ifstream in(groups);
    for (std::string line; std::getline(in, line);) {   // "0::/a/b" (v2), "4:cpu,cpuacct:/a/b" (v1)
        const size_t a = line.find(':'), b = a == std::string::npos ? a : line.find(':', a + 1);
        if (b == std::string::npos) continue;
        const std::string names = "," + line.substr(a + 1, b - a - 1) + ",";
        const bool v2 = names == ",,";
        if (!v2 && names.find(",cpu,") == std::string::npos) continue;
        // (a container may see its own group as the mount's root and the path as the host's: what isn't there is skipped)
        for (std::string group = line.substr(b + 1);; group.erase(group.rfind('/'))) {
            const std::string at = mount + (v2 ? "" : "/cpu") + group;
            const auto max = v2 ? first(at + "/cpu.max")
                                : std::make_pair(first(at + "/cpu.cfs_quota_us").first, first(at + "/cpu.cfs_period_us").first);
            const double quota = std::atof(max.first.c_str()), period = std::atof(max.second.c_str());   // ("max", -1: none)
            if (quota > 0 && period > 0 && (least == 0 || quota / period < least)) least = quota / period;
            if (group.find('/') == std::string::npos) break;
        }
    }
    return least > 0 ? std::max(1, (int) least) : 0;
}

struct CpuLimit {
    int machine = 1;   ///< the computer's hardware threads
    int allowed = 1;   ///< those this process may run on
    int cores = 1;     ///< the cores they are of
    int quota = 0;     ///< cgroup_cpus()
};

/// The CPUs there are for this process.
inline int cpus(const CpuLimit& c) {
    return std::max(1, c.quota > 0 ? std::min(c.allowed, c.quota) : c.allowed);
}

/// `threads`, an engine's own choice for the computer; under a limit at most a thread a core, and one CPU less than there
/// are, for the thread that drives the GPU (past a quota the system stops every thread until its next 100 ms).
inline int within(const CpuLimit& c, int threads) {
    const int n = cpus(c);
    return n < c.machine ? std::min(threads, std::max(1, std::min(c.cores, n - 1))) : threads;
}

inline CpuLimit read_cpu_limit() {
    CpuLimit c;
    c.machine = c.allowed = c.cores = std::max(1, (int) std::thread::hardware_concurrency());
#if defined(__linux__)
    c.quota = cgroup_cpus();
    cpu_set_t may;
    CPU_ZERO(&may);
    if (sched_getaffinity(0, sizeof may, &may) != 0) return c;
    c.allowed = c.cores = std::max(1, CPU_COUNT(&may));
    std::vector<std::pair<long, long>> seen;   // (package, core)
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (!CPU_ISSET(i, &may)) continue;
        long v[2] = {-1, -1};
        const char* what[2] = {"physical_package_id", "core_id"};
        for (int j = 0; j < 2; ++j) {
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/" + what[j]);
            if (!(f >> v[j])) return c;   // (no topology here: a core each)
        }
        if (std::find(seen.begin(), seen.end(), std::make_pair(v[0], v[1])) == seen.end()) seen.emplace_back(v[0], v[1]);
    }
    c.cores = std::max(1, (int) seen.size());
#endif
    return c;
}

/// This process's, read before main(): the affinity is the calling thread's, and the engines tie theirs to one core.
inline const CpuLimit cpu_limit = read_cpu_limit();
inline int cpus() { return cpus(cpu_limit); }
inline int within_cpu_limit(int threads) { return within(cpu_limit, threads); }

}  // namespace strata::platform
