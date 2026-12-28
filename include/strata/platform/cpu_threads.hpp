// include/strata/platform/cpu_threads.hpp - this CPU's cores, and how many threads each engine computes experts with when
// none are asked for.  The rules take the counts alone, so tests/platform/cpu_threads_test.cpp runs them on CPUs that
// aren't here.
//
// Measured on one CPU only, a Core Ultra 9 285H (6 P-cores and 8 E-cores in its L3, 2 low-power cores outside it); on
// others the same rule is a guess that Tune for this PC (tools/calibrate.py) checks.
#pragma once

#include <algorithm>
#include <cstdio>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

namespace strata::platform {

struct CpuCores {
    int all = 0;       ///< the physical cores (Linux: those this process may run on)
    int fast = 0;      ///< on a hybrid CPU its fastest kind, a Core's P-cores; 0: one kind of core, or it can't be told
    int in_l3 = 0;     ///< the ones that share an L3 (all of them where the system names none)
    int logical = 0;   ///< the hardware threads: twice `all` where every core has two
};

/// The MoE engine's CPU lane and Mistral 5 Nano's: a thread a core, less one for the thread that drives the GPU where the
/// cores have no second hardware thread for it.  On a hybrid CPU the fast cores and one in `share` of the others in the
/// L3: a layer waits for its slowest thread.
inline int lane_threads(const CpuCores& c, int share) {
    if (c.fast > 0) return c.fast + std::max(0, c.in_l3 - c.fast) / share;
    return std::max(1, c.logical > c.all ? c.all : c.all - 1);
}

/// Qwen4's expert pool, the host's thread not counted: every core but the host's.  On a hybrid CPU the L3's cores less six,
/// the host's and five for the system and the GPU's driver: on the 285H 12 workers left the E-cores 90% busy and an ordinary
/// thread woke 18-22 ms late (typing lagged), 8 left it at 1 ms for 59 tok/s instead of 61.  At least the fast cores less
/// the host's, and at least 4 where the L3 has them.
inline int pool_workers(const CpuCores& c) {
    const int most = std::max(1, c.all - 1);
    if (c.fast == 0 && c.in_l3 == c.all) return most;
    return std::min(most, std::max({1, std::min(4, c.in_l3 - 1), c.fast - 1, c.in_l3 - 6}));
}

#if defined(_WIN32)
inline CpuCores cpu_cores() {
    CpuCores c;
    c.logical = c.all = c.in_l3 = std::max(1, (int) std::thread::hardware_concurrency());
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
    std::vector<char> buf(len);
    if (len == 0 || !GetLogicalProcessorInformationEx(RelationAll, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len))
        return c;
    struct Core { GROUP_AFFINITY at; int kind; };
    std::vector<Core> cores;
    std::vector<GROUP_AFFINITY> l3;
    for (DWORD at = 0; at < len;) {
        const auto* i = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) (buf.data() + at);
        if (i->Relationship == RelationProcessorCore)
            cores.push_back({i->Processor.GroupMask[0], (int) i->Processor.EfficiencyClass});
        if (i->Relationship == RelationCache && i->Cache.Level == 3) l3.push_back(i->Cache.GroupMask);
        at += i->Size;
    }
    if (cores.empty()) return c;
    int top = 0;
    c.all = (int) cores.size();
    c.logical = c.in_l3 = 0;
    for (const Core& k : cores) {
        top = std::max(top, k.kind);
        for (KAFFINITY m = k.at.Mask; m != 0; m &= m - 1) ++c.logical;
        c.in_l3 += std::any_of(l3.begin(), l3.end(), [&](const GROUP_AFFINITY& g) {
            return g.Group == k.at.Group && (g.Mask & k.at.Mask) != 0;
        });
    }
    c.fast = (int) std::count_if(cores.begin(), cores.end(), [&](const Core& k) { return k.kind == top; });
    if (c.fast == c.all) c.fast = 0;
    if (c.in_l3 == 0) c.in_l3 = c.all;
    return c;
}
#else
#if defined(__linux__)
/// An Intel hybrid's P-cores by processor, as the kernel lists them ("0-11,16"); empty on another CPU.
inline std::vector<bool> fast_cpus() {
    std::vector<bool> fast;
    std::FILE* f = std::fopen("/sys/devices/cpu_core/cpus", "r");
    if (f == nullptr) return fast;
    fast.resize(CPU_SETSIZE, false);
    for (int a = 0, b = 0, ch = ','; ch == ',' && std::fscanf(f, "%d", &a) == 1;) {
        b = a;
        ch = std::fgetc(f);
        if (ch == '-') {
            if (std::fscanf(f, "%d", &b) != 1) break;
            ch = std::fgetc(f);
        }
        for (int i = std::max(0, a); i <= b && i < CPU_SETSIZE; ++i) fast[(size_t) i] = true;
    }
    std::fclose(f);
    return fast;
}
#endif
inline CpuCores cpu_cores() {
    CpuCores c;
    c.logical = c.all = c.in_l3 = std::max(1, (int) std::thread::hardware_concurrency());
#if defined(__linux__)
    cpu_set_t may;
    CPU_ZERO(&may);
    if (sched_getaffinity(0, sizeof may, &may) != 0) return c;
    const auto number = [](const char* path) {
        long v = -1;
        if (std::FILE* f = std::fopen(path, "r")) {
            if (std::fscanf(f, "%ld", &v) != 1) v = -1;
            std::fclose(f);
        }
        return v;
    };
    const std::vector<bool> fast = fast_cpus();
    struct Core { long package, core; };
    std::vector<Core> seen;
    int logical = 0, n_fast = 0, in_l3 = 0;
    char path[112];
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (!CPU_ISSET(i, &may)) continue;
        ++logical;
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", i);
        const long package = number(path);
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/core_id", i);
        const long core = number(path);
        if (package < 0 || core < 0) return c;   // (no topology here: the hardware threads, as counted above)
        if (std::any_of(seen.begin(), seen.end(), [&](const Core& k) { return k.package == package && k.core == core; })) continue;
        seen.push_back({package, core});
        n_fast += !fast.empty() && fast[(size_t) i];
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index3/level", i);
        in_l3 += number(path) == 3;
    }
    if (seen.empty()) return c;
    c.all = (int) seen.size();
    c.logical = logical;
    c.fast = n_fast < c.all ? n_fast : 0;
    c.in_l3 = in_l3 > 0 ? in_l3 : c.all;
#endif
    return c;
}
#endif

}  // namespace strata::platform
