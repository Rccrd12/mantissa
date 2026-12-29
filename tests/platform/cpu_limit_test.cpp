// The CPUs a container leaves this process, and the engines' threads within them (include/strata/platform/cpu_limit.hpp).
// Host code only.  cpu_limit_test [N]: this process must have N CPUs (run it in a container, or under taskset).
#include "strata/platform/cpu_limit.hpp"

#include <cstdio>
#include <filesystem>

namespace fs = std::filesystem;
using strata::platform::CpuLimit;

static int failures = 0;

static void check(const char* what, int got, int want) {
    if (got == want) return;
    ++failures;
    std::fprintf(stderr, "FAIL: %s: %d (want %d)\n", what, got, want);
}

static void put(const fs::path& p, const char* text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
}

int main(int argc, char** argv) {
    const fs::path t = fs::temp_directory_path() / ("cpu_limit_test-" + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())));
    fs::remove_all(t);
    const auto quota = [&](const char* mount, const char* groups) {
        put(t / "groups", groups);
        return strata::platform::cgroup_cpus((t / mount).string(), (t / "groups").string());
    };
    // cgroup v2: the container's own group is the mount's root; or the host's tree, where the tightest group counts
    put(t / "v2/cpu.max", "1600000 100000\n");
    check("v2, --cpus 16", quota("v2", "0::/\n"), 16);
    check("v2, a path of the host's", quota("v2", "0::/docker/abc\n"), 16);
    put(t / "tree/a/cpu.max", "250000 100000\n");
    put(t / "tree/a/b/cpu.max", "max 100000\n");
    put(t / "tree/a/b/c/cpu.max", "800000 100000\n");
    check("v2, a group above is tighter", quota("tree", "0::/a/b/c\n"), 2);
    put(t / "none/cpu.max", "max 100000\n");
    check("v2, no quota", quota("none", "0::/\n"), 0);
    put(t / "half/cpu.max", "50000 100000\n");
    check("v2, half a CPU", quota("half", "0::/\n"), 1);
    // cgroup v1
    const char* v1 = "5:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n0::/\n";
    put(t / "v1/cpu/cpu.cfs_quota_us", "400000\n");
    put(t / "v1/cpu/cpu.cfs_period_us", "100000\n");
    check("v1, --cpus 4", quota("v1", v1), 4);
    put(t / "v1/cpu/cpu.cfs_quota_us", "-1\n");
    check("v1, no quota", quota("v1", v1), 0);
    check("no cgroups", quota("missing", ""), 0);
    fs::remove_all(t);

    // machine, allowed, cores, quota: the threads an engine chose for the computer, and those it gets
    using strata::platform::within;
    check("a PC without a limit", within(CpuLimit{16, 16, 16, 0}, 10), 10);
    check("a quota as large as the PC", within(CpuLimit{16, 16, 8, 16}, 8), 8);
    check("16 CPUs of 60, by quota", within(CpuLimit{60, 60, 30, 16}, 30), 15);   // (the review's machine: 30 threads)
    check("16 of 60, 8 whole cores", within(CpuLimit{60, 16, 8, 0}, 30), 8);
    check("16 of 60, a thread a core", within(CpuLimit{60, 16, 16, 0}, 30), 15);
    check("one CPU", within(CpuLimit{60, 60, 30, 1}, 30), 1);
    check("fewer than the limit stay", within(CpuLimit{60, 60, 30, 16}, 6), 6);
    check("no lane stays none", within(CpuLimit{60, 60, 30, 16}, 0), 0);
    check("CPUs by quota", strata::platform::cpus(CpuLimit{60, 60, 30, 16}), 16);
    check("CPUs by affinity", strata::platform::cpus(CpuLimit{60, 4, 2, 16}), 4);

    const CpuLimit& c = strata::platform::cpu_limit;
    if (argc > 1) check("this process's CPUs", strata::platform::cpus(), std::atoi(argv[1]));
    std::printf("cpu_limit_test: this process: %d CPUs of %d (%d allowed, %d cores, quota %d); 30 threads become %d\n",
                strata::platform::cpus(), c.machine, c.allowed, c.cores, c.quota, strata::platform::within_cpu_limit(30));
    if (failures == 0) std::printf("cpu_limit_test: PASS\n");
    return failures == 0 ? 0 : 1;
}
