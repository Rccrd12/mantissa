// How many threads the engines compute experts with (include/strata/platform/cpu_threads.hpp), on the core counts of CPUs
// that aren't here.  Host code only.  Printed: what this PC has and gets.
#include "strata/platform/cpu_threads.hpp"

#include <cstdio>

using strata::platform::CpuCores;

static int failures = 0;

static void check(const char* cpu, const CpuCores& c, int moe, int mistral, int pool) {
    const int m = strata::platform::lane_threads(c, 2), n = strata::platform::lane_threads(c, 4), p = strata::platform::pool_workers(c);
    if (m == moe && n == mistral && p == pool) return;
    ++failures;
    std::fprintf(stderr, "FAIL: %s: MoE %d (want %d), Mistral %d (want %d), Qwen %d (want %d)\n", cpu, m, moe, n, mistral, p, pool);
}

int main() {
    //                          all fast l3 logical   the MoE engine, Mistral 5 Nano, Qwen4
    check("Core Ultra 9 285H", {16, 6, 14, 16}, 10, 8, 8);   // (measured)
    check("Core Ultra 5 125H", {14, 4, 12, 18}, 8, 6, 6);
    check("Core Ultra 7 258V", {8, 4, 4, 8}, 4, 4, 3);
    check("Core i7-12700H", {14, 6, 14, 20}, 10, 8, 8);
    check("Core i5-12600K", {10, 6, 10, 16}, 8, 7, 5);
    check("Core i7-13700K", {16, 8, 16, 24}, 12, 10, 10);
    check("Core Ultra 7 265K", {20, 8, 20, 20}, 14, 11, 14);
    check("Core i5-12400", {6, 0, 6, 12}, 6, 6, 5);
    check("Ryzen 7 5700", {8, 0, 8, 16}, 8, 8, 7);
    check("Ryzen 9 7950X", {16, 0, 16, 32}, 16, 16, 15);
    // one hardware thread a core: they got half their cores
    check("Core i5-9400F", {6, 0, 6, 6}, 5, 5, 5);
    check("Core i7-9700K", {8, 0, 8, 8}, 7, 7, 7);
    check("Core i3-9100F", {4, 0, 4, 4}, 3, 3, 3);
    check("one core", {1, 0, 1, 1}, 1, 1, 1);

    const CpuCores c = strata::platform::cpu_cores();
    if (c.all < 1 || c.logical < c.all || c.in_l3 < 1 || c.in_l3 > c.all || c.fast < 0 || c.fast >= c.all + (c.all == 1)) {
        ++failures;
        std::fprintf(stderr, "FAIL: this CPU's counts\n");
    }
    std::printf("cpu_threads_test: this CPU: %d cores (%d fast, %d in an L3), %d hardware threads: MoE %d, Mistral %d, Qwen %d\n",
                c.all, c.fast, c.in_l3, c.logical, strata::platform::lane_threads(c, 2), strata::platform::lane_threads(c, 4),
                strata::platform::pool_workers(c));
    if (failures == 0) std::printf("cpu_threads_test: PASS\n");
    return failures == 0 ? 0 : 1;
}
