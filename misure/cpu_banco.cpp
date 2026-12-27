// misure/cpu_banco.cpp - where the time of a layer's missed experts goes on this CPU: each core's speed on Gyro's rows
// (weights in its cache, weights from the RAM), then a dispatch of 1, 2 and 3 experts through the pool, a layer's time
// apart, with 8, 10 and 12 workers.
//   cpu_banco [rest|spin] [seconds a case]
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/platform/cpu_rest.hpp"
#include "../src/kernels/cpu/tq_native.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = strata::kernels::cpu;
using Clock = std::chrono::steady_clock;

static double us_since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }

int main(int argc, char** argv) {
    strata_cpu_rest_wanted() = argc < 2 || std::strcmp(argv[1], "spin") != 0;
    const double secs = argc > 2 ? std::atof(argv[2]) : 0.4;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(144, 144, 2048, 512, f, err)) { std::fprintf(stderr, "cpu_banco: %s\n", err.c_str()); return 1; }
    std::mt19937 rng(7);
    std::vector<float> gs(2048), ds(512);
    for (float& v : gs) v = rng() & 1 ? 1.0f : -1.0f;
    for (float& v : ds) v = rng() & 1 ? 1.0f : -1.0f;
    f.gu_signs = gs.data();
    f.d_signs = ds.data();
    const int NE = 1200;   // 1 GB: far more than the L3
    std::vector<uint8_t> arena((size_t) NE * f.bytes);
    for (size_t i = 0; i < f.bytes; i += 4) { const uint32_t v = rng(); std::memcpy(&arena[i], &v, 4); }
    for (size_t i = 0; i + 34 <= f.bytes; i += 34) { const uint16_t d = (uint16_t) (0x1c00 + (rng() & 0x3ff)); std::memcpy(&arena[i], &d, 2); }
    for (int e = 1; e < NE; ++e) std::memcpy(&arena[(size_t) e * f.bytes], &arena[0], f.bytes);
    std::vector<float> x(2048), out(3 * 2048 * 4), ff(512);
    for (float& v : x) v = (float) (rng() % 2001) / 1000.0f - 1.0f;
    std::vector<uint8_t> act(cpu::kNativeActBytes);
    { const auto t = Clock::now(); for (int i = 0; i < 1000; ++i) cpu::native_quant_act(f, x.data(), act.data()); std::printf("the activation: %.2f us a row\n", us_since(t) / 1000); }
    std::printf("waits: %s\n", strata_cpu_rests() ? "rest" : "spin");
    const void* a[1] = {act.data()};
    float* o[1] = {ff.data()};
    const double groups = 2.0 * 512 * 2048 / 32;
    for (const int core : cpu::physical_cores(false)) {
        const long long was = cpu::pin_current_thread(core);
        const auto warm = Clock::now();
        while (us_since(warm) < 20000.0) cpu::native_gu_rows(f, arena.data(), a, 1, o, 0, 512);
        for (const int loads : {2, 0}) {
        cpu::tq_by_loads() = loads;
        double hot = 1e9;
        for (int i = 0; i < 30; ++i) {
            const auto t = Clock::now();
            cpu::native_gu_rows(f, arena.data(), a, 1, o, 0, 64);
            hot = (std::min)(hot, us_since(t) * 8);
        }
        const auto t = Clock::now();
        int n = 0;
        for (; us_since(t) < 40000.0; ++n) cpu::native_gu_rows(f, &arena[(size_t) (rng() % NE) * f.bytes], a, 1, o, 0, 512);
        const double cold = us_since(t) / n;
        std::printf("core %2d, by %s: %.2f ns a group of 32 weights in the cache, %.2f from the RAM; an expert alone %.0f us\n", core,
                    loads ? "loads  " : "gathers", hot * 1000 / groups, cold * 1000 / groups, cold * 1.5);
        }
        cpu::restore_thread_affinity(was);
    }
    for (const int loads : {0, 1}) for (const int workers : {0, 10, 12}) {
        cpu::tq_by_loads() = loads;
        if (workers == 0) std::printf("%s\n", loads ? "E-cores by loads:" : "gathers everywhere:");
        cpu::ExpertPool pool(workers);
        for (const int n : {1, 2, 3}) {
            std::vector<double> us;
            const auto t0 = Clock::now();
            while (us_since(t0) < secs * 1e6) {
                const auto gap = Clock::now();
                while (us_since(gap) < 250.0) strata_cpu_pause();
                cpu::ExpertJobMulti jobs[3];
                for (int e = 0; e < n; ++e) {
                    jobs[e].blob = &arena[(size_t) (rng() % NE) * f.bytes];
                    jobs[e].nt = 1;
                    jobs[e].nact[0] = act.data();
                    jobs[e].out[0] = out.data() + (size_t) e * 2048;
                }
                const auto t = Clock::now();
                pool.run_split_multi_native(f, jobs, n);
                us.push_back(us_since(t));
            }
            std::sort(us.begin(), us.end());
            std::printf("%2d workers%s, %d expert%s: %.0f us (a tenth over %.0f), %.1f GB/s\n", pool.workers(), pool.host_works() ? " and the host" : "", n,
                        n > 1 ? "s" : "", us[us.size() / 2], us[us.size() * 9 / 10], (double) n * f.bytes / us[us.size() / 2] / 1000.0);
        }
    }
    return 0;
}
