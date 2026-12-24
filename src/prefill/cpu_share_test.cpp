// src/prefill/cpu_share_test.cpp - which experts of a short prompt the CPU takes (cpu_share.hpp), and its thread.
#include "strata/prefill/cpu_share.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

using namespace strata::prefill::cpu_share;

static int bad = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "cpu_share_test: %s\n", what); ++bad; }
}

int main() {
    check(units(0) == 0.0 && units(1) == 1.0 && std::abs(units(8) - 2.0) < 1e-12 && std::abs(units(16) - 4.0) < 1e-12 &&
          units(9) > units(8), "units");

    // random layers: the picks are the ones with the fewest rows, the two sides stay in order, the limits hold
    std::mt19937 rng(7);
    for (int it = 0; it < 2000; ++it) {
        std::vector<Missing> m;
        const int n = (int) (rng() % 500);
        for (int e = 0; e < n; ++e) m.push_back({e, 1 + (int32_t) (rng() % (1 + rng() % 100)), rng() % 10 != 0});
        const Rates r{0.02 + 0.001 * (double) (rng() % 100), 0.02 + 0.001 * (double) (rng() % 100)};
        Limits lim;
        lim.rows_each = 1 + (int) (rng() % 64);
        lim.rows_layer = 1 + (int64_t) (rng() % 4096);
        const std::vector<int32_t> p = pick(m, r, lim);
        double cpu = lim.start_ms;
        int64_t rows = 0;
        int most = 0;
        std::vector<char> on((size_t) n, 0);
        for (int32_t e : p) {
            check(m[(size_t) e].ram && !on[(size_t) e], "an expert the CPU cannot read, or twice");
            on[(size_t) e] = 1;
            cpu += r.cpu * units(m[(size_t) e].rows);
            rows += m[(size_t) e].rows;
            most = std::max(most, m[(size_t) e].rows);
        }
        check(p.empty() || (p.size() >= 2 && rows <= lim.rows_layer && most <= lim.rows_each), "the limits");
        check(p.empty() || cpu <= r.gpu * (double) (m.size() - p.size()) + 1e-9, "the CPU ends after the GPU");
        for (const Missing& x : m) check(p.empty() || !x.ram || on[(size_t) x.expert] || x.rows >= most, "fewest rows first");
    }
    check(pick({}, {0.05, 0.05}, {}).empty() && pick({{0, 1, true}, {1, 1, true}}, {0.05, 0.05}, {}).empty(), "too few");
    check(pick(std::vector<Missing>(100, Missing{0, 1, true}), {0.0, 0.05}, {}).empty(), "no rate");

    // the meter: the measured speeds replace the first guesses, by format
    Meter mt;
    check(mt.rates(1, 2.0).gpu == 2.0 * Meter::kGpuFirst && mt.rates(1, 2.0).cpu == 2.0 * Meter::kCpuFirst, "the guesses");
    for (int i = 0; i < 40; ++i) { mt.gpu(10.0, 100, 1.0); mt.cpu(1, 5.0, 100.0, 1.0); mt.cpu(2, 9.0, 100.0, 1.0); }
    check(std::abs(mt.rates(1, 1.0).gpu - 0.1) < 1e-9 && std::abs(mt.rates(1, 1.0).cpu - 0.05) < 1e-9 &&
          std::abs(mt.rates(3, 1.0).cpu - 0.09) < 1e-9, "the measured rates");
    mt.gpu(0.0, 5, 1.0);
    mt.cpu(1, 5.0, 0.0, 1.0);
    check(std::abs(mt.rates(1, 1.0).gpu - 0.1) < 1e-9 && std::abs(mt.rates(1, 1.0).cpu - 0.05) < 1e-9, "an empty reading");

    // the helper: jobs in turn, an exception reported, nothing pending at the end
    {
        Helper h;
        check(h.wait() == -1.0, "a wait without a job");
        std::atomic<int> sum{0};
        for (int i = 0; i < 1000; ++i) {
            h.start([&sum, i] { sum += i; });
            if (i % 3 == 0) check(h.wait() >= 0.0, "a job's time");
        }
        h.wait();
        check(sum.load() == 499500, "every job once");
        h.start([] { throw std::runtime_error("no"); });
        check(h.wait() == -1.0 && h.error() == "no", "a job that throws");
        h.start([&sum] { sum = 0; });
    }
    if (bad == 0) std::printf("cpu_share_test: ok\n");
    return bad == 0 ? 0 : 1;
}
