// layer_split_test - which experts of a prompt's layer the CPU computes, and how many are left out of the copies ahead
// (include/strata/moe/layer_split.hpp), on cases worked out by hand and against every choice tried.
#include "strata/moe/layer_split.hpp"

#include <cmath>
#include <cstdio>
#include <random>

using strata::moe::LayerTimes;
static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static double lasts(const std::vector<int>& tk, int m, int ahead, const LayerTimes& t) {
    double cpu = 0;
    for (int i = 0; i < m; ++i) cpu += t.read + t.token * tk[(size_t) i];
    const double late = ((int) tk.size() - m) * t.copy;
    return std::max(t.rest + std::max(cpu, late), late + ahead * t.copy);
}

int main() {
    using strata::moe::cpu_share;
    using strata::moe::leave_share;
    // nothing missing
    CHECK(cpu_share({}, 0, {1, 1, 1, 1}).cpu == 0);
    CHECK(cpu_share({}, 5, {1, 1, 1, 1}).s == 5);
    CHECK(leave_share({}, {1, 1, 1, 1}) == 0);
    // the link's work ends within the GPU's: nothing to the CPU, nothing left out
    CHECK(leave_share({40, 30, 20, 10}, {1, 0.1, 0.1, 10}) == 0);
    // the link has the most work: the last ones, of few tokens, left to the CPU
    CHECK(leave_share({40, 30, 2, 1, 0, 0}, {1, 0.1, 0.1, 0}) == 4);
    // two experts missing, a copy as long as the CPU's one: one each
    CHECK(cpu_share({1, 1}, 0, {1, 0.5, 0.5, 0}).cpu == 1);
    // a CPU so slow that a copy is always sooner
    CHECK(cpu_share({1, 1, 1}, 0, {1, 5, 1, 0}).cpu == 0);
    std::mt19937 rng(3);
    for (int rep = 0; rep < 2000; ++rep) {
        const auto r = [&](double a, double b) { return a + (b - a) * (double) (rng() % 1000) / 1000; };
        const LayerTimes t{r(0.05, 0.3), r(0.02, 0.2), r(0.001, 0.05), r(0, 8)};
        std::vector<int> tk((size_t) (rng() % 40));
        for (int& n : tk) n = (int) (rng() % 60) * (int) (rng() % 2);
        std::vector<int> up;
        for (int n : tk) if (n > 0) up.push_back(n);
        std::sort(up.begin(), up.end());
        const int ahead = (int) (rng() % 60);
        const auto got = cpu_share(up, ahead, t);
        double best = 1e9;
        for (int m = 0; m <= (int) up.size(); ++m) best = std::min(best, lasts(up, m, ahead, t));
        CHECK(std::abs(got.s - best) < 1e-9 && std::abs(got.s - lasts(up, got.cpu, ahead, t)) < 1e-9);
        double all = 1e9, mine = 0;
        const int leave = leave_share(tk, t);
        for (int q = 0; q <= (int) tk.size(); ++q) {
            std::vector<int> l;
            for (size_t i = tk.size() - (size_t) q; i < tk.size(); ++i) if (tk[i] > 0) l.push_back(tk[i]);
            std::sort(l.begin(), l.end());
            const double s = cpu_share(l, (int) tk.size() - q, t).s;
            all = std::min(all, s);
            if (q == leave) mine = s;
        }
        CHECK(std::abs(all - mine) < 1e-9);
    }
    std::printf(failed ? "%d checks failed\n" : "ok\n", failed);
    return failed != 0;
}
