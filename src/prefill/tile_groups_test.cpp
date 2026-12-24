// src/prefill/tile_groups_test.cpp - the launches of a prompt pass (tile_groups.hpp): every expert once, the limits kept,
// and less padding than the busiest expert's width gives.
#include "strata/prefill/tile_groups.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <random>

namespace tiles = strata::prefill::tiles;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAILED: %s\n", what); ++fails; }
}

static int64_t padded(const std::vector<int>& rows, const std::vector<tiles::Launch>& ls) {
    int64_t p = 0;
    for (const auto& l : ls)
        for (int i = l.first; i < l.first + l.n; ++i) p += (int64_t) (rows[i] + l.j - 1) / l.j * l.j;
    return p;
}

int main() {
    std::mt19937 rng(7);
    for (int round = 0; round < 200; ++round) {
        const int n = 1 + (int) (rng() % 200), most = 1 + (int) (rng() % 32);
        const int64_t rows_max = 256 + (int64_t) (rng() % 4096);
        std::vector<int> rows(n);
        std::exponential_distribution<double> d(1.0 / (1 + (double) (rng() % 400)));
        for (int& r : rows) r = 1 + (int) d(rng);
        std::sort(rows.begin(), rows.end(), std::greater<>());
        const auto ls = tiles::plan(rows, most, rows_max);
        int at = 0;
        bool whole = true, small = true;
        for (const auto& l : ls) {
            whole &= l.first == at && l.n > 0 && l.j >= 8 && l.j <= 128 && l.j % 8 == 0;
            int64_t sum = 0;
            for (int i = l.first; i < l.first + l.n; ++i) sum += rows[i];
            small &= l.n <= most && (l.n == 1 || sum <= rows_max);
            at += l.n;
        }
        check(whole && at == n, "every expert in one launch, in order");
        check(small, "the limits on a launch");
        // the old way: `most` neighbours, the width of the busiest
        std::vector<tiles::Launch> old;
        const tiles::Cost c;
        for (int i = 0; i < n;) {
            int64_t sum = rows[i];
            int k = 1;
            while (i + k < n && k < most && sum + rows[i + k] <= rows_max) sum += rows[i + k++];
            int j = 128;
            for (int w = 128; w >= 8; w -= 8)
                if ((rows[i] + w - 1) / w <= (rows[i] + 127) / 128) j = w;
            old.push_back({i, k, j});
            i += k;
        }
        const auto cost = [&](const std::vector<tiles::Launch>& v) {
            double t = 0;
            for (const auto& l : v) {
                t += c.launch;
                for (int i = l.first; i < l.first + l.n; ++i) t += tiles::cost_of(rows[i], l.j, c);
            }
            return t;
        };
        check(cost(ls) <= cost(old) + 1e-6, "no dearer than the busiest expert's width");
    }
    // a 4,096-token pass of Gemma 4: 128 experts, 32,768 rows, a few busy ones
    std::vector<int> rows;
    for (int e = 0; e < 128; ++e) rows.push_back(std::max(1, (int) (1500.0 * std::exp(-e / 22.0))));
    const auto ls = tiles::plan(rows, 16, 4096);
    int64_t real = 0, busiest = 0;
    for (int r : rows) { real += r; busiest += (r + 127) / 128 * 128; }
    std::printf("tile_groups_test: %lld rows, %lld in the plan's %zu launches, %lld in tiles of 128\n", (long long) real,
                (long long) padded(rows, ls), ls.size(), (long long) busiest);
    check(tiles::plan({}, 16, 4096).empty(), "no experts, no launches");
    const int one[3] = {10, 12, 9};
    check(tiles::width(one, 3) == 16, "three small experts in tiles of 16");
    std::printf("tile_groups_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
