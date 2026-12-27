// prompt_split_test - which missing experts a prompt's layer copies to the GPU (include/strata/moe/prompt_split.hpp), on
// made-up machines: the slower part of a layer against the best cut there is.
#include "strata/moe/prompt_split.hpp"

#include <cstdio>
#include <random>

using strata::moe::Missing;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::printf("%s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static std::vector<Missing> layer(std::mt19937& r, int tokens) {   // (the picks of a layer, some experts much liked)
    std::vector<int> rows(512, 0);
    std::exponential_distribution<double> far(1.0 / 110);
    for (int i = 0; i < tokens * 10; ++i) ++rows[(size_t) std::min(511, (int) far(r))];
    std::vector<Missing> v;
    for (int e = 60; e < 512; ++e)
        if (rows[(size_t) e] > 0) v.push_back({e, rows[(size_t) e], r() % 8 != 0});
    return v;
}

int main() {
    std::mt19937 r(7);
    // copy: us an expert copied; row: us a row of the CPU's
    for (const auto& [copy, row] : {std::pair{80.0, 100.0}, {80.0, 30.0}, {200.0, 60.0}, {40.0, 200.0}})
        for (int tokens : {20, 40, 100, 600}) {
            strata::moe::PromptSplit split;
            double got = 0, best = 0, old = 0;
            for (int li = 0; li < 28 * 4; ++li) {
                std::vector<Missing> v = layer(r, tokens);
                const auto took = [&](int n) {
                    double c = 0;
                    for (size_t i = (size_t) n; i < v.size(); ++i) c += v[i].rows * row;
                    return std::pair(n * copy, c);
                };
                const int n = split.gpu(v, 3);
                const auto [g, c] = took(n);
                split.ended(c > g);
                CHECK(n >= 0 && n <= (int) v.size());
                for (size_t i = 0; i < v.size(); ++i) {
                    if (v[i].rows >= 3) CHECK((int) i < n);
                    if (i > 0) CHECK(v[i - 1].rows >= v[i].rows);
                }
                if (li < 28) continue;   // (a prompt to learn from)
                const int least = (int) std::count_if(v.begin(), v.end(), [](const Missing& m) { return m.rows >= 3; });
                double b = 1e30;
                for (int k = least; k <= (int) v.size(); ++k) b = std::min(b, std::max(took(k).first, took(k).second));
                got += std::max(g, c);
                best += b;
                old += std::max(took(least).first, took(least).second);
            }
            std::printf("copy %3.0f us, row %3.0f us, %3d tokens: %.2f ms a layer, the best cut %.2f, three rows or more %.2f\n", copy, row, tokens,
                        got / 84e3, best / 84e3, old / 84e3);
            CHECK(got <= best * 1.12);
            CHECK(got <= old * 1.001);
        }
    std::vector<Missing> none;
    strata::moe::PromptSplit s;
    CHECK(s.gpu(none, 3) == 0);
    s.ended(true);
    s.ended(false);
    CHECK(s.copy() == 0.8);   // (nothing to learn from a layer without missing experts)
    std::printf(failed ? "%d failed\n" : "all ok\n", failed);
    return failed != 0;
}
