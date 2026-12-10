// tests/adapt_rank_test.cpp - the adaptive VRAM tier's choice of swaps (include/strata/core/adapt_rank.hpp): within a
// layer as before, and across layers with MANTISSA_ADAPT_CROSS.
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude tests/adapt_rank_test.cpp -o adapt_rank_test
#include "strata/core/adapt_rank.hpp"

#include <cstdio>
#include <vector>

using strata::core::AdaptSwap;
using strata::core::adapt_rank;

static int failures = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } \
    } while (0)

int main() {
    // 2 layers of 4 experts, 2 slots each: layer 0 holds 0 and 1, layer 1 holds 4+0 and 4+1 (slots 0..3)
    const int L = 2, E = 4;
    std::vector<int32_t> res = {0, 1, -1, -1, 2, 3, -1, -1};
    auto all_fit = [](int32_t, int32_t) { return true; };
    {
        // layer 0 misses expert 2 a lot; layer 1's residents are barely used, layer 0's are used
        std::vector<float> u = {5, 6, 9, 0, 0.5f, 0.2f, 1, 0};
        auto in = adapt_rank(u.data(), res.data(), L, E, 96, false, all_fit);
        CHECK(in.size() == 1 && in[0].layer == 0 && in[0].in == 2 && in[0].out_layer == 0 && in[0].out == 0);
        auto x = adapt_rank(u.data(), res.data(), L, E, 96, true, all_fit);
        // across layers expert 2 of layer 0 takes the least used slot of all, layer 1's expert 1
        CHECK(x.size() == 1 && x[0].layer == 0 && x[0].in == 2 && x[0].out_layer == 1 && x[0].out == 1);
        CHECK(x[0].gain > in[0].gain);
        // a slot that cannot hold the expert is passed over
        auto no_layer1 = [&](int32_t, int32_t slot) { return slot < 2; };
        auto y = adapt_rank(u.data(), res.data(), L, E, 96, true, no_layer1);
        CHECK(y.size() == 1 && y[0].out_layer == 0 && y[0].out == 0);
    }
    {
        // the margin: a candidate must be routed 1.5 more than its victim; under 2 it is no candidate
        std::vector<float> u = {3, 3, 4, 1.9f, 3, 3, 4.4f, 0};
        CHECK(adapt_rank(u.data(), res.data(), L, E, 96, true, all_fit).empty());
        CHECK(adapt_rank(u.data(), res.data(), L, E, 96, false, all_fit).empty());
        u[6] = 4.5f;
        auto x = adapt_rank(u.data(), res.data(), L, E, 96, true, all_fit);
        CHECK(x.size() == 1 && x[0].layer == 1 && x[0].in == 2);
    }
    {
        // max_swaps, and each victim taken once
        std::vector<float> u = {0, 0, 9, 8, 0, 0, 7, 6};
        auto x = adapt_rank(u.data(), res.data(), L, E, 3, true, all_fit);
        CHECK(x.size() == 3);
        bool seen[8] = {};
        for (const AdaptSwap& s : x) {
            const int v = s.out_layer * E + s.out;
            CHECK(!seen[v]);
            seen[v] = true;
        }
        CHECK(x[0].in == 2 && x[0].layer == 0 && x[1].in == 3 && x[2].layer == 1 && x[2].in == 2);
        auto w = adapt_rank(u.data(), res.data(), L, E, 96, false, all_fit);
        CHECK(w.size() == 4 && w[0].gain >= w[1].gain && w[1].gain >= w[2].gain);
        for (const AdaptSwap& s : w) CHECK(s.layer == s.out_layer);
    }
    if (failures == 0) std::printf("adapt_rank_test: all passed\n");
    return failures == 0 ? 0 : 1;
}
