// tests/fast_routing_test.cpp - Fast routing's rule on the host (include/strata/core/fast_routing.hpp): the specs, which
// entries are left out, the renormalisation, and that off changes nothing.
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude tests/fast_routing_test.cpp -o fast_routing_test
#include "strata/core/fast_routing.hpp"

#include <cmath>
#include <cstdio>
#include <set>
#include <vector>

using strata::core::FastRouting;
using strata::core::fast_routing_decide;
using strata::core::parse_fast_routing;

static int failures = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } \
    } while (0)

static bool near(float a, float b) { return std::fabs(a - b) < 1e-6f; }

int main() {
    std::string err;
    FastRouting f;
    // ---- specs
    CHECK(parse_fast_routing("off", f, err) && !f.on());
    CHECK(parse_fast_routing("", f, err) && !f.on());
    CHECK(parse_fast_routing("tail", f, err) && f.on() && near(f.min_weight, 0.04f) && f.keep == 6 && f.renorm);
    CHECK(parse_fast_routing("mass", f, err) && f.on() && near(f.mass, 0.90f) && f.keep == 4);
    CHECK(parse_fast_routing("tail,w=0.03,renorm=0", f, err) && near(f.min_weight, 0.03f) && f.keep == 6 && !f.renorm);
    CHECK(parse_fast_routing("w=0.05,keep=7", f, err) && f.on() && f.keep == 7);
    CHECK(parse_fast_routing("tail/w=0.03;renorm=0", f, err) && near(f.min_weight, 0.03f) && !f.renorm);
    CHECK(parse_fast_routing("p=0.85,keep=5", f, err) && near(f.mass, 0.85f) && f.keep == 5);
    CHECK(!parse_fast_routing("fast", f, err));
    CHECK(!parse_fast_routing("w=2", f, err));
    CHECK(!parse_fast_routing("keep=6", f, err));          // a keep without a rule
    CHECK(!parse_fast_routing("w=0.04", f, err));          // a rule without a keep
    CHECK(!parse_fast_routing("tail,keep=2.5", f, err));
    CHECK(!parse_fast_routing("tail,w=x", f, err));

    // ---- one token, 8 experts in the router's order (descending), weights summing to 1
    const int32_t ids1[8] = {10, 11, 12, 13, 14, 15, 16, 17};
    const float w1[8] = {0.30f, 0.20f, 0.15f, 0.12f, 0.10f, 0.07f, 0.035f, 0.025f};
    std::set<int> res;   // the VRAM tier
    auto resident = [&](int e) { return res.count(e) != 0; };
    uint8_t skip[1024];
    float w[64];

    parse_fast_routing("tail", f, err);
    std::copy(w1, w1 + 8, w);
    CHECK(fast_routing_decide(f, ids1, w, 1, 8, 256, resident, skip) == 2);   // ranks 6 and 7, both under 0.04, misses
    CHECK(skip[6] && skip[7] && !skip[5] && !skip[0]);
    {
        const float kept = 1.0f - 0.035f - 0.025f;
        CHECK(near(w[0], 0.30f / kept) && near(w[5], 0.07f / kept) && w[6] == 0.0f && w[7] == 0.0f);
        float s = 0; for (int j = 0; j < 8; ++j) s += w[j];
        CHECK(near(s, 1.0f));
    }
    // a hit is never left out
    res = {17};
    std::copy(w1, w1 + 8, w);
    CHECK(fast_routing_decide(f, ids1, w, 1, 8, 256, resident, skip) == 1 && skip[6] && !skip[7]);
    res.clear();
    // without renorm the weights stay as they are
    parse_fast_routing("tail,renorm=0", f, err);
    std::copy(w1, w1 + 8, w);
    CHECK(fast_routing_decide(f, ids1, w, 1, 8, 256, resident, skip) == 2);
    for (int j = 0; j < 8; ++j) CHECK(w[j] == w1[j]);
    // the rank is the weight's, not the slot's: the light ones written first are still the tail
    {
        const int32_t ids2[8] = {16, 17, 10, 11, 12, 13, 14, 15};
        const float w2[8] = {0.035f, 0.025f, 0.30f, 0.20f, 0.15f, 0.12f, 0.10f, 0.07f};
        parse_fast_routing("tail", f, err);
        std::copy(w2, w2 + 8, w);
        CHECK(fast_routing_decide(f, ids2, w, 1, 8, 256, resident, skip) == 2 && skip[0] && skip[1] && !skip[7]);
    }
    // keep: the top 6 run even when light
    {
        const float flat[8] = {0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f};
        parse_fast_routing("w=0.2,keep=6", f, err);
        std::copy(flat, flat + 8, w);
        CHECK(fast_routing_decide(f, ids1, w, 1, 8, 256, resident, skip) == 2 && skip[6] && skip[7]);
    }
    // the mass rule: past 90% of the weight, from the 5th on (above rank 4: .30+.20+.15+.12 = .77; rank 5 above .87;
    // rank 6 above .94 -> out; rank 7 above .975 -> out)
    parse_fast_routing("mass", f, err);
    std::copy(w1, w1 + 8, w);
    CHECK(fast_routing_decide(f, ids1, w, 1, 8, 256, resident, skip) == 2 && skip[6] && skip[7] && !skip[5]);
    parse_fast_routing("p=0.85,keep=4", f, err);
    std::copy(w1, w1 + 8, w);
    CHECK(fast_routing_decide(f, ids1, w, 1, 8, 256, resident, skip) == 3 && skip[5] && skip[6] && skip[7] && !skip[4]);

    // ---- a window of two tokens: an expert another token needs is kept for both
    {
        const int32_t ids3[16] = {10, 11, 12, 13, 14, 15, 16, 17,
                                  20, 21, 22, 23, 24, 17, 26, 16};   // 17 heavy for token 2; 16 light for both
        const float w3[16] = {0.30f, 0.20f, 0.15f, 0.12f, 0.10f, 0.07f, 0.035f, 0.025f,
                              0.30f, 0.20f, 0.15f, 0.12f, 0.10f, 0.07f, 0.035f, 0.025f};
        parse_fast_routing("tail", f, err);
        std::copy(w3, w3 + 16, w);
        CHECK(fast_routing_decide(f, ids3, w, 2, 8, 256, resident, skip) == 3);
        CHECK(skip[6] && !skip[7]);         // 16 left out for token 1; 17 kept: token 2 ranks it 5th
        CHECK(skip[14] && skip[15]);        // 26 and 16 left out for token 2
        CHECK(!skip[13]);
        float s0 = 0, s1 = 0;
        for (int j = 0; j < 8; ++j) { s0 += w[j]; s1 += w[8 + j]; }
        CHECK(near(s0, 1.0f) && near(s1, 1.0f));
    }

    // ---- off: nothing left out, the weights untouched
    parse_fast_routing("off", f, err);
    std::copy(w1, w1 + 8, w);
    CHECK(fast_routing_decide(f, ids1, w, 1, 8, 256, resident, skip) == 0);
    for (int j = 0; j < 8; ++j) CHECK(!skip[j] && w[j] == w1[j]);

    if (failures == 0) std::printf("fast_routing_test: all passed\n");
    return failures == 0 ? 0 : 1;
}
