// src/prefill/chunk_grid_test.cpp - the prompt chunk --prefill auto takes (chunk_grid.hpp; no GPU, no model).
#include "strata/prefill/chunk_grid.hpp"

#include <cstdint>
#include <cstdio>

using strata::prefill::auto_chunk;
using strata::prefill::biggest_chunk;

static int fail = 0;
static void expect(const char* what, int64_t got, int64_t want) {
    if (got != want) {
        std::fprintf(stderr, "%s: %lld, expected %lld\n", what, (long long) got, (long long) want);
        ++fail;
    }
}

int main() {
    // a cache that lends up to `cap` tokens' buffers
    auto fits = [](int64_t cap) { return [cap](int64_t t) { return t <= cap; }; };

    // the grid takes the largest multiple of 256 that fits; the list of before fell to its next entry
    expect("grid, 6,000 fit", biggest_chunk(8192, fits(6000)), 5888);
    expect("list, 6,000 fit", auto_chunk(8192, fits(6000), false), 4096);
    expect("grid via auto_chunk", auto_chunk(8192, fits(6000), true), 5888);
    // the ceiling holds, and an exact fit is taken
    expect("all fit", biggest_chunk(8192, fits(1 << 20)), 8192);
    expect("exact 6144", biggest_chunk(8192, fits(6144)), 6144);
    expect("ceiling not on the grid", biggest_chunk(8000, fits(1 << 20)), 7936);
    // nothing fits, or a ceiling under one step
    expect("none fits", biggest_chunk(8192, fits(255)), 0);
    expect("list, none fits", auto_chunk(8192, fits(255), false), 0);
    expect("ceiling under 256", biggest_chunk(200, fits(1 << 20)), 0);
    expect("only 256", biggest_chunk(8192, fits(300)), 256);
    // the list never goes past the ceiling
    expect("list under its ceiling", auto_chunk(5000, fits(1 << 20), false), 4096);

    // the grid is never smaller than the list, at every cap
    for (int64_t cap = 0; cap <= 9000; cap += 37) {
        const int64_t g = auto_chunk(8192, fits(cap), true), l = auto_chunk(8192, fits(cap), false);
        if (g < l || g % 256 != 0 || g > cap || (cap >= 256 && cap <= 8192 && g + 256 <= cap)) {
            std::fprintf(stderr, "cap %lld: grid %lld, list %lld\n", (long long) cap, (long long) g, (long long) l);
            ++fail;
        }
    }

    // the probes are few: a bisection over 32 steps asks at most 6 times
    int asked = 0;
    (void) biggest_chunk(8192, [&](int64_t t) { ++asked; return t <= 6000; });
    if (asked > 6) {
        std::fprintf(stderr, "bisection asked %d times\n", asked);
        ++fail;
    }

    if (fail == 0) std::printf("chunk_grid_test: ok\n");
    return fail == 0 ? 0 : 1;
}
