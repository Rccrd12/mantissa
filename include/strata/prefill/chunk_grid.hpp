// include/strata/prefill/chunk_grid.hpp - the prompt chunk `--prefill auto` takes: the largest multiple of 256 tokens
// whose buffers the expert cache can lend, found by bisection.  Ported from Basalt's biggest_chunk
// (src/models/qwen4exp/load/engine_local.hpp, https://github.com/jesdga95/basalt, MIT, Jesús Gulfo).
//
// Before, auto tried a fixed list (8192, 6144, 4096, 3072, ...) and took the first that fit: a cache that could lend
// 6,000 tokens' buffers fell to 4096.  On the 8 GB laptop, after #137 left room for the drafter, that cost 4.6% of a
// 21K prompt's reading (2,546 tok/s at 6144, 2,429 at 4096).  Pure arithmetic, no GPU: chunk_grid_test holds it.
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::prefill {

/// The prompt path's tokens are laid out in steps of this many (request_chunk rounds to it too).
inline constexpr int64_t kChunkGrid = 256;

/// The largest multiple of kChunkGrid in [kChunkGrid, ceiling] that `ok` accepts, 0 when none does.  `ok` must be
/// monotone: true up to some size, false past it (the slots a chunk borrows grow with its tokens).
template <class Ok>
int64_t biggest_chunk(int64_t ceiling, Ok&& ok) {
    if (ceiling < kChunkGrid) return 0;
    int64_t lo = 1, hi = ceiling / kChunkGrid, best = 0;   // n = T / 256; ok() is monotone in n
    while (lo <= hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (ok(mid * kChunkGrid)) {
            best = mid * kChunkGrid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

/// The sizes `--prefill auto` tried before the grid, largest first (MANTISSA_PREFILL_GRID=0 takes them again).
inline constexpr int64_t kAutoChunkList[] = {8192, 6144, 4096, 3072, 2048, 1536, 1024, 768, 512, 256};

/// Whether auto takes the grid (default) or the list of before (MANTISSA_PREFILL_GRID=0, an A/B arm).
inline bool chunk_grid_on() {
    static const bool on = [] {
        const char* v = std::getenv("MANTISSA_PREFILL_GRID");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

/// The auto chunk up to `ceiling` that `ok` accepts: the grid's largest, or the first of the list of before.  0: none.
template <class Ok>
int64_t auto_chunk(int64_t ceiling, Ok&& ok, bool grid = chunk_grid_on()) {
    if (grid) return biggest_chunk(ceiling, ok);
    for (const int64_t c : kAutoChunkList)
        if (c <= ceiling && ok(c)) return c;
    return 0;
}

}  // namespace strata::prefill
