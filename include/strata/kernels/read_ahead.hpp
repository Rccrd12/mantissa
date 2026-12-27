// include/strata/kernels/read_ahead.hpp - weights read into the GPU's L2 before the kernels that use them.
//
// While a window waits for the CPU's experts the card's memory does nothing, and the matrices of the next layer are known: the
// waiting kernel reads them meanwhile, in the order the layer uses them, so those kernels then find them in the L2 (32 MB on
// an RTX 5070 Laptop).  Nothing is computed: the results are the same bits.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Reads the `bytes` at `p` and drops them.
void read_ahead(const void* p, size_t bytes, void* stream);

constexpr size_t kReadAheadChunk = 16384;   ///< bytes a list's entry stands for

/// What a wait reads meanwhile: `chunks` pointers of kReadAheadChunk bytes each (device memory), taken in order through
/// `cursor`; `done` is the wait's own word.  `next_cursor` and `next_done` (two words) are zeroed for a later layer.
struct ReadAhead {
    const unsigned long long* chunks = nullptr;
    uint32_t n = 0;
    uint32_t* cursor = nullptr;
    uint32_t* done = nullptr;
    uint32_t* next_cursor = nullptr;
    uint32_t* next_done = nullptr;
};

/// wait_flag_ge, with `blocks` more blocks that read `a`'s chunks until the flag is up.
void wait_flag_read_ahead(const uint32_t* flag, uint32_t value, const ReadAhead& a, int blocks, void* stream);

/// Up to 12 matrices asked into the L2 by one instruction a MB (cp.async.bulk.prefetch), without waiting for them: a kernel of
/// one block between two others, whose requests leave while the one before it still runs.  Nothing without PDL (an RTX 50).
struct Prefetch {
    static constexpr int kMost = 12;
    const uint8_t* p[kMost] = {};
    uint32_t bytes[kMost] = {};
    int n = 0;
    void add(const void* w, size_t b) {
        if (w != nullptr && b >= 4096 && n < kMost) { p[n] = (const uint8_t*) w; bytes[n++] = (uint32_t) b; }
    }
};
void prefetch_l2(const Prefetch& a, void* stream);

}  // namespace strata::kernels
