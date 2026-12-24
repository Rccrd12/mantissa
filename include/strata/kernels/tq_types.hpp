// include/strata/kernels/tq_types.hpp - the sizes of Gyro's trellis types (AgentionAI; GGML type ids 144 .. 151).
//
// A block is 128 weights: an FP16 scale, then a circular stream of steps, each K new bits of a 15-bit state.  A step
// gives four weights (TQ2_T, TQK4 .. TQK7: 32 steps) or two (TQP5 .. TQP7, the pair trellis: 64 steps).
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define STRATA_TQ_FN __host__ __device__ constexpr
#else
#define STRATA_TQ_FN constexpr
#endif

namespace strata::kernels {

/// The bits a step takes, 0 for another type.
STRATA_TQ_FN int tq_bits(int type) {
    return type == 144 ? 8 : type == 145 ? 6 : type == 146 ? 7 : type == 150 ? 5 : type == 151 ? 4    // TQ2_T, TQK6, 7, 5, 4
         : type == 147 ? 5 : type == 148 ? 6 : type == 149 ? 7 : 0;                                    // TQP5, 6, 7
}
STRATA_TQ_FN bool tq_type(int type) { return tq_bits(type) != 0; }
STRATA_TQ_FN int tq_steps(int type) { return type >= 147 && type <= 149 ? 64 : 32; }
STRATA_TQ_FN size_t tq_block_bytes(int type) { return (size_t) (2 + tq_steps(type) * tq_bits(type) / 8); }
STRATA_TQ_FN size_t tq_row_bytes(int type, int64_t n) { return (size_t) (n / 128) * tq_block_bytes(type); }

}  // namespace strata::kernels
