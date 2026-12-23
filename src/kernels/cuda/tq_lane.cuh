// src/kernels/cuda/tq_lane.cuh - Gyro's trellis blocks and rotation on the device, for iq_kernels.cu and src/ik2.
// src/kernels/cpu/tq_rows.hpp says what a block is.  A lane is 16 weights: four steps, eight of the pair types.
#pragma once
#include "../../../include/strata/kernels/tq_types.hpp"
#include "../../../third_party/strata_fused/src/kernels/cuda/tq_lut_i8.cuh"   // the codebook in int8, at one scale

#include <cstdint>

namespace strata::kernels {
namespace {

// the states of steps 4q .. 4q + 3 (their low 15 bits; what is above them is noise)
template<int TY>
__device__ __forceinline__ void tq_states(const uint8_t* __restrict__ qs8, int q, uint32_t* st) {
    constexpr int K = tq_bits(TY);
    const uint16_t* qs = (const uint16_t*) qs8;   // (a block has an even size: 2-byte aligned)
    if constexpr (K == 8) {   // a step's state: the byte before it, then its own
        const uint32_t v = qs[2 * q] | (uint32_t) qs[2 * q + 1] << 16;
        st[0] = (uint32_t) qs8[(4 * q + 31) & 31] << 8 | (v & 0xFF);
        st[1] = (v & 0xFF) << 8 | (v >> 8 & 0xFF);
        st[2] = (v & 0xFF00) | (v >> 16 & 0xFF);
        st[3] = (v >> 8 & 0xFF00) | v >> 24;
    } else {                  // the windows at bits (S - 1 - t) K of the stream: all four in 3 K + 15 bits from the last one's
        constexpr int S = tq_steps(TY), NW = S * K / 16;
        const int o = (S - 4 - 4 * q) * K, i = o >> 4, r = o & 15;
        const uint64_t v = (uint64_t) qs[i] | (uint64_t) qs[i + 1 < NW ? i + 1 : i + 1 - NW] << 16 |
                           (uint64_t) qs[i + 2 < NW ? i + 2 : i + 2 - NW] << 32 |
                           (uint64_t) qs[i + 3 < NW ? i + 3 : i + 3 - NW] << 48;
#pragma unroll
        for (int j = 0; j < 4; ++j) st[j] = (uint32_t) (v >> (r + (3 - j) * K));
    }
}
// the 16 weights of lane l as four ints of int8, times the block's scale and TQ_LUT_I8_SCALE
template<int TY>
__device__ __forceinline__ void tq_lane(const uint8_t* __restrict__ block, int l, int* w) {
    uint32_t st[4];
    if constexpr (tq_steps(TY) == 64) {   // two weights a step
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            tq_states<TY>(block + 2, 2 * l + h, st);
#pragma unroll
            for (int j = 0; j < 4; ++j) st[j] = tq_lut_i8[(st[j] & 0x7FFFu) * 0x9E3779B1u >> 21];
            w[2 * h] = (int) (st[0] | st[1] << 16);
            w[2 * h + 1] = (int) (st[2] | st[3] << 16);
        }
    } else {
        tq_states<TY>(block + 2, l, st);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t x = (st[j] & 0x7FFFu) * 0x9E3779B1u;
            w[j] = (int) ((uint32_t) tq_lut_i8[x >> 21] | (uint32_t) tq_lut_i8[(x >> 10) & 2047u] << 16);
        }
    }
}

// Gyro's rotation (strata/artifact/hadamard.hpp) of a warp's 128 values: v[j] the value at 32 j + lane, already times its
// sign, and at 32 j + lane of the result
__device__ __forceinline__ void rotate128_warp(float* v, int lane) {
#pragma unroll
    for (int h = 1; h < 32; h <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], h);
            v[j] = lane & h ? o - v[j] : v[j] + o;
        }
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    const float k = 0.08838834764831845f;   // 1 / sqrt(128)
    v[0] = (a + c) * k;
    v[1] = (b + d) * k;
    v[2] = (a - c) * k;
    v[3] = (b - d) * k;
}

}  // namespace
}  // namespace strata::kernels
