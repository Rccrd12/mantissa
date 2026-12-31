// src/kernels/cpu/tq_rows.hpp - Gyro's trellis types on the CPU: AgentionAI's TQ2_T, TQK4 .. TQK7 and TQP5 .. TQP7
// (strata/kernels/tq_types.hpp), written from the format's specification (gitlab.com/agentionai-group/agention-gyro,
// SPEC.md).
//
// A block is 128 weights: an FP16 scale d, then 32 steps of K bits.  Step t's 15-bit state (a window of the stream,
// which wraps around) picks weights 4t .. 4t + 3 from a fixed codebook through a multiplicative hash; a pair type (TQP)
// has 64 steps, each the first two weights its state would give.  Here a table
// goes from the state straight to its four weights: 32768 entries of four int8 (128 KB, in a core's L2), the codebook
// at one global scale - the same int8 values the GPU's kernels read (tq_lut_i8.cuh), 0.85% of the codebook's standard
// deviation off the FP16 one where the quantization itself is some 30% off the weights.
//
// The rows are stored rotated (prism.hadamard.*, include/strata/artifact/hadamard.hpp): the caller rotates the input.
#pragma once

#include "strata/kernels/tq_types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace strata::kernels::cpu::tq {
// (a namespace per instruction set: a file built with AVX2 and one without must not share these functions' code)
#if defined(__AVX2__)
inline namespace avx2 {
#else
inline namespace plain {
#endif

#define __device__
#include "../../../third_party/strata_fused/src/kernels/cuda/tq_lut_i8.cuh"
#undef __device__

inline constexpr float kScale = TQ_LUT_I8_SCALE;
inline constexpr int kBlock = 128;

inline int kbits(int type) { return tq_bits(type); }
inline size_t block_bytes(int type) { return tq_block_bytes(type); }

/// state -> its four weights, int8 each, the first in the low byte
inline const uint32_t* state_table() {
    static const std::vector<uint32_t> t = [] {
        std::vector<uint32_t> v(1u << 15);
        for (uint32_t s = 0; s < v.size(); ++s) {
            const uint32_t x = s * 0x9E3779B1u;
            v[s] = (uint32_t) tq_lut_i8[x >> 21] | (uint32_t) tq_lut_i8[(x >> 10) & 2047u] << 16;
        }
        return v;
    }();
    return t.data();
}

/// TQ2_T: the two bytes of a step's window as they lie in memory -> its four weights (its state is the same bytes the
/// other way round).  256 KB, for the decode by plain loads.
inline const uint32_t* bytes_table() {
    static const std::vector<uint32_t> t = [] {
        const uint32_t* s = state_table();
        std::vector<uint32_t> v(1u << 16);
        for (uint32_t b = 0; b < v.size(); ++b) v[b] = s[((b & 255u) << 8 | b >> 8) & 0x7FFFu];
        return v;
    }();
    return t.data();
}

/// step t's state, as the specification writes it
inline uint32_t state(const uint8_t* qs, int K, int t, int steps = 32) {
    if (K == 8) return ((uint32_t) qs[(t + 31) & 31] << 8 | qs[t]) & 0x7FFFu;
    const int nb = steps * K / 8, off = (steps - 1 - t) * K, i = off >> 3;
    const uint32_t w = (uint32_t) qs[i] | (uint32_t) qs[(i + 1) % nb] << 8 | (uint32_t) qs[(i + 2) % nb] << 16;
    return w >> (off & 7) & 0x7FFFu;
}

/// A block's 128 weights as int8 (times d * kScale, d the FP16 at its start).
inline void decode_block(int type, const uint8_t* block, int8_t* w) {
    const int K = kbits(type), steps = tq_steps(type), each = 128 / steps;
    const uint32_t* tab = state_table();
    for (int t = 0; t < steps; ++t) std::memcpy(w + each * t, &tab[state(block + 2, K, t, steps)], (size_t) each);
}

#if defined(__AVX2__)
/// The 16 bytes from which the states of steps 8G .. 8G + 7 are read (a block's stream, which wraps around), without
/// reading past the block: TQ2_T's start a byte before the group's own, the others' where step 8g + 7's window does.
template <int TY, int G>
inline __m128i window(const uint8_t* qs) {
    constexpr int K = tq_bits(TY), NB = tq_steps(TY) * K / 8;
    if constexpr (K == 8) {
        if constexpr (G == 0) return _mm_insert_epi8(_mm_slli_si128(_mm_loadl_epi64((const __m128i*) qs), 1), qs[31], 0);
        else if constexpr (G == 3) return _mm_srli_si128(_mm_loadu_si128((const __m128i*) (qs + 16)), 7);
        else return _mm_loadu_si128((const __m128i*) (qs + 8 * G - 1));
    } else if constexpr (G == 0) {
        int32_t first;
        std::memcpy(&first, qs, 4);
        return _mm_srli_si128(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*) (qs + NB - 8)), _mm_cvtsi32_si128(first)), 8 - K);
    } else if constexpr (16 - (G + 1) * K >= 0) {
        return _mm_srli_si128(_mm_loadu_si128((const __m128i*) (qs + NB - 16)), 16 - (G + 1) * K);
    } else {
        return _mm_loadu_si128((const __m128i*) (qs + NB - (G + 1) * K));
    }
}

/// The eight states of a group of steps from its window: step j's at bit (7 - j) K, three bytes shifted down (TQ2_T: its
/// byte below the last's).
template <int TY>
struct Shuffle {
    static constexpr int K = tq_bits(TY);
    struct Table {
        alignas(32) int8_t b[32];
        alignas(32) int32_t v[8];
    };
    static constexpr Table table = [] {   // (made by the compiler: a lane's rows are short, and each has its Shuffle)
        Table t{};
        for (int j = 0; j < 8; ++j) {
            const int o = K == 8 ? 0 : (7 - j) * K;
            t.b[4 * j] = (int8_t) (K == 8 ? j + 1 : o >> 3);
            t.b[4 * j + 1] = (int8_t) (K == 8 ? j : (o >> 3) + 1);
            t.b[4 * j + 2] = (int8_t) (K == 8 ? -1 : (o >> 3) + 2);
            t.b[4 * j + 3] = -1;
            t.v[j] = o & 7;
        }
        return t;
    }();
    const __m256i shuf = _mm256_load_si256((const __m256i*) table.b), shift = _mm256_load_si256((const __m256i*) table.v);
    __m256i states(__m128i w) const {
        const __m256i v = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(w), shuf);
        return _mm256_and_si256(_mm256_srlv_epi32(v, shift), _mm256_set1_epi32(0x7FFF));
    }
    /// Weights 32 G .. 32 G + 31 of the block whose stream is qs.
    template <int G>
    __m256i weights(const int* tab, const uint8_t* qs) const {   // (a gather: half the time of eight loads and inserts)
        if constexpr (tq_steps(TY) == 64) {
            const __m256i low = _mm256_set1_epi32(0xFFFF);
            const __m256i a = _mm256_and_si256(_mm256_i32gather_epi32(tab, states(window<TY, 2 * G>(qs)), 4), low);
            const __m256i b = _mm256_and_si256(_mm256_i32gather_epi32(tab, states(window<TY, 2 * G + 1>(qs)), 4), low);
            return _mm256_permute4x64_epi64(_mm256_packus_epi32(a, b), 0xD8);
        } else {
            return _mm256_i32gather_epi32(tab, states(window<TY, G>(qs)), 4);
        }
    }
};

/// Blocks b0 .. b0 + nb - 1 of a row to w, 32 words of four weights each, by plain loads: on an Intel E-core a gather takes
/// far longer than its eight loads.  Read them back some blocks later, or the wide loads wait for the small stores.
template <int TY>
inline void blocks_by_loads(const uint8_t* row, int b0, int nb, uint32_t* w) {
    constexpr int K = tq_bits(TY), S = tq_steps(TY), NB = S * K / 8;
    const uint32_t* tab = K == 8 ? bytes_table() : state_table();
    for (int b = 0; b < nb; ++b, w += 32) {
        const uint8_t* qs = row + (size_t) (b0 + b) * tq_block_bytes(TY) + 2;
        if constexpr (K == 8) {
            w[0] = tab[(uint32_t) qs[31] | (uint32_t) qs[0] << 8];   // (the stream wraps around)
            for (int t = 1; t < 32; ++t) {
                uint16_t v;
                std::memcpy(&v, qs + t - 1, 2);
                w[t] = tab[v];
            }
        } else {
            for (int g = 0; g < S / 8; ++g) {   // eight steps: 7 K + 15 bits, at most 64
                uint64_t u;
                if (g == 0) {
                    uint16_t first;
                    std::memcpy(&u, qs + NB - 8, 8);
                    std::memcpy(&first, qs, 2);
                    u = u >> (64 - 8 * K) | (uint64_t) first << (8 * K);
                } else {
                    std::memcpy(&u, qs + NB - (g + 1) * K, 8);
                }
                if constexpr (S == 32) {
                    uint32_t* o = w + 8 * g;
                    o[0] = tab[u >> 7 * K & 0x7FFF];
                    o[1] = tab[u >> 6 * K & 0x7FFF];
                    o[2] = tab[u >> 5 * K & 0x7FFF];
                    o[3] = tab[u >> 4 * K & 0x7FFF];
                    o[4] = tab[u >> 3 * K & 0x7FFF];
                    o[5] = tab[u >> 2 * K & 0x7FFF];
                    o[6] = tab[u >> K & 0x7FFF];
                    o[7] = tab[u & 0x7FFF];
                } else {   // (two weights a step)
                    uint32_t* o = w + 4 * g;
                    o[0] = (tab[u >> 7 * K & 0x7FFF] & 0xFFFF) | tab[u >> 6 * K & 0x7FFF] << 16;
                    o[1] = (tab[u >> 5 * K & 0x7FFF] & 0xFFFF) | tab[u >> 4 * K & 0x7FFF] << 16;
                    o[2] = (tab[u >> 3 * K & 0x7FFF] & 0xFFFF) | tab[u >> 2 * K & 0x7FFF] << 16;
                    o[3] = (tab[u >> K & 0x7FFF] & 0xFFFF) | tab[u & 0x7FFF] << 16;
                }
            }
        }
    }
}

// two butterflies (h, then 2 h) over four registers
inline void fly4(__m256& a, __m256& b, __m256& c, __m256& d) {
    const __m256 ab = _mm256_add_ps(a, b), ba = _mm256_sub_ps(a, b), cd = _mm256_add_ps(c, d), dc = _mm256_sub_ps(c, d);
    a = _mm256_add_ps(ab, cd);
    b = _mm256_add_ps(ba, dc);
    c = _mm256_sub_ps(ab, cd);
    d = _mm256_sub_ps(ba, dc);
}

/// hadamard128 (strata/artifact/hadamard.hpp), the same bits: its additions and subtractions, each on the same two values
inline void rotate(float* x, const float* s, int n) {
    const __m256 scale = _mm256_set1_ps(0.08838834764831845f);   // 1 / sqrt(128)
    for (int b = 0; b < n; b += 128) {
        float* p = x + b;
        __m256 v[16];
        for (int i = 0; i < 16; ++i) {   // within a register: h = 1, 2, 4
            __m256 a = _mm256_loadu_ps(p + 8 * i);
            if (s != nullptr) a = _mm256_mul_ps(a, _mm256_loadu_ps(s + b + 8 * i));
            __m256 t = _mm256_permute_ps(a, 0xB1);
            a = _mm256_blend_ps(_mm256_add_ps(a, t), _mm256_sub_ps(t, a), 0xAA);
            t = _mm256_permute_ps(a, 0x4E);
            a = _mm256_blend_ps(_mm256_add_ps(a, t), _mm256_sub_ps(t, a), 0xCC);
            t = _mm256_permute2f128_ps(a, a, 1);
            v[i] = _mm256_blend_ps(_mm256_add_ps(a, t), _mm256_sub_ps(t, a), 0xF0);
        }
        for (int i = 0; i < 16; i += 4) fly4(v[i], v[i + 1], v[i + 2], v[i + 3]);   // h = 8, 16
        for (int i = 0; i < 4; ++i) {                                                 // h = 32, 64
            fly4(v[i], v[i + 4], v[i + 8], v[i + 12]);
            for (int j = i; j < 16; j += 4) _mm256_storeu_ps(p + 8 * j, _mm256_mul_ps(v[j], scale));
        }
    }
}
#endif

}  // inline namespace
}  // namespace strata::kernels::cpu::tq
