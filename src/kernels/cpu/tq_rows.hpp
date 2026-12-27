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
    __m256i shuf, shift;
    Shuffle() {
        alignas(32) int8_t b[32];
        alignas(32) int32_t v[8];
        for (int j = 0; j < 8; ++j) {
            const int o = K == 8 ? 0 : (7 - j) * K;
            b[4 * j] = (int8_t) (K == 8 ? j + 1 : o >> 3);
            b[4 * j + 1] = (int8_t) (K == 8 ? j : (o >> 3) + 1);
            b[4 * j + 2] = (int8_t) (K == 8 ? -1 : (o >> 3) + 2);
            b[4 * j + 3] = -1;
            v[j] = o & 7;
        }
        shuf = _mm256_load_si256((const __m256i*) b);
        shift = _mm256_load_si256((const __m256i*) v);
    }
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

/// row . x for one row of n weights (n a multiple of 128): x quantized to int8 in blocks of 32, d8 their scales.
template <int TY>
inline float row_dot(const uint8_t* row, const int8_t* q8, const float* d8, int n) {
    const int* tab = (const int*) state_table();
    const Shuffle<TY> sh;
    const __m256i one = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < n / kBlock; ++b) {
        const uint8_t* p = row + (size_t) b * tq_block_bytes(TY);
        uint16_t h;
        std::memcpy(&h, p, 2);
        const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
        const __m256i weights[4] = {sh.template weights<0>(tab, p + 2), sh.template weights<1>(tab, p + 2),
                                    sh.template weights<2>(tab, p + 2), sh.template weights<3>(tab, p + 2)};
        for (int g = 0; g < 4; ++g) {
            const __m256i w = weights[g];
            const __m256i x = _mm256_loadu_si256((const __m256i*) (q8 + (size_t) b * kBlock + 32 * g));
            const __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w)), one);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * d8[4 * b + g]), _mm256_cvtepi32_ps(dot), acc);
        }
    }
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_movehdup_ps(a));
    return _mm_cvtss_f32(a) * kScale;
}

/// out[r - r0] = W[r] . x for the rows r0 .. r1 - 1; false for another type or a width of no whole blocks
inline bool rows(int type, const uint8_t* W, size_t row_bytes, int r0, int r1, const int8_t* q8, const float* d8, int n,
                 float* out) {
    float (*f)(const uint8_t*, const int8_t*, const float*, int) = nullptr;
    switch (type) {
    case 144: f = row_dot<144>; break;
    case 145: f = row_dot<145>; break;
    case 146: f = row_dot<146>; break;
    case 147: f = row_dot<147>; break;
    case 148: f = row_dot<148>; break;
    case 149: f = row_dot<149>; break;
    case 150: f = row_dot<150>; break;
    case 151: f = row_dot<151>; break;
    default: return false;
    }
    if (n % kBlock != 0) return false;
    for (int r = r0; r < r1; ++r) out[r - r0] = f(W + (size_t) r * row_bytes, q8, d8, n);
    return true;
}
#endif

}  // inline namespace
}  // namespace strata::kernels::cpu::tq
