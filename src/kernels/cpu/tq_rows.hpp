// src/kernels/cpu/tq_rows.hpp - Gyro's trellis types on the CPU: AgentionAI's TQK4 .. TQK7 and TQ2_T (GGML types 151,
// 150, 145, 146, 144), written from the format's specification (gitlab.com/agentionai-group/agention-gyro, SPEC.md).
//
// A block is 128 weights: an FP16 scale d, then 32 steps of K bits.  Step t's 15-bit state (a window of the stream,
// which wraps around) picks weights 4t .. 4t + 3 from a fixed codebook through a multiplicative hash.  Here a table
// goes from the state straight to its four weights: 32768 entries of four int8 (128 KB, in a core's L2), the codebook
// at one global scale - the same int8 values the GPU's kernels read (tq_lut_i8.cuh), 0.85% of the codebook's standard
// deviation off the FP16 one where the quantization itself is some 30% off the weights.
//
// The rows are stored rotated (prism.hadamard.*, include/strata/artifact/hadamard.hpp): the caller rotates the input.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace strata::kernels::cpu::tq {

#define __device__
#include "../../../third_party/strata_fused/src/kernels/cuda/tq_lut_i8.cuh"
#undef __device__

inline constexpr float kScale = TQ_LUT_I8_SCALE;
inline constexpr int kBlock = 128;

/// The bits a step takes, 0 for another type.
inline int kbits(int type) {
    switch (type) {
    case 144: return 8;   // TQ2_T
    case 145: return 6;   // TQK6
    case 146: return 7;   // TQK7
    case 150: return 5;   // TQK5
    case 151: return 4;   // TQK4
    default: return 0;
    }
}
inline size_t block_bytes(int type) { return (size_t) (2 + 4 * kbits(type)); }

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

/// step t's state, as the specification writes it
inline uint32_t state(const uint8_t* qs, int K, int t) {
    if (K == 8) return ((uint32_t) qs[(t + 31) & 31] << 8 | qs[t]) & 0x7FFFu;
    const int nb = 4 * K, off = (31 - t) * K, i = off >> 3;
    const uint32_t w = (uint32_t) qs[i] | (uint32_t) qs[(i + 1) % nb] << 8 | (uint32_t) qs[(i + 2) % nb] << 16;
    return w >> (off & 7) & 0x7FFFu;
}

/// A block's 128 weights as int8 (times d * kScale, d the FP16 at its start).
inline void decode_block(int type, const uint8_t* block, int8_t* w) {
    const int K = kbits(type);
    const uint32_t* tab = state_table();
    for (int t = 0; t < 32; ++t) std::memcpy(w + 4 * t, &tab[state(block + 2, K, t)], 4);
}

#if defined(__AVX2__)
/// The 16 bytes from which the states of steps 8g .. 8g + 7 are read (a block's stream, which wraps around), without
/// reading past the block: TQ2_T's start a byte before the group's own, the others' where step 8g + 7's window does.
template <int K, int G>
inline __m128i window(const uint8_t* qs) {
    constexpr int NB = 4 * K;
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
        return _mm_loadu_si128((const __m128i*) (qs + (3 - G) * K));
    }
}

/// row . x for one row of n weights (n a multiple of 128): x quantized to int8 in blocks of 32, d8 their scales.
template <int K>
inline float row_dot(const uint8_t* row, const int8_t* q8, const float* d8, int n) {
    const int* tab = (const int*) state_table();
    // step j of a group's eight: the window at bit (7 - j) K, three bytes shifted down (TQ2_T: its byte below the last's)
    alignas(32) int8_t shuf[32];
    alignas(32) int32_t shift[8];
    for (int j = 0; j < 8; ++j) {
        const int o = K == 8 ? 0 : (7 - j) * K;
        int8_t* s = shuf + 4 * j;
        s[0] = (int8_t) (K == 8 ? j + 1 : o >> 3);
        s[1] = (int8_t) (K == 8 ? j : (o >> 3) + 1);
        s[2] = (int8_t) (K == 8 ? -1 : (o >> 3) + 2);
        s[3] = -1;
        shift[j] = o & 7;
    }
    const __m256i vshuf = _mm256_load_si256((const __m256i*) shuf), vshift = _mm256_load_si256((const __m256i*) shift);
    const __m256i mask = _mm256_set1_epi32(0x7FFF), one = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < n / kBlock; ++b) {
        const uint8_t* p = row + (size_t) b * (2 + 4 * K);
        uint16_t h;
        std::memcpy(&h, p, 2);
        const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
        const __m128i win[4] = {window<K, 0>(p + 2), window<K, 1>(p + 2), window<K, 2>(p + 2), window<K, 3>(p + 2)};
        for (int g = 0; g < 4; ++g) {
            const __m256i v = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(win[g]), vshuf);
            const __m256i st = _mm256_and_si256(_mm256_srlv_epi32(v, vshift), mask);
            const __m256i w = _mm256_i32gather_epi32(tab, st, 4);   // (half the time of eight loads and inserts)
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
    switch (kbits(type)) {
    case 4: f = row_dot<4>; break;
    case 5: f = row_dot<5>; break;
    case 6: f = row_dot<6>; break;
    case 7: f = row_dot<7>; break;
    case 8: f = row_dot<8>; break;
    default: return false;
    }
    if (n % kBlock != 0) return false;
    for (int r = r0; r < r1; ++r) out[r - r0] = f(W + (size_t) r * row_bytes, q8, d8, n);
    return true;
}
#endif

}  // namespace strata::kernels::cpu::tq
