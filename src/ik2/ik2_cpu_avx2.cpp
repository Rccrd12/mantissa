// src/ik2/ik2_cpu_avx2.cpp - maya-ik2's CPU lane kernels for CPUs with AVX2 + FMA + F16C but no AVX-512 (Intel
// Core Ultra / Arrow Lake, Alder Lake and later client CPUs, Zen 2/3), and for MSVC builds, which cannot use the
// GCC-only target attributes of ik2_cpu.cpp's AVX-512 kernels.  This file alone is compiled with AVX2 enabled
// (/arch:AVX2, -mavx2 -mfma -mf16c), and ik2_cpu.cpp calls it only after checking the CPU at run time.
// The arithmetic is the AVX-512 kernels': F32 products, F32 accumulators, the block scale on the activation.
#include "ik2_cpu.hpp"

#include <immintrin.h>

#include <cstring>

namespace ik2::cpu::avx2 {

namespace {

constexpr int kAhead = 2048;   // bytes of a row prefetched ahead of the one being read

inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

}  // namespace

// a 36-byte block of 64 values: four UE4M3 scales, then 8 bytes a 16-value sub-block (value j < 8 the low nibble of
// byte j, value j + 8 its high nibble)
void nvfp4_rows(const uint8_t* W, int K, int r0, int r1, const float* x, float* out, const float* scale) {
    // Two sub-blocks at once, the 16 bytes broadcast to both halves: the table turns the nibbles into int8 values,
    // then one in-lane shuffle a vector of 8 puts each value in the top byte of its 32-bit lane (value << 24, the
    // rest zero) - 6 shuffles for 32 values where the widening (cvtepi8_epi32) took 10.  The 2^24 goes into the
    // scale (scale24): a power of two, so every product and every sum is the same as before, to the bit.
    static float scale24[256];
    static const bool init = [&]() {
        for (int i = 0; i < 256; ++i) scale24[i] = scale[i] * (1.0f / 16777216.0f);
        return true;
    }();
    (void) init;
    const __m256i tab = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                         0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const char Z = (char) 0x80;
    // bytes 0..3 (low half) and 4..7 (high half) into lanes' top bytes; then 8..11 and 12..15
    const __m256i sp0 = _mm256_setr_epi8(Z, Z, Z, 0, Z, Z, Z, 1, Z, Z, Z, 2, Z, Z, Z, 3,
                                         Z, Z, Z, 4, Z, Z, Z, 5, Z, Z, Z, 6, Z, Z, Z, 7);
    const __m256i sp1 = _mm256_setr_epi8(Z, Z, Z, 8, Z, Z, Z, 9, Z, Z, Z, 10, Z, Z, Z, 11,
                                         Z, Z, Z, 12, Z, Z, Z, 13, Z, Z, Z, 14, Z, Z, Z, 15);
    const int nb = K / 64;
    const size_t rb = (size_t) nb * 36;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = W + (size_t) r * rb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        const float* xp = x;
        for (int i = 0; i < nb; ++i, b += 36, xp += 64) {
            _mm_prefetch((const char*) b + kAhead, _MM_HINT_T0);
            _mm_prefetch((const char*) b + kAhead + 36, _MM_HINT_T0);
            // sub-blocks A = sb, B = sb + 1: A's values 0..7 to acc0, 8..15 to acc1, B's to acc2 and acc3 - the
            // accumulators and the order the one-sub-block loop gave them
#define IK2_PAIR(sb)                                                                                     \
    {                                                                                                    \
        const __m256i raw = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (b + 4 + (sb) * 8))); \
        const __m256i lo = _mm256_shuffle_epi8(tab, _mm256_and_si256(raw, m4));                          \
        const __m256i hi = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4));    \
        const __m256 sA = _mm256_set1_ps(scale24[b[sb]]), sB = _mm256_set1_ps(scale24[b[(sb) + 1]]);    \
        const __m256 a0 = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(lo, sp0));                              \
        const __m256 a1 = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(hi, sp0));                              \
        const __m256 b0 = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(lo, sp1));                              \
        const __m256 b1 = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(hi, sp1));                              \
        acc0 = _mm256_fmadd_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(xp + (sb) * 16), sA), acc0);            \
        acc1 = _mm256_fmadd_ps(a1, _mm256_mul_ps(_mm256_loadu_ps(xp + (sb) * 16 + 8), sA), acc1);        \
        acc2 = _mm256_fmadd_ps(b0, _mm256_mul_ps(_mm256_loadu_ps(xp + (sb) * 16 + 16), sB), acc2);       \
        acc3 = _mm256_fmadd_ps(b1, _mm256_mul_ps(_mm256_loadu_ps(xp + (sb) * 16 + 24), sB), acc3);       \
    }
            IK2_PAIR(0)
            IK2_PAIR(2)
#undef IK2_PAIR
        }
        out[r - r0] = hsum(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    }
}

// ggml's 34-byte Q8_0 block: an FP16 scale, then 32 int8 values
void q8_0_rows(const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const int nb = K / 32;
    const size_t rb = (size_t) nb * 34;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = W + (size_t) r * rb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        const float* xp = x;
        for (int i = 0; i < nb; ++i, b += 34, xp += 32) {
            _mm_prefetch((const char*) b + kAhead, _MM_HINT_T0);
            uint16_t h;
            std::memcpy(&h, b, 2);
            // (F16C's vector form: MSVC has no _cvtsh_ss)
            const __m256 d = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))));
            const __m128i q0 = _mm_loadu_si128((const __m128i*) (b + 2));
            const __m128i q1 = _mm_loadu_si128((const __m128i*) (b + 18));
            const __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
            const __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
            const __m256 v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
            const __m256 v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
            acc0 = _mm256_fmadd_ps(v0, _mm256_mul_ps(_mm256_loadu_ps(xp), d), acc0);
            acc1 = _mm256_fmadd_ps(v1, _mm256_mul_ps(_mm256_loadu_ps(xp + 8), d), acc1);
            acc2 = _mm256_fmadd_ps(v2, _mm256_mul_ps(_mm256_loadu_ps(xp + 16), d), acc2);
            acc3 = _mm256_fmadd_ps(v3, _mm256_mul_ps(_mm256_loadu_ps(xp + 24), d), acc3);
        }
        out[r - r0] = hsum(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    }
}

}  // namespace ik2::cpu::avx2
