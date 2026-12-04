// src/ik2/ik2_cpu_avx2.cpp - mantissa-ik2's CPU lane kernels for CPUs with AVX2 + FMA + F16C but no AVX-512 (Intel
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
    const __m128i tab = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const int nb = K / 64;
    const size_t rb = (size_t) nb * 36;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = W + (size_t) r * rb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        const float* xp = x;
        for (int i = 0; i < nb; ++i, b += 36, xp += 64) {
            // (the rows ahead asked for now: one thread's stream of a row from RAM went from 6.6 to 8.5 GB/s, the
            //  pool's from 34 to 38 GB/s)
            _mm_prefetch((const char*) b + kAhead, _MM_HINT_T0);
            _mm_prefetch((const char*) b + kAhead + 36, _MM_HINT_T0);
#define IK2_SUB(sb, accA, accB)                                                                \
    {                                                                                          \
        const __m128i raw = _mm_loadl_epi64((const __m128i*) (b + 4 + (sb) * 8));             \
        const __m128i lo = _mm_and_si128(raw, m4);                                             \
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);                          \
        const __m128i val = _mm_shuffle_epi8(tab, _mm_unpacklo_epi64(lo, hi));                 \
        const __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(val));                       \
        const __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(val, 8)));    \
        const __m256 s = _mm256_set1_ps(scale[b[sb]]);                                         \
        accA = _mm256_fmadd_ps(v0, _mm256_mul_ps(_mm256_loadu_ps(xp + (sb) * 16), s), accA);   \
        accB = _mm256_fmadd_ps(v1, _mm256_mul_ps(_mm256_loadu_ps(xp + (sb) * 16 + 8), s), accB); \
    }
            IK2_SUB(0, acc0, acc1)
            IK2_SUB(1, acc2, acc3)
            IK2_SUB(2, acc0, acc1)
            IK2_SUB(3, acc2, acc3)
#undef IK2_SUB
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
