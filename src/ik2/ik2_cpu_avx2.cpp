// src/ik2/ik2_cpu_avx2.cpp - mantissa-ik2's CPU lane kernels for CPUs with AVX2 + FMA + F16C but no AVX-512 (Intel
// Core Ultra / Arrow Lake, Alder Lake and later client CPUs, Zen 2/3), and for MSVC builds, which cannot use the
// GCC-only target attributes of ik2_cpu.cpp's AVX-512 kernels.  This file alone is compiled with AVX2 enabled
// (/arch:AVX2, -mavx2 -mfma -mf16c), and ik2_cpu.cpp calls it only after checking the CPU at run time.
// The arithmetic is the AVX-512 kernels': F32 products, F32 accumulators, the block scale on the activation - except
// nvfp4_rows_i16's, whose activation is rounded to 16 bits and whose sums are integers inside a 64-value block.
#include "ik2_cpu.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

// AVX-VNNI's 256-bit vpdpbusd (Intel Alder Lake and later - Core Ultra's P- and E-cores - and AMD Zen 5), in a function
// of its own instruction set, as src/kernels/cpu/iq_avx2.cpp's
#if !defined(MANTISSA_NO_AVXVNNI) && \
    (defined(_MSC_VER) || (defined(__clang__) && __clang_major__ >= 12) || \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11))
#define IK2_AVXVNNI 1
#if defined(__GNUC__) || defined(__clang__)
#define IK2_VNNI_ATTR __attribute__((target("avx2,fma,f16c,avxvnni"), noinline))
#else
#define IK2_VNNI_ATTR __declspec(noinline)
#endif
#endif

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

// ---- the NVFP4 rows on a 16-bit activation ----
//
// nvfp4_rows spends its time widening every weight to F32: ~3.6 GB/s a core whether the rows come from the cache or
// from RAM, so the lane is held by the cores, not by the memory.  Here a 64-value block's activation is rounded to 16
// bits (its largest value at 32600: the rows' sums within ~5e-5 of the F32 ones, relative) and split in two signed
// bytes, v = 256 hi + lo; a weight, 0..12 and its negative, is looked up as weight + 12, an unsigned byte; so a block
// is two table lookups and four byte dot products, and the 12 x sum(v) they have too much is known beforehand.  The
// activation's bytes are kept in the order of the weights' nibbles: values 0-7 of the four sub-blocks (the low nibbles
// of the block's 32 bytes), then values 8-15 (the high ones).

namespace {

inline __m256 exp_ps(__m256 x) {   // (Cephes' expf: within 2 ulp for |x| < 87, clamped there)
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(87.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

inline __m256 tanh_ps(__m256 x) {   // (Cephes' tanhf: a polynomial below 0.625, 1 - 2 / (exp(2x) + 1) above)
    const __m256 sign = _mm256_set1_ps(-0.0f), one = _mm256_set1_ps(1.0f);
    const __m256 a = _mm256_andnot_ps(sign, x), z = _mm256_mul_ps(x, x);
    __m256 p = _mm256_set1_ps(-5.70498872745e-3f);
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(2.06390887954e-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-5.37397155531e-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.33314422036e-1f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-3.33332819422e-1f));
    const __m256 small = _mm256_fmadd_ps(_mm256_mul_ps(p, z), x, x);
    const __m256 e = exp_ps(_mm256_add_ps(a, a));
    __m256 big = _mm256_sub_ps(one, _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e, one)));
    big = _mm256_or_ps(big, _mm256_and_ps(x, sign));
    return _mm256_blendv_ps(small, big, _mm256_cmp_ps(a, _mm256_set1_ps(0.625f), _CMP_GT_OQ));
}

bool cpu_vnni() {
#if defined(IK2_AVXVNNI)
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuidex(r, 7, 1);
    return (r[0] >> 4) & 1;
#else
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 1, &a, &b, &c, &d)) return false;
    return (a >> 4) & 1;
#endif
#else
    return false;
#endif
}

}  // namespace

void nvfp4_act(const float* x, int K, Act64* q) {
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i c128 = _mm256_set1_epi16(128), c12 = _mm256_set1_epi8(12), one16 = _mm256_set1_epi16(1);
    for (int i = 0; i < K / 64; ++i, x += 64, ++q) {
        __m256 m = _mm256_setzero_ps();
        for (int j = 0; j < 64; j += 8) m = _mm256_max_ps(m, _mm256_and_ps(absm, _mm256_loadu_ps(x + j)));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        const float top = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));
        const bool some = top > 1e-30f;   // (below it 32600 / top is not a number to multiply by: the block is 0)
        q->dx = some ? top / 32600.0f : 0.0f;
        const __m256 id = _mm256_set1_ps(some ? 32600.0f / top : 0.0f);
        __m256i sum_hi = _mm256_setzero_si256(), sum_lo = _mm256_setzero_si256();
        for (int half = 0; half < 2; ++half) {
            __m256i v[4];
            for (int sb = 0; sb < 4; ++sb)
                v[sb] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + sb * 16 + half * 8), id));
            const __m256i v01 = _mm256_packs_epi32(v[0], v[1]), v23 = _mm256_packs_epi32(v[2], v[3]);
            const __m256i h01 = _mm256_srai_epi16(_mm256_add_epi16(v01, c128), 8);
            const __m256i h23 = _mm256_srai_epi16(_mm256_add_epi16(v23, c128), 8);
            const __m256i l01 = _mm256_sub_epi16(v01, _mm256_slli_epi16(h01, 8));
            const __m256i l23 = _mm256_sub_epi16(v23, _mm256_slli_epi16(h23, 8));
            const __m256i hi = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(h01, h23), order);
            const __m256i lo = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(l01, l23), order);
            _mm256_storeu_si256((__m256i*) (q->hi + half * 32), hi);
            _mm256_storeu_si256((__m256i*) (q->lo + half * 32), lo);
            sum_hi = _mm256_add_epi32(sum_hi, _mm256_madd_epi16(_mm256_maddubs_epi16(c12, hi), one16));
            sum_lo = _mm256_add_epi32(sum_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(c12, lo), one16));
        }
        _mm256_storeu_si256((__m256i*) q->sum12, _mm256_add_epi32(_mm256_slli_epi32(sum_hi, 8), sum_lo));
    }
}

// a block's int32 lanes (two a sub-block): 256 (va . hi) + va . lo over both halves
#define IK2_DOT_VNNI(s, va, vb, q)                                                                          \
    s = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), va, _mm256_loadu_si256((const __m256i*) (q)->hi));  \
    s = _mm256_dpbusd_avx_epi32(s, vb, _mm256_loadu_si256((const __m256i*) ((q)->hi + 32)));                \
    s = _mm256_slli_epi32(s, 8);                                                                            \
    s = _mm256_dpbusd_avx_epi32(s, va, _mm256_loadu_si256((const __m256i*) (q)->lo));                       \
    s = _mm256_dpbusd_avx_epi32(s, vb, _mm256_loadu_si256((const __m256i*) ((q)->lo + 32)));
// (without AVX-VNNI: a pair is at most 2 x 24 x 128 = 6144, two of them stay far from int16's end)
#define IK2_DOT_AVX2(s, va, vb, q)                                                                          \
    s = _mm256_madd_epi16(                                                                                  \
        _mm256_add_epi16(_mm256_maddubs_epi16(va, _mm256_loadu_si256((const __m256i*) (q)->hi)),            \
                         _mm256_maddubs_epi16(vb, _mm256_loadu_si256((const __m256i*) ((q)->hi + 32)))),    \
        _mm256_set1_epi16(256));                                                                            \
    s = _mm256_add_epi32(s, _mm256_madd_epi16(                                                              \
        _mm256_add_epi16(_mm256_maddubs_epi16(va, _mm256_loadu_si256((const __m256i*) (q)->lo)),            \
                         _mm256_maddubs_epi16(vb, _mm256_loadu_si256((const __m256i*) ((q)->lo + 32)))),    \
        _mm256_set1_epi16(1)));

// a scale's byte, UE4M3, is an F32's exponent and mantissa once 20 bits up, 2^120 too small (its denormals too);
// 0x7F (NaN) is read as 0, as nvfp4_rows' table does, and the table's factor 1/2 is in 2^119
#define IK2_BLOCK(DOT, p, q, acc)                                                                           \
    {                                                                                                       \
        const __m256i raw = _mm256_loadu_si256((const __m256i*) ((p) + 4));                                 \
        const __m256i va = _mm256_shuffle_epi8(tab, _mm256_and_si256(raw, m4));                             \
        const __m256i vb = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4));       \
        __m256i s;                                                                                          \
        DOT(s, va, vb, q)                                                                                   \
        s = _mm256_sub_epi32(s, _mm256_loadu_si256((const __m256i*) (q)->sum12));                           \
        int32_t c4;                                                                                         \
        std::memcpy(&c4, p, 4);                                                                             \
        __m128i c = _mm_and_si128(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(c4)), nan8);   /* (7 bits) */         \
        c = _mm_andnot_si128(_mm_cmpeq_epi32(c, nan8), c);                                                  \
        const __m128 sc = _mm_mul_ps(_mm_castsi128_ps(_mm_slli_epi32(c, 20)), _mm_set1_ps((q)->dx * two119)); \
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_permutevar8x32_ps(_mm256_castps128_ps256(sc), dup), acc); \
    }
#define IK2_ROWS_I16(DOT)                                                                                   \
    const __m256i tab = _mm256_broadcastsi128_si256(                                                        \
        _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));                          \
    const __m256i m4 = _mm256_set1_epi8(0x0F), dup = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);             \
    const __m128i nan8 = _mm_set1_epi32(0x7F);                                                              \
    const float two119 = 6.646139978924579e35f;                                                             \
    const int nb = K / 64;                                                                                  \
    const size_t rb = (size_t) nb * 36;                                                                     \
    for (int r = r0; r < r1; ++r) {                                                                         \
        const uint8_t* b = W + (size_t) r * rb;                                                             \
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();                                      \
        int i = 0;                                                                                          \
        for (; i + 1 < nb; i += 2, b += 72) {                                                               \
            _mm_prefetch((const char*) b + kAhead, _MM_HINT_T0);                                            \
            _mm_prefetch((const char*) b + kAhead + 36, _MM_HINT_T0);                                       \
            IK2_BLOCK(DOT, b, q + i, acc0)                                                                  \
            IK2_BLOCK(DOT, b + 36, q + i + 1, acc1)                                                         \
        }                                                                                                   \
        if (i < nb) IK2_BLOCK(DOT, b, q + i, acc0)                                                          \
        out[r - r0] = hsum(_mm256_add_ps(acc0, acc1));                                                      \
    }

namespace {
#if defined(IK2_AVXVNNI)
IK2_VNNI_ATTR void rows_i16_vnni(const uint8_t* W, int K, int r0, int r1, const Act64* q, float* out) {
    IK2_ROWS_I16(IK2_DOT_VNNI)
}
#endif
void rows_i16_avx2(const uint8_t* W, int K, int r0, int r1, const Act64* q, float* out) {
    IK2_ROWS_I16(IK2_DOT_AVX2)
}
}  // namespace

bool i16_vnni() {   // (IK2_LANE_VNNI=0: the form without vpdpbusd, the same bits)
    static const bool on = [] {
        const char* v = std::getenv("IK2_LANE_VNNI");
        return cpu_vnni() && !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}

void nvfp4_rows_i16(const uint8_t* W, int K, int r0, int r1, const Act64* q, float* out) {
#if defined(IK2_AVXVNNI)
    if (i16_vnni()) {
        rows_i16_vnni(W, K, r0, r1, q, out);
        return;
    }
#endif
    rows_i16_avx2(W, K, r0, r1, q, out);
}

void glu(const float* g, const float* u, int n, float sg, float su, float gcap, float ucap, float* h) {
    const __m256 vsg = _mm256_set1_ps(sg), vsu = _mm256_set1_ps(su), one = _mm256_set1_ps(1.0f);
    const __m256 gc = _mm256_set1_ps(gcap), uc = _mm256_set1_ps(ucap), both = _mm256_set1_ps(gcap * ucap);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < n; i += 8) {
        float gb[8] = {}, ub[8] = {}, hb[8];
        const int m = std::min(8, n - i);
        const float *gp = g + i, *up = u + i;
        if (m < 8) {
            std::memcpy(gb, gp, (size_t) m * 4), std::memcpy(ub, up, (size_t) m * 4);
            gp = gb, up = ub;
        }
        const __m256 gs = _mm256_mul_ps(_mm256_loadu_ps(gp), vsg), us = _mm256_mul_ps(_mm256_loadu_ps(up), vsu);
        const __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, exp_ps(_mm256_xor_ps(gs, neg))));
        const __m256 t = _mm256_mul_ps(tanh_ps(_mm256_div_ps(gs, gc)), tanh_ps(_mm256_div_ps(us, uc)));
        const __m256 y = _mm256_mul_ps(_mm256_mul_ps(both, sig), t);
        if (m == 8) _mm256_storeu_ps(h + i, y);
        else _mm256_storeu_ps(hb, y), std::memcpy(h + i, hb, (size_t) m * 4);
    }
}

}  // namespace ik2::cpu::avx2
