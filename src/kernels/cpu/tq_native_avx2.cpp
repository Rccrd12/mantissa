// src/kernels/cpu/tq_native_avx2.cpp - see tq_native.hpp: the AVX2 rows (built with AVX2, FMA and F16C).
#include "tq_native.hpp"
#include "tq_rows.hpp"

#include <algorithm>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)));
}

// one row against NC tokens (tq::row_dot, its decode shared)
template <int TY, int NC>
void row(const uint8_t* w8, const void* const* act, int n, const tq::Shuffle<TY>& sh, float* out) {
    const int* tab = (const int*) tq::state_table();
    const __m256i one = _mm256_set1_epi16(1);
    __m256 acc[NC];
    const int8_t* q8[NC];
    const float* d8[NC];
    for (int c = 0; c < NC; ++c) {
        acc[c] = _mm256_setzero_ps();
        d8[c] = (const float*) act[c];
        q8[c] = (const int8_t*) (d8[c] + n / 32);
    }
    for (int b = 0; b < n / tq::kBlock; ++b) {
        const uint8_t* p = w8 + (size_t) b * tq_block_bytes(TY);
        uint16_t h;
        std::memcpy(&h, p, 2);
        const __m256 dw = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
        const __m256i weights[4] = {sh.template weights<0>(tab, p + 2), sh.template weights<1>(tab, p + 2),
                                    sh.template weights<2>(tab, p + 2), sh.template weights<3>(tab, p + 2)};
        for (int g = 0; g < 4; ++g) {
            const __m256i w = weights[g], aw = _mm256_sign_epi8(w, w);
            for (int c = 0; c < NC; ++c) {
                const __m256i x = _mm256_loadu_si256((const __m256i*) (q8[c] + (size_t) b * tq::kBlock + 32 * g));
                const __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x, w)), one);
                acc[c] = _mm256_fmadd_ps(_mm256_mul_ps(dw, _mm256_broadcast_ss(d8[c] + 4 * b + g)), _mm256_cvtepi32_ps(dot), acc[c]);
            }
        }
    }
    for (int c = 0; c < NC; ++c) out[c] = hsum(acc[c]) * tq::kScale;
}

template <int TY>
void rows(const uint8_t* W, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const tq::Shuffle<TY> sh;
    float s[4];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* w = W + (size_t) r * row_bytes;
        for (int k = 0; k < nt; k += 4) {
            const int m = std::min(4, nt - k);
            switch (m) {
            case 1: row<TY, 1>(w, act + k, n, sh, s); break;
            case 2: row<TY, 2>(w, act + k, n, sh, s); break;
            case 3: row<TY, 3>(w, act + k, n, sh, s); break;
            default: row<TY, 4>(w, act + k, n, sh, s); break;
            }
            for (int c = 0; c < m; ++c) out[k + c][r] = s[c];
        }
    }
}

}  // namespace

void tq_quant_avx2(const float* x, void* dst, int n) {
    float* d = (float*) dst;
    int8_t* q = (int8_t*) (d + n / 32);
    const __m256 mag = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int b = 0; b < n / 32; ++b) {
        __m256 v[4], m = _mm256_setzero_ps();
        for (int i = 0; i < 4; ++i) {
            v[i] = _mm256_loadu_ps(x + 32 * b + 8 * i);
            m = _mm256_max_ps(m, _mm256_and_ps(v[i], mag));
        }
        __m128 a = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        a = _mm_max_ps(a, _mm_movehl_ps(a, a));
        const float amax = _mm_cvtss_f32(_mm_max_ss(a, _mm_movehdup_ps(a)));
        d[b] = amax / 127.0f;
        const __m256 inv = _mm256_set1_ps(amax > 0.0f ? 127.0f / amax : 0.0f);
        __m256i w[4];
        for (int i = 0; i < 4; ++i) w[i] = _mm256_cvtps_epi32(_mm256_mul_ps(v[i], inv));
        const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(w[0], w[1]), _mm256_packs_epi32(w[2], w[3]));
        _mm256_storeu_si256((__m256i*) (q + 32 * b), _mm256_permutevar8x32_epi32(p, order));
    }
}

void tq_rows_avx2(int type, const uint8_t* W, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                  int r0, int r1) {
    switch (type) {
    case 144: rows<144>(W, row_bytes, n, act, nt, out, r0, r1); break;
    case 145: rows<145>(W, row_bytes, n, act, nt, out, r0, r1); break;
    case 146: rows<146>(W, row_bytes, n, act, nt, out, r0, r1); break;
    case 147: rows<147>(W, row_bytes, n, act, nt, out, r0, r1); break;
    case 148: rows<148>(W, row_bytes, n, act, nt, out, r0, r1); break;
    case 149: rows<149>(W, row_bytes, n, act, nt, out, r0, r1); break;
    case 150: rows<150>(W, row_bytes, n, act, nt, out, r0, r1); break;
    case 151: rows<151>(W, row_bytes, n, act, nt, out, r0, r1); break;
    }
}

}  // namespace strata::kernels::cpu
