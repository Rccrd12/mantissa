// src/kernels/cpu/tq_native.cpp - see tq_native.hpp: the choice of code, and the plain form (a CPU without AVX2, ARM).
#include "tq_native.hpp"

#include "strata/artifact/hadamard.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/platform/cpu_relax.hpp"
#include "tq_rows.hpp"

#include <cmath>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

float half_to_float(uint16_t h) {
    const float m = (float) (h & 0x3FF), s = h & 0x8000 ? -1.0f : 1.0f;
    const int e = h >> 10 & 0x1F;
    return s * (e == 0 ? std::ldexp(m, -24) : std::ldexp(1024.0f + m, e - 25));
}

void quant_plain(const float* x, void* dst, int n) {
    float* d = (float*) dst;
    int8_t* q = (int8_t*) (d + n / 32);
    for (int b = 0; b < n / 32; ++b) {
        float m = 0.0f;
        for (int i = 0; i < 32; ++i) m = std::fmax(m, std::fabs(x[32 * b + i]));
        d[b] = m / 127.0f;
        const float inv = m > 0.0f ? 127.0f / m : 0.0f;
        for (int i = 0; i < 32; ++i) q[32 * b + i] = (int8_t) std::lrintf(x[32 * b + i] * inv);
    }
}

void rows_plain(int type, const uint8_t* W, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    const size_t bb = tq::block_bytes(type);
    int8_t w[tq::kBlock];
    for (int r = r0; r < r1; ++r) {
        for (int k = 0; k < nt; ++k) out[k][r] = 0.0f;
        for (int b = 0; b < n / tq::kBlock; ++b) {
            const uint8_t* p = W + (size_t) r * row_bytes + (size_t) b * bb;
            uint16_t h;
            std::memcpy(&h, p, 2);
            const float dw = half_to_float(h) * tq::kScale;
            tq::decode_block(type, p, w);
            for (int k = 0; k < nt; ++k) {
                const float* d8 = (const float*) act[k] + 4 * b;
                const int8_t* q8 = (const int8_t*) ((const float*) act[k] + n / 32) + tq::kBlock * b;
                for (int g = 0; g < 4; ++g) {
                    int32_t s = 0;
                    for (int i = 0; i < 32; ++i) s += (int32_t) w[32 * g + i] * q8[32 * g + i];
                    out[k][r] += dw * d8[g] * (float) s;
                }
            }
        }
    }
}

#if defined(STRATA_X86)
bool avx2() {
    static const bool ok = cpu_avx2_ok();
    return ok;
}
#endif

}  // namespace

void tq_quant(const float* x, void* dst, int n) {
#if defined(STRATA_X86)
    if (avx2()) return tq_quant_avx2(x, dst, n);
#endif
    quant_plain(x, dst, n);
}

void tq_rotate(float* x, const float* signs, int n) {
#if defined(STRATA_X86)
    if (avx2()) return tq_rotate_avx2(x, signs, n);
#endif
    hadamard128(x, signs, n);
}

TqRowsFn tq_rows() {
#if defined(STRATA_X86)
    if (avx2()) return tq_rows_avx2;
#endif
    return rows_plain;
}

TqRowsFn tq_rows_e_core() {
#if defined(STRATA_X86)
    if (avx2()) return tq_rows_e_core_avx2;
#endif
    return nullptr;
}

}  // namespace strata::kernels::cpu
