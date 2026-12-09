// src/kernels/cuda/nvfp4.cuh - the NVFP4 conversions on the GPU (include/strata/kernels/kv_nvfp4.hpp).
//
// STRATA_NVFP4_NATIVE: a family-specific Blackwell build (sm_100f / sm_120f / sm_121f..., or an "a" build), where
// PTX has the FP4 conversions - cvt.rn.satfinite.e2m1x2.f32 and cvt.rn.f16x2.e2m1x2. Elsewhere the same bits come
// from software: every function here returns exactly what kv_nvfp4.hpp's host reference does (the parity test
// compares them bitwise). The E4M3 scale uses the FP8 conversions of sm_89 and newer, software before.
#pragma once

#include "strata/kernels/kv_nvfp4.hpp"

#include <cuda_fp16.h>
#if defined(__CUDACC__) && __CUDACC_VER_MAJOR__ >= 12
#include <cuda_fp8.h>
#endif
#include <cstdint>

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000
#define STRATA_NVFP4_NATIVE 1
#else
#define STRATA_NVFP4_NATIVE 0
#endif

namespace strata::kernels::nvfp4 {

__device__ __forceinline__ uint32_t f2u(float f) { return __float_as_uint(f); }

/// e4m3(amax / 6) for amax >= 0, finite.
__device__ __forceinline__ uint8_t scale_code(float amax) {
    const float x = __fdiv_rn(amax, 6.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDACC_VER_MAJOR__ >= 12
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#else
    const uint32_t ax = f2u(x) & 0x7FFFFFFFu;
    if (ax >= 0x43E00000u) return 0x7E;
    if (ax < 0x3C800000u) return (uint8_t) (f2u(__fadd_rn(__uint_as_float(ax), 16384.0f)) - 0x46800000u);
    const uint32_t lsb = (ax >> 20) & 1u;
    return (uint8_t) (((ax + 0x7FFFFu + lsb) >> 20) - (120u << 3));
#endif
}

/// The value of a scale code (>= 0: the encoder never stores a negative scale).
__device__ __forceinline__ float scale_value(uint8_t q) {
    const uint32_t e = (q >> 3) & 15u, m = q & 7u;
    return e == 0 ? __fmul_rn((float) m, 0.001953125f) : __uint_as_float(((e + 120u) << 23) | (m << 20));
}

/// Software E2M1 of x (round to nearest even, saturated; a zero is +0).
__device__ __forceinline__ uint32_t e2m1_sw(float x) {
    const float a = fabsf(x);
    const uint32_t c = (uint32_t) (a > 0.25f) + (uint32_t) (a >= 0.75f) + (uint32_t) (a > 1.25f) +
                       (uint32_t) (a >= 1.75f) + (uint32_t) (a > 2.5f) + (uint32_t) (a >= 3.5f) + (uint32_t) (a > 5.0f);
    return (c != 0u && (f2u(x) >> 31)) ? (c | 8u) : c;
}

/// One byte of two codes: `lo` in the low nibble, `hi` in the high one. A negative zero is stored as +0 on both
/// paths (what the hardware gives for a tiny negative value is not this format's business).
__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {
#if STRATA_NVFP4_NATIVE
    uint16_t r;
    asm("{\n\t.reg .b8 t;\n\tcvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\n\tcvt.u16.u8 %0, t;\n\t}" : "=h"(r) : "f"(hi), "f"(lo));
    uint32_t b = r & 0xFFu;
    if ((b & 0x07u) == 0u) b &= 0xF0u;
    if ((b & 0x70u) == 0u) b &= 0x0Fu;
    return b;
#else
    return e2m1_sw(lo) | (e2m1_sw(hi) << 4);
#endif
}

/// Eight consecutive values from their four code bytes `w` (value k in nibble k) and the block's scale value `sd`.
/// Exact on both paths: an E2M1 value times an E4M3 value has at most 5 significant bits.
__device__ __forceinline__ void decode8(uint32_t w, float sd, float* out) {
#if STRATA_NVFP4_NATIVE
    uint32_t h[4];
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\tmov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\tcvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\tcvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(w));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[k]));
        out[2 * k] = __fmul_rn(f.x, sd);
        out[2 * k + 1] = __fmul_rn(f.y, sd);
    }
#else
    // the FP16 high bytes of twice the magnitudes {0, 1, 2, 3, 4, 6, 8, 12}, picked four at a time by __byte_perm
    // (a selector nibble's bit 3 would replicate a sign: masked off), the signs set apart, then x 0.5 sd
    const float hs = __fmul_rn(0.5f, sd);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t n = w >> (16 * g);
        const uint32_t r = __byte_perm(0x42403C00u, 0x4A484644u, n & 0x7777u);
        const uint32_t h01 = __byte_perm(r, 0u, 0x1404u) | ((n & 0x8u) << 12) | ((n & 0x80u) << 24);
        const uint32_t h23 = __byte_perm(r, 0u, 0x3424u) | ((n & 0x800u) << 4) | ((n & 0x8000u) << 16);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h01));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h23));
        out[4 * g] = __fmul_rn(a.x, hs);
        out[4 * g + 1] = __fmul_rn(a.y, hs);
        out[4 * g + 2] = __fmul_rn(b.x, hs);
        out[4 * g + 3] = __fmul_rn(b.y, hs);
    }
#endif
}

/// One value: code byte `byte`, the high nibble when `high`, times `sd`.
__device__ __forceinline__ float decode1(uint32_t byte, bool high, float sd) {
    const uint32_t c = high ? (byte >> 4) & 15u : byte & 15u;
    const uint32_t m = c & 7u;
    // magnitudes 0, 0.5, 1, 1.5 (m < 4) and 2, 3, 4, 6: (2 + (m & 1)) * 2^(m / 2 - 1)
    const float mag = m < 4u ? __fmul_rn((float) m, 0.5f)
                             : __uint_as_float((((m >> 1) + 126u) << 23) | ((m & 1u) << 22));
    const float v = __fmul_rn(mag, sd);
    return (c & 8u) ? -v : v;
}

/// The block maximum |x| of 16 values held 8 per lane by a lane pair (lanes 2i and 2i + 1).
__device__ __forceinline__ float pair_amax(const float* x8) {
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) a = fmaxf(a, fabsf(x8[k]));
    return fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
}

/// Quantize 8 values of a block whose scale code is `s`: the four code bytes (value k in nibble k).
__device__ __forceinline__ uint32_t encode8(const float* x8, uint8_t s) {
    const float sd = scale_value(s);
    const float inv = sd > 0.0f ? __frcp_rn(sd) : 0.0f;
    uint32_t w = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
        w |= e2m1x2(__fmul_rn(x8[2 * k], inv), __fmul_rn(x8[2 * k + 1], inv)) << (8 * k);
    return w;
}

}  // namespace strata::kernels::nvfp4
