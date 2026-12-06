// include/strata/core/bf16_q8_0.hpp - a BF16 matrix row as Q8_0 blocks, byte for byte what llama.cpp writes.
//
// ISTA-DASLab's Qwen4 GSQ-RCO GGUFs keep some of the QSA layers' projections (attn_k, attn_v) in BF16, where
// unsloth's quants store them as Q8_0. The decode and verify paths read those projections only as native GGUF
// blocks (native_mmvq), which has no BF16 form, so NativeDense uploads such a matrix as Q8_0 instead: the same
// blocks llama-quantize makes from the same BF16 values (ggml's quantize_row_q8_0_ref, its scale rounded to FP16 as
// ggml_compute_fp32_to_fp16 does). tests/core/bf16_q8_0_test.cpp checks it against ggml_quantize_chunk.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::core {

inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

/// FP32 to IEEE FP16, round to nearest even: ggml_compute_fp32_to_fp16 (ggml-impl.h, from the FP16 library),
/// which is what x86's F16C conversion gives too.
inline uint16_t f32_to_f16(float f) {
    auto bits = [](float v) { uint32_t u; std::memcpy(&u, &v, sizeof u); return u; };
    auto from_bits = [](uint32_t u) { float v; std::memcpy(&v, &u, sizeof v); return v; };
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
    float base = (std::fabs(f) * scale_to_inf) * scale_to_zero;
    const uint32_t w = bits(f);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & UINT32_C(0x80000000);
    uint32_t bias = shl1_w & UINT32_C(0xFF000000);
    if (bias < UINT32_C(0x71000000)) bias = UINT32_C(0x71000000);
    base = from_bits((bias >> 1) + UINT32_C(0x07800000)) + base;
    const uint32_t b = bits(base);
    const uint32_t exp_bits = (b >> 13) & UINT32_C(0x00007C00);
    const uint32_t mantissa_bits = b & UINT32_C(0x00000FFF);
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (uint16_t) ((sign >> 16) | (shl1_w > UINT32_C(0xFF000000) ? UINT16_C(0x7E00) : nonsign));
}

constexpr int kQ8_0Elems = 32;   // a Q8_0 block: FP16 d, then 32 int8
constexpr int kQ8_0Bytes = 34;

/// `n` BF16 values (n a multiple of 32) into n / 32 Q8_0 blocks at `out` (n / 32 * 34 bytes).
inline void bf16_row_to_q8_0(const uint16_t* x, int64_t n, uint8_t* out) {
    for (int64_t b = 0; b < n / kQ8_0Elems; ++b) {
        float v[kQ8_0Elems];
        float amax = 0.0f;
        for (int j = 0; j < kQ8_0Elems; ++j) {
            v[j] = bf16_to_f32(x[b * kQ8_0Elems + j]);
            amax = std::fmax(amax, std::fabs(v[j]));
        }
        const float d = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f / d : 0.0f;
        uint8_t* blk = out + b * kQ8_0Bytes;
        const uint16_t h = f32_to_f16(d);
        std::memcpy(blk, &h, sizeof h);
        for (int j = 0; j < kQ8_0Elems; ++j) {
            const int8_t q = (int8_t) std::roundf(v[j] * id);
            std::memcpy(blk + 2 + j, &q, 1);
        }
    }
}

}  // namespace strata::core
