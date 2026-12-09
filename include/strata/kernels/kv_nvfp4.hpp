// include/strata/kernels/kv_nvfp4.hpp - NVFP4 KV storage for the QSA layers (`--kv nvfp4`).
//
// Qwen4 35B-A3B was trained for an NVFP4 KV cache in its 10 QSA layers (vLLM serves it with
// `--kv-cache-dtype nvfp4`). NVFP4 is NVIDIA's 4-bit float format: every value an E2M1 code (sign, 2 exponent bits,
// 1 mantissa bit: 0, 0.5, 1, 1.5, 2, 3, 4, 6), every 16 values one E4M3 scale (the block's largest |x| / 6,
// rounded to nearest even and saturated at 448), and a per-tensor FP32 scale, here 1.0 (vLLM's value when the
// checkpoint has none, which the GGUF files do not carry).
//
// One row (one cell, one KV head, head_dim 256) is 144 bytes, the same as q4_0's (kv_q4.hpp):
//     bytes [0, 128)    the codes, two per byte: value 2j in the low nibble of byte j, 2j + 1 in the high one
//     bytes [128, 144)  the 16 E4M3 scales, block b = values [16b, 16b + 16)
// So an NVFP4 state is a q4 state (QsaState::kv_q4, the k_q4 / v_q4 pools, kKvQ4 for the block movers, the same
// KV streaming and MTP ring) with QsaState::kv_nvfp4 set: only the append, the gather and the attention's reads
// differ. Unlike q4_0, K and V are stored as the model computed them - the format it was trained for - with no
// Hadamard rotation (MANTISSA_KV_NVFP4_ROTATE=1 adds q4_0's rotation, to compare).
//
// Quantization of one block of 16, the same on every GPU:
//     s  = e4m3(amax / 6)          (round to nearest even, saturated at 448; amax = the largest |x| of the block)
//     sd = the value of s          (0 when s is 0: the whole block is stored as zeros)
//     c  = e2m1(x * (1 / sd))      (round to nearest even, saturated at 6; a zero is stored as +0)
//     x' = value(c) * sd           (exact in FP32 and in FP16)
// On Blackwell (a family-specific build: sm_100f / sm_120f, CMakeLists.txt) the conversions run on the GPU's own
// FP4 and FP8 instructions (cvt ... e2m1x2 / e4m3x2); every other GPU computes the same bits in software
// (src/kernels/cuda/nvfp4.cuh, against the host functions below: tests/kv_nvfp4_codec_test.cpp and
// src/kernels/kv_nvfp4_parity.cpp).
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::kernels {

inline constexpr int NVFP4_BLOCK = 16;

/// Bytes per cell and KV head: head_dim / 2 of codes + head_dim / 16 scales -> 144 for head_dim 256.
inline constexpr uint64_t kv_nvfp4_bytes_per_head(int head_dim) {
    return (uint64_t) (head_dim / 2 + head_dim / NVFP4_BLOCK);
}

/// Bytes per cell (one token, one layer): K and V of every KV head.
inline uint64_t kv_nvfp4_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * kv_nvfp4_bytes_per_head((int) s.head_dim) * 2;
}

/// The host reference of the codec (the tests' oracle; the kernels' software path computes the same bits).
namespace nvfp4_ref {

inline uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

/// E4M3 (the "fn" variant: no infinity, max 448) of a finite x >= 0: round to nearest even, saturated at 448.
inline uint8_t e4m3_from_f32(float x) {
    const uint32_t ax = bits(x) & 0x7FFFFFFFu;
    if (ax >= 0x43E00000u) return 0x7E;                 // >= 448: 448
    if (ax < 0x3C800000u) {                             // below 2^-6: a subnormal, in steps of 2^-9
        const float r = from_bits(ax) + 16384.0f;       // 2^14: its FP32 ulp is 2^-9, the add rounds to nearest even
        return (uint8_t) (bits(r) - 0x46800000u);       // (8 is 2^-6, the smallest normal: still right)
    }
    const uint32_t lsb = (ax >> 20) & 1u;               // 3 mantissa bits of 23, nearest even; a carry is the next
    return (uint8_t) (((ax + 0x7FFFFu + lsb) >> 20) - (120u << 3));   // exponent (bias 127 -> 7)
}

/// The value of an E4M3 code (sign bit honoured; 0x7F / 0xFF, the NaNs, never stored).
inline float e4m3_to_f32(uint8_t q) {
    const uint32_t mag = q & 0x7Fu, e = mag >> 3, m = mag & 7u;
    const float v = e == 0 ? (float) m * 0.001953125f : from_bits(((e + 120u) << 23) | (m << 20));
    return (q & 0x80u) ? -v : v;
}

/// E2M1 of x: round to nearest even onto 0, 0.5, 1, 1.5, 2, 3, 4, 6, saturated at 6; a zero is +0 (0x0).
inline uint8_t e2m1_from_f32(float x) {
    const float a = std::fabs(x);
    const uint8_t c = (uint8_t) ((a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) +
                                 (a >= 3.5f) + (a > 5.0f));
    return (c != 0 && std::signbit(x)) ? (uint8_t) (c | 8u) : c;
}

inline float e2m1_to_f32(uint8_t c) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (c & 8u) ? -kMag[c & 7u] : kMag[c & 7u];
}

/// One block of 16 values: 8 code bytes and the scale.
inline void encode_block(const float* x, uint8_t* codes, uint8_t* scale) {
    float amax = 0.0f;
    for (int i = 0; i < NVFP4_BLOCK; ++i) amax = std::fmax(amax, std::fabs(x[i]));
    const uint8_t s = e4m3_from_f32(amax / 6.0f);
    const float sd = e4m3_to_f32(s);
    const float inv = sd > 0.0f ? 1.0f / sd : 0.0f;
    for (int j = 0; j < NVFP4_BLOCK / 2; ++j)
        codes[j] = (uint8_t) (e2m1_from_f32(x[2 * j] * inv) | (e2m1_from_f32(x[2 * j + 1] * inv) << 4));
    *scale = s;
}

/// One row of `head_dim` values into its kv_nvfp4_bytes_per_head bytes, and back.
inline void encode_row(const float* x, int head_dim, uint8_t* row) {
    for (int b = 0; b < head_dim / NVFP4_BLOCK; ++b)
        encode_block(x + b * NVFP4_BLOCK, row + b * (NVFP4_BLOCK / 2), row + head_dim / 2 + b);
}
inline float decode(const uint8_t* row, int head_dim, int d) {
    const uint8_t byte = row[d / 2];
    return e2m1_to_f32((uint8_t) ((d & 1) ? byte >> 4 : byte & 0x0F)) * e4m3_to_f32(row[head_dim / 2 + d / NVFP4_BLOCK]);
}

}  // namespace nvfp4_ref

/// `--kv nvfp4`: the engine's global switches (layer.cpp) read this to decide whether K / V / q / the output are
/// rotated; true only with MANTISSA_KV_NVFP4_ROTATE=1.
bool kv_nvfp4_rotate_env();

/// Append the cell at step[kStepPos]. With a host copy (KV streaming) it is written there too, and to VRAM only if
/// its block is resident (kv_q4.hpp's rules, the same KvHostPools k_q4 / v_q4 fields).
void kv_append_nvfp4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                          const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                          const KvHostPools* host = nullptr);

/// The prompt path: T consecutive cells from pos0, K/V [T, n_head_kv, head_dim]; also into `stage` (identity
/// layout, the one-layer staging pool of a streamed session) when given.
void kv_append_nvfp4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T,
                     const float* K, const float* V, const QsaShapes& s, void* stream,
                     const KvHostPools* host = nullptr, const KvHostPools* stage = nullptr);

/// Gather step[kStepWidth] cells named by `ids` into FP16 scratch [id][kv_head][head_dim] (exact: every NVFP4
/// value is an FP16 value).
void kv_gather_nvfp4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                          const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                          uint16_t* v_scratch, void* stream);

/// True when the current GPU runs code built with its FP4 instructions (a family-specific Blackwell build: sm_100f,
/// sm_120f...), false when it takes the software path. One tiny kernel, synchronous; for the engine's log.
bool kv_nvfp4_native();

}  // namespace strata::kernels
