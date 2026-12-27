// src/kernels/cpu/tq_native.hpp - Gyro's trellis types (tq_rows.hpp) as native_expert.cpp's experts take them: rows
// against several tokens' activations, a row decoded once for all of them.
//
// Their activation: n / 32 float scales, then n int8 values (max |x| / 127 a block of 32, as the GPU's q8_1).
#pragma once

#include "strata/kernels/tq_types.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// iq256_rows' signature: out[k][r] = W[r] . act[k] for the rows [r0, r1) of n values.
using TqRowsFn = void (*)(int type, const uint8_t* W, size_t row_bytes, int n, const void* const* act, int nt,
                          float* const* out, int r0, int r1);

constexpr size_t tq_act_bytes(int64_t n) { return (size_t) (n / 32) * sizeof(float) + (size_t) n; }

/// The activation of n floats (a multiple of 128), and the rows for this CPU: AVX2, or plain code without it.
void tq_quant(const float* x, void* dst, int n);
TqRowsFn tq_rows();
/// TQ2_T's rows as an Intel E-core computes them, whose gathers are slow: tq_rows() picks them there by itself.  The same
/// bits.  Null without AVX2.
TqRowsFn tq_rows_e_core();

/// hadamard128 (strata/artifact/hadamard.hpp), the same bits: 2048 values in some 0.3 us instead of 4.5.
void tq_rotate(float* x, const float* signs, int n);

/// (tq_native_avx2.cpp, only on a CPU with AVX2)
void tq_quant_avx2(const float* x, void* dst, int n);
void tq_rotate_avx2(float* x, const float* signs, int n);
void tq_rows_avx2(int type, const uint8_t* W, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                  int r0, int r1);
void tq_rows_e_core_avx2(int type, const uint8_t* W, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1);

}  // namespace strata::kernels::cpu
