// expert_kernels.hpp - the products with a written token's experts, in the VRAM or brought there (expert_kernels.cuh).
#pragma once

#include <cstddef>

struct CUstream_st;

namespace nemo {

/// Whether expert_rows takes matrices of a type, n_in columns (768 or 4096) and n_out rows: IQ1_S to IQ3_S, MXFP4 and
/// Gyro's TQ2_T, TQK4 .. TQK7.  trunk_init comes before.
bool expert_supported(int type, int n_in, int n_out);

/// y [rows * used][n_out]: for each row the products with the matrices at at[row * used + e] + off (at: on the GPU, read as
/// the kernel runs; nothing is written for nullptr).  q, s: what trunk_quant made, a row of n_in for each row, or with own for
/// each of the rows * used experts.
void expert_rows(int type, const unsigned char* const* at, std::size_t off, int used, int rows, bool own, const void* q,
                 const float* s, int n_in, int n_out, float* y, CUstream_st* stream);

/// Several experts with a few rows each: y [sum of rows][n_out], the rows of w[0] first, then w[1]'s, ..: row r is q's row
/// pick[r] (on the GPU; r itself for nullptr) times its expert's matrix.  At most EXPERT_SET experts, one of more than
/// EXPERT_COLS rows counted once for every EXPERT_COLS of them.  The same bits as expert_rows.
constexpr int EXPERT_SET = 32, EXPERT_COLS = 8;
void expert_cols(int type, const unsigned char* const* w, const int* rows, int n, const void* q, const float* s, const int* pick,
                 int n_in, int n_out, float* y, CUstream_st* stream);

/// n matrices of `weights` weights each (a multiple of 512) in MXFP4 or one of Gyro's types as Q8_0, the same int8 weights: the i-th
/// from w[i] to y + i * stride, both multiples of 16.  Whether there is a kernel for the type: expert_q8_supported.
constexpr int EXPERT_Q8 = 16;
bool expert_q8_supported(int type);
void expert_q8(int type, const unsigned char* const* w, int n, long weights, void* y, std::size_t stride, CUstream_st* stream);

/// n pieces of `bytes` each (a multiple of 16) from pinned RAM, from[i] as the GPU addresses it, to to[i] in the VRAM: a kernel
/// of `blocks` blocks reads them, `deep` (2, 4 or 8) reads at a time, where the copy engine would be slower.
constexpr int FETCH_SET = 16;
void fetch(const void* const* from, void* const* to, int n, std::size_t bytes, int blocks, int deep, CUstream_st* stream);

/// x [n][F] through the experts' activation, rotated by signs unless they are nullptr, and rounded into q [n][F] and s
/// [n][F / 32] pairs of floats.  Rows with at[row] == nullptr are left alone (at itself nullptr: none).
void expert_hidden(const unsigned char* const* at, const float* x, const float* signs, void* q, float* s, int F, int n,
                   CUstream_st* stream);

/// x [n][F] (F a multiple of 512) through the experts' activation, rotated by signs unless they are nullptr, and rounded into
/// y as strata::prefill::mmq::quantize does, for the types with a scale every 32 values: with sums (Q4_K's kind) or without
/// (Q8_0's).
void hidden_mmq(const float* x, const float* signs, void* y, bool sums, int F, int n, CUstream_st* stream);

}  // namespace nemo
