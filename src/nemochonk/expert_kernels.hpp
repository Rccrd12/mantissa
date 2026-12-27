// expert_kernels.hpp - the products with a written token's experts, in the VRAM or brought there (expert_kernels.cuh).
#pragma once

#include <cstddef>

struct CUstream_st;

namespace nemo {

/// Whether expert_rows takes matrices of a type, n_in columns (768 or 4096) and n_out rows: IQ1_S to IQ3_S and Gyro's TQ2_T,
/// TQK4 .. TQK7.  trunk_init comes before.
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

/// x [n][F] through the experts' activation, rotated by signs unless they are nullptr, and rounded into q [n][F] and s
/// [n][F / 32] pairs of floats.  Rows with at[row] == nullptr are left alone (at itself nullptr: none).
void expert_hidden(const unsigned char* const* at, const float* x, const float* signs, void* q, float* s, int F, int n,
                   CUstream_st* stream);

}  // namespace nemo
