// include/strata/kernels/dense_tc.hpp - a verify window's dense projections on int8 tensor cores (from Basalt, MIT).
//
// y[c][r] = sum over the row's 32-value blocks of the format's float term on the block's exact integer dot with
// column c's q8_1 codes (mma.sync m16n8k32 s8, 16 rows x 8 columns per tile).  Terms per block:
//   Q4_K / Q5_K   d8 * (d * sc * dot - dmin * m * sum)      (sum: the block's q8_1 code sum)
//   Q6_K          d * d8 * (sc0 * dot0 + sc1 * dot1)        (the two 16-value halves)
//   IQ4_XS        d * d8 * (ls - 32) * dot
//   IQ3_S         d * d8 * (1 + 2 * sc) * dot
//   Q3_K          d * d8 * ((sc0 - 32) * dot0 + (sc1 - 32) * dot1)
//   Q8_0          d * d8 * dot
// The same math as native_mmvq's with its own order of float additions, so not its bits (the tokens can differ where
// two candidates are within a rounding).  Every column is summed in an order fixed by the shape alone, so a column's
// value does not depend on how many columns ride along.  Weights are the GGUF row-major blocks; x_q8_1 holds ncols
// columns of n_in / 32 q8_1 blocks (native_quantize_q8_1's layout).  Compute capability 9.0 or newer.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Whether dense_tc takes this matrix (type, n_in a multiple of 512; IQ3_S only where every 16-row tile has a block).
bool dense_tc_supported(int ggml_type, int n_in, int n_out, const void* weights) noexcept;

/// Which projections take dense_tc (bits: 1 GDN qkv, 2 GDN z, 4 GDN out, 8 QSA q, 16 QSA out, 64 the head, 128 the
/// DFlash 2 drafter's projections, 256 its head): by default all of them (479) on a 12.x GPU (an RTX 50) with a build
/// for it, else 0; MANTISSA_DENSE_TC=1 takes it on a 9.0+ GPU,
/// =0 turns it off; MANTISSA_DENSE_TC_MASK sets the bits.
int dense_tc_mask();

void dense_tc(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
              void* stream);

}  // namespace strata::kernels
