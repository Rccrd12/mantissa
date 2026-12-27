// include/strata/kernels/head2.hpp - the vocabulary head (Q6_K or Q5_K) read in two passes (MANTISSA_HEAD2=1).
//
// The head is the largest matrix of a token: 417 MB for Qwen4 35B-A3B, all of it read to keep one word.  Here a first
// pass reads only the two high bits of each weight and the scales, 82 bytes of a super-block's 210 (Q5_K: 80 of 176), and
// scores every word roughly.  The kHead2Want best of each token (its logit bias included) then get their exact score, the same
// operations in the same order as dense_tc's, so the same bits; the others get -inf.  The sampler keeps at most 64.
//
// The weights are laid out again for it, in place: a tile of 32 rows holds its first pass's words (interleaved by row,
// so a warp's 32 lanes read 512 bytes in a row), then its low bits row by row.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr int kHead2Want = 4096;     ///< words that get an exact score, at least
constexpr int kHead2MaxCols = 8;     ///< tokens a call scores

/// Whether a head can be read this way: Q6_K or Q5_K, 2048 wide, whole tiles of 32 rows, 16-byte aligned.
bool head2_supported(int ggml_type, int n_in, int n_out, const void* weights) noexcept;
/// The bytes of the counts the two passes share; zeroed before the first call.
size_t head2_count_bytes();
/// The GGUF's blocks to the tiles; dst may be src.
void head2_layout(int ggml_type, const void* src, void* dst, int n_out, void* stream);
/// n_tok (1..8) rows of n_out logits.  x_q8_1: native_quantize_q8_1's columns; bias: n_out floats or null; want: the
/// words that get an exact score (n_out: all of them).
void head2_logits(int ggml_type, const void* tiles, const void* x_q8_1, float* logits, int n_out, int n_tok, const float* bias,
                  int want, void* counts, void* stream);
/// The check: adds a call to out[4] - rows compared, words whose score has other bits, tokens whose best word was lost,
/// tokens with a word lost among the best 64 - and keeps in out[4 + i] the tokens whose first lost word was below 2^i.
void head2_check(const float* logits, const float* exact, int n_out, int n_tok, const float* bias,
                 unsigned long long* out, void* stream);

}  // namespace strata::kernels
