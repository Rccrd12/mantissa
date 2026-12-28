// include/strata/kernels/q6k_rows.hpp - a Q6_K matrix of 256 columns with its rows set 216 bytes apart.
//
// UD-IQ4_XS and UD-IQ3_S keep the hyper-connections' up matrices (hc_*_up, 256 weights a row) in Q6_K, a super-block of
// 210 bytes a row: ql[128], qh[64], scales[16], an FP16 d.  NativeDense uploads each row followed by six zeros, so that
// it starts on 8 bytes and the fused read (fused_gr.cu, WQ6) takes a chunk's codes in two loads.  The values are the
// file's.  0.84 bytes a weight, where the pack's BF16 copy has 2.
#pragma once

#include <cstdint>
#include <cstring>

namespace strata::kernels {

constexpr int kQ6KRows = 1 << 21;       // the form's type number: it matches no GGML type
constexpr int kQ6KRowWeights = 256;
constexpr int kQ6KBlockBytes = 210;     // the GGUF's
constexpr int kQ6KRowBytes = 216;       // on the card

/// `rows` rows of the GGUF's blocks into `out` (rows * kQ6KRowBytes bytes).
inline void q6k_pad_rows(const uint8_t* blocks, int64_t rows, uint8_t* out) {
    for (int64_t r = 0; r < rows; ++r) {
        std::memcpy(out + r * kQ6KRowBytes, blocks + r * kQ6KBlockBytes, kQ6KBlockBytes);
        std::memset(out + r * kQ6KRowBytes + kQ6KBlockBytes, 0, kQ6KRowBytes - kQ6KBlockBytes);
    }
}

}  // namespace strata::kernels
