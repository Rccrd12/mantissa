// src/kernels/embed_kquant_parity.cpp - the token-embedding dequantizers for Q8_0, Q4_K, Q5_K, Q6_K and BF16 against
// ggml's own interpretation.
//
//   build/embed_kquant_parity
//
// unsloth's Qwen4-35B-A3B UD-IQ3_S, UD-IQ4_XS and UD-Q4_K_M store token_embd in Q5_K (the other quants in IQ4_NL),
// which NativeEmbed reads through iq_dequant_f32 (one token) and iq_embed_rows (a prompt's tokens, device ids).
// Synthesized-but-valid blocks (random bytes, finite fp16 scales) dequantized by both, and by ggml's trait
// to_float, must agree to fp32 rounding; the gathered rows must be the right rows.
#include "strata/kernels/iq_kernels.hpp"
#include "ggml.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Case { ggml_type type; const char* name; std::vector<int> scale_offsets; int block_bytes; int block_elems; };

double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { num += std::fabs((double) a[i] - b[i]); den += std::fabs((double) b[i]); }
    return num / (den + 1e-30);
}

}  // namespace

int main() {
    constexpr int kRows = 64, kCols = 2048;   // Qwen4's n_embd
    const Case cases[] = {
        {GGML_TYPE_Q8_0, "Q8_0", {0}, 34, 32},
        {GGML_TYPE_Q4_K, "Q4_K", {0, 2}, 144, 256},
        {GGML_TYPE_Q5_K, "Q5_K", {0, 2}, 176, 256},
        {GGML_TYPE_Q6_K, "Q6_K", {208}, 210, 256},
        {GGML_TYPE_BF16, "BF16", {}, 512, 256},   // ISTA-DASLab's GSQ-RCO GGUFs (a "block" here: 256 values)
    };
    int failures = 0;
    cudaStream_t s;
    cudaStreamCreate(&s);
    std::mt19937 rng(4321);
    std::uniform_real_distribution<float> ud(1e-4f, 3e-2f);
    std::uniform_int_distribution<int> byte(0, 255);
    for (const Case& c : cases) {
        if (!strata::kernels::embed_supported((int) c.type)) { std::printf("%s: FAIL not embed_supported\n", c.name); ++failures; continue; }
        const size_t row_bytes = (size_t) kCols / c.block_elems * c.block_bytes;
        if (strata::kernels::iq_row_bytes((int) c.type, kCols) != row_bytes) {
            std::printf("%s: FAIL iq_row_bytes %zu, expected %zu\n", c.name, strata::kernels::iq_row_bytes((int) c.type, kCols),
                        row_bytes);
            ++failures;
            continue;
        }
        std::vector<uint8_t> raw(row_bytes * kRows);
        for (auto& b : raw) b = (uint8_t) byte(rng);
        if (c.type == GGML_TYPE_BF16) {   // random bytes would hold NaNs: BF16 values of real-looking weights instead
            std::normal_distribution<float> nd(0.0f, 0.02f);
            for (size_t i = 0; i < raw.size() / 2; ++i) {
                const uint16_t h = ggml_fp32_to_bf16(nd(rng)).bits;
                std::memcpy(raw.data() + 2 * i, &h, 2);
            }
        }
        for (size_t blk = 0; blk < raw.size() / c.block_bytes; ++blk)
            for (int off : c.scale_offsets) {
                float d = ud(rng);
                if (off == c.scale_offsets[0] && (blk & 1) && (c.type == GGML_TYPE_Q8_0 || c.type == GGML_TYPE_Q6_K)) d = -d;
                const uint16_t h = ggml_fp32_to_fp16(d);
                std::memcpy(raw.data() + blk * c.block_bytes + off, &h, 2);
            }
        std::vector<float> ref((size_t) kRows * kCols);
        ggml_get_type_traits(c.type)->to_float(raw.data(), ref.data(), (int64_t) ref.size());

        uint8_t* dw = nullptr;
        float* dq = nullptr;
        int32_t* dtok = nullptr;
        cudaMalloc(&dw, raw.size());
        cudaMalloc(&dq, ref.size() * 4);
        cudaMemcpy(dw, raw.data(), raw.size(), cudaMemcpyHostToDevice);

        // 1. the whole table, flat (gather_one's path is this, one row at a time)
        strata::kernels::iq_dequant_f32((int) c.type, dw, (int64_t) ref.size(), dq, s);
        std::vector<float> got(ref.size());
        cudaMemcpy(got.data(), dq, got.size() * 4, cudaMemcpyDeviceToHost);
        const double flat = rel(got, ref);

        // 2. one row through gather_one's call (token 37)
        strata::kernels::iq_dequant_f32((int) c.type, dw + row_bytes * 37, kCols, dq, s);
        std::vector<float> one(kCols);
        cudaMemcpy(one.data(), dq, one.size() * 4, cudaMemcpyDeviceToHost);
        const double row = rel(one, std::vector<float>(ref.begin() + (size_t) 37 * kCols, ref.begin() + (size_t) 38 * kCols));

        // 3. a prompt's tokens through iq_embed_rows, in an order that is not the table's
        const std::vector<int32_t> tok = {5, 0, 63, 5, 41, 12, 7};
        cudaMalloc(&dtok, tok.size() * 4);
        cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice);
        strata::kernels::iq_embed_rows((int) c.type, dw, row_bytes, dtok, (int64_t) tok.size(), kCols, dq, s);
        std::vector<float> gath(tok.size() * kCols), want(tok.size() * kCols);
        cudaMemcpy(gath.data(), dq, gath.size() * 4, cudaMemcpyDeviceToHost);
        for (size_t t = 0; t < tok.size(); ++t)
            std::memcpy(want.data() + t * kCols, ref.data() + (size_t) tok[t] * kCols, kCols * 4);
        const double gathered = rel(gath, want);

        const cudaError_t e = cudaDeviceSynchronize();
        const bool ok = e == cudaSuccess && flat < 1e-6 && row < 1e-6 && gathered < 1e-6;
        std::printf("%-5s flat rel %.2e  row rel %.2e  gathered rel %.2e  %s%s\n", c.name, flat, row, gathered,
                    ok ? "ok" : "FAIL", e == cudaSuccess ? "" : cudaGetErrorString(e));
        if (!ok) ++failures;
        cudaFree(dw); cudaFree(dq); cudaFree(dtok);
    }
    std::printf(failures ? "embed_kquant_parity: FAIL (%d)\n" : "embed_kquant_parity: PASS\n", failures);
    return failures ? 1 : 0;
}
