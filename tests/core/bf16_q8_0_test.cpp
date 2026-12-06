// tests/core/bf16_q8_0_test.cpp - bf16_row_to_q8_0 (include/strata/core/bf16_q8_0.hpp) against ggml.
//
// NativeDense uploads a BF16 GDN/QSA projection (ISTA-DASLab's Qwen4 GSQ-RCO GGUFs keep attn_k / attn_v in BF16) as
// Q8_0 blocks. They must be byte for byte the blocks llama.cpp makes from the same BF16 values
// (ggml_quantize_chunk(GGML_TYPE_Q8_0, ...)): the matrix then means exactly what unsloth's Q8_0 one means. Rows of
// Qwen4's widths, with the cases that test the rounding: an all-zero block, FP16-subnormal scales, ties at .5, and
// values that make the scale round up or down in FP16.
#include "strata/core/bf16_q8_0.hpp"
#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

uint16_t to_bf16(float f) {   // truncation is fine here: the test only needs BF16 values, not a rounding of them
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}

int check(const char* what, const std::vector<uint16_t>& bf, int64_t rows, int64_t cols) {
    std::vector<float> f(bf.size());
    for (size_t i = 0; i < bf.size(); ++i) f[i] = strata::core::bf16_to_f32(bf[i]);
    const size_t row_bytes = (size_t) cols / 32 * 34;
    std::vector<uint8_t> want(row_bytes * rows), got(row_bytes * rows);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), want.data(), 0, rows, cols, nullptr);
    for (int64_t r = 0; r < rows; ++r)
        strata::core::bf16_row_to_q8_0(bf.data() + r * cols, cols, got.data() + r * row_bytes);
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < want.size(); ++i)
        if (want[i] != got[i] && bad++ == 0) first = i;
    std::printf("  %-34s %lld x %lld: %zu of %zu bytes differ%s\n", what, (long long) rows, (long long) cols, bad,
                want.size(), bad ? "" : "  ok");
    if (bad) std::printf("    first at byte %zu (block %zu)\n", first, first / 34);
    return bad ? 1 : 0;
}

}  // namespace

int main() {
    ggml_quantize_init(GGML_TYPE_Q8_0);
    int failures = 0;
    std::mt19937 rng(20261206);

    {   // Qwen4's attn_k / attn_v shape: n_embd 2048 in, 512 out (2 KV heads x 256)
        std::normal_distribution<float> nd(0.0f, 0.02f);
        std::vector<uint16_t> bf(512 * 2048);
        for (auto& v : bf) v = to_bf16(nd(rng));
        failures += check("normal weights", bf, 512, 2048);
    }
    {   // every scale from FP16-subnormal to large, so f32_to_f16's rounding of d is exercised across the range
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f), ex(-30.0f, 10.0f);
        std::vector<uint16_t> bf(256 * 256);
        for (size_t b = 0; b < bf.size() / 32; ++b) {
            const float scale = std::exp2(ex(rng));
            for (int j = 0; j < 32; ++j) bf[b * 32 + j] = to_bf16(ud(rng) * scale);
        }
        failures += check("scales 2^-30 .. 2^10", bf, 256, 256);
    }
    {   // special blocks: all zero, one non-zero, ties at x.5 after scaling, a negative maximum
        std::vector<uint16_t> bf(4 * 32, 0);
        bf[32 + 7] = to_bf16(-0.75f);
        for (int j = 0; j < 32; ++j) bf[64 + j] = to_bf16((float) (j - 16) * 0.5f);   // amax 8: x*127/8 has .5s
        for (int j = 0; j < 32; ++j) bf[96 + j] = to_bf16(j == 3 ? -3.0f : (float) j * 0.0625f);
        failures += check("zero / single / ties / negative max", bf, 4, 32);
    }
    std::printf(failures ? "bf16_q8_0_test: FAIL (%d)\n" : "bf16_q8_0_test: PASS\n", failures);
    return failures ? 1 : 0;
}
