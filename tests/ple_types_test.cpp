// The n-gram table's row types the reader decodes (src/kernels/ngram.cpp ple_row_bytes / ple_dequant_row), against
// ggml's own formulas written out here: Q4_0 and Q4_1 (llama.cpp's Q3-and-lower quants of Qwen4 store the table in
// Q4_0: synthetic0x's Heretic IQ1_M ... Q3_K_L), then the Q8_0 and Q5_0 it read before, as a check of the harness.
// Host only: no GPU, no file.
#include "strata/kernels/ngram.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace k = strata::kernels;

namespace {
int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

// IEEE half for the few exact values used here (powers of two and small integers)
uint16_t half(float f) {
    if (f == 0.0f) return 0;
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000, exp = ((u >> 23) & 0xFF) - 127 + 15, man = (u >> 13) & 0x3FF;
    return (uint16_t) (sign | (exp << 10) | man);
}

void put16(std::vector<uint8_t>& row, size_t at, uint16_t v) { std::memcpy(row.data() + at, &v, 2); }
}  // namespace

int main() {
    const int dim = 128, blocks = dim / 32;
    constexpr uint32_t Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q8_0 = 8, Q4_K = 12;
    expect(k::ple_row_bytes(Q4_0, dim) == (uint32_t) blocks * 18, "Q4_0 row bytes");
    expect(k::ple_row_bytes(Q4_1, dim) == (uint32_t) blocks * 20, "Q4_1 row bytes");
    expect(k::ple_row_bytes(Q4_K, dim) == 0, "Q4_K is not a table type");

    // nibble j of block b: (j + 3 * b) % 16 low, (15 - j + b) % 16 high
    auto lo = [](int b, int j) { return (j + 3 * b) % 16; };
    auto hi = [](int b, int j) { return (15 - j + b) % 16; };
    std::vector<float> out(dim);

    std::vector<uint8_t> q40((size_t) blocks * 18);
    for (int b = 0; b < blocks; ++b) {
        put16(q40, b * 18, half(0.25f * (b + 1)));
        for (int j = 0; j < 16; ++j) q40[b * 18 + 2 + j] = (uint8_t) (lo(b, j) | (hi(b, j) << 4));
    }
    k::ple_dequant_row(Q4_0, q40.data(), dim, 1.0f, out.data());
    bool ok = true;
    for (int b = 0; b < blocks; ++b)
        for (int j = 0; j < 16; ++j) {   // dequantize_row_q4_0: y[j] = (lo - 8) d, y[j + 16] = (hi - 8) d
            const float d = 0.25f * (b + 1);
            ok &= out[b * 32 + j] == (lo(b, j) - 8) * d && out[b * 32 + j + 16] == (hi(b, j) - 8) * d;
        }
    expect(ok, "Q4_0 values");
    k::ple_dequant_row(Q4_0, q40.data(), dim, 0.5f, out.data());
    expect(out[0] == (lo(0, 0) - 8) * 0.25f * 0.5f, "Q4_0 with the table's scale");

    std::vector<uint8_t> q41((size_t) blocks * 20);
    for (int b = 0; b < blocks; ++b) {
        put16(q41, b * 20, half(0.5f));
        put16(q41, b * 20 + 2, half(-2.0f * (b + 1)));
        for (int j = 0; j < 16; ++j) q41[b * 20 + 4 + j] = (uint8_t) (lo(b, j) | (hi(b, j) << 4));
    }
    k::ple_dequant_row(Q4_1, q41.data(), dim, 1.0f, out.data());
    ok = true;
    for (int b = 0; b < blocks; ++b)
        for (int j = 0; j < 16; ++j) {   // dequantize_row_q4_1: y[j] = lo d + m, y[j + 16] = hi d + m
            const float m = -2.0f * (b + 1);
            ok &= out[b * 32 + j] == lo(b, j) * 0.5f + m && out[b * 32 + j + 16] == hi(b, j) * 0.5f + m;
        }
    expect(ok, "Q4_1 values");

    // the types read before: Q8_0 (d, 32 int8) and Q5_0 (d, qh, 16 nibbles; element j's fifth bit qh bit j)
    std::vector<uint8_t> q80((size_t) blocks * 34);
    for (int b = 0; b < blocks; ++b) {
        put16(q80, b * 34, half(2.0f));
        for (int j = 0; j < 32; ++j) q80[b * 34 + 2 + j] = (uint8_t) (int8_t) (j - 16);
    }
    k::ple_dequant_row(Q8_0, q80.data(), dim, 1.0f, out.data());
    expect(out[0] == -32.0f && out[31] == 30.0f && out[dim - 1] == 30.0f, "Q8_0 values");
    std::vector<uint8_t> q50((size_t) blocks * 22, 0);
    for (int b = 0; b < blocks; ++b) {
        put16(q50, b * 22, half(1.0f));
        const uint32_t qh = 0x00010001u;   // the fifth bit of elements 0 and 16
        std::memcpy(q50.data() + b * 22 + 2, &qh, 4);
        q50[b * 22 + 6] = 0x21;            // element 0: 1, element 16: 2
    }
    k::ple_dequant_row(Q5_0, q50.data(), dim, 1.0f, out.data());
    expect(out[0] == (float) (17 - 16) && out[16] == (float) (18 - 16) && out[1] == -16.0f, "Q5_0 values");

    std::printf("%s (%d failures)\n", failures ? "FAILED" : "ple_types_test: all passed", failures);
    return failures ? 1 : 0;
}
