// tests/kv_nvfp4_codec_test.cpp - the NVFP4 KV codec's host reference (include/strata/kernels/kv_nvfp4.hpp), no GPU.
//
// The kernels' software path and the Blackwell instructions are checked against these functions bitwise
// (src/kernels/kv_nvfp4_parity.cpp, on a GPU); here the functions themselves are checked against a brute-force
// oracle that shares no code with them: every representable value listed, the nearest taken, ties to the even code,
// saturation at the largest finite value.
//   1. E2M1: a sweep of floats (every 37th bit pattern up to 2^11, both signs) and the exact ties
//   2. E4M3: the same sweep, for x >= 0 (a scale is never negative); the decode of all 127 finite codes
//   3. blocks: the layout (144 B a row of 256), the round trip's error bound, an all-zero block, saturation
#include "strata/kernels/kv_nvfp4.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace r = strata::kernels::nvfp4_ref;

namespace {

int g_fail = 0;

void fail(const char* what) {
    if (g_fail < 20) std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_fail;
}

// the oracle: the code of the nearest value among `n` ascending magnitudes, ties to the even code, saturated
uint8_t nearest_even(double a, const double* mag, int n) {
    if (a >= mag[n - 1]) return (uint8_t) (n - 1);
    int best = 0;
    for (int i = 1; i < n; ++i) {
        const double d = std::fabs(a - mag[i]), db = std::fabs(a - mag[best]);
        if (d < db || (d == db && (i & 1) == 0)) best = i;
    }
    return (uint8_t) best;
}

double e2m1_mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
double e4m3_mag[127];

void init_e4m3() {
    for (int c = 0; c < 127; ++c) {
        const int e = c >> 3, m = c & 7;
        e4m3_mag[c] = e == 0 ? m * std::ldexp(1.0, -9) : (8 + m) * std::ldexp(1.0, e - 10);
    }
}

void check_scalar(float x) {
    // E2M1, both signs (a zero is +0)
    const uint8_t got = r::e2m1_from_f32(x);
    uint8_t want = nearest_even(std::fabs((double) x), e2m1_mag, 8);
    if (want != 0 && std::signbit(x)) want |= 8;
    if (got != want) {
        char b[128];
        std::snprintf(b, sizeof(b), "e2m1(%a) = 0x%x, want 0x%x", (double) x, got, want);
        fail(b);
    }
    if (x >= 0.0f && !std::signbit(x)) {
        const uint8_t g8 = r::e4m3_from_f32(x), w8 = nearest_even((double) x, e4m3_mag, 127);
        if (g8 != w8) {
            char b[128];
            std::snprintf(b, sizeof(b), "e4m3(%a) = 0x%02x, want 0x%02x", (double) x, g8, w8);
            fail(b);
        }
    }
}

}  // namespace

int main() {
    init_e4m3();
    // ---- 1 + 2: the scalar conversions
    for (int c = 0; c < 127; ++c)
        if ((double) r::e4m3_to_f32((uint8_t) c) != e4m3_mag[c]) fail("e4m3_to_f32 of a finite code");
    if (r::e4m3_to_f32(0x7E) != 448.0f) fail("e4m3 0x7E is 448");
    for (int c = 0; c < 16; ++c)
        if ((double) r::e2m1_to_f32((uint8_t) c) != ((c & 8) ? -e2m1_mag[c & 7] : e2m1_mag[c & 7]))
            fail("e2m1_to_f32");
    long n = 0;
    for (uint32_t u = 0; u < 0x45000000u; u += 37) {   // 0 .. 2048, every 37th float
        const float f = r::from_bits(u);
        check_scalar(f);
        check_scalar(-f);
        n += 2;
    }
    // the ties and their neighbours, and the E4M3 boundaries (subnormal steps, 448, 464)
    const float edges[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.0f, 7.0f, 1e30f,
                           0.0009765625f, 0.0029296875f, 0.015625f, 0.0146484375f, 448.0f, 456.0f, 464.0f, 1e9f};
    for (const float e : edges)
        for (const float x : {e, std::nextafter(e, 0.0f), std::nextafter(e, 1e38f)}) {
            check_scalar(x);
            check_scalar(-x);
            n += 2;
        }
    std::printf("[1-2] E2M1 / E4M3 conversions against the brute-force oracle: %ld values\n", n);

    // ---- 3: blocks and rows
    constexpr int D = 256;
    static_assert(strata::kernels::kv_nvfp4_bytes_per_head(D) == 144, "144 B a row of 256, as q4_0");
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(D);
    std::vector<uint8_t> row(144);
    double worst_rel = 0.0;
    for (int it = 0; it < 2000; ++it) {
        const float sc = std::ldexp(1.0f, (int) (rng() % 24) - 12);   // 2^-12 .. 2^11: subnormal scales to large K
        for (int i = 0; i < D; ++i) x[i] = nd(rng) * sc * ((rng() % 61 == 0) ? 20.0f : 1.0f);   // a few outliers
        r::encode_row(x.data(), D, row.data());
        for (int b = 0; b < D / 16; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) amax = std::fmax(amax, std::fabs(x[b * 16 + i]));
            const float sd = r::e4m3_to_f32(row[128 + b]);
            if (row[128 + b] != r::e4m3_from_f32(amax / 6.0f)) fail("a block's scale is e4m3(amax / 6)");
            for (int i = 0; i < 16; ++i) {
                const int d = b * 16 + i;
                const float got = r::decode(row.data(), D, d);
                // the layout: value 2j low nibble of byte j, 2j + 1 the high one; scale byte 128 + block
                const uint8_t c = (uint8_t) ((d & 1) ? row[d / 2] >> 4 : row[d / 2] & 15);
                if (got != r::e2m1_to_f32(c) * sd) fail("decode follows the layout");
                // the round trip: within half the largest step (1 * sd, between 4 and 6), or the clipping at 6 * sd
                // when the scale rounded down (by up to 1/16, more among the subnormal scales)
                if (sd > 0.0f && amax / 6.0f < 448.0f &&
                    std::fabs(got - x[d]) > std::fmax(sd, amax - 6.0f * sd) * 1.000001f)
                    fail("round trip beyond a step");
                if (sd > 0.0f && amax >= 0.1f && amax / 6.0f < 448.0f) worst_rel = std::fmax(worst_rel, std::fabs(got - x[d]) / amax);
            }
        }
    }
    std::printf("[3] 2,000 rows: worst |x' - x| / amax of a block = %.4f (an E2M1 step is 1/6 to 1/3 of amax)\n", worst_rel);
    if (worst_rel > 0.25) fail("relative round-trip error");
    // an all-zero block: zero bytes, zero values
    std::fill(x.begin(), x.end(), 0.0f);
    r::encode_row(x.data(), D, row.data());
    for (uint8_t b : row)
        if (b != 0) { fail("a zero row is all zero bytes"); break; }
    // saturation: a huge block keeps scale 448 and clips at 6 x 448
    for (int i = 0; i < D; ++i) x[i] = (i & 1) ? 1e6f : -3e3f;
    r::encode_row(x.data(), D, row.data());
    if (row[128] != 0x7E || r::decode(row.data(), D, 1) != 2688.0f || r::decode(row.data(), D, 0) != -2688.0f)
        fail("saturation at 6 x 448");
    // tiny negatives store +0 codes
    for (int i = 0; i < 16; ++i) x[i] = i == 0 ? 6.0f : -1e-4f;
    r::encode_row(x.data(), D, row.data());
    for (int j = 0; j < 8; ++j)
        if ((row[j] & 0x0F) == 0x08 || (row[j] & 0xF0) == 0x80) { fail("a negative zero code"); break; }

    if (g_fail) {
        std::fprintf(stderr, "kv_nvfp4_codec_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("kv_nvfp4_codec_test: OK\n");
    return 0;
}
