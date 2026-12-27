// src/kernels/head2_parity.cpp - the vocabulary head read in two passes against the whole one (GPU, synthetic, no model).
//
// head2_logits' exact scores must have dense_tc's bits, on every word when all of them are asked for; when 8192 are, at
// least the 8192 best by the first pass are kept, the best 64 of each token among them, and the counts are zero again for
// the next call.  Q6_K and Q5_K, 1 to 8 tokens, with and without a bias.  Exits 77 (skipped) without a GPU of compute
// capability 9.0 or newer.
#include "strata/kernels/dense_tc.hpp"
#include "strata/kernels/head2.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace {

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

constexpr int IN = 2048, OUT = 32 * 2000, NC = 8;
cudaStream_t g_st = nullptr;

uint16_t half(float v) {
    const __half h = __float2half(v);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
void* dev(size_t bytes, const void* from) {
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes));
    if (from != nullptr) CK(cudaMemcpy(p, from, bytes, cudaMemcpyHostToDevice));
    return p;
}

int run(int type) {
    using namespace strata::kernels;
    std::mt19937 rng((unsigned) type);
    std::normal_distribution<float> nd;
    const size_t sb = type == 14 ? 210 : 176, row = 8 * sb;
    std::vector<uint8_t> w(row * OUT, 0), x((size_t) NC * 64 * 36);
    const auto code = [&](float v, int top) { return (uint8_t) std::min(std::max((int) std::lround(v), 0), top); };
    for (size_t s = 0; s < (size_t) OUT * 8; ++s) {   // weights near a normal distribution, as a quantizer leaves them
        uint8_t* b = w.data() + s * sb;
        if (type == 14) {
            for (int j = 0; j < 256; ++j) {
                const int n = j / 128, i = j % 128 / 32, o = j % 32, q = code(nd(rng) * 13.0f + 32.0f, 63);
                b[64 * n + 32 * (i & 1) + o] |= (uint8_t) ((q & 15) << (4 * (i >> 1)));
                b[128 + 32 * n + o] |= (uint8_t) ((q >> 4) << (2 * i));
            }
            for (int k = 0; k < 16; ++k) b[192 + k] = (uint8_t) (int8_t) ((int) (rng() % 100 + 28) * (rng() % 2 ? 1 : -1));
            const uint16_t d = half(2e-5f);
            std::memcpy(b + 208, &d, 2);
        } else {
            const uint16_t d[2] = {half(1e-4f), half(1.5e-3f)};
            std::memcpy(b, d, 4);
            for (int k = 0; k < 12; ++k) b[4 + k] = (uint8_t) rng();
            for (int j = 0; j < 256; ++j) {
                const int i = j / 32, o = j % 32, q = code(nd(rng) * 7.0f + 15.5f, 31);
                b[48 + 32 * (i >> 1) + o] |= (uint8_t) ((q & 15) << (4 * (i & 1)));
                b[16 + o] |= (uint8_t) ((q >> 4) << i);
            }
        }
    }
    for (int k = 0; k < NC * 64; ++k) {
        uint8_t* b = x.data() + (size_t) k * 36;
        const uint16_t d = half(0.01f + 0.02f * (float) (rng() % 100) / 100.0f);
        std::memcpy(b, &d, 2);
        for (int o = 0; o < 32; ++o) b[4 + o] = (uint8_t) (int8_t) std::min(std::max((int) (nd(rng) * 40.0f), -127), 127);
    }
    std::vector<float> bias(OUT, 0.0f);
    for (int i = 0; i < OUT; i += 7) bias[(size_t) i] = -INFINITY;
    bias[33] = 100.0f;
    void *dw = dev(w.size(), w.data()), *dx = dev(x.size(), x.data()), *counts = dev(head2_count_bytes(), nullptr);
    float *db = (float*) dev(OUT * 4, bias.data()), *dr = (float*) dev((size_t) OUT * NC * 4, nullptr),
          *dy = (float*) dev((size_t) OUT * NC * 4, nullptr);
    CK(cudaMemset(counts, 0, head2_count_bytes()));
    if (!head2_supported(type, IN, OUT, dw)) { std::printf("  type %d: not taken  <-- FAIL\n", type); return 1; }
    dense_tc(type, dw, dx, dr, IN, OUT, NC, g_st);
    CK(cudaStreamSynchronize(g_st));
    head2_layout(type, dw, dw, OUT, g_st);
    std::vector<float> ref((size_t) OUT * NC), y((size_t) OUT * NC);
    CK(cudaMemcpy(ref.data(), dr, ref.size() * 4, cudaMemcpyDeviceToHost));
    int fails = 0;
    for (const int nc : {1, 2, 3, 5, 8})
        for (const int want : {kHead2Want, OUT})
            for (const bool with : {false, true}) {
                head2_logits(type, dw, dx, dy, OUT, nc, with ? db : nullptr, want, counts, g_st);
                CK(cudaStreamSynchronize(g_st));
                CK(cudaMemcpy(y.data(), dy, (size_t) OUT * nc * 4, cudaMemcpyDeviceToHost));
                long other = 0, kept = 0, few = 0, lost = 0;
                for (int c = 0; c < nc; ++c) {
                    std::vector<float> all, out;   // the scores with the bias, of every word and of those left out
                    long here = 0;
                    for (int r = 0; r < OUT; ++r) {
                        const size_t i = (size_t) c * OUT + r;
                        const float v = ref[i] + (with ? bias[(size_t) r] : 0.0f);
                        all.push_back(v);
                        if (y[i] == -INFINITY) out.push_back(v);
                        else { ++here; other += std::memcmp(&y[i], &ref[i], 4) != 0; }
                    }
                    kept += here;
                    few += here < want;
                    std::nth_element(all.begin(), all.begin() + 63, all.end(), std::greater<float>());
                    lost += !out.empty() && *std::max_element(out.begin(), out.end()) >= all[63];
                }
                const bool ok = other == 0 && few == 0 && lost == 0 && (want == OUT || kept < (long) OUT * nc / 2);
                std::printf("  type %d, %d tokens, %5d wanted%s: %ld kept a token, %ld with other bits, %ld tokens lost one of "
                            "the best 64%s\n", type, nc, want, with ? ", bias" : "", kept / nc, other, lost, ok ? "" : "  <-- FAIL");
                fails += !ok;
            }
    std::vector<uint8_t> left(head2_count_bytes());
    CK(cudaMemcpy(left.data(), counts, left.size(), cudaMemcpyDeviceToHost));
    if (std::any_of(left.begin(), left.end(), [](uint8_t b) { return b != 0; })) { std::printf("  counts left  <-- FAIL\n"); ++fails; }
    for (void* p : {dw, dx, counts, (void*) db, (void*) dr, (void*) dy}) cudaFree(p);
    return fails;
}

}  // namespace

int main() {
    int n = 0, major = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { std::printf("head2_parity: no GPU, skipped\n"); return 77; }
    CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    if (major < 9) { std::printf("head2_parity: compute capability below 9.0, skipped\n"); return 77; }
    CK(cudaStreamCreate(&g_st));
    const int fails = run(14) + run(13);
    std::printf(fails == 0 ? "head2_parity: OK\n" : "head2_parity: %d FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}
