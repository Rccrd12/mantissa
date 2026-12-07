// src/kernels/hit_multi_parity.cpp - native_expert_grouped with several entries a group must equal the same entries
// each in a group of its own, in bits (GPU, synthetic, no model).
//
// With several entries in a group the kernels read a weight row once for 2 or 4 of them (row_dot_gather,
// row_dot_multi); an entry alone in its group takes the one-at-a-time loop.  Same per-lane order and the same
// warp sum, so the two must give the same bits: this compares them for every expert format, a mixed layer
// (gate and up of two types) and groups of 1 to 8 entries.  Weights and activations are random bytes with their
// fp16 scales kept finite.  Exits 77 (skipped) without a GPU.
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

void finite_halves(std::vector<uint8_t>& b) {   // no Inf/NaN fp16 anywhere a scale may sit
    for (size_t i = 0; i + 1 < b.size(); i += 2) {
        uint16_t w = (uint16_t) (b[i] | (b[i + 1] << 8));
        w = (uint16_t) ((w & 0x83FFu) | (((w >> 10) & 0x1F) % 14 + 1) << 10);   // exponent 1 .. 14: |x| in [2^-14, 2]
        b[i] = (uint8_t) (w & 0xFF);
        b[i + 1] = (uint8_t) (w >> 8);
    }
}

struct Case { int gu, u, d; };

// one layer: NE experts, T tokens each routed to K of them; the grouped plan (one group an expert, its entries
// together) against the single plan (one group an entry), the same entry order so the scratch rows match
uint64_t g_hash = 1469598103934665603ull;   // FNV-1a of every grouped output's bits, over all the cases

int run(const Case& c, int seed, int64_t FF) {
    const int64_t H = 512;
    const int NE = 6, T = 8, K = 4, NT = T * K;
    const auto L = strata::kernels::native_expert_layout(c.gu, c.u, c.d, H, FF);
    if (L.bytes == 0) { std::printf("  %d/%d/%d: no layout\n", c.gu, c.u, c.d); return 1; }
    std::mt19937 rng((unsigned) seed);
    const size_t stride = (L.bytes + 255) & ~(size_t) 255;   // each blob aligned, as in the pack
    std::vector<uint8_t> hw(stride * NE);
    for (auto& b : hw) b = (uint8_t) rng();
    finite_halves(hw);
    const size_t xrow = (size_t) (H / 32) * 36;   // q8_1 bytes a token
    std::vector<uint8_t> hx(xrow * T);
    for (auto& b : hx) b = (uint8_t) rng();
    for (size_t i = 0; i < hx.size(); i += 36) {   // each block: ds = (d, s) small finite halves, qs random int8
        const uint16_t d = (uint16_t) (0x1c00 + (rng() & 0x3FF)), s = (uint16_t) (0x3c00 + (rng() & 0x3FF));
        std::memcpy(&hx[i], &d, 2);
        std::memcpy(&hx[i + 2], &s, 2);
    }
    // routing: token t picks K distinct experts; skew it so expert 0 gets every token (a group of 8)
    std::vector<int> ex(NT);
    for (int t = 0; t < T; ++t) {
        std::vector<int> p(NE);
        for (int i = 0; i < NE; ++i) p[i] = i;
        std::shuffle(p.begin() + 1, p.end(), rng);
        for (int k = 0; k < K; ++k) ex[t * K + k] = p[k];
    }
    std::vector<int> order(NT);
    for (int i = 0; i < NT; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ex[a] < ex[b]; });
    std::vector<int32_t> tok(NT), dst(NT), gstart, sstart(NT + 1);
    std::vector<unsigned long long> gptr, sptr(NT);
    uint8_t* dw = nullptr;
    CK(cudaMalloc(&dw, hw.size()));
    CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    int sizes[9] = {0};
    for (int i = 0; i < NT; ++i) {
        const int a = order[i];
        tok[i] = a / K;
        dst[i] = a;
        const unsigned long long p = (unsigned long long) (uintptr_t) (dw + (size_t) ex[a] * stride);
        if (i == 0 || ex[a] != ex[order[i - 1]]) { gstart.push_back(i); gptr.push_back(p); }
        sptr[i] = p;
        sstart[i] = i;
    }
    sstart[NT] = NT;
    const int ng = (int) gstart.size();
    gstart.push_back(NT);
    for (int g = 0; g < ng; ++g) ++sizes[std::min(8, gstart[g + 1] - gstart[g])];

    auto dev = [](const void* h, size_t n) { void* d = nullptr; CK(cudaMalloc(&d, n)); CK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice)); return d; };
    void* d_tok = dev(tok.data(), NT * 4);
    void* d_dst = dev(dst.data(), NT * 4);
    void* d_x = dev(hx.data(), hx.size());
    void* d_gptr = dev(gptr.data(), gptr.size() * 8);
    void* d_gst = dev(gstart.data(), gstart.size() * 4);
    void* d_sptr = dev(sptr.data(), sptr.size() * 8);
    void* d_sst = dev(sstart.data(), sstart.size() * 4);
    const int32_t nsg = NT;
    void* d_ng = dev(&ng, 4);
    void* d_nsg = dev(&nsg, 4);
    void* scr = nullptr;
    CK(cudaMalloc(&scr, strata::kernels::native_expert_scratch_bytes(NT, FF)));
    float *out_g = nullptr, *out_s = nullptr;
    CK(cudaMalloc(&out_g, (size_t) NT * H * 4));
    CK(cudaMalloc(&out_s, (size_t) NT * H * 4));
    CK(cudaMemset(out_g, 0xFF, (size_t) NT * H * 4));
    CK(cudaMemset(out_s, 0xFF, (size_t) NT * H * 4));
    bool ok = strata::kernels::native_expert_grouped(L, (const unsigned long long*) d_gptr, (const int32_t*) d_gst,
                                                     (const int32_t*) d_ng, (const int32_t*) d_dst, (const int32_t*) d_tok,
                                                     NT, NT, d_x, scr, out_g, nullptr);
    ok = ok && strata::kernels::native_expert_grouped(L, (const unsigned long long*) d_sptr, (const int32_t*) d_sst,
                                                      (const int32_t*) d_nsg, (const int32_t*) d_dst,
                                                      (const int32_t*) d_tok, NT, NT, d_x, scr, out_s, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> g((size_t) NT * H), s((size_t) NT * H);
    CK(cudaMemcpy(g.data(), out_g, g.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s.data(), out_s, s.size() * 4, cudaMemcpyDeviceToHost));
    size_t diff = 0, nonzero = 0;
    for (size_t i = 0; i < g.size(); ++i) {
        uint32_t b;
        std::memcpy(&b, &g[i], 4);
        for (int k = 0; k < 4; ++k) g_hash = (g_hash ^ ((b >> (8 * k)) & 0xFF)) * 1099511628211ull;
        diff += std::memcmp(&g[i], &s[i], 4) != 0;
        nonzero += g[i] != 0.0f;
    }
    for (void* p : {(void*) dw, d_tok, d_dst, d_x, d_gptr, d_gst, d_sptr, d_sst, d_ng, d_nsg, scr, (void*) out_g, (void*) out_s})
        cudaFree(p);
    std::printf("  n_ff %3lld gate %2d up %2d down %2d: %d groups (sizes 1:%d 2:%d 3:%d 4:%d 5-8:%d), %zu values differ, %zu nonzero%s\n",
                (long long) FF, c.gu, c.u, c.d, ng, sizes[1], sizes[2], sizes[3], sizes[4], sizes[5] + sizes[6] + sizes[7] + sizes[8],
                diff, nonzero, ok ? "" : " (not launched)");
    return (!ok || diff != 0 || nonzero < g.size() / 2) ? 1 : 0;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("hit_multi_parity: no GPU, skipped\n"); return 77; }
    const Case cases[] = {
        {18, 18, 23}, {18, 18, 20}, {16, 16, 42}, {17, 17, 18}, {19, 19, 21}, {21, 21, 22}, {22, 22, 6},
        {23, 23, 29}, {29, 29, 16}, {20, 20, 17}, {10, 10, 19}, {11, 11, 12}, {12, 12, 13}, {13, 13, 14},
        {14, 14, 10}, {42, 42, 11}, {18, 21, 23}, {16, 23, 18},
    };
    int fails = 0, seed = 7;
    for (const int64_t ff : {256, 512})   // (512: an i-quant down row of 16 calls, two a warp)
        for (const auto& c : cases) fails += run(c, seed++, ff);
    // the same hash with MANTISSA_DOWN_H16=0, MANTISSA_EXPERT_FUSE=0 or MANTISSA_HIT_MULTI=0: the same bits
    std::printf("hit_multi_parity: outputs hash %016llx\n", (unsigned long long) g_hash);
    std::printf("hit_multi_parity: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
