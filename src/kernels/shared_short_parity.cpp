// src/kernels/shared_short_parity.cpp - the shared expert of a verify window in 5 launches (shared_expert_short, its gate
// applied by the combine) against shared_expert_multi and the plain combine, bit for bit; then the combine that waits for
// the CPU's rows and reads them itself (GPU, synthetic).
//
// Random weights in the four formats that have it, 1 to 8 tokens.  Exits 77 (skipped) without a GPU.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels;
constexpr int N = 2048, F = 512, K = 8;

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

// a matrix's bytes: random codes, and scales a float can hold (the FP16 fields of its blocks)
std::vector<uint8_t> weights(int type, int n_in, int n_out, std::mt19937& rng) {
    std::vector<uint8_t> w(native_mmvq_weight_bytes(type, n_in, n_out));
    for (uint8_t& b : w) b = (uint8_t) rng();
    const size_t block = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210;
    const auto half = [&](size_t at) {   // +-(1 .. 2) * 2^-10 .. 2^-7
        const uint16_t v = (uint16_t) ((rng() & 0x83FFu) | (5u + rng() % 4u) << 10);
        std::memcpy(w.data() + at, &v, 2);
    };
    for (size_t b = 0; b + block <= w.size(); b += block) {
        if (type == 12 || type == 13) { half(b); half(b + 2); }          // Q4_K, Q5_K: d, dmin first
        else half(type == 8 ? b : b + block - 2);                        // Q8_0 first, Q6_K last
    }
    return w;
}

template<class T>
T* to_card(const std::vector<T>& v) {
    T* p = nullptr;
    CK(cudaMalloc((void**) &p, v.size() * sizeof(T) + 64));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
float* room(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc((void**) &p, n * sizeof(float) + 64));
    CK(cudaMemset(p, 0, n * sizeof(float) + 64));
    return p;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("shared_short_parity: no GPU, skipped\n");
        return 77;
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    cudaStream_t s = nullptr;
    CK(cudaStreamCreate(&s));
    shared_expert_set_native_bf16(true);
    int bad = 0;
    float *gate = room(8 * F), *up = room(8 * F), *g = room(8), *one = room(8 * N), *other = room(8 * N), *y1 = room(8 * N),
          *y2 = room(8 * N), *q8 = room(8 * (N / 32) * 9);
    float *h_rows = nullptr, *m_rows = nullptr;
    uint32_t *h_flag = nullptr, *m_flag = nullptr;
    CK(cudaHostAlloc((void**) &h_rows, 8 * K * N * 4, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**) &m_rows, h_rows, 0));
    CK(cudaHostAlloc((void**) &h_flag, 64, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**) &m_flag, h_flag, 0));
    const std::vector<float> junk(N, 1e30f);
    for (const int type : {8, 12, 13, 14}) {
        const auto wg = weights(type, N, F, rng), wu = weights(type, N, F, rng), wd = weights(type == 14 ? 13 : type, F, N, rng);
        std::vector<uint16_t> wi(N);   // BF16
        for (uint16_t& v : wi) {
            const float f = 0.05f * gauss(rng);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            v = (uint16_t) (u >> 16);
        }
        std::vector<float> x(8 * N), parts(8 * K * N), w(8 * K);
        for (float& v : x) v = gauss(rng);
        for (float& v : parts) v = gauss(rng);
        for (float& v : w) v = 0.125f + 0.01f * gauss(rng);
        NativeSharedWeights nw;
        nw.gate_type = nw.up_type = type;
        nw.down_type = type == 14 ? 13 : type;
        nw.gate_data = to_card(wg); nw.up_data = to_card(wu); nw.down_data = to_card(wd);
        nw.q8_1 = q8;
        const uint16_t* di = to_card(wi);
        const float *dx = to_card(x), *dp = to_card(parts), *dw = to_card(w);
        for (int n = 1; n <= 8; ++n) {
            shared_expert_multi(n, dx, nullptr, nw, di, gate, up, g, one, N, F, s);
            native_moe_combine_multi(dp, dw, one, y1, N, K, n, s);
            if (!shared_expert_short(n, dx, nw, di, gate, up, g, other, N, F, s)) {
                std::printf("type %d: refused\n", type);
                return 1;
            }
            native_moe_combine_multi(dp, dw, other, y2, N, K, n, s, g);
            CK(cudaStreamSynchronize(s));
            std::vector<float> a((size_t) n * N), b((size_t) n * N);
            CK(cudaMemcpy(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost));
            // the CPU's rows in host memory, the card's in y's place, the flag raised already
            float* yw = y1;
            std::vector<int32_t> mine;
            for (int r = 0; r < n * K; ++r)
                if (rng() % 4 != 0) mine.push_back(r);
            std::shuffle(mine.begin(), mine.end(), rng);
            const int32_t count = (int32_t) mine.size();
            mine.push_back(-1);
            std::vector<float> holes(parts.begin(), parts.begin() + (size_t) n * K * N);
            for (int r = 0; r < n * K; ++r) {
                const bool gpu = std::find(mine.begin(), mine.end(), r) != mine.end();
                std::memcpy(h_rows + (size_t) r * N, gpu ? junk.data() : parts.data() + (size_t) r * N, N * 4);
                if (!gpu) std::memcpy(holes.data() + (size_t) r * N, junk.data(), N * 4);
            }
            *h_flag = 5;
            int32_t* d_mine = to_card(mine);
            const int32_t* d_count = to_card(std::vector<int32_t>{count});
            float* d_holes = to_card(holes);
            native_moe_combine_wait(d_holes, m_rows, d_mine, d_count, m_flag, 5, dw, other, g, yw, N, K, n, s);
            CK(cudaStreamSynchronize(s));
            std::vector<float> c((size_t) n * N);
            CK(cudaMemcpy(c.data(), yw, c.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(b.data(), c.data(), c.size() * 4) != 0) {
                std::printf("FAIL type %d, %d tokens: the combine that waits differs\n", type, n);
                ++bad;
            }
            CK(cudaFree(d_mine));
            CK(cudaFree((void*) d_count));
            CK(cudaFree(d_holes));
            int differ = 0, odd = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                differ += std::memcmp(&a[i], &b[i], 4) != 0;
                odd += !(a[i] > -1e30f && a[i] < 1e30f);
            }
            if (differ != 0 || odd != 0) {
                std::printf("FAIL type %d, %d tokens: %d values of %zu differ, %d not finite\n", type, n, differ, a.size(), odd);
                ++bad;
            }
        }
    }
    std::printf("shared_short_parity: %s\n", bad == 0 ? "OK, the same bits" : "FAILED");
    return bad == 0 ? 0 : 1;
}
