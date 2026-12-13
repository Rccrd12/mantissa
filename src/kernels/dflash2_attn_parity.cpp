// src/kernels/dflash2_attn_parity.cpp - the DFlash 2 drafter's window attention (dflash2::window_attn) against a CPU
// reference in double: random queries, a ring of fp16 keys and values that wraps, blocks of 1-8 rows, causal or not,
// short and full windows, the ring's first position (pos_dev[1]) above 0, positions given by value and on the device.
// It checks the kernel MANTISSA_DFLASH2_ATTN=1 turns on; MANTISSA_DFLASH2_ATTN=0 checks the kernel of before.  Exits 77 (skipped) without a GPU.
#include "strata/kernels/dflash2.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

constexpr int HD = 128;

}  // namespace

int main() {
    if (std::getenv("MANTISSA_DFLASH2_ATTN") == nullptr) {   // before the first call: the switch is read once
#ifdef _WIN32
        _putenv_s("MANTISSA_DFLASH2_ATTN", "1");
#else
        setenv("MANTISSA_DFLASH2_ATTN", "1", 0);
#endif
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no GPU: skipped\n"); return 77; }
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    int fails = 0, cases = 0;
    double worst = 0.0;
    struct Shape { int nh, nkv; };
    for (const Shape sh : {Shape{32, 4}, Shape{16, 2}, Shape{8, 8}})
        for (const int64_t window : {(int64_t) 64, (int64_t) 2048})
            for (int rep = 0; rep < 24; ++rep) {
                const int T = 1 + rep % 8;
                const bool causal = (rep & 8) != 0;
                const int64_t cap = window + 64;
                // the block's first position: inside the first window, past it, or far past it (the ring wraps)
                const int64_t pos0 = rep % 3 == 0 ? 5 + rep : rep % 3 == 1 ? window + 37 : 9 * cap + 11 + rep;
                const int64_t minpos = (rep % 5 == 2) ? std::max<int64_t>(0, pos0 - 40) : 0;
                const bool by_dev = (rep & 1) != 0;
                if (!by_dev && minpos != 0) continue;   // (by value the ring's first position is 0)
                const int nh = sh.nh, nkv = sh.nkv, G = nh / nkv;
                std::vector<float> q((size_t) T * nh * HD);
                for (float& x : q) x = U(rng);
                std::vector<__half> kc((size_t) cap * nkv * HD), vc((size_t) cap * nkv * HD);
                for (auto& x : kc) x = __float2half(U(rng));
                for (auto& x : vc) x = __float2half(U(rng));
                // the reference: row t attends [max(minpos, pos0 + t - window + 1), hi_t)
                std::vector<double> want((size_t) T * nh * HD, 0.0);
                for (int t = 0; t < T; ++t)
                    for (int h = 0; h < nh; ++h) {
                        const int kh = h / G;
                        const int64_t hi = causal ? pos0 + t + 1 : pos0 + T;
                        const int64_t lo = std::max<int64_t>(minpos, pos0 + t - window + 1);
                        std::vector<double> s;
                        double m = -1e300;
                        for (int64_t p = lo; p < hi; ++p) {
                            const size_t cell = (size_t) (p % cap);
                            double acc = 0.0;
                            for (int d = 0; d < HD; ++d)
                                acc += (double) q[((size_t) t * nh + h) * HD + d] *
                                       (double) __half2float(kc[(cell * nkv + kh) * HD + d]);
                            acc /= std::sqrt((double) HD);
                            s.push_back(acc);
                            m = std::max(m, acc);
                        }
                        double z = 0.0;
                        for (double& x : s) { x = std::exp(x - m); z += x; }
                        for (int d = 0; d < HD; ++d) {
                            double acc = 0.0;
                            for (int64_t p = lo; p < hi; ++p)
                                acc += s[(size_t) (p - lo)] *
                                       (double) __half2float(vc[((size_t) (p % cap) * nkv + kh) * HD + d]);
                            want[((size_t) t * nh + h) * HD + d] = s.empty() ? 0.0 : acc / z;
                        }
                    }
                float *d_q = nullptr, *d_out = nullptr, *d_scr = nullptr;
                __half *d_k = nullptr, *d_v = nullptr;
                int32_t* d_pos = nullptr;
                const int64_t scr = strata::kernels::dflash2::window_attn_scratch_floats(T, nh, window);
                CK(cudaMalloc(&d_q, q.size() * 4));
                CK(cudaMalloc(&d_out, q.size() * 4));
                CK(cudaMalloc(&d_scr, (size_t) scr * 4));
                CK(cudaMalloc(&d_k, kc.size() * 2));
                CK(cudaMalloc(&d_v, vc.size() * 2));
                CK(cudaMalloc(&d_pos, 8));
                CK(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_k, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_v, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice));
                const int32_t pos2[2] = {(int32_t) pos0, (int32_t) minpos};
                CK(cudaMemcpy(d_pos, pos2, 8, cudaMemcpyHostToDevice));
                strata::kernels::dflash2::window_attn(d_q, (const uint16_t*) d_k, (const uint16_t*) d_v, by_dev ? 0 : pos0, T,
                                                      nh, nkv, window, cap, causal, d_out, d_scr, nullptr,
                                                      by_dev ? d_pos : nullptr);
                CK(cudaDeviceSynchronize());
                std::vector<float> got(q.size());
                CK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
                double err = 0.0;
                for (size_t i = 0; i < got.size(); ++i) err = std::max(err, std::fabs((double) got[i] - want[i]));
                worst = std::max(worst, err);
                ++cases;
                if (!(err < 2e-4)) {
                    if (fails < 5)
                        std::printf("FAIL nh=%d nkv=%d window=%lld T=%d causal=%d pos0=%lld minpos=%lld dev=%d: max error %.3g\n",
                                    nh, nkv, (long long) window, T, causal ? 1 : 0, (long long) pos0, (long long) minpos,
                                    by_dev ? 1 : 0, err);
                    ++fails;
                }
                cudaFree(d_q); cudaFree(d_out); cudaFree(d_scr); cudaFree(d_k); cudaFree(d_v); cudaFree(d_pos);
            }
    std::printf("dflash2 window attention: %d of %d cases agree with the reference (worst %.3g)\n", cases - fails, cases,
                worst);
    return fails == 0 ? 0 : 1;
}
