// tests/gyro_parity.cpp - Gyro's trellis types on the GPU against the CPU: iq_mmvq, iq_mmvq_experts, tq_to_q8_0 and
// rotate128 (strata/kernels/iq_kernels.hpp) against src/kernels/cpu/tq_rows.hpp and strata/artifact/hadamard.hpp, which
// gyro_test checks against the format's specification.  Every stream of bits is a valid block, so the blocks are random.
#include "../src/kernels/cpu/tq_rows.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/hadamard.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace tq = strata::kernels::cpu::tq;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); std::exit(2); } } while (0)

static int fails = 0, checks = 0;
static void check(bool ok, const char* what, int type, int n_in, int n_out, int cols, double err) {
    ++checks;
    if (!ok) ++fails;
    std::printf("%s %-15s type %3d %4d x %4d, %2d: %.2e\n", ok ? "ok  " : "FAIL", what, type, n_in, n_out, cols, err);
}
template <class T> static T* up(const std::vector<T>& v) {
    T* p;
    CK(cudaMalloc((void**) &p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> static std::vector<T> down(const void* p, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
static float half_at(const uint8_t* p) {
    uint16_t u;
    std::memcpy(&u, p, 2);
    return strata::fp16_to_fp32(u);
}

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) { std::printf("no GPU, skipped\n"); return 77; }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    struct Shape { int in, out; };
    for (int type : {144, 145, 146, 147, 148, 149, 150, 151}) {
        const size_t bs = tq::block_bytes(type);
        if (!k::tq_supported(type) || k::native_mmvq_supported(type)) { std::printf("FAIL type %d: support\n", type); ++fails; continue; }
        for (const Shape sh : {Shape{768, 4096}, Shape{4096, 768}, Shape{128, 3}}) {
            const size_t rb = sh.in / 128 * bs, mat = rb * sh.out;
            const int EX = 3;
            std::vector<uint8_t> w(mat * EX);
            for (auto& b : w) b = (uint8_t) rng();
            for (size_t b = 0; b < w.size(); b += bs) {   // scales from 2^-7 up to 2^-6, either sign
                const uint16_t d = (uint16_t) (0x2000 | (rng() & 0x83FF));
                std::memcpy(&w[b], &d, 2);
            }
            // the weights as int8, and each block's scale
            std::vector<int8_t> wi(w.size() / bs * 128);
            for (size_t b = 0; b < w.size() / bs; ++b) tq::decode_block(type, &w[b * bs], &wi[b * 128]);
            uint8_t* dw = up(w);
            const int cols = 8;   // (the most the quantizer takes at once)
            std::vector<float> x((size_t) sh.in * cols);
            for (auto& v : x) v = nd(rng);
            float* dx = up(x);
            void *dq, *dy, *d8;
            CK(cudaMalloc(&dq, k::native_q8_1_bytes(sh.in, cols)));
            CK(cudaMalloc(&dy, (size_t) sh.out * cols * EX * 4));
            CK(cudaMalloc(&d8, (size_t) sh.in * sh.out / 32 * 34));
            k::native_quantize_q8_1(dx, dq, sh.in, cols, st);
            CK(cudaStreamSynchronize(st));
            const auto q = down<uint8_t>(dq, (size_t) sh.in / 32 * 36 * cols);
            // expert e, column c, row r: the same int8 products, summed in double
            auto worst = [&](const std::vector<float>& y, int e, int c, size_t at) {
                double bad = 0;
                for (int r = 0; r < sh.out; ++r) {
                    double ref = 0, mag = 0;
                    for (int b = 0; b < sh.in / 32; ++b) {
                        const size_t wb = ((size_t) (e * sh.out + r) * (sh.in / 128) + b / 4);
                        const uint8_t* xb = &q[((size_t) c * (sh.in / 32) + b) * 36];
                        long s = 0;
                        for (int i = 0; i < 32; ++i) s += (long) wi[wb * 128 + b % 4 * 32 + i] * (int8_t) xb[4 + i];
                        const double t = (double) half_at(&w[wb * bs]) * tq::kScale * half_at(xb) * s;
                        ref += t;
                        mag += std::fabs(t);
                    }
                    bad = std::fmax(bad, std::fabs(y[at + r] - ref) / (mag + 1e-30));
                }
                return bad;
            };
            for (int n : {1, 2, 5, 8}) {
                k::native_mmvq(type, dw, dq, (float*) dy, sh.in, sh.out, n, st);
                CK(cudaStreamSynchronize(st));
                const auto y = down<float>(dy, (size_t) sh.out * n);
                double bad = 0;
                for (int c = 0; c < n; ++c) bad = std::fmax(bad, worst(y, 0, c, (size_t) c * sh.out));
                check(bad < 1e-5, "mmvq", type, sh.in, sh.out, n, bad);
            }
            // several matrices at once, on one row of x and on a row each (36 bytes a q8_1 block)
            const void* ex[EX];
            for (int e = 0; e < EX; ++e) ex[e] = dw + e * mat;
            for (const int stride : {0, sh.in / 32}) {
                const bool ran = k::iq_mmvq_experts(type, ex, EX, dq, stride, (float*) dy, sh.in, sh.out, st);
                CK(cudaStreamSynchronize(st));
                const auto y = down<float>(dy, (size_t) sh.out * EX);
                double bad = ran ? 0 : 1;
                for (int e = 0; e < EX; ++e) bad = std::fmax(bad, worst(y, e, stride ? e : 0, (size_t) e * sh.out));
                check(bad < 1e-5, stride ? "experts, x each" : "experts, one x", type, sh.in, sh.out, EX, bad);
            }
            k::tq_to_q8_0(type, dw + mat, d8, (int64_t) sh.in * sh.out, st);
            CK(cudaStreamSynchronize(st));
            const auto b8 = down<uint8_t>(d8, (size_t) sh.in * sh.out / 32 * 34);
            size_t differ = 0;
            double bad = 0;
            for (size_t b = 0; b < b8.size() / 34; ++b) {
                const size_t wb = mat / bs + b / 4;
                differ += std::memcmp(&b8[b * 34 + 2], &wi[wb * 128 + b % 4 * 32], 32) != 0;
                const double d = (double) half_at(&w[wb * bs]) * tq::kScale;
                bad = std::fmax(bad, std::fabs(half_at(&b8[b * 34]) - d) / std::fabs(d));
            }
            check(differ == 0 && bad < 1e-3, "to Q8_0", type, sh.in, sh.out, 1, differ ? (double) differ : bad);
            cudaFree(dw); cudaFree(dx); cudaFree(dq); cudaFree(dy); cudaFree(d8);
        }
    }
    for (int n : {128, 768, 4096}) {
        const int rows = 5;
        std::vector<float> x((size_t) n * rows), sg(n);
        for (auto& v : x) v = nd(rng);
        for (auto& v : sg) v = rng() & 1 ? 1.0f : -1.0f;
        float *dx = up(x), *ds = up(sg);
        k::rotate128(dx, ds, n, rows, st);
        CK(cudaStreamSynchronize(st));
        const auto y = down<float>(dx, x.size());
        for (int r = 0; r < rows; ++r) strata::hadamard128(&x[(size_t) r * n], sg.data(), n);
        double bad = 0;
        for (size_t i = 0; i < x.size(); ++i) bad = std::fmax(bad, std::fabs(x[i] - y[i]));
        check(bad < 1e-5, "rotate", 0, n, n, rows, bad);
        cudaFree(dx); cudaFree(ds);
    }
    std::printf("%d of %d checks passed\n", checks - fails, checks);
    return fails ? 1 : 0;
}
