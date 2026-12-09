// tests/plain_fmt_dot_test.cu - the grouped experts' dots for the plain formats (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0: GGML
// types 2, 3, 6, 7, 8; iq_kernels.cu's Fmt<> through iq_mmvq) against native_mmvq's own kernels for them, which the
// Gemma 4 engine runs and tests/q41_q51_mmvq_test.cu checks against a CPU sum.  Both take the same Q8_1 activations,
// so the two must agree to float rounding (the order of a row's sums differs); a wrong bit, scale or offset is far off.
// Every ncols the engines use.
#include "strata/kernels/iq_kernels.hpp"
#include <algorithm>
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

uint16_t f2h(float f) { __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }

int block_bytes(int t) { return t == 2 ? 18 : t == 3 ? 20 : t == 6 ? 22 : t == 7 ? 24 : 34; }

void random_block(int t, std::mt19937& rng, uint8_t* b) {
    for (int i = 0; i < block_bytes(t); ++i) b[i] = (uint8_t) (rng() & 0xFF);
    std::uniform_real_distribution<float> u(0.002f, 0.02f), m(-0.1f, 0.1f);
    const uint16_t d = f2h(u(rng));
    std::memcpy(b, &d, 2);
    if (t == 3 || t == 7) {                             // d, m
        const uint16_t mm = f2h(m(rng));
        std::memcpy(b + 2, &mm, 2);
    }
}

float h2f(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return __half2float(h); }

// ggml-quants.c's dequantize_row_q4_0 / q4_1 / q5_1 / q8_0, one block
void dequant(int t, const uint8_t* b, float* y) {
    uint16_t u;
    std::memcpy(&u, b, 2);
    const float d = h2f(u);
    if (t == 8) { for (int j = 0; j < 32; ++j) y[j] = d * (int8_t) b[2 + j]; return; }
    if (t == 6) {   // Q5_0
        uint32_t qh; std::memcpy(&qh, b + 2, 4);
        for (int j = 0; j < 16; ++j) {
            // (int: qh is unsigned, and x - 16 below 16 would wrap)
            y[j] = d * ((int) ((b[6 + j] & 0xF) | (((qh >> j) << 4) & 0x10)) - 16);
            y[j + 16] = d * ((int) ((b[6 + j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16);
        }
        return;
    }
    float m = -8.0f * d;
    if (t == 3 || t == 7) { std::memcpy(&u, b + 2, 2); m = h2f(u); }
    uint32_t qh = 0;
    if (t == 7) std::memcpy(&qh, b + 4, 4);
    const uint8_t* qs = b + (t == 2 ? 2 : t == 3 ? 4 : 8);
    for (int j = 0; j < 16; ++j) {
        int a = qs[j] & 0xF, c = qs[j] >> 4;
        if (t == 7) { a |= ((qh >> j) & 1) << 4; c |= ((qh >> (j + 16)) & 1) << 4; }
        y[j] = d * a + m;
        y[j + 16] = d * c + m;
    }
}

}  // namespace

int main() {
    std::mt19937 rng(11);
    const int types[] = {2, 3, 6, 7, 8};
    const char* names[] = {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0"};
    struct Shape { int n_in, n_out; };
    const Shape shapes[] = {{2048, 512}, {512, 2048}, {2816, 704}, {704, 2816}};
    const int ncols_list[] = {1, 2, 3, 4, 5, 8, 9};
    cudaStream_t st;
    cudaStreamCreate(&st);
    int fails = 0, runs = 0;
    for (int ti = 0; ti < 5; ++ti) {
        const int t = types[ti];
        double worst = 0;
        for (const Shape& s : shapes) {
            const int nb = s.n_in / 32;
            std::vector<uint8_t> w((size_t) s.n_out * nb * block_bytes(t));
            for (size_t r = 0; r < (size_t) s.n_out * nb; ++r) random_block(t, rng, w.data() + r * block_bytes(t));
            for (int ncols : ncols_list) {
                std::vector<float> x((size_t) ncols * s.n_in);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (float& v : x) v = nd(rng);
                uint8_t* dw; float *dx, *dy1, *dy2; void* dq;
                cudaMalloc(&dw, w.size());
                cudaMalloc(&dx, x.size() * 4);
                cudaMalloc(&dq, (size_t) ncols * nb * 36);
                cudaMalloc(&dy1, (size_t) ncols * s.n_out * 4);
                cudaMalloc(&dy2, (size_t) ncols * s.n_out * 4);
                cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
                for (int c0 = 0; c0 < ncols; c0 += 8)  // (it quantizes at most 8 columns a call too)
                    k::native_quantize_q8_1(dx + (size_t) c0 * s.n_in, (uint8_t*) dq + (size_t) c0 * nb * 36, s.n_in,
                                            std::min(8, ncols - c0), st);
                for (int c0 = 0; c0 < ncols; c0 += 8)  // native_mmvq takes at most 8 columns: the reference in chunks
                    k::native_mmvq(t, dw, (const uint8_t*) dq + (size_t) c0 * nb * 36, dy1 + (size_t) c0 * s.n_out, s.n_in,
                                   s.n_out, std::min(8, ncols - c0), st);
                k::iq_mmvq(t, dw, dq, dy2, s.n_in, s.n_out, ncols, st);
                cudaStreamSynchronize(st);
                std::vector<float> y1((size_t) ncols * s.n_out), y2(y1.size());
                cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(y2.data(), dy2, y2.size() * 4, cudaMemcpyDeviceToHost);
                double scale = 0, err = 0;
                for (size_t i = 0; i < y1.size(); ++i) {
                    scale = std::fmax(scale, std::fabs(y1[i]));
                    err = std::fmax(err, std::fabs((double) y1[i] - y2[i]));
                }
                const double rel = err / (scale + 1e-12);
                worst = std::fmax(worst, rel);
                ++runs;
                if (!(rel < 1e-4) || scale == 0) {
                    ++fails;
                    std::printf("FAIL %s %dx%d ncols %d: largest difference %.3g of %.3g\n", names[ti], s.n_out, s.n_in,
                                ncols, err, scale);
                }
                cudaFree(dw); cudaFree(dx); cudaFree(dq); cudaFree(dy1); cudaFree(dy2);
            }
        }
        std::printf("%-5s grouped dot vs native_mmvq: largest relative difference %.2e\n", names[ti], worst);
    }
    // the dequantizers (iq_dequant_f32 / _f16: the Qwen4 engine's prompt path) against ggml's, a block at a time
    for (int ti = 0; ti < 5; ++ti) {
        const int t = types[ti], n = 256 * 64, nb = n / 32;
        std::vector<uint8_t> w((size_t) nb * block_bytes(t));
        for (int b = 0; b < nb; ++b) random_block(t, rng, w.data() + (size_t) b * block_bytes(t));
        std::vector<float> ref(n), got(n);
        std::vector<uint16_t> goth(n);
        for (int b = 0; b < nb; ++b) dequant(t, w.data() + (size_t) b * block_bytes(t), ref.data() + 32 * b);
        uint8_t* dw; float* dd; uint16_t* dh;
        cudaMalloc(&dw, w.size()); cudaMalloc(&dd, (size_t) n * 4); cudaMalloc(&dh, (size_t) n * 2);
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        k::iq_dequant_f32(t, dw, n, dd, st);
        k::iq_dequant_f16(t, dw, n, dh, st);
        cudaStreamSynchronize(st);
        cudaMemcpy(got.data(), dd, (size_t) n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(goth.data(), dh, (size_t) n * 2, cudaMemcpyDeviceToHost);
        double e32 = 0, e16 = 0;
        for (int i = 0; i < n; ++i) {
            e32 = std::fmax(e32, std::fabs(got[i] - ref[i]) / (std::fabs(ref[i]) + 1e-6));
            e16 = std::fmax(e16, std::fabs(h2f(goth[i]) - ref[i]) / (std::fabs(ref[i]) + 1e-4));
        }
        ++runs;
        const bool ok = e32 < 1e-5 && e16 < 2e-3;
        if (!ok) ++fails;
        std::printf("%s %-5s dequant: FP32 rel err %.1e, FP16 %.1e\n", ok ? "ok  " : "FAIL", names[ti], e32, e16);
        if (!ok) {   // where: the first values that differ (block, place in it, the GPU's, ggml's)
            int shown = 0;
            for (int i = 0; i < n && shown < 6; ++i)
                if (std::fabs(got[i] - ref[i]) > 1e-5 * (std::fabs(ref[i]) + 1e-6)) {
                    std::printf("FAIL   %s value %d (block %d, %d): gpu %.6g fp16 %.6g ggml %.6g\n", names[ti], i, i / 32,
                                i % 32, got[i], h2f(goth[i]), ref[i]);
                    ++shown;
                }
        }
        cudaFree(dw); cudaFree(dd); cudaFree(dh);
    }
    // BF16 weights (Fmt<30>) against a CPU sum over the unquantized x: the Q8_1 rounding's tolerance
    {
        const int n_in = 2048, n_out = 512;
        std::vector<uint16_t> w((size_t) n_in * n_out);
        std::vector<float> wf(w.size());
        std::normal_distribution<float> nd(0.0f, 0.05f);
        for (size_t i = 0; i < w.size(); ++i) {
            const float f = nd(rng);
            uint32_t u; std::memcpy(&u, &f, 4);
            w[i] = (uint16_t) (u >> 16);
            const uint32_t b = (uint32_t) w[i] << 16; std::memcpy(&wf[i], &b, 4);
        }
        for (int ncols : {1, 3, 8}) {
            std::vector<float> x((size_t) ncols * n_in);
            std::normal_distribution<float> xd(0.0f, 1.0f);
            for (float& v : x) v = xd(rng) + 0.2f;
            uint16_t* dw; float *dx, *dy; void* dq;
            cudaMalloc(&dw, w.size() * 2); cudaMalloc(&dx, x.size() * 4);
            cudaMalloc(&dq, (size_t) ncols * (n_in / 32) * 36); cudaMalloc(&dy, (size_t) ncols * n_out * 4);
            cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            k::native_quantize_q8_1(dx, dq, n_in, ncols, st);
            k::iq_mmvq(30, dw, dq, dy, n_in, n_out, ncols, st);
            cudaStreamSynchronize(st);
            std::vector<float> y((size_t) ncols * n_out);
            cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
            double worst = 0;
            for (int c = 0; c < ncols; ++c)
                for (int r = 0; r < n_out; ++r) {
                    double ref = 0, mag = 0;
                    for (int i = 0; i < n_in; ++i) {
                        const double p = (double) wf[(size_t) r * n_in + i] * x[(size_t) c * n_in + i];
                        ref += p; mag += std::fabs(p);
                    }
                    worst = std::fmax(worst, std::fabs(y[(size_t) c * n_out + r] - ref) / (mag + 1e-30));
                }
            ++runs;
            const bool ok = worst < 2e-2;
            if (!ok) ++fails;
            std::printf("%s BF16  grouped dot ncols %d: rel err %.2e (vs the CPU over unquantized x)\n", ok ? "ok  " : "FAIL", ncols, worst);
            cudaFree(dw); cudaFree(dx); cudaFree(dq); cudaFree(dy);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::printf("CUDA error %s\n", cudaGetErrorString(e)); ++fails; }
    std::printf("%d runs, %d failed\n", runs, fails);
    return fails ? 1 : 0;
}
