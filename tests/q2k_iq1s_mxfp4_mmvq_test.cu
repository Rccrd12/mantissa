// tests/q2k_iq1s_mxfp4_mmvq_test.cu - the Q2_K, IQ1_S and MXFP4 matvecs (GGML types 10, 19, 39) against a CPU sum.
//
// unsloth's UD-Q2_K_XL / UD-IQ1_S quants keep experts in Q2_K and IQ1_S, their MXFP4_MOE ones in MXFP4.  Blocks of
// random bits (with a sane scale) are decoded on the CPU the way ggml-quants.c's dequantize_row_* does, with
// ggml-common.h's grid; the dot with x in double is the reference.  The GPU quantizes x to Q8_1 first, so the
// tolerance is that rounding's (1/254 of a block's largest |x|), well below what a wrong bit, scale or grid entry
// moves.  Every ncols the engines use, and the dispatcher against itself (one column at a time).
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace k = strata::kernels;

namespace {

uint16_t f2h(float f) { __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }
float h2f(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return __half2float(h); }

int block_values(int t) { return t == 39 ? 32 : 256; }
int block_bytes(int t) { return t == 10 ? 84 : t == 19 ? 50 : 17; }

// a block of random bits with sane scales
void random_block(int t, std::mt19937& rng, uint8_t* b) {
    for (int i = 0; i < block_bytes(t); ++i) b[i] = (uint8_t) (rng() & 0xFF);
    std::uniform_real_distribution<float> u(0.002f, 0.02f);
    if (t == 10) {                                      // scales[16], qs[64], d, dmin
        const uint16_t d = f2h(u(rng)), m = f2h(u(rng));
        std::memcpy(b + 80, &d, 2);
        std::memcpy(b + 82, &m, 2);
    } else if (t == 19) {                               // d, qs[32], qh[8]
        const uint16_t d = f2h(u(rng));
        std::memcpy(b, &d, 2);
    } else {                                            // e, qs[16]
        b[0] = (uint8_t) (118 + rng() % 12);
    }
}

void dequant(int t, const uint8_t* b, float* y) {
    if (t == 10) {
        const uint8_t* sc = b;
        const uint8_t* q = b + 16;
        uint16_t u;
        std::memcpy(&u, b + 80, 2); const float d = h2f(u);
        std::memcpy(&u, b + 82, 2); const float mn = h2f(u);
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t s = sc[is++];
                float dl = d * (s & 0xF), ml = mn * (s >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((q[l] >> shift) & 3) - ml;
                s = sc[is++];
                dl = d * (s & 0xF), ml = mn * (s >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((q[l + 16] >> shift) & 3) - ml;
                shift += 2;
            }
            q += 32;
        }
    } else if (t == 19) {
        uint16_t u;
        std::memcpy(&u, b, 2);
        const float d = h2f(u);
        const uint8_t* qs = b + 2;
        uint16_t qh[8];
        std::memcpy(qh, b + 34, 16);
        for (int ib = 0; ib < 8; ++ib) {
            const float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
            const float delta = qh[ib] & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; ++l) {
                const int8_t* g = (const int8_t*) (iq1s_grid + (qs[l] | (((qh[ib] >> 3 * l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) *y++ = dl * (g[j] + delta);
            }
            qs += 4;
        }
    } else {
        const float d = std::ldexp(1.0f, (int) b[0] - 128);   // E8M0 / 2 (the table holds 2x the E2M1 values)
        for (int j = 0; j < 16; ++j) {
            y[j] = kvalues_mxfp4[b[1 + j] & 0xF] * d;
            y[j + 16] = kvalues_mxfp4[b[1 + j] >> 4] * d;
        }
    }
}

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); return 2; } } while (0)

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) { std::printf("no GPU, skipped\n"); return 77; }
    int fails = 0, checks = 0;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    struct Shape { int n_in, n_out; };
    const char* names[] = {"Q2_K", "IQ1_S", "MXFP4"};
    const int types[] = {10, 19, 39};
    for (int ti = 0; ti < 3; ++ti) {
        const int t = types[ti], be = block_values(t), bb = block_bytes(t);
        ++checks;
        if (!k::native_mmvq_supported(t)) { std::printf("FAIL %s not supported\n", names[ti]); ++fails; continue; }
        const Shape shapes[] = {{2816, 704}, {2048, 512}, {256, 3}, {t == 39 ? 704 : 768, 64}};
        for (const Shape s : shapes) {
            const int nb = s.n_in / be;
            const size_t wb = k::native_mmvq_weight_bytes(t, s.n_in, s.n_out);
            ++checks;
            if (wb != (size_t) s.n_out * nb * bb) { std::printf("FAIL %s bytes %zu\n", names[ti], wb); ++fails; continue; }
            std::vector<uint8_t> w(wb);
            for (size_t o = 0; o < wb; o += bb) random_block(t, rng, w.data() + o);
            std::vector<float> wf((size_t) s.n_out * s.n_in);
            for (int r = 0; r < s.n_out; ++r)
                for (int b = 0; b < nb; ++b) dequant(t, w.data() + ((size_t) r * nb + b) * bb, wf.data() + (size_t) r * s.n_in + b * be);
            if (s.n_in % 256 == 0 && (size_t) s.n_out * s.n_in % 256 == 0) {
                // the FP32 / FP16 dequantizers (iq_dequant_f32 / _f16: the Qwen4 engine's prompt and embedding paths)
                void* dw; float* dd; uint16_t* dh;
                CK(cudaMalloc(&dw, wb)); CK(cudaMalloc(&dd, wf.size() * 4)); CK(cudaMalloc(&dh, wf.size() * 2));
                CK(cudaMemcpy(dw, w.data(), wb, cudaMemcpyHostToDevice));
                k::iq_dequant_f32(t, dw, (int64_t) wf.size(), dd, nullptr);
                k::iq_dequant_f16(t, dw, (int64_t) wf.size(), dh, nullptr);
                CK(cudaDeviceSynchronize());
                std::vector<float> got(wf.size());
                std::vector<uint16_t> goth(wf.size());
                CK(cudaMemcpy(got.data(), dd, got.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(goth.data(), dh, goth.size() * 2, cudaMemcpyDeviceToHost));
                double e32 = 0, e16 = 0;
                for (size_t i = 0; i < wf.size(); ++i) {
                    e32 = std::fmax(e32, std::fabs(got[i] - wf[i]) / (std::fabs(wf[i]) + 1e-6));
                    e16 = std::fmax(e16, std::fabs(h2f(goth[i]) - wf[i]) / (std::fabs(wf[i]) + 1e-4));
                }
                const bool ok = e32 < 1e-5 && e16 < 2e-3;
                ++checks;
                if (!ok) ++fails;
                std::printf("%s %-5s dequant %4d x %4d: FP32 rel err %.1e, FP16 %.1e\n", ok ? "ok  " : "FAIL", names[ti], s.n_out,
                            s.n_in, e32, e16);
                cudaFree(dw); cudaFree(dd); cudaFree(dh);
            }
            for (int ncols : {1, 2, 5, 8}) {
                std::vector<float> x((size_t) s.n_in * ncols);
                for (auto& v : x) v = nd(rng) + 0.2f;
                void *dw, *dq; float *dx, *dy, *dy1;
                const size_t qb = k::native_q8_1_bytes(s.n_in, ncols), qb1 = k::native_q8_1_bytes(s.n_in, 1);
                CK(cudaMalloc(&dw, wb)); CK(cudaMalloc(&dq, qb));
                CK(cudaMalloc(&dx, x.size() * 4));
                CK(cudaMalloc(&dy, (size_t) s.n_out * ncols * 4)); CK(cudaMalloc(&dy1, (size_t) s.n_out * ncols * 4));
                CK(cudaMemcpy(dw, w.data(), wb, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
                cudaStream_t st; CK(cudaStreamCreate(&st));
                k::native_quantize_q8_1(dx, dq, s.n_in, ncols, st);
                k::native_mmvq(t, dw, dq, dy, s.n_in, s.n_out, ncols, st);
                // one column at a time: the same values (a batch must not change a column)
                void* dq1; CK(cudaMalloc(&dq1, qb1));
                for (int c = 0; c < ncols; ++c) {
                    k::native_quantize_q8_1(dx + (size_t) c * s.n_in, dq1, s.n_in, 1, st);
                    k::native_mmvq(t, dw, dq1, dy1 + (size_t) c * s.n_out, s.n_in, s.n_out, 1, st);
                }
                CK(cudaStreamSynchronize(st));
                CK(cudaGetLastError());
                std::vector<float> y((size_t) s.n_out * ncols), y1(y.size());
                CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost));
                double worst = 0;
                for (int c = 0; c < ncols; ++c)
                    for (int r = 0; r < s.n_out; ++r) {
                        double ref = 0, mag = 0;
                        for (int i = 0; i < s.n_in; ++i) {
                            const double p = (double) wf[(size_t) r * s.n_in + i] * x[(size_t) c * s.n_in + i];
                            ref += p;
                            mag += std::fabs(p);
                        }
                        worst = std::fmax(worst, std::fabs(y[(size_t) c * s.n_out + r] - ref) / (mag + 1e-30));
                    }
                double batch = 0;
                for (size_t i = 0; i < y.size(); ++i) batch = std::fmax(batch, std::fabs(y[i] - y1[i]) / (std::fabs(y1[i]) + 1e-3));
                const bool ok = worst < 2e-2 && batch < 1e-4;
                ++checks;
                if (!ok) ++fails;
                std::printf("%s %-5s n_in %4d n_out %4d ncols %d: rel err %.2e, batch vs one column %.1e\n", ok ? "ok  " : "FAIL",
                            names[ti], s.n_in, s.n_out, ncols, worst, batch);
                cudaFree(dw); cudaFree(dq); cudaFree(dq1); cudaFree(dx); cudaFree(dy); cudaFree(dy1);
                cudaStreamDestroy(st);
            }
        }
    }
    std::printf("%d checks, %d failed\n", checks, fails);
    return fails ? 1 : 0;
}
