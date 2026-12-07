// src/kernels/dense_tc_parity.cpp - dense_tc against native_mmvq (GPU, synthetic, no model).
//
// dense_tc adds the same block terms as native_mmvq in another order, so the two agree to a float rounding (and native_mmvq's
// Q4_K / Q5_K take the code sums as the q8_1 block's fp16 s, dense_tc as exact integers), not in bits: every output must be within 5e-3 of the matrix's rms output from native_mmvq's.  And a column's value must not
// depend on the window it rides in: column c of an 8-column call, of a 12-column one (two tiles) and of a 1-column
// call must be the same bits.  Every format dense_tc takes, on shapes that take each of its layouts (one tile a block,
// whole tiles, 512-value chunks).  Exits 77 (skipped) without a GPU of compute capability 9.0 or newer.
#include "strata/kernels/dense_tc.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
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

int sb_bytes(int t) {   // a 256-value super-block's bytes
    return t == 8 ? 272 : t == 12 ? 144 : t == 13 ? 176 : t == 14 ? 210 : t == 11 ? 110 : t == 21 ? 110 : 136;
}

cudaStream_t g_st = nullptr;   // (native_mmvq refuses the null stream)

int run(int type, int n_in, int n_out, int seed) {
    if (!strata::kernels::dense_tc_supported(type, n_in, n_out, (const void*) 256)) {
        std::printf("  type %2d %5d x %5d: not taken\n", type, n_out, n_in);
        return 0;
    }
    std::mt19937 rng((unsigned) seed);
    const size_t row_bytes = (size_t) (n_in / 256) * sb_bytes(type);
    std::vector<uint8_t> hw(row_bytes * n_out);
    for (auto& b : hw) b = (uint8_t) rng();
    finite_halves(hw);
    const int NC = 12;
    const size_t xrow = (size_t) (n_in / 32) * 36;
    std::vector<uint8_t> hx(xrow * NC);
    for (auto& b : hx) b = (uint8_t) rng();
    for (size_t i = 0; i < hx.size(); i += 36) {   // each block: d a small finite half, s = d * the codes' sum, qs random
        const uint16_t d = (uint16_t) (0x1c00 + (rng() & 0x3FF));
        int sum = 0;
        for (int k = 0; k < 32; ++k) sum += (int8_t) hx[i + 4 + k];
        const __half hs = __float2half(__half2float(*reinterpret_cast<const __half*>(&d)) * (float) sum);
        std::memcpy(&hx[i], &d, 2);
        std::memcpy(&hx[i + 2], &hs, 2);
    }
    uint8_t *dw = nullptr, *dx = nullptr;
    float *yr = nullptr, *y8 = nullptr, *y12 = nullptr, *y1 = nullptr;
    CK(cudaMalloc(&dw, hw.size()));
    CK(cudaMalloc(&dx, hx.size()));
    const size_t ny = (size_t) n_out * NC;
    CK(cudaMalloc(&yr, ny * 4));
    CK(cudaMalloc(&y8, ny * 4));
    CK(cudaMalloc(&y12, ny * 4));
    CK(cudaMalloc(&y1, ny * 4));
    CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), hx.size(), cudaMemcpyHostToDevice));
    strata::kernels::native_mmvq(type, dw, dx, yr, n_in, n_out, 8, g_st);
    strata::kernels::dense_tc(type, dw, dx, y8, n_in, n_out, 8, g_st);
    strata::kernels::dense_tc(type, dw, dx, y12, n_in, n_out, NC, g_st);
    for (int c = 0; c < NC; ++c)
        strata::kernels::dense_tc(type, dw, dx + (size_t) c * xrow, y1 + (size_t) c * n_out, n_in, n_out, 1, g_st);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(g_st));
    std::vector<float> r(ny), a8(ny), a12(ny), a1(ny);
    CK(cudaMemcpy(r.data(), yr, (size_t) n_out * 8 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(a8.data(), y8, (size_t) n_out * 8 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(a12.data(), y12, ny * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(a1.data(), y1, ny * 4, cudaMemcpyDeviceToHost));
    double ss = 0.0, worst = 0.0;
    bool finite = true;
    for (size_t i = 0; i < (size_t) n_out * 8; ++i) {
        ss += (double) r[i] * r[i];
        finite = finite && std::isfinite(a8[i]) && std::isfinite(r[i]);
        worst = std::max(worst, std::fabs((double) a8[i] - r[i]));
    }
    const double rms = std::sqrt(ss / ((double) n_out * 8));
    long bits = 0;
    for (size_t i = 0; i < ny; ++i) {
        if (std::memcmp(&a12[i], &a1[i], 4) != 0) ++bits;
        if (i < (size_t) n_out * 8 && std::memcmp(&a8[i], &a1[i], 4) != 0) ++bits;
    }
    const bool ok = finite && rms > 0.0 && worst <= 5e-3 * rms && bits == 0;
    std::printf("  type %2d %5d x %5d: worst %.3g of rms %.3g (%.2g), %ld values differ by window%s\n", type, n_out, n_in,
                worst, rms, rms > 0 ? worst / rms : 0.0, bits, ok ? "" : "  <-- FAIL");
    cudaFree(dw); cudaFree(dx); cudaFree(yr); cudaFree(y8); cudaFree(y12); cudaFree(y1);
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    int n = 0, major = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { std::printf("dense_tc_parity: no GPU, skipped\n"); return 77; }
    CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    if (major < 9) { std::printf("dense_tc_parity: compute capability below 9.0, skipped\n"); return 77; }
    CK(cudaStreamCreate(&g_st));
    int fails = 0, seed = 1;
    const int types[] = {8, 12, 13, 14, 23, 11, 21};
    // (n_in, n_out): few tiles (a block each), many tiles of short rows (whole tiles), long rows (512-value chunks)
    const int shapes[][2] = {{2048, 256}, {2048, 4096}, {4096, 2048}, {8192, 1024}};
    for (int t : types)
        for (const auto& s : shapes) {
            try {
                fails += run(t, s[0], s[1], seed++);
            } catch (const std::exception& e) {
                std::printf("  type %2d %5d x %5d: %s  <-- FAIL\n", t, s[1], s[0], e.what());
                ++fails;
            }
            std::fflush(stdout);
        }
    std::printf(fails == 0 ? "dense_tc_parity: OK\n" : "dense_tc_parity: %d FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}
