// tests/q41_q51_mmvq_test.cu - the Q4_1 / Q5_1 matvec (GGML types 3 / 7) against a CPU computation.
//
// Gemma 4's experts' down projections are Q5_1 (704 inputs, no 256-element K type fits).  The CPU side reads
// back the GPU's own Q8_1 activations and does the same sum in double: d * d8 * sum(code * q8) + m * s8 per
// block, s8 being the Q8_1 block's stored sum.  A wrong nibble, a lost high bit or a doubled minimum moves the
// result by far more than the tolerance; float rounding does not.  Also: the dispatcher, the byte count, and
// against the unquantised x (loose: only the Q8_1 rounding of x apart).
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
float h2f(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return __half2float(h); }

// quantise one row the way ggml's quantize_row_q{4,5}_1_ref does: min and (max - min) / (2^bits - 1)
void quant_row(int bits, const float* x, int n, std::vector<uint8_t>& out) {
    const int nb = n / 32;
    const int bs = bits == 4 ? 20 : 24;
    const int qmax = (1 << bits) - 1;
    for (int b = 0; b < nb; ++b) {
        const float* v = x + b * 32;
        float mn = v[0], mx = v[0];
        for (int i = 1; i < 32; ++i) { mn = std::fmin(mn, v[i]); mx = std::fmax(mx, v[i]); }
        const float d = (mx - mn) / qmax, id = d ? 1.0f / d : 0.0f;
        uint8_t blk[24] = {};
        const uint16_t dh = f2h(d), mh = f2h(mn);
        std::memcpy(blk, &dh, 2);
        std::memcpy(blk + 2, &mh, 2);
        uint32_t qh = 0;
        uint8_t* qs = blk + (bits == 4 ? 4 : 8);
        for (int j = 0; j < 16; ++j) {
            int a = (int) std::lround((v[j] - mn) * id), c = (int) std::lround((v[j + 16] - mn) * id);
            a = a < 0 ? 0 : (a > qmax ? qmax : a);
            c = c < 0 ? 0 : (c > qmax ? qmax : c);
            qs[j] = (uint8_t) ((a & 0xF) | ((c & 0xF) << 4));
            qh |= (uint32_t) ((a >> 4) & 1) << j;
            qh |= (uint32_t) ((c >> 4) & 1) << (j + 16);
        }
        if (bits == 5) std::memcpy(blk + 4, &qh, 4);
        out.insert(out.end(), blk, blk + bs);
    }
}

// one block's codes, 0..2^bits-1
void codes(int bits, const uint8_t* blk, int* c) {
    const uint8_t* qs = blk + (bits == 4 ? 4 : 8);
    uint32_t qh = 0;
    if (bits == 5) std::memcpy(&qh, blk + 4, 4);
    for (int j = 0; j < 16; ++j) {
        c[j] = qs[j] & 0xF;
        c[j + 16] = qs[j] >> 4;
        if (bits == 5) { c[j] |= ((qh >> j) & 1) << 4; c[j + 16] |= ((qh >> (j + 16)) & 1) << 4; }
    }
}

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); return 2; } } while (0)

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) { std::printf("no GPU, skipped\n"); return 77; }
    int fails = 0, checks = 0;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    struct Shape { int n_in, n_out; };
    const Shape shapes[] = {{704, 2816}, {64, 3}, {2816, 704}, {32, 1}};
    for (int bits : {4, 5}) {
        const int type = bits == 4 ? 3 : 7;
        const int bs = bits == 4 ? 20 : 24;
        if (!k::native_mmvq_supported(type)) { std::printf("FAIL type %d not supported\n", type); ++fails; continue; }
        for (const Shape s : shapes) {
            const size_t wb = k::native_mmvq_weight_bytes(type, s.n_in, s.n_out);
            ++checks;
            if (wb != (size_t) s.n_out * (s.n_in / 32) * bs) { std::printf("FAIL type %d bytes %zu\n", type, wb); ++fails; continue; }
            // weights: a per-row offset so the minimum is not ~symmetric (a dropped m term must show)
            std::vector<float> wf((size_t) s.n_in * s.n_out);
            for (int r = 0; r < s.n_out; ++r) {
                const float off = 0.3f * nd(rng);
                for (int i = 0; i < s.n_in; ++i) wf[(size_t) r * s.n_in + i] = 0.05f * nd(rng) + off;
            }
            std::vector<uint8_t> w;
            for (int r = 0; r < s.n_out; ++r) quant_row(bits, wf.data() + (size_t) r * s.n_in, s.n_in, w);
            for (int ncols : {1, 2, 5, 8}) {
                std::vector<float> x((size_t) s.n_in * ncols);
                for (auto& v : x) v = nd(rng) + 0.2f;   // a nonzero mean: the m * s8 term matters
                void *dw, *dq; float *dx, *dy, *dy2;
                const size_t qb = k::native_q8_1_bytes(s.n_in, ncols);
                CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dq, qb));
                CK(cudaMalloc(&dx, x.size() * 4));
                CK(cudaMalloc(&dy, (size_t) s.n_out * ncols * 4)); CK(cudaMalloc(&dy2, (size_t) s.n_out * ncols * 4));
                CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
                cudaStream_t st; CK(cudaStreamCreate(&st));
                if (bits == 4) k::native_q4_1_f32(dw, dx, dq, dy, s.n_in, s.n_out, ncols, st);
                else k::native_q5_1_f32(dw, dx, dq, dy, s.n_in, s.n_out, ncols, st);
                k::native_mmvq(type, dw, dq, dy2, s.n_in, s.n_out, ncols, st);
                CK(cudaStreamSynchronize(st));
                CK(cudaGetLastError());
                std::vector<float> y((size_t) s.n_out * ncols), y2(y.size());
                std::vector<uint8_t> q(qb);
                CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(y2.data(), dy2, y2.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(q.data(), dq, qb, cudaMemcpyDeviceToHost));
                const int nb = s.n_in / 32;
                double worst = 0, worst_raw = 0;
                bool disp_ok = std::memcmp(y.data(), y2.data(), y.size() * 4) == 0;
                for (int c = 0; c < ncols; ++c)
                    for (int r = 0; r < s.n_out; ++r) {
                        double ref = 0, mag = 0, raw = 0, rawmag = 0;
                        for (int b = 0; b < nb; ++b) {
                            const uint8_t* blk = w.data() + ((size_t) r * nb + b) * bs;
                            const uint8_t* xb = q.data() + ((size_t) c * nb + b) * 36;
                            uint16_t u; std::memcpy(&u, blk, 2); const double d = h2f(u);
                            std::memcpy(&u, blk + 2, 2); const double m = h2f(u);
                            std::memcpy(&u, xb, 2); const double d8 = h2f(u);
                            std::memcpy(&u, xb + 2, 2); const double s8 = h2f(u);
                            int cw[32]; codes(bits, blk, cw);
                            long sumi = 0;
                            for (int i = 0; i < 32; ++i) {
                                sumi += (long) cw[i] * (int8_t) xb[4 + i];
                                const double xv = x[(size_t) c * s.n_in + b * 32 + i];
                                raw += (d * cw[i] + m) * xv;
                                rawmag += std::fabs((d * cw[i] + m) * xv);
                            }
                            ref += d * d8 * sumi + m * s8;
                            mag += std::fabs(d * d8 * sumi) + std::fabs(m * s8);
                        }
                        const double got = y[(size_t) c * s.n_out + r];
                        worst = std::fmax(worst, std::fabs(got - ref) / (mag + 1e-30));
                        worst_raw = std::fmax(worst_raw, std::fabs(got - raw) / (rawmag + 1e-30));
                    }
                // exact path: float accumulation only (~1e-6 of the magnitude); raw: Q8_1's 1/254 step on x
                const bool ok = worst < 2e-5 && worst_raw < 2e-2 && disp_ok;
                ++checks;
                if (!ok) ++fails;
                std::printf("%s Q%d_1 n_in %4d n_out %4d ncols %d: rel err %.2e (vs float x %.2e)%s\n",
                            ok ? "ok  " : "FAIL", bits, s.n_in, s.n_out, ncols, worst, worst_raw,
                            disp_ok ? "" : " dispatcher differs");
                cudaFree(dw); cudaFree(dq); cudaFree(dx); cudaFree(dy); cudaFree(dy2); cudaStreamDestroy(st);
            }
        }
    }
    std::printf("%d of %d checks passed\n", checks - fails, checks);
    return fails ? 1 : 0;
}
