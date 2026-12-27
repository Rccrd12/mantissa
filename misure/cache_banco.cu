// cache_banco.cu - what the card's L2 is worth to the engine's own kernels: each one with its weights in VRAM, then with the
// same weights read into the L2 just before by a kernel that only reads.  Synthetic weights in the sizes of Qwen4 35B A3B
// Gyro-M-fast, no model.  One JSON line a case.
//     cache_banco [--layers 24] [--reps 20]
#include "strata/kernels/dense_tc.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/read_ahead.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); \
    std::exit(1); } } while (0)

cudaStream_t s;
std::mt19937 rng(7);

uint8_t* weights(size_t bytes) {   // random codes, every half a small finite scale
    std::vector<uint8_t> h(1 << 20);
    for (auto& b : h) b = (uint8_t) rng();
    for (size_t i = 1; i < h.size(); i += 2) h[i] = (uint8_t) ((h[i] & 0x83) | ((((h[i] >> 2) & 31) % 6 + 1) << 2));
    uint8_t* d = nullptr;
    CK(cudaMalloc(&d, bytes));
    for (size_t o = 0; o < bytes; o += h.size()) CK(cudaMemcpy(d + o, h.data(), std::min(h.size(), bytes - o), cudaMemcpyHostToDevice));
    return d;
}

float* floats(size_t n) {
    std::vector<float> h(n);
    for (auto& v : h) v = (float) ((int) (rng() % 2001) - 1000) * 1e-3f;
    float* d = nullptr;
    CK(cudaMalloc(&d, n * 4));
    CK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
    return d;
}

struct Clocked { cudaEvent_t a, b; };

double us(const std::vector<Clocked>& c, size_t skip) {
    std::vector<double> v;
    for (size_t i = skip; i < c.size(); ++i) { float ms = 0; CK(cudaEventElapsedTime(&ms, c[i].a, c[i].b)); v.push_back(ms * 1e3); }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/// `run(l)` reads the matrix of layer l: timed with the matrix cold, then read into the L2 just before with `between` bytes
/// of other weights read in the middle.
__global__ void spin_kernel(unsigned long long ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        __nanosleep(100);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < ns);
}

void one(const char* name, int T, uint8_t* w, size_t bytes, int layers, int reps, uint8_t* other, size_t other_bytes,
         const std::function<void(int)>& run) {
    const size_t stride = (bytes + 255) & ~(size_t) 255;
    std::string line;
    for (const int between : {-1, 0, 8, 16, 24}) {          // MB (-1: cold)
        std::vector<Clocked> c((size_t) layers * reps);
        for (auto& e : c) { CK(cudaEventCreate(&e.a)); CK(cudaEventCreate(&e.b)); }
        size_t at = 0;
        for (int r = 0; r < reps; ++r)
            for (int l = 0; l < layers; ++l) {
                const size_t n = (size_t) std::max(between, 0) << 20, junk = between < 0 ? bytes : n;
                if (between >= 0) strata::kernels::read_ahead(w + stride * l, bytes, s);
                if (junk > 0) {
                    if (at + junk > other_bytes) at = 0;
                    strata::kernels::read_ahead(other + at, junk, s);
                    at += junk;
                }
                Clocked& e = c[(size_t) r * layers + l];
                CK(cudaEventRecord(e.a, s));
                run(l);
                CK(cudaEventRecord(e.b, s));
            }
        CK(cudaStreamSynchronize(s));
        char b[96];
        std::snprintf(b, sizeof b, ", \"%s\": %.1f", between < 0 ? "vram_us" : ("l2_dopo_" + std::to_string(between) + "MB_us").c_str(), us(c, layers));
        line += b;
        for (auto& e : c) { cudaEventDestroy(e.a); cudaEventDestroy(e.b); }
    }
    for (const int wait : {0, 20, 60}) {   // cold, asked for by one bulk prefetch, then so many us in which the card does nothing
        std::vector<Clocked> c((size_t) layers * reps);
        for (auto& e : c) { CK(cudaEventCreate(&e.a)); CK(cudaEventCreate(&e.b)); }
        size_t at = 0;
        const size_t junk = (size_t) 40 << 20;             // (more than the L2)
        for (int r = 0; r < reps; ++r)
            for (int l = 0; l < layers; ++l) {
                if (at + junk > other_bytes) at = 0;
                strata::kernels::read_ahead(other + at, junk, s);
                at += junk;
                CK(cudaStreamSynchronize(s));
                strata::kernels::Prefetch a;
                a.add(w + stride * l, bytes);
                strata::kernels::prefetch_l2(a, s);
                if (wait > 0) spin_kernel<<<1, 32, 0, s>>>((unsigned long long) wait * 1000);
                Clocked& e = c[(size_t) r * layers + l];
                CK(cudaEventRecord(e.a, s));
                run(l);
                CK(cudaEventRecord(e.b, s));
            }
        CK(cudaStreamSynchronize(s));
        char b[96];
        std::snprintf(b, sizeof b, ", \"chiesti_%dus_prima\": %.1f", wait, us(c, layers));
        line += b;
        for (auto& e : c) { cudaEventDestroy(e.a); cudaEventDestroy(e.b); }
    }
    std::printf("{\"kernel\": \"%s\", \"parole\": %d, \"MB\": %.2f%s}\n", name, T, bytes / 1e6, line.c_str());
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    int layers = 24, reps = 20;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--layers")) layers = std::atoi(argv[i + 1]);
        if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[i + 1]);
    }
    CK(cudaStreamCreate(&s));
    strata::kernels::pdl::wanted();
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    int l2 = 0;
    CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
    std::printf("{\"gpu\": \"%s\", \"sm\": %d, \"l2_MB\": %.1f}\n", p.name, p.multiProcessorCount, l2 / 1048576.0);
    const size_t other_bytes = (size_t) 512 << 20;
    uint8_t* other = weights(other_bytes);
    {   // the reader alone: how fast it goes, from VRAM and from the L2
        for (const size_t mb : {2, 11, 256}) {
            const size_t n = mb << 20;
            float cold = 0, warm = 0;
            cudaEvent_t a, b, c;
            CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); CK(cudaEventCreate(&c));
            for (int r = 0; r < 5; ++r) {
                strata::kernels::read_ahead(other + ((size_t) 300 << 20), (size_t) 128 << 20, s);
                CK(cudaEventRecord(a, s));
                strata::kernels::read_ahead(other, n, s);
                CK(cudaEventRecord(b, s));
                strata::kernels::read_ahead(other, n, s);
                CK(cudaEventRecord(c, s));
                CK(cudaStreamSynchronize(s));
                float x = 0, y = 0;
                CK(cudaEventElapsedTime(&x, a, b)); CK(cudaEventElapsedTime(&y, b, c));
                cold = r == 0 ? x : std::min(cold, x); warm = r == 0 ? y : std::min(warm, y);
            }
            std::printf("{\"kernel\": \"sola lettura\", \"MB\": %zu, \"vram_GBs\": %.0f, \"l2_GBs\": %.0f}\n", mb, n / 1e6 / cold, n / 1e6 / warm);
        }
    }
    struct Dense { const char* name; int type, n_in, n_out, sb; };
    uint8_t* x = weights((size_t) 8 * (8192 / 32) * 36);
    float* y = nullptr;
    CK(cudaMalloc(&y, (size_t) 8 * 8192 * 4));
    for (const Dense& d : {Dense{"qkv Q5_K", 13, 2048, 8192, 176}, Dense{"gate Q4_K", 12, 2048, 4096, 144}, Dense{"out Q5_K", 13, 4096, 2048, 176}}) {
        const size_t bytes = (size_t) d.n_out * (d.n_in / 256) * d.sb, stride = (bytes + 255) & ~(size_t) 255;
        uint8_t* w = weights(stride * layers);
        for (const int T : {1, 2, 4})
            if (strata::kernels::dense_tc_supported(d.type, d.n_in, d.n_out, w))
                one(d.name, T, w, bytes, layers, reps, other, other_bytes,
                    [&](int l) { strata::kernels::dense_tc(d.type, w + stride * l, x, y, d.n_in, d.n_out, T, s); });
        cudaFree(w);
    }
    {
        const size_t bytes = (size_t) 512 * 8 * 176, stride = bytes;   // the shared expert's gate (Q5_K, 2048 x 512)
        uint8_t* w = weights(stride * layers);
        for (const int T : {1, 2, 4})
            one("esperto condiviso Q5_K", T, w, bytes, layers, reps, other, other_bytes,
                [&](int l) { strata::kernels::native_mmvq(13, w + stride * l, x, y, 2048, 512, T, s); });
        cudaFree(w);
    }
    {
        constexpr int N = 2048, LR = 256, HC = 4, D = HC * N;
        const size_t bd = (size_t) LR * (D / 32) * 34, bu = (size_t) D * (LR / 32) * 34, bi = (size_t) HC * (D / 32) * 34;
        const size_t bytes = bd + bu + bi, stride = (bytes + 255) & ~(size_t) 255;
        uint8_t* w = weights(stride * layers);
        float *R = floats((size_t) 8 * D), *wn = floats(D), *bo = floats(8 * N), *inj = floats(8 * HC);
        float *Ro, *lo, *rs, *io, *mix, *xn;
        CK(cudaMalloc(&Ro, 8 * D * 4)); CK(cudaMalloc(&lo, 8 * LR * 4)); CK(cudaMalloc(&rs, 8 * HC * 4)); CK(cudaMalloc(&io, 8 * HC * 4));
        CK(cudaMalloc(&mix, 8 * N * 4)); CK(cudaMalloc(&xn, 8 * D * 4));
        for (const int T : {1, 2, 4})
            one("lettura hc Q8_0 (norma, giu', su)", T, w, bytes, layers, reps, other, other_bytes, [&](int l) {
                strata::kernels::FusedGrArgs a[8];
                for (int t = 0; t < T; ++t) {
                    strata::kernels::FusedGrArgs& g = a[t];
                    g.R = R + (size_t) t * D; g.R_out = Ro + (size_t) t * D; g.apply = true; g.bo_prev = bo + t * N; g.inj_prev = inj + t * HC;
                    g.w_norm = wn; g.w_down = (const uint16_t*) (w + stride * l); g.w_up = (const uint16_t*) (w + stride * l + bd);
                    g.w_inject = (const uint16_t*) (w + stride * l + bd + bu);
                    g.lo = lo + t * LR; g.rs = rs + t * HC; g.inject_out = io + t * HC; g.mixed = mix + t * N;
                    g.n_embd = N; g.hc_lr = LR; g.q8 = true;
                }
                strata::kernels::fused_gr_read_multi(a, T, xn, s);
            });
    }
    return 0;
}
