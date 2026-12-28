// src/kernels/fused_gr_bench.cpp - the multi-token hyper-connection read's kernels, timed on this card.
//
// For each window size T = 1..8 it times the read with every choice of FusedGrChoice, checks that
// each choice writes the same bits as the kernels of before (all of them 0), and prints the fastest choice a window
// size, as fused_gr.cu's g_choice holds them.
// The weights are Qwen4 35B-A3B's shape (n_embd 2048, hc_lr 256) in the GGUF's Q8_0, and each call of a timed run
// reads another copy of them, more than the L2 holds, as a decode window reads 80 layers' weights from VRAM.
//   fused_gr_bench [--bf16 | --up-q6] [--reps N]      (--up-q6: the up weights in Q6_K, as UD-IQ4_XS and UD-IQ3_S have them)
// Needs a CUDA GPU: exit 77 (SKIPPED) without one.
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/q6k_rows.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace strata::kernels;
constexpr int HC = 4, N = 2048, LR = 256, D = HC * N, T8 = kFusedGrMaxT;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_bench: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// random Q8_0 blocks (an fp16 scale, then 32 int8) or bf16 values, `n` weights
std::vector<uint8_t> weights(size_t n, bool bf16, std::mt19937& rng, float scale) {
    std::uniform_int_distribution<int> q(-127, 127);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<uint8_t> out;
    if (bf16) {
        out.resize(n * 2);
        for (size_t i = 0; i < n; ++i) {
            const float v = scale * g(rng);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            const uint16_t h = (uint16_t) (u >> 16);
            std::memcpy(&out[i * 2], &h, 2);
        }
    } else {
        out.resize(n / 32 * 34);
        for (size_t b = 0; b < n / 32; ++b) {
            const uint16_t d = 0x2000 + (uint16_t) (rng() & 0x3ff);   // fp16 around 2^-7
            std::memcpy(&out[b * 34], &d, 2);
            for (int i = 0; i < 32; ++i) out[b * 34 + 2 + i] = (uint8_t) (int8_t) q(rng);
        }
    }
    return out;
}

// random Q6_K super-blocks in the rows of q6k_rows.hpp, `rows` rows of 256 weights
std::vector<uint8_t> weights_q6(size_t rows, std::mt19937& rng) {
    std::vector<uint8_t> blocks(rows * kQ6KBlockBytes), out(rows * kQ6KRowBytes);
    for (auto& b : blocks) b = (uint8_t) rng();
    for (size_t r = 0; r < rows; ++r) {
        const uint16_t d = 0x0400 + (uint16_t) (rng() & 0x3ff);   // fp16 around 2^-14: up to 0.25 with a scale and a code
        std::memcpy(&blocks[r * kQ6KBlockBytes + 208], &d, 2);
    }
    q6k_pad_rows(blocks.data(), (int64_t) rows, out.data());
    return out;
}

struct Set {
    uint16_t *down, *up, *inject;
};

std::string table(const int* v) {
    std::string s;
    for (int k = 0; k < T8; ++k) s += (k ? "," : "") + std::to_string(v[k]);
    return s;
}
}  // namespace

int main(int argc, char** argv) {
    bool bf16 = false, up_q6 = false;
    int reps = 40;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bf16")) bf16 = true;
        else if (!std::strcmp(argv[i], "--up-q6")) up_q6 = true;
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    if (bf16 && up_q6) {
        std::fprintf(stderr, "fused_gr_bench: --bf16 or --up-q6, not both\n");
        return 2;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("fused_gr_bench: no CUDA device - SKIPPED\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "properties");
    // enough copies of the weights to fill the L2 four times over
    const size_t per_set = (size_t) (LR + D + HC) * D / 32 * 34;
    const int nset = std::max(8, (int) (4 * (size_t) prop.l2CacheSize / per_set) + 1);
    std::printf("fused_gr_bench: %s, sm_%d%d, L2 %d MB, %s weights, %d copies of %.1f MB\n", prop.name, prop.major,
                prop.minor, prop.l2CacheSize >> 20, bf16 ? "BF16" : up_q6 ? "Q8_0 + Q6_K up" : "Q8_0", nset, per_set / 1048576.0);
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<Set> sets((size_t) nset);
    for (auto& s : sets) {
        const auto wd = weights((size_t) LR * D, bf16, rng, 0.03f), wu = up_q6 ? weights_q6((size_t) D, rng) : weights((size_t) D * LR, bf16, rng, 0.1f),
                   wi = weights((size_t) HC * D, bf16, rng, 0.02f);
        ck(cudaMalloc(&s.down, wd.size()), "down");
        ck(cudaMalloc(&s.up, wu.size()), "up");
        ck(cudaMalloc(&s.inject, wi.size()), "inject");
        ck(cudaMemcpy(s.down, wd.data(), wd.size(), cudaMemcpyHostToDevice), "down up");
        ck(cudaMemcpy(s.up, wu.data(), wu.size(), cudaMemcpyHostToDevice), "up up");
        ck(cudaMemcpy(s.inject, wi.data(), wi.size(), cudaMemcpyHostToDevice), "inject up");
    }
    std::vector<float> R((size_t) T8 * D), bo((size_t) T8 * N), inj((size_t) T8 * HC), wn((size_t) D);
    for (auto& x : R) x = g(rng);
    for (auto& x : bo) x = g(rng);
    for (auto& x : inj) x = g(rng);
    for (auto& x : wn) x = 1.0f + 0.1f * g(rng);
    auto up_f = [](const std::vector<float>& h) {
        float* p = nullptr;
        ck(cudaMalloc(&p, h.size() * 4), "malloc");
        ck(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "upload");
        return p;
    };
    float *dR = up_f(R), *dBo = up_f(bo), *dInj = up_f(inj), *dWn = up_f(wn);
    float *dRo, *dLo, *dRs, *dIo, *dMix, *dXn;
    ck(cudaMalloc(&dRo, (size_t) T8 * D * 4), "R_out");
    ck(cudaMalloc(&dLo, (size_t) T8 * LR * 4), "lo");
    ck(cudaMalloc(&dRs, (size_t) T8 * HC * 4), "rs");
    ck(cudaMalloc(&dIo, (size_t) T8 * HC * 4), "inject_out");
    ck(cudaMalloc(&dMix, (size_t) T8 * N * 4), "mixed");
    ck(cudaMalloc(&dXn, (size_t) T8 * D * 4), "xn");
    auto args = [&](int T, const Set& s, FusedGrArgs* a) {
        for (int t = 0; t < T; ++t) {
            FusedGrArgs& x = a[t];
            x = FusedGrArgs{};
            x.R = dR + (size_t) t * D; x.R_out = dRo + (size_t) t * D; x.apply = true;
            x.bo_prev = dBo + (size_t) t * N; x.inj_prev = dInj + (size_t) t * HC;
            x.w_norm = dWn; x.w_down = s.down; x.w_up = s.up; x.w_inject = s.inject; x.eps = 1e-6f;
            x.lo = dLo + (size_t) t * LR; x.rs = dRs + (size_t) t * HC; x.inject_out = dIo + (size_t) t * HC;
            x.mixed = dMix + (size_t) t * N; x.n_embd = N; x.hc_lr = LR; x.q8 = !bf16; x.up_q6 = up_q6;
        }
    };
    auto outputs = [&](int T) {
        std::vector<float> o((size_t) T * (D + LR + HC + HC + N + D));
        float* p = o.data();
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy(p, dRo, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "out"); p += (size_t) T * D;
        ck(cudaMemcpy(p, dLo, (size_t) T * LR * 4, cudaMemcpyDeviceToHost), "out"); p += (size_t) T * LR;
        ck(cudaMemcpy(p, dRs, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "out"); p += (size_t) T * HC;
        ck(cudaMemcpy(p, dIo, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "out"); p += (size_t) T * HC;
        ck(cudaMemcpy(p, dMix, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "out"); p += (size_t) T * N;
        ck(cudaMemcpy(p, dXn, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "out");
        return o;
    };
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    // one read a call, `reps` calls a graph through the copies in turn; the median of 7 launches of the graph
    auto time_read = [&](int T) {
        FusedGrArgs a[T8];
        cudaGraph_t gr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
        for (int r = 0; r < reps; ++r) {
            args(T, sets[(size_t) (r % nset)], a);
            fused_gr_read_multi(a, T, dXn, st);
        }
        ck(cudaStreamEndCapture(st, &gr), "end capture");
        cudaGraphExec_t ex;
        ck(cudaGraphInstantiate(&ex, gr, 0), "instantiate");
        ck(cudaGraphLaunch(ex, st), "warm");
        std::vector<float> ms;
        for (int i = 0; i < 7; ++i) {
            ck(cudaEventRecord(e0, st), "rec");
            ck(cudaGraphLaunch(ex, st), "launch");
            ck(cudaEventRecord(e1, st), "rec");
            ck(cudaEventSynchronize(e1), "sync");
            float x = 0.0f;
            ck(cudaEventElapsedTime(&x, e0, e1), "elapsed");
            ms.push_back(x);
        }
        cudaGraphExecDestroy(ex);
        cudaGraphDestroy(gr);
        std::sort(ms.begin(), ms.end());
        return ms[3] * 1000.0f / (float) reps;   // us a read
    };
    const FusedGrChoice saved = fused_gr_choice();
    const int downs[] = {0, 1, 2, 4}, ups[] = {0, 4, 8, 16};
    FusedGrChoice best{};
    int bad = 0;
    std::printf("\n  T | before (us) | down 0/1/2/4 rows, up 0 (before)                | up 0/4/8/16, down 0               | best: down up  us   x\n");
    float sum_before = 0.0f, sum_best = 0.0f;
    for (int T = 1; T <= T8; ++T) {
        auto run = [&](int dn, int upv, bool check, const std::vector<float>* want) {
            FusedGrChoice c{};
            for (int k = 0; k < T8; ++k) { c.down[k] = dn; c.up[k] = upv; }
            fused_gr_set_choice(c);
            if (check) {
                FusedGrArgs a[T8];
                args(T, sets[0], a);
                fused_gr_read_multi(a, T, dXn, st);
                const auto got = outputs(T);
                if (want && std::memcmp(got.data(), want->data(), got.size() * 4) != 0) {
                    std::printf("  T=%d down %d up %d: NOT the same bits as before *** FAIL ***\n", T, dn, upv);
                    ++bad;
                }
            }
            return time_read(T);
        };
        // the bits of before
        FusedGrChoice c0{};
        fused_gr_set_choice(c0);
        {
            FusedGrArgs a[T8];
            args(T, sets[0], a);
            fused_gr_read_multi(a, T, dXn, st);
        }
        const auto want = outputs(T);
        const float before = time_read(T);
        float td[4], tu[4];
        for (int i = 0; i < 4; ++i) td[i] = run(downs[i], 0, true, &want);
        for (int i = 0; i < 4; ++i) tu[i] = run(0, ups[i], true, &want);
        float bt = 1e30f;
        int bd = 0, bu = 0;
        for (int dn : downs)
            for (int upv : ups) {
                const float x = run(dn, upv, true, &want);
                if (x < bt) { bt = x; bd = dn; bu = upv; }
            }
        best.down[T - 1] = bd;
        best.up[T - 1] = bu;
        sum_before += before;
        sum_best += bt;
        std::printf("  %d | %11.2f | %6.2f %6.2f %6.2f %6.2f                   | %6.2f %6.2f %6.2f %6.2f       | %d %2d  %6.2f  %.2fx\n",
                    T, before, td[0], td[1], td[2], td[3], tu[0], tu[1], tu[2], tu[3], bd, bu, bt, before / bt);
        std::fflush(stdout);
    }
    fused_gr_set_choice(saved);
    std::printf("\n  the read, all window sizes together: %.1f us before, %.1f us with the fastest choices (%.2fx)\n",
                sum_before, sum_best, sum_before / sum_best);
    std::printf("  g_choice = {{%s}, {%s}}\n", table(best.down).c_str(), table(best.up).c_str());
    std::printf("fused_gr_bench: %s\n", bad ? "FAILED (a choice changed the bits)" : "every choice wrote the same bits");
    return bad ? 1 : 0;
}
