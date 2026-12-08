// src/kernels/langfix_parity.cpp - the language correction's CUDA kernels (src/kernels/cuda/langfix.cu) against the
// host reference (include/strata/kernels/langfix.hpp), element by element.
//
//     langfix_parity [rows] [scale]       (exit 77: no GPU, skipped)
//
// A synthetic file (30 languages, n_embd 2048, a 5,000-token vocabulary with a range of penalties) is written to the
// temp folder, unless LANGFIX_FILE names a real one (the published langfix.bin: the whole 248,320-token vocabulary).
// `scale` spreads the rows from flat to peaked, so they fall below, inside and above the gate's ramp (default 40);
// the rows' logits start at random values, and the corrected ones must agree within 1e-4 (relative).
#include "strata/kernels/langfix.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using strata::kernels::LangfixTables;

static std::string synthetic(std::mt19937& rng) {
    const int K = 30, N = 2048, V = 5000;
    const std::string dir = std::getenv("TMPDIR") ? std::getenv("TMPDIR") : (std::getenv("TEMP") ? std::getenv("TEMP") : "/tmp");
    const std::string path = dir + "/langfix_parity.bin";
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return std::string();
    auto u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, f); };
    auto f32 = [&](float v) { std::fwrite(&v, 4, 1, f); };
    std::fwrite("LFX1", 1, 4, f);
    u32(2); u32(K); u32(N); u32(V); f32(1.0f); u32(K * 16); u32(0);
    f32(0.9f); f32(0.99f); f32(0.1f); u32(0);
    for (int k = 0; k < K; ++k) {
        char name[16] = {0};
        std::snprintf(name, sizeof name, "l%d", k);
        std::fwrite(name, 1, 16, f);
    }
    std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt((float) N));
    for (int i = 0; i < K * N; ++i) f32(nd(rng));
    std::uniform_real_distribution<float> ub(-0.5f, 0.5f);
    for (int k = 0; k < K; ++k) f32(ub(rng));
    // A: mostly 0 (a script every language uses), else a penalty in [-5, 0); some tokens penalised by every language
    std::uniform_int_distribution<int> kind(0, 9);
    std::uniform_real_distribution<float> pen(-5.0f, -0.01f);
    for (int v = 0; v < V; ++v) {
        const int c = kind(rng);
        for (int k = 0; k < K; ++k) f32(c < 5 ? 0.0f : c < 8 ? (kind(rng) < 5 ? 0.0f : pen(rng)) : pen(rng));
    }
    std::fclose(f);
    return path;
}

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("langfix_parity: no GPU - skipped\n");
        return 77;
    }
    const int T = argc > 1 ? std::atoi(argv[1]) : 24;
    const float scale = argc > 2 ? (float) std::atof(argv[2]) : 40.0f;
    std::mt19937 rng(1234);
    std::string path = std::getenv("LANGFIX_FILE") ? std::getenv("LANGFIX_FILE") : synthetic(rng);
    if (path.empty()) { std::fprintf(stderr, "langfix_parity: cannot write the synthetic file\n"); return 1; }
#ifdef _WIN32
    _putenv_s("MANTISSA_LANGFIX", path.c_str());
#else
    setenv("MANTISSA_LANGFIX", path.c_str(), 1);
#endif
    LangfixTables t;
    std::string err;
    if (!strata::kernels::langfix_read(path, t, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const int64_t N = t.N, V = t.V + 7;   // a head wider than the file: the extra columns stay as they are
    if (!strata::kernels::langfix_prepare(N, V, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }

    // rows h: a random direction times a scale that grows with the row, so the probe goes from unsure to sure
    std::vector<float> h((size_t) T * N), logits((size_t) T * V);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int r = 0; r < T; ++r)
        for (int64_t i = 0; i < N; ++i) h[(size_t) r * N + i] = nd(rng) * scale * (float) (r + 1) / (float) T;
    for (float& x : logits) x = nd(rng) * 4.0f;
    std::vector<float> want = logits;
    strata::kernels::langfix_reference(t, h.data(), want.data(), T, V);

    float *dh = nullptr, *dl = nullptr, *ds = nullptr;
    if (cudaMalloc(&dh, h.size() * 4) != cudaSuccess || cudaMalloc(&dl, logits.size() * 4) != cudaSuccess ||
        cudaMalloc(&ds, (size_t) strata::kernels::langfix_scratch_floats(T) * 4) != cudaSuccess) {
        std::fprintf(stderr, "langfix_parity: cudaMalloc failed\n");
        return 1;
    }
    cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dl, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
    strata::kernels::langfix_apply(dh, dl, T, N, V, ds, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::fprintf(stderr, "langfix_parity: the kernels failed\n"); return 1; }
    std::vector<float> got(logits.size());
    cudaMemcpy(got.data(), dl, got.size() * 4, cudaMemcpyDeviceToHost);

    // the rows' gate as the reference sees it (how many fall in each part of the ramp)
    int below = 0, ramp = 0, above = 0;
    std::vector<float> gp((size_t) t.K), q((size_t) t.K);
    for (int r = 0; r < T; ++r) {
        strata::kernels::langfix_probe_row(t, h.data() + (size_t) r * N, gp.data(), q.data());
        float w = 0.0f;
        for (float x : q) w = std::max(w, x);
        if (!t.gated() || w == 0.0f) ++above; else if (w >= 1.0f) ++below; else ++ramp;
    }
    double worst = 0.0;
    int64_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs((double) got[i] - want[i]) / (1.0 + std::fabs((double) want[i]));
        worst = std::max(worst, d);
        bad += d > 1e-4;
    }
    std::printf("langfix_parity: %d rows (gate 0: %d, on the ramp: %d, 1: %d), %d languages, vocabulary %d (+7 past it): "
                "max rel. error %.2e, %lld over 1e-4\n", T, below, ramp, above, t.K, t.V, worst, (long long) bad);
    cudaFree(dh); cudaFree(dl); cudaFree(ds);
    return bad == 0 ? 0 : 1;
}
