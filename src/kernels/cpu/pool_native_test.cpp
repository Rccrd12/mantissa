// src/kernels/cpu/pool_native_test.cpp - a native pack's CPU experts through the pool (run_split_multi_native) against
// the serial rows, bit for bit: the one-batch layer (gate/up parts, each expert's quantization by its last part, then
// its down parts) and, with MANTISSA_POOL_FUSED=0, the three phases.  Random IQ3_XXS gate/up and IQ4_XS down blobs at
// Qwen4 35B-A3B's width (2048 x 512), every batch size from 1 to 12 experts and 1 to 8 tokens each, thousands of
// layers, with workers that sleep between them (a short spin before sleep).  Synthetic, CPU only.
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

int main(int argc, char** argv) {
    const int layers = argc > 1 ? std::atoi(argv[1]) : 2000;
    const cpu::CpuFeatures feat = cpu::cpu_features();
    if (!feat.usable()) {
        std::printf("pool_native_test: CPU lacks %s - SKIPPED\n", feat.reason());
        return 77;
    }
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS, 2048, 512, f, err)) {
        std::fprintf(stderr, "pool_native_test: %s\n", err.c_str());
        return 1;
    }
    std::mt19937 rng(4321);
    const int NE = 12;
    std::vector<std::vector<uint8_t>> blobs((size_t) NE, std::vector<uint8_t>(f.bytes));
    const size_t gu_blk = ggml_type_size(GGML_TYPE_IQ3_XXS), d_blk = ggml_type_size(GGML_TYPE_IQ4_XS);
    for (auto& b : blobs) {
        for (auto& v : b) v = (uint8_t) rng();
        // every block's fp16 scale small and finite, so the outputs are ordinary numbers
        for (size_t o = 0; o < f.down_off; o += gu_blk) { const uint16_t d = (uint16_t) (0x1c00 + (rng() & 0x3ff)); std::memcpy(&b[o], &d, 2); }
        for (size_t o = f.down_off; o < f.bytes; o += d_blk) { const uint16_t d = (uint16_t) (0x1c00 + (rng() & 0x3ff)); std::memcpy(&b[o], &d, 2); }
    }
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f);
    std::vector<float> x((size_t) cpu::MAXT * f.n_embd);
    for (auto& v : x) v = ux(rng);
    std::vector<uint8_t> act((size_t) cpu::MAXT * cpu::kNativeActBytes);
    for (int t = 0; t < cpu::MAXT; ++t) cpu::native_quant_act(f, x.data() + (size_t) t * f.n_embd, act.data() + (size_t) t * cpu::kNativeActBytes);
    // the serial reference of each expert for every token count
    std::vector<float> ref((size_t) NE * cpu::MAXT * f.n_embd);
    {
        std::vector<float> ff((size_t) cpu::MAXT * f.n_ff);
        std::vector<uint8_t> hq((size_t) cpu::MAXT * cpu::kNativeHBytes);
        const void* a[cpu::MAXT];
        float* fp[cpu::MAXT];
        const void* h[cpu::MAXT];
        float* o[cpu::MAXT];
        for (int e = 0; e < NE; ++e) {
            for (int t = 0; t < cpu::MAXT; ++t) {
                a[t] = act.data() + (size_t) t * cpu::kNativeActBytes;
                fp[t] = ff.data() + (size_t) t * f.n_ff;
                h[t] = hq.data() + (size_t) t * cpu::kNativeHBytes;
                o[t] = ref.data() + ((size_t) e * cpu::MAXT + t) * f.n_embd;
            }
            cpu::native_gu_rows(f, blobs[(size_t) e].data(), a, cpu::MAXT, fp, 0, (int) f.n_ff);
            for (int t = 0; t < cpu::MAXT; ++t) cpu::native_quant_h(f, fp[t], hq.data() + (size_t) t * cpu::kNativeHBytes);
            cpu::native_down_rows(f, blobs[(size_t) e].data(), h, cpu::MAXT, o, 0, (int) f.n_embd);
        }
    }
    // the multi-token rows give each token the same bits whatever the token count: the reference above (8 tokens)
    // holds for a job of any nt over the first tokens
    cpu::ExpertPool pool(3);
    std::vector<float> out((size_t) NE * cpu::MAXT * f.n_embd);
    std::vector<cpu::ExpertJobMulti> jobs((size_t) NE);
    long long bad = 0, checked = 0;
    for (int l = 0; l < layers; ++l) {
        const int n = 1 + (int) (rng() % NE);
        std::vector<int> pick((size_t) NE);
        for (int i = 0; i < NE; ++i) pick[(size_t) i] = i;
        std::shuffle(pick.begin(), pick.end(), rng);
        for (int j = 0; j < n; ++j) {
            cpu::ExpertJobMulti& jb = jobs[(size_t) j];
            const int e = pick[(size_t) j];
            jb.blob = blobs[(size_t) e].data();
            jb.nt = 1 + (int) (rng() % cpu::MAXT);
            for (int t = 0; t < jb.nt; ++t) {
                jb.nact[t] = act.data() + (size_t) t * cpu::kNativeActBytes;
                jb.out[t] = out.data() + ((size_t) j * cpu::MAXT + t) * f.n_embd;
            }
        }
        std::memset(out.data(), 0xff, out.size() * sizeof(float));
        pool.run_split_multi_native(f, jobs.data(), n);
        for (int j = 0; j < n; ++j)
            for (int t = 0; t < jobs[(size_t) j].nt; ++t) {
                const float* got = jobs[(size_t) j].out[t];
                const float* want = ref.data() + ((size_t) pick[(size_t) j] * cpu::MAXT + t) * f.n_embd;
                ++checked;
                if (std::memcmp(got, want, (size_t) f.n_embd * sizeof(float)) != 0) {
                    if (bad < 5)
                        std::fprintf(stderr, "pool_native_test: layer %d expert %d token %d differs (%g vs %g)\n", l, j, t,
                                     (double) got[0], (double) want[0]);
                    ++bad;
                }
            }
    }
    const char* fused = std::getenv("MANTISSA_POOL_FUSED");
    std::printf("pool_native_test: %lld token rows over %d layers, %lld differ (%s)\n", checked, layers, bad,
                fused && fused[0] == '0' ? "three phases" : "one batch a layer");
    return bad == 0 ? 0 : 1;
}
