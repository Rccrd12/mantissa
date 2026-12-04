// src/kernels/cpu/native_down_multi_test.cpp - the native pool's contiguous-blob expert rows for a window of tokens
// against ggml-cpu's single-token dot, bit for bit, at Qwen4 35B-A3B's expert sizes (2048 x 512) in the K-quant
// formats of its GGUFs (Q4_K gate/up; Q4_K, Q5_K and Q6_K down).  native_down_rows takes the exact multi-token rows
// where this CPU has them and ggml's dot otherwise: both must equal the token-at-a-time dot.  Synthetic, CPU only.
#include "strata/kernels/cpu/native_expert.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int fails = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "native_down_multi_test: %s\n", what.c_str());
        ++fails;
    }
}

int main() {
    namespace cpu = strata::kernels::cpu;
    ggml_cpu_init();
    const int64_t H = 2048, FF = 512;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.02f), na(0.0f, 1.0f);
    for (const ggml_type dt : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(GGML_TYPE_Q4_K, dt, H, FF, f, err)) {
            check(false, "native_fmt " + std::string(ggml_type_name(dt)) + ": " + err);
            continue;
        }
        std::vector<uint8_t> blob(f.bytes);
        std::vector<float> w((size_t) H * FF);
        for (auto& v : w) v = nd(rng);
        ggml_quantize_chunk(GGML_TYPE_Q4_K, w.data(), blob.data(), 0, FF, H, nullptr);
        for (auto& v : w) v = nd(rng);
        ggml_quantize_chunk(GGML_TYPE_Q4_K, w.data(), blob.data() + f.up_off, 0, FF, H, nullptr);
        for (auto& v : w) v = nd(rng);
        ggml_quantize_chunk(dt, w.data(), blob.data() + f.down_off, 0, H, FF, nullptr);
        for (const int nt : {1, 2, 3, 4}) {
            std::vector<std::vector<uint8_t>> aq((size_t) nt, std::vector<uint8_t>(f.act_bytes)),
                hq((size_t) nt, std::vector<uint8_t>(f.h_bytes));
            std::vector<std::vector<float>> h((size_t) nt, std::vector<float>((size_t) FF)),
                h1((size_t) nt, std::vector<float>((size_t) FF)), o((size_t) nt, std::vector<float>((size_t) H)),
                o1((size_t) nt, std::vector<float>((size_t) H));
            std::vector<const void*> act((size_t) nt), hp((size_t) nt);
            std::vector<float*> hptr((size_t) nt), optr((size_t) nt);
            for (int t = 0; t < nt; ++t) {
                std::vector<float> x((size_t) H);
                for (auto& v : x) v = na(rng);
                cpu::native_quant_act(f, x.data(), aq[(size_t) t].data());
                act[(size_t) t] = aq[(size_t) t].data();
                hptr[(size_t) t] = h[(size_t) t].data();
            }
            // gate/up for the window (in two row ranges, as the pool's tasks split them), then each token alone
            cpu::native_gu_rows(f, blob.data(), act.data(), nt, hptr.data(), 0, 200);
            cpu::native_gu_rows(f, blob.data(), act.data(), nt, hptr.data(), 200, (int) FF);
            for (int t = 0; t < nt; ++t) {
                float* one[] = {h1[(size_t) t].data()};
                const void* a1[] = {act[(size_t) t]};
                cpu::native_gu_rows(f, blob.data(), a1, 1, one, 0, (int) FF);
            }
            for (int t = 0; t < nt; ++t) {
                // (the multi-token gate/up rows are ggml's dot to float rounding, not to the bit: the down check
                //  below quantizes the window's own h, so it compares like with like)
                double md = 0;
                for (int64_t r = 0; r < FF; ++r) md = std::fmax(md, std::fabs(h[(size_t) t][r] - h1[(size_t) t][r]));
                check(md < 1e-4, std::string("gate/up ") + std::to_string(nt) + " tokens, token " + std::to_string(t) +
                                     ": max |diff| " + std::to_string(md));
                cpu::native_quant_h(f, h[(size_t) t].data(), hq[(size_t) t].data());
                hp[(size_t) t] = hq[(size_t) t].data();
                optr[(size_t) t] = o[(size_t) t].data();
            }
            cpu::native_down_rows(f, blob.data(), hp.data(), nt, optr.data(), 0, 777);
            cpu::native_down_rows(f, blob.data(), hp.data(), nt, optr.data(), 777, (int) H);
            const ggml_vec_dot_t dot = ggml_get_type_traits_cpu(dt)->vec_dot;
            for (int t = 0; t < nt; ++t)
                for (int64_t r = 0; r < H; ++r) {
                    float s = 0.f;
                    dot((int) FF, &s, 0, blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[(size_t) t], 0, 1);
                    o1[(size_t) t][r] = s;
                }
            for (int t = 0; t < nt; ++t)
                check(std::memcmp(o[(size_t) t].data(), o1[(size_t) t].data(), (size_t) H * sizeof(float)) == 0,
                      std::string("down ") + ggml_type_name(dt) + ", " + std::to_string(nt) + " tokens, token " +
                          std::to_string(t) + ": differs from ggml-cpu's dot");
        }
    }
    if (fails) return 1;
    std::puts("native_down_multi_test: ok");
    return 0;
}
