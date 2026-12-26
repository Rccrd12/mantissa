// tools/experts_iq_bench.cpp - what the matrices of an i-quant expert cost a core of each kind, with and without the GFNI
// form of their rows (src/kernels/cpu/iq_avx2.cpp), for one and two tokens.  Each time another matrix, from anywhere in
// `MB` of RAM (2048), as in the engine's CPU lane; the median of them.  Half a minute.
//
//     cl /O2 /arch:AVX2 /fp:strict /std:c++20 /EHsc /I include /I third_party/ggml /I src/kernels/cpu tools/experts_iq_bench.cpp src/kernels/cpu/iq_avx2.cpp
//     g++ -O3 -mavx2 -mfma -mf16c -ffp-contract=off -std=c++20 -Iinclude -Ithird_party/ggml -Isrc/kernels/cpu tools/experts_iq_bench.cpp src/kernels/cpu/iq_avx2.cpp
#include "strata/kernels/cpu/iq_avx2.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <utility>
#include <vector>
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif

namespace cpu = strata::kernels::cpu;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr size_t ACT = 292;   // (ggml's block_q8_K: a float scale, 256 int8, 16 int16 sums)

// a core of each class, the fastest first: (class, logical processor)
static std::vector<std::pair<int, int>> kinds() {
    std::vector<std::pair<int, int>> v;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> b(len);
    GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) b.data(), &len);
    for (DWORD o = 0; o < len;) {
        const auto* i = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (b.data() + o);
        const int cls = i->Processor.EfficiencyClass;
        unsigned long at = 0;
        _BitScanForward64(&at, i->Processor.GroupMask[0].Mask);
        // (the last of the class: not the one the system's interrupts go to)
        const auto it = std::find_if(v.begin(), v.end(), [&](const auto& c) { return c.first == cls; });
        if (it == v.end()) v.emplace_back(cls, (int) at);
        else it->second = (int) at;
        o += i->Size;
    }
    std::sort(v.rbegin(), v.rend());
#else
    v.emplace_back(0, -1);
#endif
    return v;
}

int main(int argc, char** argv) {
    const size_t bytes = (size_t) (argc > 1 ? std::atoi(argv[1]) : 2048) << 20;
    std::unique_ptr<uint8_t[]> w(new uint8_t[bytes + 4096]);
    std::mt19937_64 rng(2);
    for (size_t k = 0; k + 8 <= bytes; k += 8) { const uint64_t v = rng(); std::memcpy(&w[k], &v, 8); }
    std::vector<uint8_t> x(2 * 16 * ACT);
    for (size_t b = 0; b < x.size(); b += ACT) {
        const float d = 0.01f;
        std::memcpy(&x[b], &d, 4);
        for (int k = 0; k < 256; ++k) x[b + 4 + k] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
    }
    const bool gfni = cpu::iq256_set_gfni(1) != 0;
    std::printf("GFNI: %s\n", gfni ? "yes" : "no, or MANTISSA_GFNI=0");
    for (const auto& [cls, id] : kinds()) {
#if defined(_WIN32)
        SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << id);
#endif
        std::printf("\na core of class %d (processor %d); us a matrix of 3.1M weights\n%-8s %-13s %7s | %8s %10s %8s %8s\n", cls, id, "", "",
                    "tokens", "before", "broadcasts", "gather", "loads");
        const struct { int type, block; const char* name; } types[] = {{16, 66, "IQ2_XXS"}, {17, 74, "IQ2_XS"}, {22, 82, "IQ2_S"}, {18, 98, "IQ3_XXS"}, {21, 110, "IQ3_S"}};
        for (const auto& t : types)
            for (int nt = 1; nt <= 2; ++nt)
                for (int down = 0; down < 2; ++down) {
                    const int n = down ? 4096 : 768, rows = down ? 768 : 4096;
                    const size_t rb = (size_t) n / 256 * t.block, one = rb * rows;
                    std::vector<float> o((size_t) rows * nt);
                    const void* act[2] = {x.data(), x.data() + 16 * ACT};
                    float* out[2] = {o.data(), o.data() + (nt - 1) * rows};
                    std::printf("%-8s %-13s %7d |", t.name, down ? "4096 in" : "768 in", nt);
                    std::vector<double> took[4];
                    for (int rep = 0; rep < 60; ++rep)
                        for (int mode = 0; mode < (gfni ? 4 : 1); ++mode) {
                            const uint8_t* m = w.get() + rng() % (bytes / one) * one;
                            cpu::iq256_set_gfni(mode);
                            const double t0 = now();
                            for (int r = 0; r < rows; r += 64) cpu::iq256_rows(t.type, m, rb, n, act, nt, out, r, r + 64);
                            took[mode].push_back(now() - t0);
                        }
                    for (auto& v : took) {
                        if (v.empty()) continue;
                        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                        std::printf(" %8.0f", v[v.size() / 2] * 1e6);
                    }
                    std::printf("\n");
                    std::fflush(stdout);
                }
    }
}
