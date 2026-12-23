// tests/gyro_experts_parity.cpp - Gyro's experts (Qwen4 35B-A3B's shape, rows stored rotated) on the GPU against the CPU's
// (native_expert.hpp, which tq_native_test checks against floating point): the grouped kernels of a decode window
// (native_expert_grouped) and the prompt's fused kernels (fused_experts.hpp).  Exits 77 (skipped) without a GPU.
#include "strata/artifact/hadamard.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/prefill/fused_experts.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace cpu = strata::kernels::cpu;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); std::exit(2); } } while (0)

static int fails = 0;
static void* dev(size_t bytes, const void* from = nullptr) {
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes));
    if (from != nullptr) CK(cudaMemcpy(p, from, bytes, cudaMemcpyHostToDevice));
    return p;
}

static constexpr int H = 2048, FF = 512, NE = 6, T = 8, K = 4, N = T * K;

// the parts [pair][H] of the GPU against the CPU's
static void check(const char* what, int gu, int d, const float* got, const std::vector<int>& row, const std::vector<float>& ref) {
    std::vector<float> g((size_t) N * H);
    CK(cudaMemcpy(g.data(), got, g.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int i = 0; i < N; ++i) {
        double e = 0, n = 0;
        for (int j = 0; j < H; ++j) {
            const double a = g[(size_t) row[(size_t) i] * H + j], b = ref[(size_t) i * H + j];
            e += (a - b) * (a - b);
            n += b * b;
        }
        worst = std::fmax(worst, std::sqrt(e / n));
    }
    const bool ok = worst < 1e-2;
    std::printf("%s %-24s gate/up %d down %d: worst row %.2e\n", ok ? "ok  " : "FAIL", what, gu, d, worst);
    if (!ok) ++fails;
}

static void run(int gu, int d) {
    std::mt19937 rng((unsigned) (gu * 31 + d));
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu, d, H, FF, f, err)) { std::printf("FAIL %s\n", err.c_str()); ++fails; return; }
    std::vector<uint8_t> blobs(f.bytes * NE);
    for (auto& b : blobs) b = (uint8_t) rng();
    const auto scales = [&](uint8_t* at, size_t bytes, size_t block) {
        for (size_t b = 0; b < bytes; b += block) {
            const uint16_t s = (uint16_t) (0x2000 | (rng() & 0x83FF));
            std::memcpy(at + b, &s, 2);
        }
    };
    for (int e = 0; e < NE; ++e) {
        uint8_t* b = blobs.data() + f.bytes * (size_t) e;
        scales(b, f.down_off, f.gu_row / (H / 128));
        scales(b + f.down_off, f.bytes - f.down_off, f.d_row / (FF / 128));
    }
    // (rotation_signs keeps a device copy by the signs' address, as a model's stay put: no two runs may share one)
    static std::deque<std::vector<float>> signs;
    std::vector<float>&sx = signs.emplace_back(H), &sh = signs.emplace_back(FF);
    std::vector<float> x((size_t) T * H), ref((size_t) N * H);
    for (auto& s : sx) s = rng() & 1 ? 1.0f : -1.0f;
    for (auto& s : sh) s = rng() & 1 ? 1.0f : -1.0f;
    std::normal_distribution<float> nd;
    for (auto& v : x) v = nd(rng);
    f.gu_signs = sx.data();
    f.d_signs = sh.data();
    std::vector<int32_t> ids(N);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < K; ++j) ids[(size_t) (t * K + j)] = j == 0 ? 0 : 1 + (t + j) % (NE - 1);   // (expert 0: every token)
    std::vector<uint8_t> xq(f.act_bytes), hq(f.h_bytes);
    std::vector<float> h(FF);
    for (int i = 0; i < N; ++i) {
        const uint8_t* b = blobs.data() + f.bytes * (size_t) ids[(size_t) i];
        cpu::native_quant_act(f, x.data() + (size_t) (i / K) * H, xq.data());
        const void* a = xq.data();
        float* o = h.data();
        cpu::native_gu_rows(f, b, &a, 1, &o, 0, FF);
        cpu::native_quant_h(f, h.data(), hq.data());
        a = hq.data();
        o = ref.data() + (size_t) i * H;
        cpu::native_down_rows(f, b, &a, 1, &o, 0, H);
    }
    auto* db = (uint8_t*) dev(blobs.size(), blobs.data());
    auto* dx = (float*) dev(x.size() * 4, x.data());
    std::vector<int> row(N);

    // a decode window: groups by expert, each entry its token's row in and its pair's row out
    std::vector<unsigned long long> ptr;
    std::vector<int32_t> start, dst, tok;
    for (int e = 0; e < NE; ++e) {
        ptr.push_back((unsigned long long) (uintptr_t) (db + f.bytes * (size_t) e));
        start.push_back((int32_t) dst.size());
        for (int i = 0; i < N; ++i)
            if (ids[(size_t) i] == e) { dst.push_back(i); tok.push_back(i / K); }
    }
    start.push_back(N);
    const int32_t ng = NE;
    void *dp = dev(ptr.size() * 8, ptr.data()), *ds = dev(start.size() * 4, start.data()), *dn = dev(4, &ng);
    void *dd = dev(N * 4, dst.data()), *dt = dev(N * 4, tok.data());
    void *dq = dev((size_t) T * H / 32 * 36), *scr = dev(k::native_expert_scratch_bytes(N, FF)), *out = dev((size_t) N * H * 4);
    k::rotate_quantize_q8_1_rows(dx, k::rotation_signs(f.gu_signs, H), T, H, dq, nullptr);
    k::NativeExpertLayout L = k::native_expert_layout(gu, d, H, FF);
    L.h_signs = k::rotation_signs(f.d_signs, FF);
    for (int i = 0; i < N; ++i) row[(size_t) i] = i;
    if (!k::native_expert_grouped(L, (const unsigned long long*) dp, (const int32_t*) ds, (const int32_t*) dn, (const int32_t*) dd,
                                  (const int32_t*) dt, N, N, dq, scr, (float*) out, nullptr)) ++fails;
    CK(cudaDeviceSynchronize());
    check("a window's groups", gu, d, (const float*) out, row, ref);

    // a prompt's: the fused kernels, where this card has them for these types
    if (mfused::covers(H, FF, gu, d)) {
        void *xa = dev(mfused::act_bytes(T, H)), *ha = dev(mfused::act_bytes(N, FF)), *tab = dev(mfused::group_bytes(N, NE));
        auto *di = (int32_t*) dev(N * 4, ids.data()), *slot = (int32_t*) dev(N * 4), *src = (int32_t*) dev(N * 4);
        k::rotate128(dx, k::rotation_signs(f.gu_signs, H), H, T, nullptr);
        mfused::quantize_act(dx, T, H, xa, nullptr);
        mfused::group(di, N, K, NE, tab, slot, src, nullptr);
        mfused::Batch b;
        b.e1 = NE;
        for (int e = 0; e < NE; ++e) b.blob[e] = db + f.bytes * (size_t) e;
        const mfused::Geom g{gu, d, f.gu_row, f.d_row, f.up_off, f.down_off};
        mfused::rotate_down(k::rotation_signs(f.d_signs, FF));
        mfused::experts(b, g, NE, N, tab, xa, src, ha, (float*) out, nullptr);
        mfused::rotate_down(nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<int32_t> s(N);
        CK(cudaMemcpy(s.data(), slot, N * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; ++i) row[(size_t) i] = s[(size_t) i];
        check("the prompt's fused kernels", gu, d, (const float*) out, row, ref);
        for (void* p : {xa, ha, tab, (void*) di, (void*) slot, (void*) src}) cudaFree(p);
    } else {
        std::printf("     the prompt's fused kernels gate/up %d down %d: not on this card\n", gu, d);
    }
    for (void* p : {(void*) db, (void*) dx, dp, ds, dn, dd, dt, dq, scr, out}) cudaFree(p);
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no GPU, skipped\n"); return 77; }
#if defined(_WIN32)
    _putenv_s("MANTISSA_PF_FUSED_TQ", "1");
#else
    setenv("MANTISSA_PF_FUSED_TQ", "1", 1);
#endif
    run(144, 144);   // Gyro-M
    run(145, 146);   // Gyro-S
    run(148, 149);   // Gyro-L
    run(150, 147);
    std::printf("gyro_experts_parity: %d failures\n", fails);
    return fails ? 1 : 0;
}
