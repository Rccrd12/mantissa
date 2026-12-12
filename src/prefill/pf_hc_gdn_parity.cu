// src/prefill/pf_hc_gdn_parity.cu - the prompt path's kernels taken from Strata, against the ones they replace, on the
// card it runs on (Qwen4 35B-A3B's sizes):
//   - the GDN recurrence: the pipelined and key-head kernels against the columns kernel, the warp norm against the
//     block norm - all must be the same bits (state, FP16 output);
//   - the hyper-connection read: gr_upmix (the up GEMM and the mix in one kernel) against cuBLAS's up GEMM + gr_mix_r.
//     The same bits where cuBLAS sums K in the kernel's order; anything else is reported (elements apart, the largest
//     difference) and fails, so MANTISSA_HC_UPMIX's default is decided by this run on the card.
//
//   pf_hc_gdn_parity            the checks (exit 0: all the same bits; 1: a difference; 77: no CUDA sm_80+ card)
//   pf_hc_gdn_parity --bench    and the timings of each pair at 1,024 / 4,096 / 6,144 tokens
#include "strata/core/layout.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata;

namespace {
constexpr int64_t N = 2048, HC = 4, D = N * HC, LR = 256, S = 128, HK = 16, HV = 32, C = 2 * S * HK + S * HV;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

template <class T> T* dev(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T) + 256));
    CK(cudaMemset(p, 0, n * sizeof(T) + 256));
    return p;
}
template <class T> void up(T* d, const std::vector<T>& h) { CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
template <class T> int64_t differ(const std::vector<T>& a, const std::vector<T>& b) {
    int64_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}
double max_abs(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i]));
    return m;
}
float ms_of(cudaEvent_t a, cudaEvent_t b) {
    float t = 0;
    cudaEventElapsedTime(&t, a, b);
    return t;
}

// ---- GDN
struct GdnIn {
    float *h, *gate, *beta, *z, *gamma, *state0;
};
GdnIn gdn_inputs(int64_t T, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    std::vector<float> h((size_t) (T * C)), gate((size_t) (T * HV)), beta((size_t) (T * HV)), z((size_t) (T * HV * S)),
        gamma((size_t) S), st((size_t) (S * HV * S));
    for (int64_t t = 0; t < T; ++t) {   // q and k rows L2-normalized, as gdn_conv leaves them
        for (int64_t r = 0; r < 2 * HK; ++r) {
            float ss = 0;
            for (int64_t i = 0; i < S; ++i) ss += (h[(size_t) (t * C + r * S + i)] = nd(rng)) * h[(size_t) (t * C + r * S + i)];
            for (int64_t i = 0; i < S; ++i) h[(size_t) (t * C + r * S + i)] /= std::sqrt(ss + 1e-6f);
        }
        for (int64_t i = 2 * HK * S; i < C; ++i) h[(size_t) (t * C + i)] = nd(rng);
    }
    for (auto& v : gate) v = -0.05f - 2.0f * ud(rng);   // log of a decay in (0, 1)
    for (auto& v : beta) v = ud(rng);
    for (auto& v : z) v = nd(rng);
    for (auto& v : gamma) v = 0.5f + ud(rng);
    for (auto& v : st) v = 0.1f * nd(rng);
    GdnIn in;
    in.h = dev<float>(h.size()); up(in.h, h);
    in.gate = dev<float>(gate.size()); up(in.gate, gate);
    in.beta = dev<float>(beta.size()); up(in.beta, beta);
    in.z = dev<float>(z.size()); up(in.z, z);
    in.gamma = dev<float>(gamma.size()); up(in.gamma, gamma);
    in.state0 = dev<float>(st.size()); up(in.state0, st);
    return in;
}
struct GdnOut {
    std::vector<float> state;
    std::vector<uint16_t> y16;
};
GdnOut gdn_run(const GdnIn& in, int64_t T, int rec, int norm, float* state, float* y, uint16_t* y16, cudaStream_t cs,
               float* ms = nullptr, int reps = 1) {
    const size_t sn = (size_t) (S * HV * S);
    prefill::gdn_recurrence_force(rec, norm);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    float best = 1e30f;
    for (int i = 0; i < reps; ++i) {
        CK(cudaMemcpyAsync(state, in.state0, sn * 4, cudaMemcpyDeviceToDevice, cs));
        CK(cudaMemsetAsync(y16, 0, (size_t) (T * HV * S) * 2, cs));
        cudaEventRecord(a, cs);
        prefill::gdn_recurrence(state, in.h, in.gate, in.beta, in.z, in.gamma, 1e-6f, y, y16, T, cs);
        cudaEventRecord(b, cs);
        CK(cudaStreamSynchronize(cs));
        best = std::min(best, ms_of(a, b));
    }
    if (ms) *ms = best;
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    prefill::gdn_recurrence_force(0, 0);
    return {down(state, sn), down(y16, (size_t) (T * HV * S))};
}

// ---- the hyper-connection read
struct HcIn {
    uint16_t *lo16, *wu;
    float *R, *rs, *w;
};
HcIn hc_inputs(int64_t T, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> lo16((size_t) (T * LR)), wu((size_t) (D * LR));
    std::vector<float> R((size_t) (T * D)), rs((size_t) (T * HC)), w((size_t) D);
    for (auto& v : lo16) v = bf16_of(0.5f * nd(rng));
    for (auto& v : wu) v = bf16_of(0.06f * nd(rng));
    for (auto& v : R) v = nd(rng);
    for (auto& v : rs) v = 0.5f + 0.1f * std::fabs(nd(rng));
    for (auto& v : w) v = 1.0f + 0.1f * nd(rng);
    HcIn in;
    in.lo16 = dev<uint16_t>(lo16.size()); up(in.lo16, lo16);
    in.wu = dev<uint16_t>(wu.size()); up(in.wu, wu);
    in.R = dev<float>(R.size()); up(in.R, R);
    in.rs = dev<float>(rs.size()); up(in.rs, rs);
    in.w = dev<float>(w.size()); up(in.w, w);
    return in;
}
struct HcOut {
    std::vector<float> mixed;
    std::vector<uint16_t> bf, h;
};

int check_gdn(cudaStream_t cs, std::mt19937& rng, bool bench) {
    int fails = 0;
    for (const int64_t T : {1, 7, 8, 9, 33, 511, 2048}) {
        GdnIn in = gdn_inputs(T, rng);
        float* state = dev<float>((size_t) (S * HV * S));
        float* y = dev<float>((size_t) (T * HV * S));
        uint16_t* y16 = dev<uint16_t>((size_t) (T * HV * S));
        const GdnOut ref = gdn_run(in, T, 2, 1, state, y, y16, cs);
        struct { int rec, norm; const char* name; } arms[] = {{3, 1, "pipelined"}, {4, 1, "key heads"}, {2, 2, "warp norm"},
                                                             {4, 2, "key heads + warp norm"}, {1, 1, "a block per head"}};
        for (const auto& a : arms) {
            const GdnOut got = gdn_run(in, T, a.rec, a.norm, state, y, y16, cs);
            const int64_t ds = differ(ref.state, got.state), dy = differ(ref.y16, got.y16);
            if (ds || dy) ++fails;
            std::printf("%s gdn T=%-5lld %-22s state %lld of %zu apart, y16 %lld of %zu apart\n", ds || dy ? "FAIL" : "ok  ",
                        (long long) T, a.name, (long long) ds, ref.state.size(), (long long) dy, ref.y16.size());
        }
        cudaFree(in.h); cudaFree(in.gate); cudaFree(in.beta); cudaFree(in.z); cudaFree(in.gamma); cudaFree(in.state0);
        cudaFree(state); cudaFree(y); cudaFree(y16);
    }
    if (bench) {
        for (const int64_t T : {1024, 4096, 6144}) {
            GdnIn in = gdn_inputs(T, rng);
            float* state = dev<float>((size_t) (S * HV * S));
            float* y = dev<float>((size_t) (T * HV * S));
            uint16_t* y16 = dev<uint16_t>((size_t) (T * HV * S));
            float t_cols = 0, t_pipe = 0, t_kh = 0, t_khw = 0;
            gdn_run(in, T, 2, 1, state, y, y16, cs, &t_cols, 5);
            gdn_run(in, T, 3, 1, state, y, y16, cs, &t_pipe, 5);
            gdn_run(in, T, 4, 1, state, y, y16, cs, &t_kh, 5);
            gdn_run(in, T, 4, 2, state, y, y16, cs, &t_khw, 5);
            std::printf("bench gdn T=%lld (one layer, recurrence + norm): columns %.3f ms, pipelined %.3f, key heads %.3f, "
                        "key heads + warp norm %.3f (%.2fx)\n", (long long) T, t_cols, t_pipe, t_kh, t_khw, t_cols / t_khw);
            cudaFree(in.h); cudaFree(in.gate); cudaFree(in.beta); cudaFree(in.z); cudaFree(in.gamma); cudaFree(in.state0);
            cudaFree(state); cudaFree(y); cudaFree(y16);
        }
    }
    return fails;
}

int check_hc(cudaStream_t cs, std::mt19937& rng, bool bench) {
    int fails = 0;
    prefill::Gemm gm;
    std::string err;
    if (!gm.init(cs, 1 << 20, err)) { std::printf("FAIL: cuBLAS: %s\n", err.c_str()); return 1; }
    const int64_t Tmax = 6144;
    float* gated = dev<float>((size_t) (Tmax * D));
    float* mixed = dev<float>((size_t) (Tmax * N));
    uint16_t* bf = dev<uint16_t>((size_t) (Tmax * N));
    uint16_t* h = dev<uint16_t>((size_t) (Tmax * N));
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    auto pair = [&](const HcIn& in, int64_t T) {
        gm.bf16(in.lo16, in.wu, gated, T, D, LR);
        prefill::gr_mix_r(in.R, in.rs, in.w, gated, mixed, bf, T, cs, h);
    };
    auto fused = [&](const HcIn& in, int64_t T, bool with_f32) {
        return prefill::gr_upmix(in.lo16, in.wu, in.R, in.rs, in.w, with_f32 ? mixed : nullptr, bf, h, T, cs);
    };
    auto out = [&](int64_t T) {
        CK(cudaStreamSynchronize(cs));
        return HcOut{down(mixed, (size_t) (T * N)), down(bf, (size_t) (T * N)), down(h, (size_t) (T * N))};
    };
    auto clear = [&](int64_t T) {
        CK(cudaMemsetAsync(mixed, 0, (size_t) (T * N) * 4, cs));
        CK(cudaMemsetAsync(bf, 0, (size_t) (T * N) * 2, cs));
        CK(cudaMemsetAsync(h, 0, (size_t) (T * N) * 2, cs));
    };
    for (const int64_t T : {33, 100, 128, 129, 1000, 2048, 4096, 6144}) {
        HcIn in = hc_inputs(T, rng);
        clear(T);
        pair(in, T);
        const HcOut ref = out(T);
        clear(T);
        if (!fused(in, T, true)) { std::printf("FAIL: gr_upmix refused T=%lld (needs CUDA sm_80+)\n", (long long) T); return fails + 1; }
        const HcOut got = out(T);
        const int64_t dm = differ(ref.mixed, got.mixed), db = differ(ref.bf, got.bf), dh = differ(ref.h, got.h);
        clear(T);
        fused(in, T, false);   // without the FP32 output: the same images
        const HcOut got2 = out(T);
        const int64_t db2 = differ(ref.bf, got2.bf), dh2 = differ(ref.h, got2.h);
        const bool bad = dm || db || dh || db2 || dh2;
        if (bad) ++fails;
        std::printf("%s upmix T=%-5lld mixed %lld of %zu apart (largest %.3g), bf16 %lld, fp16 %lld; without FP32: bf16 %lld, "
                    "fp16 %lld\n", bad ? "FAIL" : "ok  ", (long long) T, (long long) dm, ref.mixed.size(),
                    max_abs(ref.mixed, got.mixed), (long long) db, (long long) dh, (long long) db2, (long long) dh2);
        if (bench && (T == 1000 || T == 4096 || T == 6144)) {
            float tp = 1e30f, tf = 1e30f, tf2 = 1e30f;
            for (int r = 0; r < 5; ++r) {
                cudaEventRecord(a, cs); pair(in, T); cudaEventRecord(b, cs); CK(cudaStreamSynchronize(cs)); tp = std::min(tp, ms_of(a, b));
                cudaEventRecord(a, cs); fused(in, T, true); cudaEventRecord(b, cs); CK(cudaStreamSynchronize(cs)); tf = std::min(tf, ms_of(a, b));
                cudaEventRecord(a, cs); fused(in, T, false); cudaEventRecord(b, cs); CK(cudaStreamSynchronize(cs)); tf2 = std::min(tf2, ms_of(a, b));
            }
            std::printf("bench upmix T=%lld (one half-layer): GEMM + mix %.3f ms, fused %.3f (%.2fx), fused without FP32 %.3f (%.2fx)\n",
                        (long long) T, tp, tf, tp / tf, tf2, tp / tf2);
        }
        {
            // MANTISSA_HC_UPMIX_XN: the mix from the norm's BF16 image instead of R, rs and w - against cuBLAS's up
            // GEMM and gr_mix over the image's values (the same bits where cuBLAS sums K in the kernel's order)
            std::vector<float> Rh((size_t) (T * D)), rsh((size_t) (T * HC)), wh((size_t) D), xnf((size_t) (T * D));
            std::vector<uint16_t> xnh((size_t) (T * D));
            CK(cudaMemcpy(Rh.data(), in.R, Rh.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(rsh.data(), in.rs, rsh.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(wh.data(), in.w, wh.size() * 4, cudaMemcpyDeviceToHost));
            for (int64_t t = 0; t < T; ++t)
                for (int64_t c = 0; c < HC; ++c)
                    for (int64_t d = 0; d < N; ++d) {
                        const size_t j = (size_t) (t * D + c * N + d);
                        const float x = Rh[j] * rsh[(size_t) (t * HC + c)] * wh[(size_t) (c * N + d)];
                        xnh[j] = bf16_of(x);
                        const uint32_t u = (uint32_t) xnh[j] << 16;
                        std::memcpy(&xnf[j], &u, 4);
                    }
            uint16_t* xn16 = dev<uint16_t>(xnh.size()); up(xn16, xnh);
            float* xnd = dev<float>(xnf.size()); up(xnd, xnf);
            clear(T);
            gm.bf16(in.lo16, in.wu, gated, T, D, LR);
            prefill::gr_mix(xnd, gated, mixed, bf, T, cs, h);
            const HcOut rx = out(T);
            clear(T);
            const bool took = prefill::gr_upmix(in.lo16, in.wu, in.R, in.rs, in.w, mixed, bf, h, T, cs, xn16);
            const HcOut gx = out(T);
            const int64_t xm = differ(rx.mixed, gx.mixed), xb = differ(rx.bf, gx.bf), xh = differ(rx.h, gx.h);
            const bool badx = !took || xm || xb || xh;
            if (badx) ++fails;
            std::printf("%s upmix xn16 T=%-5lld mixed %lld of %zu apart (largest %.3g), bf16 %lld, fp16 %lld; against the "
                        "FP32 mix, largest %.3g\n", badx ? "FAIL" : "ok  ", (long long) T, (long long) xm, rx.mixed.size(),
                        max_abs(rx.mixed, gx.mixed), (long long) xb, (long long) xh, max_abs(ref.mixed, gx.mixed));
            if (bench && (T == 4096 || T == 6144)) {
                float tf = 1e30f, tx = 1e30f;
                for (int r = 0; r < 5; ++r) {
                    cudaEventRecord(a, cs); fused(in, T, true); cudaEventRecord(b, cs); CK(cudaStreamSynchronize(cs)); tf = std::min(tf, ms_of(a, b));
                    cudaEventRecord(a, cs);
                    prefill::gr_upmix(in.lo16, in.wu, in.R, in.rs, in.w, mixed, bf, h, T, cs, xn16);
                    cudaEventRecord(b, cs); CK(cudaStreamSynchronize(cs)); tx = std::min(tx, ms_of(a, b));
                }
                std::printf("bench upmix T=%lld: from R %.3f ms, from xn16 %.3f (%.2fx)\n", (long long) T, tf, tx, tf / tx);
            }
            cudaFree(xn16); cudaFree(xnd);
        }
        cudaFree(in.lo16); cudaFree(in.wu); cudaFree(in.R); cudaFree(in.rs); cudaFree(in.w);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaFree(gated); cudaFree(mixed); cudaFree(bf); cudaFree(h);
    return fails;
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) { std::printf("pf_hc_gdn_parity: no CUDA device, skipped\n"); return 77; }
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    if (p.major < 8) { std::printf("pf_hc_gdn_parity: sm_%d%d, the kernels need sm_80+: skipped\n", p.major, p.minor); return 77; }
    int rt = 0, drv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    std::printf("pf_hc_gdn_parity: %s, sm_%d%d, %d SMs, CUDA runtime %d, driver %d\n", p.name, p.major, p.minor,
                p.multiProcessorCount, rt, drv);
    core::ModelGeometry g;   // Qwen4 35B-A3B
    g.n_embd = N; g.hc = HC; g.hc_lr = LR; g.ssm_state_size = S; g.ssm_k_heads = HK; g.ssm_v_heads = HV;
    g.ssm_conv_channels = C; g.ssm_value_dim = S * HV; g.n_head = 16; g.n_head_kv = 2; g.head_dim = 256; g.n_ff = 512;
    g.n_ff_shexp = 512; g.n_expert = 256; g.n_expert_used = 8;
    std::string err;
    if (!prefill::set_geometry(g, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    cudaStream_t cs;
    CK(cudaStreamCreate(&cs));
    std::mt19937 rng(1234);
    const int fg = check_gdn(cs, rng, bench);
    const int fh = check_hc(cs, rng, bench);
    std::printf("pf_hc_gdn_parity: GDN %s (%d failures), hyper-connection read %s (%d failures)\n",
                fg ? "DIFFERS" : "same bits", fg, fh ? "DIFFERS" : "same bits", fh);
    return fg || fh ? 1 : 0;
}
