// tq_banco.cu - Gyro's experts on the GPU (TQ2_T, 144): the engine's kernels against ones that hold the activations in registers.
// Random weights, the sizes of Qwen4 35B A3B (n_embd 2048, n_ff 512), no model.  One JSON line a case; every variant's rows
// must equal today's in bits.  Includes the engine's kernels, so it measures those of the sources it is built from.
//     tq_banco [--gib 1] [--layers 40] [--reps 30]
#include "../src/kernels/cuda/iq_kernels.cu"

#include <algorithm>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace strata::kernels {
namespace {

#include "tq_righe.cuh"

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); \
    std::exit(1); } } while (0)

struct Layer { unsigned long long* p; int32_t *st, *ng, *tok, *dst; };   // (on the device)

}  // namespace

int banco(double gib, int layers, int reps) {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("{\"gpu\": \"%s\", \"sm\": %d}\n", prop.name, prop.multiProcessorCount);
    const int64_t H = 2048, FF = 512;
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    std::mt19937 rng(11);
    std::vector<float> signs(FF);
    for (auto& v : signs) v = rng() & 1 ? 1.0f : -1.0f;
    float* d_signs = nullptr;
    CK(cudaMalloc(&d_signs, FF * 4));
    CK(cudaMemcpy(d_signs, signs.data(), FF * 4, cudaMemcpyHostToDevice));
    bool all_same = true;
    for (const int ty : {144, 18}) {
        NativeExpertLayout L = native_expert_layout(ty, ty == 144 ? 144 : 23, H, FF);   // (IQ3_XXS gate/up, IQ4_XS down, as a GSQ-RCO layer)
        if (L.bytes == 0) { std::fprintf(stderr, "no layout for %d\n", ty); return 1; }
        if (ty == 144) L.h_signs = d_signs;
        const size_t stride = (L.bytes + 255) & ~(size_t) 255;
        const int experts = (int) (gib * (double) (1ull << 30) / (double) stride);
        std::vector<uint8_t> one(stride * 16);
        for (auto& b : one) b = (uint8_t) rng();
        for (size_t i = 0; i + 1 < one.size(); i += 2)      // (no fp16 infinity wherever a scale sits)
            one[i + 1] = (uint8_t) ((one[i + 1] & 0x83) | ((((one[i + 1] >> 2) & 31) % 14 + 1) << 2));
        uint8_t* w = nullptr;
        CK(cudaMalloc(&w, stride * experts));
        for (int i = 0; i < experts; i += 16)
            CK(cudaMemcpy(w + stride * i, one.data(), stride * std::min(16, experts - i), cudaMemcpyHostToDevice));
        for (const auto& [groups, tokens] : {std::pair<int, int>{8, 1}, std::pair<int, int>{13, 2}, std::pair<int, int>{24, 4}}) {   // distinct experts in VRAM, tokens a round
            const int NE = 8 * tokens;
            std::vector<uint8_t> hx((size_t) tokens * (H / 32) * 36);
            for (auto& b : hx) b = (uint8_t) rng();
            for (size_t i = 0; i < hx.size(); i += 36) { const uint16_t d = 0x1c00 + (rng() & 0x3FF), m = 0x3c00; std::memcpy(&hx[i], &d, 2); std::memcpy(&hx[i + 2], &m, 2); }
            block_q8_1* x = nullptr;
            CK(cudaMalloc(&x, hx.size()));
            CK(cudaMemcpy(x, hx.data(), hx.size(), cudaMemcpyHostToDevice));
            std::vector<Layer> plan(layers);
            auto dev = [](const auto& v) { void* d = nullptr; CK(cudaMalloc(&d, v.size() * sizeof(v[0]))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice)); return d; };
            for (auto& P : plan) {
                std::vector<int> size(groups, 1);
                for (int left = NE - groups; left > 0; --left) { int g; do g = rng() % groups; while (size[g] >= tokens); ++size[g]; }
                std::vector<unsigned long long> p;
                std::vector<int32_t> st, tok, dst, ng{groups};
                for (int g = 0; g < groups; ++g) {
                    p.push_back((unsigned long long) (uintptr_t) (w + stride * (rng() % experts)));
                    st.push_back((int32_t) tok.size());
                    for (int e = 0; e < size[g]; ++e) { tok.push_back(e); dst.push_back((int32_t) dst.size()); }
                }
                st.push_back((int32_t) tok.size());
                P = {(unsigned long long*) dev(p), (int32_t*) dev(st), (int32_t*) dev(ng), (int32_t*) dev(tok), (int32_t*) dev(dst)};
            }
            const int cap = 64;                                 // (a verify window's groups, as the engine launches it)
            float *gate = nullptr, *up = nullptr, *out = nullptr;
            CK(cudaMalloc(&gate, (size_t) NE * FF * 4));
            CK(cudaMalloc(&up, (size_t) NE * FF * 4));
            CK(cudaMalloc(&out, (size_t) cap * H * 4));
            std::vector<uint8_t> hh((size_t) NE * (FF / 32) * 36);
            for (auto& b : hh) b = (uint8_t) rng();
            for (size_t i = 0; i < hh.size(); i += 36) { const uint16_t d = 0x1c00 + (rng() & 0x3FF), m = 0x3c00; std::memcpy(&hh[i], &d, 2); std::memcpy(&hh[i + 2], &m, 2); }
            block_q8_1* hq = nullptr;
            CK(cudaMalloc(&hq, hh.size()));
            CK(cudaMemcpy(hq, hh.data(), hh.size(), cudaMemcpyHostToDevice));
            const int gy = std::min(cap, kHitGridRows);
            const int h16 = down_h16(L) ? 1 : 0;
            const dim3 ggu((unsigned) (2 * FF / GU_ROWS), gy), gd((unsigned) (h16 ? H / 16 : H / 8), gy);
            using Fn = void (*)(const NativeExpertLayout&, const Layer&, const block_q8_1*, float*, float*, dim3, int, cudaStream_t);
            struct Var { const char* name; bool down; Fn go; };
            std::vector<Var> vars;
            if (ty == 144) {
                vars.push_back({"oggi", false, [](const NativeExpertLayout& L, const Layer& P, const block_q8_1* x, float* a, float* b, dim3 g, int, cudaStream_t s) {
                    tq2t_rows_kernel<false><<<dim3((unsigned) (2 * L.n_ff / TQ2T_ROWS), g.y), 256, 0, s>>>(P.p, P.st, P.ng, P.tok, x, L, a, b); }});
                vars.push_back({"oggi", true, [](const NativeExpertLayout& L, const Layer& P, const block_q8_1* x, float* a, float* b, dim3 g, int, cudaStream_t s) {
                    tq2t_rows_kernel<true><<<dim3((unsigned) (L.n_embd / TQ2T_ROWS), g.y), 256, 0, s>>>(P.p, P.st, P.ng, P.dst, x, L, a, b); }});
#define V(NAME, RS, AHEAD, WARPS) \
                vars.push_back({NAME, false, [](const NativeExpertLayout& L, const Layer& P, const block_q8_1* x, float* a, float* b, dim3 g, int, cudaStream_t s) { \
                    tenute<RS, AHEAD, WARPS, false>(L, P.p, P.st, P.ng, P.tok, x, a, b, (int) g.y, s); }}); \
                vars.push_back({NAME, true, [](const NativeExpertLayout& L, const Layer& P, const block_q8_1* x, float* a, float* b, dim3 g, int, cudaStream_t s) { \
                    tenute<RS, AHEAD, WARPS, true>(L, P.p, P.st, P.ng, P.dst, x, a, b, (int) g.y, s); }});
                V("tenute-1", 1, false, 8)
                V("tenute-2", 2, false, 8)
                V("tenute-4", 4, false, 8)
                V("tenute-8", 8, false, 8)
                V("tenute-1-avanti", 1, true, 8)
                V("tenute-2-avanti", 2, true, 8)
                V("tenute-4-avanti", 4, true, 8)
                V("tenute-2-avanti-16", 2, true, 16)
                V("tenute-4-avanti-16", 4, true, 16)
                V("tenute-4-avanti-4", 4, true, 4)
#undef V
#define W(NAME, DOWN, RS, PART) \
                vars.push_back({NAME, DOWN, [](const NativeExpertLayout& L, const Layer& P, const block_q8_1* x, float* a, float* b, dim3 g, int, cudaStream_t s) { \
                    tq2t_held_kernel<DOWN, RS, PART><<<dim3((DOWN ? 2048 : 1024) / (8 * RS), g.y), 256, 0, s>>>(P.p, P.st, P.ng, DOWN ? P.dst : P.tok, x, L, a, b); }});
                W("pesi-2", false, 2, 0)
                W("pesi-4", false, 4, 0)
                W("pesi-8", false, 8, 0)
                W("pesi-4, senza leggerli", false, 4, 1)
                W("pesi-4, senza tabella", false, 4, 2)
                W("pesi-2", true, 2, 0)
                W("pesi-4", true, 4, 0)
                W("pesi-8", true, 8, 0)
                W("pesi-16", true, 16, 0)
                W("pesi-8, senza leggerli", true, 8, 1)
                W("pesi-8, senza tabella", true, 8, 2)
#undef W
            } else {
                vars.push_back({"oggi", false, [](const NativeExpertLayout& L, const Layer& P, const block_q8_1* x, float* a, float* b, dim3 g, int, cudaStream_t s) {
                    native_gu_kernel<18><<<g, 256, 0, s>>>(P.p, P.st, P.ng, P.tok, x, L, a, b); }});
                vars.push_back({"oggi", true, [](const NativeExpertLayout& L, const Layer& P, const block_q8_1* x, float* a, float*, dim3 g, int h, cudaStream_t s) {
                    native_down_kernel<23><<<g, 256, 0, s>>>(P.p, nullptr, P.st, P.ng, P.dst, x, L, a, h); }});
            }
            std::vector<float> ref[2];
            std::vector<std::vector<double>> us(vars.size());
            cudaEvent_t t0, t1;
            CK(cudaEventCreate(&t0));
            CK(cudaEventCreate(&t1));
            for (int rep = -2; rep < reps; ++rep)               // (the variants in turn, so the clocks weigh on all alike)
                for (size_t v = 0; v < vars.size(); ++v) {
                    const Var& V = vars[v];
                    CK(cudaEventRecord(t0, s));
                    for (const Layer& P : plan)
                        V.go(L, P, V.down ? hq : x, V.down ? out : gate, up, V.down ? gd : ggu, h16, s);
                    CK(cudaEventRecord(t1, s));
                    CK(cudaEventSynchronize(t1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, t0, t1));
                    if (rep >= 0) us[v].push_back(1000.0 * ms / layers);
                }
            for (size_t v = 0; v < vars.size(); ++v) {
                const Var& V = vars[v];
                const size_t n = V.down ? (size_t) NE * H : (size_t) NE * FF;
                CK(cudaMemset(V.down ? out : gate, 0xFF, n * 4));
                if (!V.down) CK(cudaMemset(up, 0xFF, n * 4));
                V.go(L, plan[0], V.down ? hq : x, V.down ? out : gate, up, V.down ? gd : ggu, h16, s);
                CK(cudaStreamSynchronize(s));
                std::vector<float> got(V.down ? n : 2 * n);
                CK(cudaMemcpy(got.data(), V.down ? out : gate, n * 4, cudaMemcpyDeviceToHost));
                if (!V.down) CK(cudaMemcpy(got.data() + n, up, n * 4, cudaMemcpyDeviceToHost));
                auto& R = ref[V.down];
                if (R.empty()) R = got;
                const bool same = std::memcmp(R.data(), got.data(), got.size() * 4) == 0;
                all_same = all_same && (same || std::strstr(V.name, "senza") != nullptr);
                std::sort(us[v].begin(), us[v].end());
                const double med = us[v][us[v].size() / 2], mb = (double) groups * (V.down ? L.bytes - L.down_off : L.down_off) / 1e6;
                std::printf("{\"tipo\": %d, \"parte\": \"%s\", \"esperti\": %d, \"token\": %d, \"variante\": \"%s\", \"us\": %.2f, \"us_min\": %.2f, "
                            "\"MB\": %.2f, \"GBs\": %.1f, \"stessi_bit\": %s}\n", ty, V.down ? "down" : "gate+up", groups, tokens, V.name, med,
                            us[v][0], mb, mb * 1000 / med, same ? "true" : "false");
                std::fflush(stdout);
            }
            if (ty == 144) {                                     // the step between them: act(gate) * up, rotated, to q8_1
                const long long nh = (long long) cap * FF;
                CK(cudaEventRecord(t0, s));
                for (int i = 0; i < 200; ++i)
                    swiglu_rotate_q8_1_entries_kernel<<<(unsigned) ((nh + 1023) / 1024), 256, 0, s>>>(
                        gate, up, L.h_signs, hq, std::numeric_limits<float>::infinity(), plan[0].st, plan[0].ng, (int) FF, nh, 0);
                CK(cudaEventRecord(t1, s));
                CK(cudaEventSynchronize(t1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, t0, t1));
                std::printf("{\"tipo\": 144, \"parte\": \"rotazione\", \"esperti\": %d, \"token\": %d, \"us\": %.2f}\n", groups, tokens, 1000.0 * ms / 200);
            }
            for (auto& P : plan) for (void* q : {(void*) P.p, (void*) P.st, (void*) P.ng, (void*) P.tok, (void*) P.dst}) cudaFree(q);
            for (void* q : {(void*) x, (void*) gate, (void*) up, (void*) out, (void*) hq}) cudaFree(q);
        }
        cudaFree(w);
    }
    std::printf("{\"stessi_bit_ovunque\": %s}\n", all_same ? "true" : "false");
    return all_same ? 0 : 1;
}
}  // namespace strata::kernels

int main(int argc, char** argv) {
    double gib = 1;
    int layers = 40, reps = 30;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--gib") gib = std::atof(argv[i + 1]);
        else if (a == "--layers") layers = std::atoi(argv[i + 1]);
        else if (a == "--reps") reps = std::atoi(argv[i + 1]);
        else { std::fprintf(stderr, "unknown: %s\n", a.c_str()); return 2; }
    }
    return strata::kernels::banco(gib, layers, reps);
}
