// tests/ik2_gyro_test.cpp - Gyro's experts in src/ik2: random TQ2_T blocks decoded on the GPU, rows rotated there, and
// an expert's products (a slot at a time and grouped) against the CPU's reading (src/kernels/cpu/tq_rows.hpp,
// strata/artifact/hadamard.hpp).
#include "../src/kernels/cpu/tq_rows.hpp"
#include "ik2_kernels.cuh"
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/hadamard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace k = ik2::k;
namespace tq = strata::kernels::cpu::tq;
constexpr int TY = k::kTQ2_T, C = 2304, F = 1152, S = 24, T = 4;   // (Inkling 2 Mini's widths)

template <class V>
V* device(const std::vector<V>& v) {
    V* p = nullptr;
    if (cudaMalloc(&p, v.size() * sizeof(V)) != cudaSuccess) return nullptr;
    cudaMemcpy(p, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice);
    return p;
}
template <class V>
std::vector<V> host(const V* p, size_t n) {
    std::vector<V> v(n);
    cudaDeviceSynchronize();
    cudaMemcpy(v.data(), p, n * sizeof(V), cudaMemcpyDeviceToHost);
    return v;
}

std::vector<float> decode(const std::vector<uint8_t>& b) {
    std::vector<float> w(b.size() / 34 * 128);
    for (size_t i = 0; i < b.size() / 34; ++i) {
        int8_t q[128];
        uint16_t h;
        tq::decode_block(TY, b.data() + i * 34, q);
        std::memcpy(&h, b.data() + i * 34, 2);
        const float d = strata::fp16_to_fp32(h) * tq::kScale;
        for (int j = 0; j < 128; ++j) w[i * 128 + j] = d * q[j];
    }
    return w;
}

int fails = 0;
// the largest difference over the largest value of the reference
void compare(const char* what, const std::vector<float>& got, const std::vector<float>& ref, double tol) {
    double e = 0, m = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        e = std::max(e, std::isfinite(got[i]) ? (double) std::fabs(got[i] - ref[i]) : 1e30);
        m = std::max(m, (double) std::fabs(ref[i]));
    }
    const bool ok = m > 0 && e <= tol * m;
    fails += !ok;
    std::printf("%s %-34s off by %.1e of the largest value\n", ok ? "ok  " : "FAIL", what, m > 0 ? e / m : e);
}
std::vector<float> widen(const std::vector<uint16_t>& h) {
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); ++i) f[i] = strata::fp16_to_fp32(h[i]);
    return f;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) { std::printf("no GPU, skipped\n"); return 77; }
    std::mt19937 rng(7);
    std::normal_distribution<float> gauss;

    // S experts in one buffer: gate, up, down
    const size_t row_c = C / 128 * 34, row_f = F / 128 * 34, eb = F * row_c, per = 2 * eb + C * row_f;
    std::vector<uint8_t> blocks(S * per);
    for (auto& b : blocks) b = (uint8_t) rng();
    for (size_t i = 0; i < blocks.size(); i += 34) {   // (an FP16 scale of 2^-7 .. 2^-6)
        const uint16_t h = (uint16_t) (0x2000 | (rng() & 0x3FF));
        std::memcpy(blocks.data() + i, &h, 2);
    }
    const std::vector<float> w = decode(blocks);
    uint8_t* const db = device(blocks);
    {
        const size_t n = 2 * per / 34 * 128;
        const std::vector<float> ref(w.begin(), w.begin() + n);
        float* d32 = device(std::vector<float>(n));
        uint16_t* d16 = device(std::vector<uint16_t>(n));
        k::decode_f32(TY, db, n, d32, nullptr);
        k::decode_f16(TY, db, n, d16, nullptr);
        compare("decode, FP32", host(d32, n), ref, 1e-6);
        compare("decode, FP16", widen(host(d16, n)), ref, 5e-4);
        cudaFree(d32), cudaFree(d16);
    }

    // the rotation of the inputs
    k::RowSigns sg[2];
    std::vector<float> signs[2];
    for (int i = 0; i < 2; ++i) {
        sg[i].n = i ? F : C;
        for (int j = 0; j < sg[i].n; ++j) {
            const bool neg = rng() & 1;
            signs[i].push_back(neg ? -1.0f : 1.0f);
            if (neg) sg[i].neg[j / 32] |= 1u << (j % 32);
        }
    }
    std::vector<float> x(T * C);
    for (auto& v : x) v = gauss(rng);
    std::vector<float> xr = x;
    for (int t = 0; t < T; ++t) strata::hadamard128(xr.data() + t * C, signs[0].data(), C);
    float *dx = device(x), *dxr = device(std::vector<float>(x.size()));
    k::rotate_rows(dx, sg[0], T, dxr, nullptr);
    compare("rotation, FP32", host(dxr, xr.size()), xr, 1e-6);

    // slot s: expert s, token s % T; h = capped SwiGLU(gate, up), rotated, then down
    const float cap = 30.0f;
    std::vector<float> ref_h(S * F), ref_hr, ref_y(S * C);
    std::vector<const uint8_t*> blob(S);
    std::vector<int> tok(S);
    auto dot = [](const float* a, const float* b, int n) {
        double v = 0;
        for (int i = 0; i < n; ++i) v += (double) a[i] * b[i];
        return (float) v;
    };
    for (int s = 0; s < S; ++s) {
        blob[s] = db + s * per;
        tok[s] = s % T;
        const float* we = w.data() + s * (per / 34 * 128);
        for (int i = 0; i < F; ++i) {
            const float g = dot(we + (size_t) i * C, xr.data() + tok[s] * C, C);
            const float u = dot(we + (size_t) (F + i) * C, xr.data() + tok[s] * C, C);
            ref_h[s * F + i] = cap * std::tanh(g / cap) / (1.0f + std::exp(-g)) * cap * std::tanh(u / cap);
        }
    }
    ref_hr = ref_h;
    for (int s = 0; s < S; ++s) {
        strata::hadamard128(ref_hr.data() + s * F, signs[1].data(), F);
        const float* wd = w.data() + s * (per / 34 * 128) + (size_t) 2 * F * C;
        for (int i = 0; i < C; ++i) ref_y[s * C + i] = dot(wd + (size_t) i * F, ref_hr.data() + s * F, F);
    }
    const uint8_t** dblob = device(blob);
    int* dtok = device(tok);
    uint16_t* dh = device(std::vector<uint16_t>(S * F));
    float* dy = device(std::vector<float>(S * C));
    auto check = [&](const char* way) {
        char m[64];
        std::snprintf(m, sizeof m, "%s, gate and up", way);
        compare(m, widen(host(dh, S * F)), ref_h, 2e-3);
        k::rotate_rows_f16(dh, sg[1], S, dh, nullptr);
        std::snprintf(m, sizeof m, "%s, rotation in FP16", way);
        compare(m, widen(host(dh, S * F)), ref_hr, 2e-3);
    };
    k::experts_gate_up_swiglu(dblob, dtok, S, TY, TY, eb, dxr, C, F, nullptr, nullptr, cap, cap, dh, nullptr);
    check("a slot at a time");
    k::experts_down(dblob, S, TY, 2 * eb, dh, C, F, dy, nullptr);
    compare("a slot at a time, down", host(dy, S * C), ref_y, 2e-3);

    // grouped: expert 0 by 3 tokens, 1 by 1, ... - every group's rows its own
    {
        std::vector<const uint8_t*> gb;
        std::vector<int> gn, gt, gr;
        std::vector<float> gh, gy;
        int row = 0;
        for (int g = 0; row < S; ++g) {
            const int n = std::min({1 + g % T, T, S - row});
            const float* we = w.data() + g * (per / 34 * 128);
            gb.push_back(db + g * per);
            gn.push_back(n);
            for (int j = 0; j < k::kGroupMax; ++j) {
                gt.push_back(j < n ? j : 0);
                gr.push_back(j < n ? row + j : 0);
            }
            for (int j = 0; j < n; ++j) {
                std::vector<float> h(F);
                for (int i = 0; i < F; ++i) {
                    const float a = dot(we + (size_t) i * C, xr.data() + j * C, C);
                    const float u = dot(we + (size_t) (F + i) * C, xr.data() + j * C, C);
                    h[i] = cap * std::tanh(a / cap) / (1.0f + std::exp(-a)) * cap * std::tanh(u / cap);
                }
                gh.insert(gh.end(), h.begin(), h.end());
                strata::hadamard128(h.data(), signs[1].data(), F);
                for (int i = 0; i < C; ++i) gy.push_back(dot(we + (size_t) 2 * F * C + (size_t) i * F, h.data(), F));
            }
            row += n;
        }
        const uint8_t** d_b = device(gb);
        int *d_n = device(gn), *d_t = device(gt), *d_r = device(gr);
        k::experts_gate_up_swiglu_g(d_b, d_n, d_t, d_r, (int) gb.size(), TY, TY, eb, dxr, C, F, nullptr, nullptr, cap,
                                    cap, dh, nullptr);
        compare("grouped, gate and up", widen(host(dh, S * F)), gh, 2e-3);
        k::rotate_rows_f16(dh, sg[1], S, dh, nullptr);
        k::experts_down_g(d_b, d_n, d_r, (int) gb.size(), TY, 2 * eb, dh, C, F, dy, nullptr);
        compare("grouped, down", host(dy, S * C), gy, 2e-3);
    }
    if (cudaGetLastError() != cudaSuccess) ++fails, std::printf("FAIL a CUDA call\n");
    std::printf("%d failed\n", fails);
    return fails ? 1 : 0;
}
