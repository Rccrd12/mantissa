// tests/ik2_decode_types_test.cu - src/ik2's decode_value for every type unsloth's quants hold, against references.
//
// Random blocks (sane scales) of each type are decoded three ways: ik2's host decode (decode_host), ik2's device
// decode (decode_f32: the same decode_value, compiled for the GPU), and a reference - ggml's own dequantizers as
// transcribed in src/kernels/cuda/iq_kernels.cu (iq_dequant_f16: the IQ types, Q3_K, Q5_0, IQ4_NL), strata's host
// dequantizers (include/strata/artifact/dequant.hpp: Q4_0, Q4_K, Q5_K, Q6_K, IQ4_XS) or the few lines of
// ggml-quants.c written here (Q2_K, Q4_1, Q5_1, MXFP4).  Host and device must agree exactly; the reference within
// FP16's rounding where it is FP16, exactly otherwise.
#include "ik2_kernels.cuh"
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

uint16_t f2h(float f) { __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }
float h2f(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return __half2float(h); }

struct Ty { int t; const char* name; int be, bb; int dpos[3]; };   // dpos: where its FP16 scales are (-1: none)
const Ty TYPES[] = {
    {2, "Q4_0", 32, 18, {0, -1, -1}},      {3, "Q4_1", 32, 20, {0, 2, -1}},     {6, "Q5_0", 32, 22, {0, -1, -1}},
    {7, "Q5_1", 32, 24, {0, 2, -1}},       {20, "IQ4_NL", 32, 18, {0, -1, -1}},  {39, "MXFP4", 32, 17, {-1, -1, -1}},
    {10, "Q2_K", 256, 84, {80, 82, -1}},   {11, "Q3_K", 256, 110, {108, -1, -1}}, {12, "Q4_K", 256, 144, {0, 2, -1}},
    {13, "Q5_K", 256, 176, {0, 2, -1}},    {14, "Q6_K", 256, 210, {208, -1, -1}}, {16, "IQ2_XXS", 256, 66, {0, -1, -1}},
    {17, "IQ2_XS", 256, 74, {0, -1, -1}},  {22, "IQ2_S", 256, 82, {0, -1, -1}},   {18, "IQ3_XXS", 256, 98, {0, -1, -1}},
    {21, "IQ3_S", 256, 110, {0, -1, -1}},  {19, "IQ1_S", 256, 50, {0, -1, -1}},   {29, "IQ1_M", 256, 56, {-1, -1, -1}},
    {23, "IQ4_XS", 256, 136, {0, -1, -1}}, {42, "Q2_0", 64, 18, {0, -1, -1}},   {30, "BF16", 1, 2, {-1, -1, -1}},
    {1, "F16", 1, 2, {0, -1, -1}},
};

void random_block(const Ty& ty, std::mt19937& rng, uint8_t* b) {
    for (int i = 0; i < ty.bb; ++i) b[i] = (uint8_t) (rng() & 0xFF);
    std::uniform_real_distribution<float> u(0.002f, 0.02f);
    for (int p : ty.dpos)
        if (p >= 0) { const uint16_t h = f2h(u(rng)); std::memcpy(b + p, &h, 2); }
    if (ty.t == 39) b[0] = (uint8_t) (118 + rng() % 12);
    if (ty.t == 30) {   // a finite BF16
        const float f = std::uniform_real_distribution<float>(-2.0f, 2.0f)(rng);
        uint32_t u; std::memcpy(&u, &f, 4);
        const uint16_t h = (uint16_t) (u >> 16);
        std::memcpy(b, &h, 2);
    }
    if (ty.t == 29) {   // IQ1_M: d in the top nibbles of the four scale words - a small positive FP16
        const uint16_t d = f2h(u(rng));
        for (int k = 0; k < 4; ++k) {
            uint16_t s; std::memcpy(&s, b + 48 + 2 * k, 2);
            s = (uint16_t) ((s & 0x0FFF) | (((d >> (4 * k)) & 0xF) << 12));
            std::memcpy(b + 48 + 2 * k, &s, 2);
        }
    }
}

// the reference, or false when this test has none for the type
bool reference(int t, const uint8_t* b, int n_blocks, int be, int bb, float* y, std::vector<uint16_t>& tmp16, bool& fp16) {
    using namespace strata;
    fp16 = false;
    for (int k = 0; k < n_blocks; ++k) {
        const uint8_t* p = b + (size_t) k * bb;
        float* o = y + (size_t) k * be;
        switch (t) {
        case 2: dequantize_q4_0(p, o); break;
        case 12: dequantize_q4_K(p, o); break;
        case 13: dequantize_q5_K(p, o); break;
        case 14: dequantize_q6_K(p, o); break;
        case 23: dequantize_iq4_xs(p, o); break;
        case 3: case 7: {
            const float d = h2f((uint16_t) (p[0] | p[1] << 8)), m = h2f((uint16_t) (p[2] | p[3] << 8));
            uint32_t qh = 0;
            if (t == 7) std::memcpy(&qh, p + 4, 4);
            const uint8_t* qs = p + (t == 3 ? 4 : 8);
            for (int j = 0; j < 16; ++j) {
                int a = qs[j] & 0xF, c = qs[j] >> 4;
                if (t == 7) { a |= ((qh >> j) & 1) << 4; c |= ((qh >> (j + 16)) & 1) << 4; }
                o[j] = d * a + m;
                o[j + 16] = d * c + m;
            }
            break;
        }
        case 42: {   // Q2_0: d * (code - 1), four 2-bit codes a byte from the low bits
            const float d = h2f((uint16_t) (p[0] | p[1] << 8));
            for (int i = 0; i < 64; ++i) o[i] = d * (float) (((p[2 + i / 4] >> ((i % 4) * 2)) & 3) - 1);
            break;
        }
        case 30: { const uint32_t u = (uint32_t) (p[0] | p[1] << 8) << 16; std::memcpy(o, &u, 4); break; }
        case 1: o[0] = h2f((uint16_t) (p[0] | p[1] << 8)); break;
        case 39: {
            static const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
            const float d = std::ldexp(1.0f, (int) p[0] - 128);
            for (int j = 0; j < 16; ++j) { o[j] = kv[p[1 + j] & 0xF] * d; o[j + 16] = kv[p[1 + j] >> 4] * d; }
            break;
        }
        case 10: {
            const float d = h2f((uint16_t) (p[80] | p[81] << 8)), mn = h2f((uint16_t) (p[82] | p[83] << 8));
            const uint8_t* q = p + 16;
            int is = 0;
            float* yy = o;
            for (int nn = 0; nn < 256; nn += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = p[is++];
                    for (int l = 0; l < 16; ++l) *yy++ = d * (sc & 0xF) * ((q[l] >> shift) & 3) - mn * (sc >> 4);
                    sc = p[is++];
                    for (int l = 0; l < 16; ++l) *yy++ = d * (sc & 0xF) * ((q[l + 16] >> shift) & 3) - mn * (sc >> 4);
                    shift += 2;
                }
                q += 32;
            }
            break;
        }
        default: fp16 = true; break;
        }
    }
    if (!fp16) return true;
    if (!(strata::kernels::iq_supported(t) || t == 6) || be != 256) {
        if (t != 20 && t != 6) return false;
    }
    // ggml's CUDA dequantizers (FP16 out), on 256-value runs
    const size_t n = (size_t) n_blocks * be;
    if (n % 256) return false;
    void* db; uint16_t* dy;
    cudaMalloc(&db, (size_t) n_blocks * bb);
    cudaMalloc(&dy, n * 2);
    cudaMemcpy(db, b, (size_t) n_blocks * bb, cudaMemcpyHostToDevice);
    strata::kernels::iq_dequant_f16(t, db, (int64_t) n, dy, nullptr);
    cudaDeviceSynchronize();
    tmp16.resize(n);
    cudaMemcpy(tmp16.data(), dy, n * 2, cudaMemcpyDeviceToHost);
    cudaFree(db);
    cudaFree(dy);
    for (size_t i = 0; i < n; ++i) y[i] = h2f(tmp16[i]);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) { std::printf("no GPU, skipped\n"); return 77; }
    std::mt19937 rng(5);
    int fails = 0;
    for (const Ty& ty : TYPES) {
        if (ik2::k::block_values(ty.t) != ty.be || (int) ik2::k::block_bytes(ty.t) != ty.bb) {
            std::printf("FAIL %-7s block %d / %zu, expected %d / %d\n", ty.name, ik2::k::block_values(ty.t),
                        ik2::k::block_bytes(ty.t), ty.be, ty.bb);
            ++fails;
            continue;
        }
        const int nb = 64 * (256 / ty.be);   // 16,384 values
        const size_t n = (size_t) nb * ty.be;
        std::vector<uint8_t> blk((size_t) nb * ty.bb);
        for (int k = 0; k < nb; ++k) random_block(ty, rng, blk.data() + (size_t) k * ty.bb);
        std::vector<float> host(n), dev_out(n), ref(n);
        ik2::k::decode_host(ty.t, blk.data(), n, host.data());
        uint8_t* db; float* dy;
        cudaMalloc(&db, blk.size());
        cudaMalloc(&dy, n * 4);
        cudaMemcpy(db, blk.data(), blk.size(), cudaMemcpyHostToDevice);
        ik2::k::decode_f32(ty.t, db, n, dy, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(dev_out.data(), dy, n * 4, cudaMemcpyDeviceToHost);
        cudaFree(db);
        cudaFree(dy);
        std::vector<uint16_t> tmp;
        bool fp16 = false;
        const bool has_ref = reference(ty.t, blk.data(), nb, ty.be, ty.bb, ref.data(), tmp, fp16);
        double hd = 0, hr = 0, scale = 0;
        for (size_t i = 0; i < n; ++i) {
            scale = std::fmax(scale, std::fabs(host[i]));
            hd = std::fmax(hd, std::fabs(host[i] - dev_out[i]));
            if (has_ref) {
                // (the FP16 reference: its own rounding of each value)
                const double tol = fp16 ? std::fabs(ref[i]) * 1e-3 + 1e-7 : 1e-6 * std::fabs(ref[i]) + 1e-9;
                const double e = std::fabs(host[i] - ref[i]);
                if (e > tol) hr = std::fmax(hr, e / (std::fabs(ref[i]) + 1e-9));
            }
        }
        const bool ok = hd <= 1e-6 * scale && hr == 0 && has_ref && scale > 0;
        if (!ok) ++fails;
        std::printf("%s %-7s host vs device %.1e, vs %s reference %s (largest |w| %.3g)\n", ok ? "ok  " : "FAIL", ty.name, hd,
                    fp16 ? "ggml's CUDA" : "the CPU", has_ref ? (hr == 0 ? "exact" : "DIFFERS") : "MISSING", scale);
    }
    std::printf("%zu types, %d failed\n", sizeof(TYPES) / sizeof(TYPES[0]), fails);
    return fails ? 1 : 0;
}
