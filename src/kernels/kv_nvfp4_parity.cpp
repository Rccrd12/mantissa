// src/kernels/kv_nvfp4_parity.cpp - NVFP4 KV (kv_nvfp4.hpp) on the GPU against the host reference, bitwise
// (GPU, synthetic, no model). It runs on any GPU: on a family-specific Blackwell build (sm_120f) the kernels take the
// FP4 instructions, elsewhere the software path - both must give the host reference's bits (the log says which ran).
//   1. kv_append_nvfp4_step through a permuted page table, with the host copy of KV streaming: every row bitwise
//      against nvfp4_ref::encode_row, a block that is not resident written to the host copy only
//   2. kv_append_nvfp4 (the prompt path) with a staging pool: the same rows in all three
//   3. kv_gather_nvfp4_step: the FP16 scratch bitwise against the host decode (every NVFP4 value is an FP16 value)
//   4. qsa_decode_attn (step and batch, G = 8 and 12) over the NVFP4 pools against the same kernel over FP16 pools
//      holding the decoded values: bitwise, as both read the same floats
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_nvfp4.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace r = strata::kernels::nvfp4_ref;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}
template <typename T> T* halloc(size_t n) {   // pinned, mapped; returns the device pointer
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped), "hostalloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "devptr");
    return (T*) d;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return h;
}
template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
}

// K/V-like rows: Gaussian at a per-row magnitude 2^-10 .. 2^8 (subnormal scales to large keys), a few outliers
std::vector<float> rows_like_kv(std::mt19937& rng, size_t n) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(n);
    for (size_t i = 0; i < n; i += 256) {
        const float sc = std::ldexp(1.0f, (int) (rng() % 19) - 10);
        for (size_t j = i; j < i + 256 && j < n; ++j) x[j] = nd(rng) * sc * ((rng() % 53 == 0) ? 12.0f : 1.0f);
    }
    return x;
}

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

}  // namespace

int main() {
    int dev = 0, major = 0, minor = 0;
    ck(cudaGetDevice(&dev), "device");
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    const bool native = k::kv_nvfp4_native();
    std::printf("=== kv_nvfp4_parity: sm_%d%d, %s ===\n", major, minor,
                native ? "the GPU's FP4 instructions" : "the software FP4 conversions");

    std::mt19937 rng(20261208);
    k::QsaShapes s = k::qsa_real_shapes();   // 2 KV heads of 256, page_size 4
    s.n_head = 16;                           // Qwen4 35B-A3B: G = 8
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, P = (int) s.page_size;
    const int ROW = (int) k::kv_nvfp4_bytes_per_head(D);
    const int pages = 96, cells = pages * P;
    const int missing = 17;   // this block is not resident: its cells go to the host copy only
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 37 + 11) % pages;   // a permutation (37 and 96 coprime)
    table[missing] = -1;
    int32_t* d_table = dalloc<int32_t>(pages);
    up(d_table, table);
    const size_t pool = (size_t) pages * H * P * ROW;
    uint8_t* d_k = dalloc<uint8_t>(pool);
    uint8_t* d_v = dalloc<uint8_t>(pool);
    k::KvHostPools host;
    host.k_q4 = halloc<uint8_t>(pool);
    host.v_q4 = halloc<uint8_t>(pool);
    float* d_kcur = dalloc<float>((size_t) H * D);
    float* d_vcur = dalloc<float>((size_t) H * D);
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);

    // ---- 1. the decode path's append, cell by cell in a shuffled order
    std::vector<std::vector<float>> K(cells), V(cells);
    std::vector<int> order(cells);
    for (int i = 0; i < cells; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    const int n_fill = cells - 40;
    for (int n = 0; n < n_fill; ++n) {
        const int pos = order[n];
        K[pos] = rows_like_kv(rng, (size_t) H * D);
        V[pos] = rows_like_kv(rng, (size_t) H * D);
        const int32_t hs[k::kStepCount] = {pos, pos + 1, 0, 0};
        ck(cudaMemcpy(d_step, hs, sizeof(hs), cudaMemcpyHostToDevice), "step");
        up(d_kcur, K[pos]);
        up(d_vcur, V[pos]);
        k::kv_append_nvfp4_step(d_k, d_v, d_table, d_step, d_kcur, d_vcur, s, nullptr, &host);
    }
    ck(cudaDeviceSynchronize(), "append step");
    {
        const auto hk = down(d_k, pool), hv = down(d_v, pool);
        const auto ck_ = down(host.k_q4, pool), cv = down(host.v_q4, pool);
        std::vector<uint8_t> want(ROW);
        long bad = 0, bad_host = 0, stale = 0;
        for (int n = 0; n < n_fill; ++n) {
            const int pos = order[n];
            for (int side = 0; side < 2; ++side)
                for (int h = 0; h < H; ++h) {
                    r::encode_row((side ? V : K)[pos].data() + (size_t) h * D, D, want.data());
                    const long long ident = ((long long) (pos / P) * H + h) * P + pos % P;
                    if (std::memcmp(want.data(), (side ? cv : ck_).data() + ident * ROW, ROW) != 0) ++bad_host;
                    if (table[pos / P] < 0) continue;
                    const long long row = ((long long) table[pos / P] * H + h) * P + pos % P;
                    const uint8_t* got = (side ? hv : hk).data() + row * ROW;
                    if (std::memcmp(want.data(), got, ROW) != 0) {
                        if (bad == 0) {
                            std::fprintf(stderr, "  first mismatch: pos %d side %d head %d\n  want", pos, side, h);
                            for (int i = 0; i < ROW; ++i) std::fprintf(stderr, " %02x", want[i]);
                            std::fprintf(stderr, "\n  got ");
                            for (int i = 0; i < ROW; ++i) std::fprintf(stderr, " %02x", got[i]);
                            std::fprintf(stderr, "\n");
                        }
                        ++bad;
                    }
                }
        }
        // the slot no block maps to stays zero (nothing wrote the non-resident block's cells to VRAM)
        std::vector<bool> used(pages, false);
        for (int b = 0; b < pages; ++b)
            if (table[b] >= 0) used[table[b]] = true;
        for (int pg = 0; pg < pages; ++pg)
            if (!used[pg])
                for (size_t i = (size_t) pg * H * P * ROW; i < (size_t) (pg + 1) * H * P * ROW; ++i)
                    stale += hk[i] != 0 || hv[i] != 0;
        std::printf("[1] append step: %d cells, %ld rows differ in VRAM, %ld in the host copy, %ld stray bytes\n",
                    n_fill, bad, bad_host, stale);
        expect(bad == 0 && bad_host == 0 && stale == 0, "kv_append_nvfp4_step bitwise");
    }

    // ---- 2. the prompt path: T cells from pos0, a staging pool too
    {
        const int pos0 = 5, T = 150;
        uint8_t* d_k2 = dalloc<uint8_t>(pool);
        uint8_t* d_v2 = dalloc<uint8_t>(pool);
        k::KvHostPools h2, st2;
        h2.k_q4 = halloc<uint8_t>(pool);
        h2.v_q4 = halloc<uint8_t>(pool);
        st2.k_q4 = dalloc<uint8_t>(pool);
        st2.v_q4 = dalloc<uint8_t>(pool);
        const auto Kb = rows_like_kv(rng, (size_t) T * H * D), Vb = rows_like_kv(rng, (size_t) T * H * D);
        float* d_K = dalloc<float>(Kb.size());
        float* d_V = dalloc<float>(Vb.size());
        up(d_K, Kb);
        up(d_V, Vb);
        k::kv_append_nvfp4(d_k2, d_v2, d_table, pos0, T, d_K, d_V, s, nullptr, &h2, &st2);
        ck(cudaDeviceSynchronize(), "append batch");
        const auto hk = down(d_k2, pool), hv = down(d_v2, pool), ck2 = down(h2.k_q4, pool),
                   cv2 = down(h2.v_q4, pool), sk = down(st2.k_q4, pool), sv = down(st2.v_q4, pool);
        std::vector<uint8_t> want(ROW);
        long bad = 0;
        for (int t = 0; t < T; ++t)
            for (int side = 0; side < 2; ++side)
                for (int h = 0; h < H; ++h) {
                    const int pos = pos0 + t;
                    r::encode_row((side ? Vb : Kb).data() + ((size_t) t * H + h) * D, D, want.data());
                    const long long ident = ((long long) (pos / P) * H + h) * P + pos % P;
                    bad += std::memcmp(want.data(), (side ? cv2 : ck2).data() + ident * ROW, ROW) != 0;
                    bad += std::memcmp(want.data(), (side ? sv : sk).data() + ident * ROW, ROW) != 0;
                    if (table[pos / P] >= 0) {
                        const long long row = ((long long) table[pos / P] * H + h) * P + pos % P;
                        bad += std::memcmp(want.data(), (side ? hv : hk).data() + row * ROW, ROW) != 0;
                    }
                }
        std::printf("[2] append batch: %d cells, %ld rows differ (VRAM, host copy, staging)\n", T, bad);
        expect(bad == 0, "kv_append_nvfp4 bitwise");
        cudaFree(d_k2); cudaFree(d_v2); cudaFree(st2.k_q4); cudaFree(st2.v_q4); cudaFree(d_K); cudaFree(d_V);
    }

    // the cells every reader below may name: filled and resident
    std::vector<int> live;
    for (int n = 0; n < n_fill; ++n)
        if (table[order[n] / P] >= 0) live.push_back(order[n]);

    // ---- 3. gather into FP16 scratch
    const int cap = 1000;
    int32_t* d_ids = dalloc<int32_t>(cap);
    {
        const int width = 777;
        std::vector<int32_t> ids(cap, 0);
        for (int i = 0; i < width; ++i) ids[i] = live[rng() % live.size()];
        up(d_ids, ids);
        const int32_t hs[k::kStepCount] = {0, 0, 0, width};
        ck(cudaMemcpy(d_step, hs, sizeof(hs), cudaMemcpyHostToDevice), "step");
        uint16_t* d_ks = dalloc<uint16_t>((size_t) cap * H * D);
        uint16_t* d_vs = dalloc<uint16_t>((size_t) cap * H * D);
        k::kv_gather_nvfp4_step(d_k, d_v, d_table, d_ids, d_step, cap, s, d_ks, d_vs, nullptr);
        ck(cudaDeviceSynchronize(), "gather");
        const auto ks = down(d_ks, (size_t) cap * H * D), vs = down(d_vs, (size_t) cap * H * D);
        std::vector<uint8_t> row(ROW);
        long bad = 0;
        for (int i = 0; i < width; ++i)
            for (int side = 0; side < 2; ++side)
                for (int h = 0; h < H; ++h) {
                    r::encode_row((side ? V : K)[ids[i]].data() + (size_t) h * D, D, row.data());
                    const uint16_t* got = (side ? vs : ks).data() + ((size_t) i * H + h) * D;
                    for (int d = 0; d < D; ++d) bad += got[d] != k::f16_from_f32(r::decode(row.data(), D, d));
                }
        std::printf("[3] gather: %d cells, %ld values differ from the host decode\n", width, bad);
        expect(bad == 0, "kv_gather_nvfp4_step bitwise");
        cudaFree(d_ks); cudaFree(d_vs);
    }

    // ---- 4. the decode attention: NVFP4 pools against FP16 pools of the decoded values
    {
        const size_t rows = (size_t) pages * H * P;
        std::vector<uint16_t> kf(rows * D, 0), vf(rows * D, 0);
        const auto hk = down(d_k, pool), hv = down(d_v, pool);
        for (size_t rr = 0; rr < rows; ++rr)
            for (int d = 0; d < D; ++d) {
                kf[rr * D + d] = k::f16_from_f32(r::decode(hk.data() + rr * ROW, D, d));
                vf[rr * D + d] = k::f16_from_f32(r::decode(hv.data() + rr * ROW, D, d));
            }
        uint16_t* d_kf = dalloc<uint16_t>(kf.size());
        uint16_t* d_vf = dalloc<uint16_t>(vf.size());
        up(d_kf, kf);
        up(d_vf, vf);
        k::QsaAttnPools p4, p16;
        p4.k_q4 = d_k; p4.v_q4 = d_v; p4.q4_nvfp4 = true; p4.page_table = d_table;
        p16.k_pool = d_kf; p16.v_pool = d_vf; p16.page_table = d_table;
        const int n_q = 3;
        for (const int nh : {16, 24}) {
            k::QsaShapes sh = s;
            sh.n_head = nh;
            std::vector<int32_t> ids((size_t) n_q * cap, 0), steps((size_t) n_q * k::kStepCount, 0);
            for (int q = 0; q < n_q; ++q) {
                const int width = 300 + 250 * q;   // up to 800 of the cap
                steps[(size_t) q * k::kStepCount + k::kStepWidth] = width;
                for (int i = 0; i < width; ++i) ids[(size_t) q * cap + i] = live[rng() % live.size()];
            }
            int32_t* d_qids = dalloc<int32_t>(ids.size());
            int32_t* d_steps = dalloc<int32_t>(steps.size());
            up(d_qids, ids);
            up(d_steps, steps);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> q((size_t) n_q * nh * D);
            for (auto& x : q) x = nd(rng) * 0.2f;
            float* d_q = dalloc<float>(q.size());
            up(d_q, q);
            const size_t scr = k::qsa_decode_attn_scratch_floats(cap, sh);
            float* d_scr = dalloc<float>(scr * n_q);
            float* d_a4 = dalloc<float>((size_t) n_q * nh * D);
            float* d_a16 = dalloc<float>((size_t) n_q * nh * D);
            k::qsa_decode_attn_batch(d_q, p4, d_qids, d_steps, cap, sh, d_scr, d_a4, n_q, nullptr);
            k::qsa_decode_attn_batch(d_q, p16, d_qids, d_steps, cap, sh, d_scr, d_a16, n_q, nullptr);
            ck(cudaDeviceSynchronize(), "attn batch");
            const auto a4 = down(d_a4, (size_t) n_q * nh * D), a16 = down(d_a16, (size_t) n_q * nh * D);
            const bool same_batch = std::memcmp(a4.data(), a16.data(), a4.size() * 4) == 0;
            // the single-query form, query 1
            k::qsa_decode_attn_step(d_q + (size_t) nh * D, p4, d_qids + cap, d_steps + k::kStepCount, cap, sh, d_scr,
                                    d_a4, nullptr);
            k::qsa_decode_attn_step(d_q + (size_t) nh * D, p16, d_qids + cap, d_steps + k::kStepCount, cap, sh,
                                    d_scr, d_a16, nullptr);
            ck(cudaDeviceSynchronize(), "attn step");
            const auto b4 = down(d_a4, (size_t) nh * D), b16 = down(d_a16, (size_t) nh * D);
            const bool same_step = std::memcmp(b4.data(), b16.data(), b4.size() * 4) == 0;
            double worst = 0.0;
            for (size_t i = 0; i < a4.size(); ++i) worst = std::max(worst, (double) std::fabs(a4[i] - a16[i]));
            std::printf("[4] decode attention, %d heads (G = %d): batch %s, step %s (max |diff| %.3g)\n", nh, nh / H,
                        same_batch ? "bitwise equal" : "DIFFERS", same_step ? "bitwise equal" : "DIFFERS", worst);
            expect(same_batch && same_step, "qsa_decode_attn over NVFP4 == over FP16 of the decoded values");
            cudaFree(d_qids); cudaFree(d_steps); cudaFree(d_q); cudaFree(d_scr); cudaFree(d_a4); cudaFree(d_a16);
        }
        cudaFree(d_kf); cudaFree(d_vf);
    }

    if (g_fail) {
        std::fprintf(stderr, "=== kv_nvfp4_parity: FAILED (%d) ===\n", g_fail);
        return 1;
    }
    std::printf("=== kv_nvfp4_parity: OK ===\n");
    return 0;
}
