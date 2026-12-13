// src/kernels/resident_plan_parity.cpp - the device plan of a verify window's layer (resident_plan) against the host
// pool's plan (expert_source.cpp, the GPU share when every routed expert is resident), word for word (GPU, synthetic).
//
// Routed ids with repeats (T tokens x K, a few hot experts), slots by index or by per-slot offsets, both plan widths
// the windows use; then the two ways a plan can fail: E-6's (skip given: *skip = 0, the plan left to the host) and the
// all-resident window's (skip null: an empty plan and *plan_err = 1).  Exits 77 (skipped) without a GPU.
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

int64_t ptr_off_of(int64_t capx) { return ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll; }
int64_t words_of(int64_t capx) { return ptr_off_of(capx) + 4 * capx + (capx + 1) + 1; }

// the host pool's plan (expert_source.cpp) with every expert resident: distinct experts in routing order, a group's
// entries ascending; only the words a plan defines are written (the rest stay as `pl` had them)
void host_plan(const std::vector<int32_t>& ids, int k, const std::vector<int32_t>& res, uint64_t base,
               const std::vector<unsigned long long>* off, uint64_t blob, int64_t capx, std::vector<int32_t>& pl) {
    const int n = (int) ids.size();
    int32_t* start = pl.data() + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    auto* ptr = (unsigned long long*) (pl.data() + ptr_off_of(capx));
    int32_t* start2 = pl.data() + ptr_off_of(capx) + 4 * capx;
    std::vector<int> first(n);   // each entry's first occurrence, all of them before the groups are counted
    for (int i = 0; i < n; ++i) {
        first[i] = i;
        for (int j = 0; j < i; ++j)
            if (ids[j] == ids[i]) { first[i] = first[j]; break; }
    }
    int groups = 0, entries = 0;
    for (int i = 0; i < n; ++i) {
        if (first[i] != i) continue;
        const int32_t slot = res[ids[i]];
        ptr[groups] = base + (off ? (*off)[slot] : (unsigned long long) slot * blob);
        start[groups] = entries;
        for (int m = i; m < n; ++m)
            if (first[m] == i) { dst[entries] = m; tok[entries] = m / k; ++entries; }
        ++groups;
    }
    start[groups] = entries;
    start2[0] = entries;
    pl[0] = groups; pl[1] = entries; pl[2] = 0; pl[3] = 0;   // (counts[3]: the PCIe groups to copy, none)
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no GPU: skipped\n"); return 77; }
    const int NE = 256, NSLOT = 512;
    const uint64_t blob = 1u << 20;
    std::vector<unsigned long long> off(NSLOT);
    for (int s = 0; s < NSLOT; ++s) off[s] = (unsigned long long) s * blob + (unsigned long long) (s % 7) * 4096;
    int32_t *d_ids = nullptr, *d_res = nullptr, *d_pl = nullptr;
    unsigned long long* d_off = nullptr;
    uint32_t *d_skip = nullptr, *h_err = nullptr, *m_err = nullptr;
    const int64_t capx_max = 8 * 10;
    CK(cudaMalloc(&d_ids, 128 * 4));
    CK(cudaMalloc(&d_res, NE * 4));
    CK(cudaMalloc(&d_pl, words_of(capx_max) * 4 + 64));
    CK(cudaMalloc(&d_off, NSLOT * 8));
    CK(cudaMalloc(&d_skip, 64));
    CK(cudaHostAlloc((void**) &h_err, 64, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**) &m_err, h_err, 0));
    CK(cudaMemcpy(d_off, off.data(), NSLOT * 8, cudaMemcpyHostToDevice));
    const auto* base = (const uint8_t*) (uintptr_t) 0x7f0000000000ull;   // never read: the plan only computes from it
    std::mt19937 rng(1234);
    int fails = 0, cases = 0;
    for (int k : {8, 10})
        for (int T = 1; T <= 8; ++T)
            for (int rep = 0; rep < 40; ++rep) {
                const int n = T * k;
                const int64_t capx = (rep & 1) ? (int64_t) 8 * k : (int64_t) T * k;   // the window's width or a wider one
                std::vector<int32_t> res(NE);
                for (int e = 0; e < NE; ++e) res[e] = (int32_t) ((e * 37 + rep) % NSLOT);
                std::vector<int32_t> ids(n);
                const int hot = 1 + (int) (rng() % 12);   // a few hot experts: repeats across the tokens
                for (int i = 0; i < n; ++i) ids[i] = (int32_t) ((rng() % 3) ? rng() % hot : rng() % NE);
                const bool by_off = (rep % 3) == 0;
                std::vector<int32_t> want((size_t) words_of(capx), -7), got((size_t) words_of(capx), -7);
                host_plan(ids, k, res, (uint64_t) (uintptr_t) base, by_off ? &off : nullptr, blob, capx, want);
                CK(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_pl, got.data(), got.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemset(d_skip, 0, 64));
                const bool with_skip = (rep % 4) == 1;
                strata::kernels::resident_plan(d_ids, n, k, d_res, NE, base, by_off ? d_off : nullptr, (long long) blob,
                                               d_pl, capx, with_skip ? d_skip : nullptr, 5u, nullptr, m_err);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(got.data(), d_pl, got.size() * 4, cudaMemcpyDeviceToHost));
                uint32_t skip = 0;
                CK(cudaMemcpy(&skip, d_skip, 4, cudaMemcpyDeviceToHost));
                ++cases;
                bool ok = got == want && (!with_skip || skip == 5u);
                if (!ok && fails < 5) {
                    size_t w = 0;
                    while (w < got.size() && got[w] == want[w]) ++w;
                    std::printf("FAIL k=%d T=%d rep=%d: first difference at word %zu (%d, host %d), skip %u\n", k, T, rep, w,
                                w < got.size() ? got[w] : 0, w < want.size() ? want[w] : 0, skip);
                }
                fails += !ok;
            }
    // a routed expert not resident
    for (int with_skip = 0; with_skip < 2; ++with_skip) {
        const int k = 8, n = 64;
        const int64_t capx = 64;
        std::vector<int32_t> res(NE, 3), ids(n);
        for (int i = 0; i < n; ++i) ids[i] = (int32_t) (i % 20);
        res[11] = -1;
        std::vector<int32_t> pl((size_t) words_of(capx), 9);
        CK(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pl, pl.data(), pl.size() * 4, cudaMemcpyHostToDevice));
        const uint32_t seven = 7u;
        CK(cudaMemcpy(d_skip, &seven, 4, cudaMemcpyHostToDevice));
        *(volatile uint32_t*) h_err = 0;
        strata::kernels::resident_plan(d_ids, n, k, d_res, NE, base, nullptr, (long long) blob, d_pl, capx,
                                       with_skip ? d_skip : nullptr, 5u, nullptr, m_err);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(pl.data(), d_pl, 3 * 4, cudaMemcpyDeviceToHost));
        uint32_t skip = 0;
        CK(cudaMemcpy(&skip, d_skip, 4, cudaMemcpyDeviceToHost));
        const uint32_t perr = *(volatile uint32_t*) h_err;
        const bool ok = with_skip ? (skip == 0 && perr == 0 && pl[0] == 9)
                                  : (skip == 7u && perr == 1 && pl[0] == 0 && pl[1] == 0 && pl[2] == 0);
        ++cases;
        if (!ok) std::printf("FAIL a missing expert, skip %s: skip %u, plan_err %u, counts %d %d %d\n",
                             with_skip ? "given" : "null", skip, perr, pl[0], pl[1], pl[2]);
        fails += !ok;
    }
    std::printf("resident_plan: %d of %d cases as the host's plan\n", cases - fails, cases);
    return fails == 0 ? 0 : 1;
}
