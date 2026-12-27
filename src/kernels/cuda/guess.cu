// src/kernels/cuda/guess.cu - see include/strata/kernels/guess.hpp.
#include "strata/kernels/guess.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

constexpr int kThreads = 256;
__device__ __forceinline__ int width(int m) { return m < 5 ? 4 + 2 * m : 16; }   // kGuessWidth

// thread e = expert e.  Its rank for a token: the experts whose guessed score is above its own.
__global__ void __launch_bounds__(kThreads)
guess_count_kernel(const float* __restrict__ guess, const int32_t* __restrict__ ids, const int32_t* __restrict__ res,
                   int T, int K, unsigned long long* __restrict__ out) { STRATA_PDL_ENTRY();
    __shared__ float s[kThreads];
    __shared__ unsigned int sum[kGuessCounts];
    const int e = threadIdx.x;
    if (e < kGuessCounts) sum[e] = 0;
    int best = kThreads;
    bool used = false;
    for (int t = 0; t < T; ++t) {
        __syncthreads();
        s[e] = guess[t * kThreads + e];
        __syncthreads();
        int rank = 0;
        for (int o = 0; o < kThreads; ++o) rank += s[o] > s[e] || (s[o] == s[e] && o < e);
        best = min(best, rank);
        bool mine = false;
        for (int k = 0; k < K; ++k) mine |= ids[t * K + k] == e;
        if (mine) {
            used = true;
            atomicAdd(&sum[0], 1u);
            for (int m = 0; m < kGuessWidths; ++m)
                if (rank < width(m)) atomicAdd(&sum[2 + m], 1u);
        }
    }
    __syncthreads();
    if (res[e] < 0) {
        if (used) atomicAdd(&sum[1], 1u);
        for (int m = 0; m < kGuessWidths; ++m)
            if (best < width(m)) atomicAdd(&sum[2 + (used ? 1 : 2) * kGuessWidths + m], 1u);
    }
    __syncthreads();
    if (e < kGuessCounts) out[e] += sum[e];
}

// thread i = the i-th likeliest guess: every token's first, then every token's second ...
__global__ void __launch_bounds__(128)
guess_pick_kernel(const int32_t* __restrict__ ids, int T, int K, const int32_t* __restrict__ res,
                  const unsigned long long* __restrict__ alias, int layer, int cap, unsigned long long* __restrict__ ptr,
                  int32_t* __restrict__ count, int32_t* list) { STRATA_PDL_ENTRY();
    __shared__ int32_t who[128];
    __shared__ int take[128];
    const int i = threadIdx.x, n = T * K;
    const int32_t e = i < n ? ids[(i % T) * K + i / T] : -1;
    const unsigned long long at = e >= 0 && e < 256 && res[e] < 0 ? alias[e] : 0ull;
    who[i] = e;
    __syncthreads();
    bool first = at != 0;
    for (int j = 0; j < i && first; ++j) first = who[j] != e;
    take[i] = first ? 1 : 0;
    __syncthreads();
    int before = 0;
    for (int j = 0; j < i; ++j) before += take[j];
    if (first && before < cap) {
        ptr[before] = at;
        list[2 + before] = e;
    }
    if (i == 127) {
        const int all = min(before + (first ? 1 : 0), cap);
        *count = all;
        list[1] = all;
        list[0] = layer;
    }
    __threadfence_system();
}

}  // namespace

void guess_pick(const int32_t* ids, int n_tok, int k, const int32_t* res_layer, const unsigned long long* alias, int layer,
                int cap, unsigned long long* ptr, int32_t* count, int32_t* list, void* stream) {
    pdl::launch(guess_pick_kernel, 1, 128, 0, (cudaStream_t) stream, ids, n_tok, k, res_layer, alias, layer, cap, ptr, count, list);
}

void guess_count(const float* guess, const int32_t* ids, const int32_t* res_layer, int n_tok, int k,
                 unsigned long long* out, void* stream) {
    pdl::launch(guess_count_kernel, 1, kThreads, 0, (cudaStream_t) stream, guess, ids, res_layer, n_tok, k, out);
}

}  // namespace strata::kernels
