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

}  // namespace

void guess_count(const float* guess, const int32_t* ids, const int32_t* res_layer, int n_tok, int k,
                 unsigned long long* out, void* stream) {
    pdl::launch(guess_count_kernel, 1, kThreads, 0, (cudaStream_t) stream, guess, ids, res_layer, n_tok, k, out);
}

}  // namespace strata::kernels
