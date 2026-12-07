// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path (Qwen3.8-Flash-Next), and the
// same kernel at 256 experts / 8 outputs (Qwen4 35B-A3B) as a second template instance.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/pdl.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
// NE experts (NE / 32 per lane), the top K of them (K <= 32: lane k writes weight k)
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    STRATA_PDL_ENTRY();
    static_assert(NE % 32 == 0 && NE / 32 <= 32 && K >= 1 && K <= 32, "native router: unsupported instance");
    constexpr int V = NE / 32;    // values per lane: 16 at 512 experts
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * NE; ids += (size_t) blockIdx.x * K; weights += (size_t) blockIdx.x * K;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    __syncthreads();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }
bool native_router_supported(int64_t n_expert, int64_t k) {
    return (n_expert == 512 && k == 10) || (n_expert == 256 && k == 8);
}
namespace {
void launch(const float* logits, int32_t* ids, float* weights, int n_tok, int64_t n_expert, int64_t k, void* stream) {
    const dim3 grid((unsigned) n_tok), block(32, 8);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (n_expert == 512 && k == 10) strata::kernels::pdl::launch(route<512, 10>, grid, block, 0, st, logits, ids, weights);
    else strata::kernels::pdl::launch(route<256, 8>, grid, block, 0, st, logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
void native_router_topk(const float* logits, int32_t* ids, float* weights, int64_t n_expert, int64_t k, void* stream) {
    if (!native_router_supported(n_expert, k))
        throw std::invalid_argument("native router: no kernel for this expert count and top-k");
    const size_t ln = (size_t) n_expert * 4, kn = (size_t) k * 4;
    if (!stream || !valid(logits, ln) || !valid(ids, kn) || !valid(weights, kn)
        || overlap(logits, ln, ids, kn) || overlap(logits, ln, weights, kn)
        || overlap(ids, kn, weights, kn))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    launch(logits, ids, weights, 1, n_expert, k, stream);
}
void native_router_topk_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int64_t n_expert, int64_t k,
                              void* stream) {
    if (!native_router_supported(n_expert, k))
        throw std::invalid_argument("native router (multi): no kernel for this expert count and top-k");
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,experts]/[n,k] buffers");
    launch(logits, ids, weights, n_tok, n_expert, k, stream);
}
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    native_router_topk(logits, ids, weights, 512, 10, stream);
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    native_router_topk_multi(logits, ids, weights, n_tok, 512, 10, stream);
}
}
