// cuda_on_cpu.hpp - the little of CUDA the kernels of src/nemochonk/*.cuh use, on the CPU: a block's threads as threads of
// the host, a warp's shuffles and the block's barriers between them.  Included by their tests before the kernels.
#pragma once

#include <algorithm>
#include <atomic>
#include <barrier>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#define __global__ static
#define __device__ static
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __restrict__
struct float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct int2 { int x, y; };
struct uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct __half { uint16_t b; };
struct __half2 { __half x, y; };
static float __half2float(__half h) {
    const int e = (h.b >> 10) & 31, m = h.b & 1023;
    const float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m + 1024), e - 25);
    return h.b & 0x8000 ? -v : v;
}
static float2 __half22float2(__half2 h) { return {__half2float(h.x), __half2float(h.y)}; }
// (to the nearest, ties to even; values a half holds only as a normal number, or 0)
[[maybe_unused]] static __half __float2half(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f), a = u & 0x7fffffffu;
    if (a < 0x38800000u) return {(uint16_t) (u >> 16 & 0x8000u)};
    uint32_t h = (a - 0x38000000u) >> 13;
    const uint32_t rest = a & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;
    return {(uint16_t) ((u >> 16 & 0x8000u) | h)};
}
static float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
[[maybe_unused]] static uint32_t __float_as_uint(float f) { return std::bit_cast<uint32_t>(f); }
[[maybe_unused]] static int __popc(uint32_t v) { return std::popcount(v); }
using std::min;

struct Dim { int x = 0, y = 0; };
static thread_local Dim blockIdx, threadIdx;
static Dim blockDim, gridDim;   // (one launch at a time)
struct Warp {
    explicit Warp(int n) : sync(n) {}
    std::barrier<> sync;
    uint32_t v[32] = {};
};
static thread_local Warp* t_warp;
static thread_local std::barrier<>* t_block;
template <class T> static T warp_get(T v, int from) {   // lane `from`'s v, its own where there is none
    const int lane = threadIdx.x & 31;
    t_warp->v[lane] = std::bit_cast<uint32_t>(v);
    t_warp->sync.arrive_and_wait();
    const T r = std::bit_cast<T>(t_warp->v[from < 0 ? lane : from]);
    t_warp->sync.arrive_and_wait();
    return r;
}
template <class T> static T __shfl_xor_sync(unsigned, T v, int o) { return warp_get(v, (threadIdx.x & 31) ^ o); }
template <class T> static T __shfl_up_sync(unsigned, T v, int o) { return warp_get(v, (threadIdx.x & 31) - o); }
static void __syncthreads() { t_block->arrive_and_wait(); }
[[maybe_unused]] static void __threadfence_system() { std::atomic_thread_fence(std::memory_order_seq_cst); }
[[maybe_unused]] static uint32_t atomicAdd(uint32_t* p, uint32_t v) { return std::atomic_ref<uint32_t>(*p).fetch_add(v); }

// the kernel fn over a grid of blocks, one after another
static void launch(int gx, int gy, int threads, const std::function<void()>& fn) {
    blockDim = {threads, 1};
    gridDim = {gx, gy};
    for (int y = 0; y < gy; ++y)
        for (int x = 0; x < gx; ++x) {
            std::barrier<> block(threads);
            std::vector<std::unique_ptr<Warp>> warps;
            for (int w = 0; w < (threads + 31) / 32; ++w) warps.push_back(std::make_unique<Warp>(std::min(32, threads)));
            std::vector<std::thread> th;
            for (int t = 0; t < threads; ++t)
                th.emplace_back([&, t, x, y] {
                    blockIdx = {x, y};
                    threadIdx = {t, 0};
                    t_warp = warps[(size_t) t / 32].get();
                    t_block = &block;
                    fn();
                    t_warp->sync.arrive_and_drop();
                    block.arrive_and_drop();
                });
            for (auto& t : th) t.join();
        }
}
