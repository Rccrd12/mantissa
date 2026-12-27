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

#define NEMO_ON_CPU 1   // (the kernels' inline assembly has a plain form for it)
#define __global__ static
#define __host__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __restrict__
#define __grid_constant__
struct float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct int2 { int x, y; };
struct int4 { int x, y, z, w; };
struct uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct __half { uint16_t b; };
struct __half2 { __half x, y; };
static float __half2float(__half h) {
    const int e = (h.b >> 10) & 31, m = h.b & 1023;
    const float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m + 1024), e - 25);
    return h.b & 0x8000 ? -v : v;
}
[[maybe_unused]] static float2 __half22float2(__half2 h) { return {__half2float(h.x), __half2float(h.y)}; }
// (to the nearest, ties to even; values a half holds only as a normal number, or 0)
[[maybe_unused]] static __half __float2half(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f), a = u & 0x7fffffffu;
    if (a < 0x38800000u) return {(uint16_t) (u >> 16 & 0x8000u)};
    uint32_t h = (a - 0x38000000u) >> 13;
    const uint32_t rest = a & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;
    return {(uint16_t) ((u >> 16 & 0x8000u) | h)};
}
[[maybe_unused]] static float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
[[maybe_unused]] static uint32_t __float_as_uint(float f) { return std::bit_cast<uint32_t>(f); }
[[maybe_unused]] static float __int_as_float(int v) { return std::bit_cast<float>(v); }
[[maybe_unused]] static float __uint_as_float(uint32_t v) { return std::bit_cast<float>(v); }
[[maybe_unused]] alignas(16) static uint4 cpu_shared[8192];   // (a block's dynamic shared memory: one block at a time)
[[maybe_unused]] static __half __ushort_as_half(unsigned short v) { return {v}; }
[[maybe_unused]] static unsigned short __half_as_ushort(__half h) { return h.b; }
[[maybe_unused]] static int __popc(uint32_t v) { return std::popcount(v); }
[[maybe_unused]] static int __float2int_rn(float f) { return (int) std::nearbyint(f); }
[[maybe_unused]] static int __dp4a(int a, int b, int c) {   // (signed bytes)
    for (int i = 0; i < 4; ++i) c += (int) (int8_t) (a >> (8 * i)) * (int8_t) (b >> (8 * i));
    return c;
}
[[maybe_unused]] static uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint64_t v = (uint64_t) y << 32 | x;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= (uint32_t) (v >> (8 * (s >> (4 * i) & 7)) & 255) << (8 * i);
    return r;
}
using std::max;
using std::min;

struct Dim { int x = 0, y = 0; };
static thread_local Dim blockIdx, threadIdx;
static Dim blockDim, gridDim;   // (one launch at a time)
struct Warp {
    explicit Warp(int n) : sync(n) {}
    std::barrier<> sync;
    uint32_t v[32] = {}, m[32][6] = {};
};
static thread_local Warp* t_warp;
static thread_local std::barrier<>* t_block;
template <class T> static T warp_get(T v, int from) {   // lane `from`'s v, its own where there is none
    const int lane = threadIdx.x & 31;
    t_warp->v[lane] = std::bit_cast<uint32_t>(v);
    t_warp->sync.arrive_and_wait();
    const T r = std::bit_cast<T>(t_warp->v[from < 0 || from > 31 ? lane : from]);
    t_warp->sync.arrive_and_wait();
    return r;
}
template <class T> static T __shfl_xor_sync(unsigned, T v, int o) { return warp_get(v, (threadIdx.x & 31) ^ o); }
template <class T> static T __shfl_up_sync(unsigned, T v, int o) { return warp_get(v, (threadIdx.x & 31) - o); }
template <class T> static T __shfl_down_sync(unsigned, T v, int o) { return warp_get(v, (threadIdx.x & 31) + o); }
[[maybe_unused]] static uint32_t __ballot_sync(uint32_t mask, bool b) {
    uint32_t r = 0;
    for (int i = 0; i < 32; ++i) r |= (uint32_t) (warp_get<uint32_t>(b, i) & 1u) << i;
    return r & mask;
}
// mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32, c += a b^T: a [16][32], b [8][32], c [16][8], each lane with its fragments
[[maybe_unused]] static void cpu_mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const int lane = threadIdx.x & 31;
    const uint32_t mine[6] = {a[0], a[1], a[2], a[3], b0, b1};
    std::copy(mine, mine + 6, t_warp->m[lane]);
    t_warp->sync.arrive_and_wait();
    for (int l = 0; l < 4; ++l) {
        const int row = lane / 4, col = lane % 4 * 2 + l % 2;
        for (int k = 0; k < 8; ++k) {   // (words of four)
            const uint32_t x = t_warp->m[row * 4 + k % 4][k / 4 * 2 + l / 2], y = t_warp->m[col * 4 + k % 4][4 + k / 4];
            for (int i = 0; i < 4; ++i) c[l] += (int) (int8_t) (x >> (8 * i)) * (int8_t) (y >> (8 * i));
        }
    }
    t_warp->sync.arrive_and_wait();
}
// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (or bf16.bf16), c += a b: a [16][16], b [16][8], c [16][8]; value: of
// the low 16 bits
template <class F> static void cpu_mma_16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, F&& value) {
    const int lane = threadIdx.x & 31;
    const uint32_t mine[6] = {a[0], a[1], a[2], a[3], b0, b1};
    std::copy(mine, mine + 6, t_warp->m[lane]);
    t_warp->sync.arrive_and_wait();
    for (int l = 0; l < 4; ++l) {
        const int row = lane / 4, col = lane % 4 * 2 + l % 2;
        for (int k = 0; k < 8; ++k) {   // (words of two)
            const uint32_t x = t_warp->m[row * 4 + k % 4][k / 4 * 2 + l / 2], y = t_warp->m[col * 4 + k % 4][4 + k / 4];
            for (int i = 0; i < 2; ++i) c[l] += value(x >> (16 * i) & 0xffffu) * value(y >> (16 * i) & 0xffffu);
        }
    }
    t_warp->sync.arrive_and_wait();
}
[[maybe_unused]] static void __syncwarp() { t_warp->sync.arrive_and_wait(); }
static void __syncthreads() { t_block->arrive_and_wait(); }
template <class T> static T __ldcv(const T* p) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return *p;
}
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
