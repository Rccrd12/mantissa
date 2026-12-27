// src/kernels/cuda/head2.cu - see include/strata/kernels/head2.hpp.
#include "strata/kernels/head2.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int kH2Threads = 256, kH2Bins = 1024;
// A tile, 32 rows: `Words` words a row for the first pass, interleaved by row, then `Low` words a row, row by row.  Of each
// super-block the first pass takes four words of high bits (byte k of blocks 4n .. 4n + 3 has the two high bits of
// their value k, as Q6_K's qh) and one of scales.
template <int TYPE> struct H2;
template <> struct H2<14> { static constexpr int Sb = 210, Words = 41, Low = 64; };   // Q6_K: the eight d's in word 40
template <> struct H2<13> { static constexpr int Sb = 176, Words = 40, Low = 48; };   // Q5_K: d, dmin, scales as they are
template <int TYPE> constexpr int kH2Tile = 32 * 8 * H2<TYPE>::Sb;
constexpr float kH2Low = -64.0f, kH2Per = 8.0f;   // a score's bin: eight a unit from -64 on

struct H2Block { __half2 d; uint32_t v[8]; };   // a q8_1 block: d and d times the sum (unused), 32 codes

__device__ __forceinline__ int h2_byte(const uint4& w, int i) {
    const uint32_t u = i < 8 ? (i < 4 ? w.x : w.y) : (i < 12 ? w.z : w.w);
    return (int) (int8_t) (uint8_t) (u >> (8 * (i & 3)));
}
__device__ __forceinline__ float h2_half(const uint4& w, int i) {
    const uint32_t u = i < 4 ? (i < 2 ? w.x : w.y) : (i < 6 ? w.z : w.w);
    return __half2float(__ushort_as_half((unsigned short) (u >> (16 * (i & 1)))));
}
__device__ __forceinline__ int h2_dot(uint4 a, uint4 b) {
    return __dp4a((int) a.x, (int) b.x, __dp4a((int) a.y, (int) b.y, __dp4a((int) a.z, (int) b.z, __dp4a((int) a.w, (int) b.w, 0))));
}
__device__ __forceinline__ uint4 h2_high(uint4 w, int sh) {   // block i's two high bits of the word's 16 values
    return make_uint4((w.x >> sh) & 0x03030303u, (w.y >> sh) & 0x03030303u, (w.z >> sh) & 0x03030303u,
                      (w.w >> sh) & 0x03030303u);
}
__device__ __forceinline__ int h2_bin(float v) {
    const float b = (v - kH2Low) * kH2Per;
    return b >= (float) kH2Bins ? kH2Bins - 1 : b > 0.0f ? (int) b : 0;   // (a NaN: 0)
}

// Q5_K: the scale and the min of block b, 6 bits each, from its super-block's first word
__device__ __forceinline__ void h2_scale_min(const uint4& w, int b, int& sc, int& m) {
    const int sh = 8 * (b & 3);
    if (b < 4) { sc = (int) (w.y >> sh) & 63; m = (int) (w.z >> sh) & 63; return; }
    sc = (int) ((w.w >> sh) & 15u) | (int) ((w.y >> (sh + 6)) & 3u) << 4;
    m = (int) ((w.w >> (sh + 4)) & 15u) | (int) ((w.z >> (sh + 6)) & 3u) << 4;
}

// ---- the layout: a block a tile
template <int TYPE>
__global__ void __launch_bounds__(kH2Threads) head2_layout_kernel(const uint4* src, uint4* dst) {
    constexpr int SB = H2<TYPE>::Sb, W = H2<TYPE>::Words, L = H2<TYPE>::Low, ROW = 8 * SB;
    extern __shared__ uint4 smem[];
    const size_t tile = (size_t) blockIdx.x * (kH2Tile<TYPE> / 16);
    for (int i = threadIdx.x; i < kH2Tile<TYPE> / 16; i += kH2Threads) smem[i] = src[tile + i];
    __syncthreads();
    const uint8_t* rows = (const uint8_t*) smem;
    auto word = [&](int off) {   // 16 bytes from any even offset
        uint32_t u[4];
        for (int k = 0; k < 4; ++k)
            u[k] = (uint32_t) *(const uint16_t*) (rows + off + 4 * k) | (uint32_t) *(const uint16_t*) (rows + off + 4 * k + 2) << 16;
        return make_uint4(u[0], u[1], u[2], u[3]);
    };
    auto code = [&](const uint8_t* sb, int block, int k) {   // Q5_K: value k of a super-block's block, 0-31
        return ((sb[48 + 32 * (block >> 1) + k] >> (4 * (block & 1))) & 15) | ((sb[16 + k] >> block) & 1) << 4;
    };
    for (int i = threadIdx.x; i < 32 * (W + L); i += kH2Threads) {
        const bool first = i < 32 * W;
        const int k = i - 32 * W, row = first ? i % 32 : k / L, w = first ? i / 32 : k % L;
        uint4 v;
        if constexpr (TYPE == 14) {
            if (!first) v = word(row * ROW + SB * (w / 8) + 16 * (w % 8));
            else if (w < 40) v = word(row * ROW + SB * (w / 5) + 128 + 16 * (w % 5));   // the high bits, then the scales
            else {
                uint32_t u[4];
                for (int j = 0; j < 4; ++j)
                    u[j] = (uint32_t) *(const uint16_t*) (rows + row * ROW + SB * (2 * j) + 208) |
                           (uint32_t) *(const uint16_t*) (rows + row * ROW + SB * (2 * j + 1) + 208) << 16;
                v = make_uint4(u[0], u[1], u[2], u[3]);
            }
        } else {
            const uint8_t* sb = rows + row * ROW + SB * (first ? w / 5 : w / 6);
            const int p = first ? w % 5 : w % 6;
            if (first && p == 4) v = word((int) (sb - rows));
            else {
                uint32_t u[4] = {0, 0, 0, 0};
                for (int o = 0; o < 16; ++o) {
                    int b = 0;
                    if (first)         // the two high bits: values o or 16 + o of four blocks
                        for (int j = 0; j < 4; ++j) b |= (code(sb, 4 * (p >> 1) + j, 16 * (p & 1) + o) >> 3) << (2 * j);
                    else if (p < 4)    // the two low bits of blocks 2p and 2p + 1: values o and 16 + o
                        for (int j = 0; j < 4; ++j) b |= (code(sb, 2 * p + (j >> 1), 16 * (j & 1) + o) & 3) << (2 * j);
                    else               // the middle bit of four blocks: values o and 16 + o
                        for (int j = 0; j < 8; ++j) b |= ((code(sb, 4 * (p - 4) + (j >> 1), 16 * (j & 1) + o) >> 2) & 1) << j;
                    u[o >> 2] |= (uint32_t) b << (8 * (o & 3));
                }
                v = make_uint4(u[0], u[1], u[2], u[3]);
            }
        }
        dst[tile + i] = v;
    }
}

// ---- the first pass.  A lane a row, a warp a tile.  Q6_K: value = 16 high + low - 32 with low taken as 7.5, so a half
// block's term is d * scale * d8 * (16 dot(high, x) - 24.5 sum(x)).  Q5_K: 8 high + 3.5, and less dmin * min * d8 * sum(x).
template <int TYPE, int NC>
__global__ void __launch_bounds__(kH2Threads)
head2_rough_kernel(const uint4* __restrict__ w, const H2Block* __restrict__ x, float* __restrict__ y, int n_out,
                   const float* __restrict__ bias, uint32_t* __restrict__ count) { STRATA_PDL_ENTRY();
    constexpr float kHigh = TYPE == 14 ? 16.0f : 8.0f, kRest = TYPE == 14 ? -24.5f : 3.5f;
    extern __shared__ uint4 smem[];
    uint4* codes = smem;                                                    // [column][block][half]
    float2* coef = (float2*) (codes + NC * 128);                            // [column][block][half]
    uint32_t* bins = (uint32_t*) (coef + NC * 128);                         // [column][bin / 2], 16 bits a bin
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < NC * 64; i += kH2Threads) {
        const H2Block& b = x[i];
        const float d = __half2float(b.d.x);
        for (int h = 0; h < 2; ++h) {
            const uint4 v = make_uint4(b.v[4 * h], b.v[4 * h + 1], b.v[4 * h + 2], b.v[4 * h + 3]);
            codes[2 * i + h] = v;
            coef[2 * i + h] = make_float2(kHigh * d, kRest * d * (float) h2_dot(make_uint4(0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u), v));
        }
    }
    for (int i = tid; i < NC * (kH2Bins / 2); i += kH2Threads) bins[i] = 0;
    __syncthreads();
    const int warps = (int) gridDim.x * (kH2Threads / 32), tiles = n_out / 32;
    for (int tile = warp * (int) gridDim.x + (int) blockIdx.x; tile < tiles; tile += warps) {
        const uint4* p = w + (size_t) tile * (kH2Tile<TYPE> / 16) + lane;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        uint4 ds;
        if constexpr (TYPE == 14) ds = p[40 * 32];
        uint4 q[5];
#pragma unroll
        for (int k = 0; k < 5; ++k) q[k] = p[k * 32];
        for (int s = 0; s < 8; ++s) {
            uint4 next[5];   // the super-block after this one, asked for before this one is worked on
            if (s < 7)
#pragma unroll
                for (int k = 0; k < 5; ++k) next[k] = p[(5 * (s + 1) + k) * 32];
            const float d = TYPE == 14 ? h2_half(ds, s) : h2_half(q[4], 0);
#pragma unroll
            for (int h = 0; h < 4; ++h)          // 16 bytes of high bits: four blocks' values 0-15 or 16-31
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int b = 4 * (h >> 1) + i, e = h & 1;
                    const uint4 hi = h2_high(q[h], 2 * i);
                    float f, g = 0.0f;
                    if constexpr (TYPE == 14) f = d * (float) h2_byte(q[4], 2 * b + e);
                    else {
                        int sc, m;
                        h2_scale_min(q[4], b, sc, m);
                        f = d * (float) sc;
                        g = f - h2_half(q[4], 1) * (float) m * (1.0f / kRest);
                    }
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const int k = c * 128 + 16 * s + 2 * b + e;
                        const float2 a = coef[k];
                        if constexpr (TYPE == 14) acc[c] += f * (a.x * (float) h2_dot(hi, codes[k]) + a.y);
                        else acc[c] += f * a.x * (float) h2_dot(hi, codes[k]) + g * a.y;
                    }
                }
#pragma unroll
            for (int k = 0; k < 5; ++k) q[k] = next[k];
        }
        const int row = tile * 32 + lane;
        const float add = bias != nullptr ? bias[row] : 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            y[(size_t) c * n_out + row] = acc[c];
            const int b = h2_bin(acc[c] + add);
            atomicAdd(&bins[c * (kH2Bins / 2) + (b >> 1)], 1u << (16 * (b & 1)));
        }
    }
    __syncthreads();
    for (int i = tid; i < NC * kH2Bins; i += kH2Threads) {
        const uint32_t n = (bins[i >> 1] >> (16 * (i & 1))) & 0xffffu;
        if (n != 0) atomicAdd(&count[i], n);
    }
}

// ---- the exact score of one row by a warp.  Lanes 2u and 2u + 1 take half super-block u % 4 of chunk u / 4 (512 values),
// four blocks of 32: dense_tc's float operations in the order of its tiled kernel's eight warps.
__device__ __forceinline__ float h2_sum8(float acc, int lane) {
    // lanes 17, 19 .. 31 hold the eight warps' sums w0 .. w7: ((w0 + w4) + (w1 + w5)) + ((w2 + w6) + (w3 + w7))
    acc += __shfl_sync(0xffffffffu, acc, (lane + 8) & 31);
    acc += __shfl_sync(0xffffffffu, acc, (lane + 2) & 31);
    acc += __shfl_sync(0xffffffffu, acc, (lane + 4) & 31);
    return __shfl_sync(0xffffffffu, acc, 17);
}

__device__ __forceinline__ float h2_exact_q5(const uint4* tile, int row, const uint4* codes, const float* d8, const int* sums) {
    const int lane = threadIdx.x & 31, u = lane >> 1, h = lane & 1, c = u >> 2, hb = u & 3;
    const int s = 2 * c + (hb >> 1), n = hb & 1;
    const uint4* low = tile + 32 * H2<13>::Words + row * H2<13>::Low + 6 * s;
    const uint4* high = tile + row;
    const uint4 h0 = high[(5 * s + 2 * n) * 32], h1 = high[(5 * s + 2 * n + 1) * 32], sm = high[(5 * s + 4) * 32];
    const uint4 two = low[2 * n + h], mid = low[4 + n];
    const float d = h2_half(sm, 0), dmin = h2_half(sm, 1);
    float term[2], dx[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {   // block 4n + 2h + j
        const int i = 2 * h + j, k = 8 * s + 4 * n + i;
        auto five = [&](uint32_t hi, uint32_t lo, uint32_t md, int e) {
            return ((hi >> (2 * i)) & 0x03030303u) << 3 | ((md >> (2 * i + e)) & 0x01010101u) << 2 |
                   ((lo >> (4 * j + 2 * e)) & 0x03030303u);
        };
        const uint4 v0 = make_uint4(five(h0.x, two.x, mid.x, 0), five(h0.y, two.y, mid.y, 0), five(h0.z, two.z, mid.z, 0),
                                    five(h0.w, two.w, mid.w, 0));
        const uint4 v1 = make_uint4(five(h1.x, two.x, mid.x, 1), five(h1.y, two.y, mid.y, 1), five(h1.z, two.z, mid.z, 1),
                                    five(h1.w, two.w, mid.w, 1));
        int sc, m;
        h2_scale_min(sm, 4 * n + i, sc, m);
        const float f1 = d * (float) sc, f2 = dmin * (float) m;
        term[j] = fmaf(f1, (float) (h2_dot(v0, codes[2 * k]) + h2_dot(v1, codes[2 * k + 1])), -(f2 * (float) sums[k]));
        dx[j] = d8[k];
    }
    // a warp's sum: its eight blocks one after the other, lanes l, l + 1, l + 16, l + 17
    float acc = fmaf(dx[1], term[1], fmaf(dx[0], term[0], 0.0f));
    float before = __shfl_sync(0xffffffffu, acc, lane & ~1);
    if (h == 1) acc = fmaf(dx[1], term[1], fmaf(dx[0], term[0], before));
    before = __shfl_sync(0xffffffffu, acc, (lane & 15) | 1);
    if (lane >= 16) acc = fmaf(dx[1], term[1], fmaf(dx[0], term[0], before));
    before = __shfl_sync(0xffffffffu, acc, lane & ~1);
    if (lane >= 16 && h == 1) acc = fmaf(dx[1], term[1], fmaf(dx[0], term[0], before));
    return h2_sum8(acc, lane);
}

__device__ __forceinline__ float h2_exact_q6(const uint4* tile, int row, const uint4* codes, const float* d8) {
    const int lane = threadIdx.x & 31, u = lane >> 1, h = lane & 1, c = u >> 2, hb = u & 3;
    const int s = 2 * c + (hb >> 1), n = hb & 1;
    const uint4* low = tile + 32 * H2<14>::Words + row * H2<14>::Low + 8 * s + 4 * n;
    const uint4* high = tile + row;
    const uint4 h0 = high[(5 * s + 2 * n) * 32], h1 = high[(5 * s + 2 * n + 1) * 32], sc = high[(5 * s + 4) * 32];
    const float d = h2_half(high[40 * 32], s);
    int sum[2];
    float dx[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {   // block 4n + 2h + j: low bits' nibble h of 32 bytes, high bits 2 (2h + j)
        const int i = 2 * h + j, k = 8 * s + 4 * n + i;
        const uint4 l0 = low[2 * j], l1 = low[2 * j + 1];
        const uint4 b0 = h2_high(h0, 2 * i), b1 = h2_high(h1, 2 * i), x0 = codes[2 * k], x1 = codes[2 * k + 1];
        const int sh = 4 * h;
        auto six = [&](uint32_t l, uint32_t b) {   // the 6-bit codes less 32
            return ((((l >> sh) & 0x0f0f0f0fu) | (b << 4) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        };
        const int e0 = h2_dot(make_uint4(six(l0.x, b0.x), six(l0.y, b0.y), six(l0.z, b0.z), six(l0.w, b0.w)), x0);
        const int e1 = h2_dot(make_uint4(six(l1.x, b1.x), six(l1.y, b1.y), six(l1.z, b1.z), six(l1.w, b1.w)), x1);
        sum[j] = h2_byte(sc, 8 * n + 2 * i) * e0 + h2_byte(sc, 8 * n + 2 * i + 1) * e1;
        dx[j] = d8[k];
    }
    float part = fmaf(dx[1], (float) sum[1], dx[0] * (float) sum[0]);
    const float before = __shfl_sync(0xffffffffu, part, lane & ~1);
    if (h == 1) part = fmaf(dx[1], (float) sum[1], fmaf(dx[0], (float) sum[0], before));
    float acc = d * part;
    const float first = __shfl_sync(0xffffffffu, acc, lane & 15);
    if (lane >= 16) acc = fmaf(d, part, first);
    return h2_sum8(acc, lane);
}

template <int TYPE>
__global__ void __launch_bounds__(kH2Threads)
head2_exact_kernel(const uint4* __restrict__ w, const H2Block* __restrict__ x, float* __restrict__ y, int n_out, int nc,
                   const float* __restrict__ bias, int want, uint32_t* count) { STRATA_PDL_ENTRY();
    __shared__ uint4 codes[kHead2MaxCols * 128];
    __shared__ float d8[kHead2MaxCols * 64];
    __shared__ int sums[TYPE == 13 ? kHead2MaxCols * 64 : 1];   // Q5_K: the sums of the blocks' codes
    __shared__ int from[kHead2MaxCols];
    __shared__ uint32_t last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < nc * 64; i += kH2Threads) {
        const H2Block& b = x[i];
        d8[i] = __half2float(b.d.x);
        int sum = 0;
        for (int h = 0; h < 2; ++h) {
            codes[2 * i + h] = make_uint4(b.v[4 * h], b.v[4 * h + 1], b.v[4 * h + 2], b.v[4 * h + 3]);
            sum += h2_dot(make_uint4(0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u), codes[2 * i + h]);
        }
        if constexpr (TYPE == 13) sums[i] = sum;
    }
    if (warp < nc) {   // column `warp`: the highest bin with `want` words in it and above
        const uint4* col = (const uint4*) (count + warp * kH2Bins);
        auto up_from = [&](uint32_t v) {   // the sum of lanes lane .. 31
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const uint32_t o = __shfl_sync(0xffffffffu, v, (lane + d) & 31);
                if (lane + d < 32) v += o;
            }
            return v;
        };
        uint32_t v = 0;
        for (int k = 0; k < 8; ++k) { const uint4 a = col[lane * 8 + k]; v += a.x + a.y + a.z + a.w; }
        v = up_from(v);
        const int g = 31 - __clz((int) (__ballot_sync(0xffffffffu, v >= (uint32_t) want) | 1u));
        const uint32_t above = g < 31 ? __shfl_sync(0xffffffffu, v, (g + 1) & 31) : 0u;
        const uint32_t in = up_from(count[warp * kH2Bins + 32 * g + lane]);
        const int b = 32 * g + 31 - __clz((int) (__ballot_sync(0xffffffffu, above + in >= (uint32_t) want) | 1u));
        if (lane == 0) from[warp] = want >= n_out ? 0 : b;
    }
    __syncthreads();
    // the last block to have read the counts zeroes them for the next call
    uint32_t* done = count + kHead2MaxCols * kH2Bins;
    if (tid == 0) last = atomicAdd(done, 1u) + 1u == gridDim.x;
    __syncthreads();
    if (last) {
        for (int i = tid; i < nc * kH2Bins; i += kH2Threads) count[i] = 0;
        if (tid == 0) *done = 0;
    }
    const int warps = (int) gridDim.x * (kH2Threads / 32), tiles = n_out / 32;
    for (int tile = warp * (int) gridDim.x + (int) blockIdx.x; tile < tiles; tile += warps) {
        const uint4* p = w + (size_t) tile * (kH2Tile<TYPE> / 16);
        const float add = bias != nullptr ? bias[tile * 32 + lane] : 0.0f;
        for (int c = 0; c < nc; ++c) {
            float* out = y + (size_t) c * n_out + tile * 32;
            const bool keep = h2_bin(out[lane] + add) >= from[c];
            if (!keep) out[lane] = __int_as_float((int) 0xff800000);
            for (uint32_t m = __ballot_sync(0xffffffffu, keep); m != 0; m &= m - 1) {
                const int row = __ffs((int) m) - 1;
                float v;
                if constexpr (TYPE == 13) v = h2_exact_q5(p, row, codes + c * 128, d8 + c * 64, sums + c * 64);
                else v = h2_exact_q6(p, row, codes + c * 128, d8 + c * 64);
                if (lane == row) out[row] = v;
            }
        }
    }
}

int sms() {
    static const int n = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v;
    }();
    return n;
}

void check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "mantissa head2: %s: %s\n", what, cudaGetErrorString(e));
    std::abort();
}

// as many blocks as the card holds at once
template <class F>
int grid(F* kernel, size_t smem, int tiles) {
    int occ = 0;
    if (smem > 48 * 1024) check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "shared memory");
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, kH2Threads, smem), "occupancy");
    return std::min(std::max(occ, 1) * sms(), (tiles + 7) / 8);
}

template <int TYPE, int NC>
void rough(const void* w, const void* x, float* y, int n_out, const float* bias, void* counts, cudaStream_t s) {
    const size_t smem = (size_t) NC * (128 * 16 + 128 * 8 + kH2Bins * 2);
    const int g = grid(head2_rough_kernel<TYPE, NC>, smem, n_out / 32);
    pdl::launch(head2_rough_kernel<TYPE, NC>, dim3((unsigned) g), dim3(kH2Threads), smem, s, (const uint4*) w,
                (const H2Block*) x, y, n_out, bias, (uint32_t*) counts);
}

template <int TYPE>
void layout(const void* src, void* dst, int n_out, cudaStream_t s) {
    check(cudaFuncSetAttribute(head2_layout_kernel<TYPE>, cudaFuncAttributeMaxDynamicSharedMemorySize, kH2Tile<TYPE>),
          "shared memory");
    head2_layout_kernel<TYPE><<<n_out / 32, kH2Threads, kH2Tile<TYPE>, s>>>((const uint4*) src, (uint4*) dst);
    check(cudaGetLastError(), "the layout");
}

template <int TYPE>
void logits(const void* w, const void* x, float* y, int n_out, int n_tok, const float* bias, int want, void* counts,
            cudaStream_t s) {
    switch (n_tok) {
        case 1: rough<TYPE, 1>(w, x, y, n_out, bias, counts, s); break;
        case 2: rough<TYPE, 2>(w, x, y, n_out, bias, counts, s); break;
        case 3: rough<TYPE, 3>(w, x, y, n_out, bias, counts, s); break;
        case 4: rough<TYPE, 4>(w, x, y, n_out, bias, counts, s); break;
        case 5: rough<TYPE, 5>(w, x, y, n_out, bias, counts, s); break;
        case 6: rough<TYPE, 6>(w, x, y, n_out, bias, counts, s); break;
        case 7: rough<TYPE, 7>(w, x, y, n_out, bias, counts, s); break;
        case 8: rough<TYPE, 8>(w, x, y, n_out, bias, counts, s); break;
        default: std::fprintf(stderr, "mantissa head2: %d tokens\n", n_tok); std::abort();
    }
    const int g = grid(head2_exact_kernel<TYPE>, 0, n_out / 32);
    pdl::launch(head2_exact_kernel<TYPE>, dim3((unsigned) g), dim3(kH2Threads), 0, s, (const uint4*) w, (const H2Block*) x, y,
                n_out, n_tok, bias, std::min(want, n_out), (uint32_t*) counts);
    check(cudaPeekAtLastError(), "launch");
}

}  // namespace

bool head2_supported(int type, int n_in, int n_out, const void* w) noexcept {
    return (type == 13 || type == 14) && n_in == 2048 && n_out >= 32 && n_out % 32 == 0 && ((uintptr_t) w & 15) == 0;
}

size_t head2_count_bytes() { return (size_t) (kHead2MaxCols * kH2Bins + 4) * 4; }

void head2_layout(int type, const void* src, void* dst, int n_out, void* stream) {
    type == 13 ? layout<13>(src, dst, n_out, (cudaStream_t) stream) : layout<14>(src, dst, n_out, (cudaStream_t) stream);
}

void head2_logits(int type, const void* w, const void* x, float* y, int n_out, int n_tok, const float* bias, int want,
                  void* counts, void* stream) {
    type == 13 ? logits<13>(w, x, y, n_out, n_tok, bias, want, counts, (cudaStream_t) stream)
               : logits<14>(w, x, y, n_out, n_tok, bias, want, counts, (cudaStream_t) stream);
}

}  // namespace strata::kernels
