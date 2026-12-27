// src/kernels/cuda/head2.cuh - the kernels of head2.cu (see include/strata/kernels/head2.hpp), apart so that their test
// can run them on the CPU.
#pragma once

namespace strata::kernels {
namespace {

constexpr int kH2Threads = 256, kH2Bins = 1024, kH2Words = 41, kH2Row = 1680;
constexpr int kH2Tile = 32 * kH2Row;   // bytes of 32 rows: 41 * 512 of the first pass's words, then 32 * 1024 of low bits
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

// ---- the layout: a block a tile
__global__ void __launch_bounds__(kH2Threads) head2_layout_kernel(const uint4* src, uint4* dst) {
    extern __shared__ uint4 smem[];
    const size_t tile = (size_t) blockIdx.x * (kH2Tile / 16);
    for (int i = threadIdx.x; i < kH2Tile / 16; i += kH2Threads) smem[i] = src[tile + i];
    __syncthreads();
    const uint8_t* rows = (const uint8_t*) smem;
    auto word = [&](int off) {   // 16 bytes from any even offset
        uint32_t u[4];
        for (int k = 0; k < 4; ++k)
            u[k] = (uint32_t) *(const uint16_t*) (rows + off + 4 * k) | (uint32_t) *(const uint16_t*) (rows + off + 4 * k + 2) << 16;
        return make_uint4(u[0], u[1], u[2], u[3]);
    };
    for (int i = threadIdx.x; i < 32 * (kH2Words + 64); i += kH2Threads) {
        if (i < 32 * kH2Words) {
            const int w = i / 32, row = (i % 32) * kH2Row, s = w / 5, p = w % 5;
            uint4 v;
            if (w < 40) v = word(row + 210 * s + 128 + 16 * p);   // the high bits, then the scales
            else {
                uint32_t u[4];
                for (int k = 0; k < 4; ++k)
                    u[k] = (uint32_t) *(const uint16_t*) (rows + row + 210 * (2 * k) + 208) |
                           (uint32_t) *(const uint16_t*) (rows + row + 210 * (2 * k + 1) + 208) << 16;
                v = make_uint4(u[0], u[1], u[2], u[3]);
            }
            dst[tile + i] = v;
        } else {
            const int k = i - 32 * kH2Words, row = k / 64, w = k % 64;
            dst[tile + i] = word(row * kH2Row + 210 * (w / 8) + 16 * (w % 8));
        }
    }
}

// ---- the first pass.  A lane a row, a warp a tile: value = 16 high + low - 32 with low taken as 7.5, so a half
// block's term is d * scale * d8 * (16 dot(high, x) - 24.5 sum(x)).
template <int NC>
__global__ void __launch_bounds__(kH2Threads)
head2_rough_kernel(const uint4* __restrict__ w, const H2Block* __restrict__ x, float* __restrict__ y, int n_out,
                   const float* __restrict__ bias, uint32_t* __restrict__ count) { STRATA_PDL_ENTRY();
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
            coef[2 * i + h] = make_float2(16.0f * d, -24.5f * d * (float) h2_dot(make_uint4(0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u), v));
        }
    }
    for (int i = tid; i < NC * (kH2Bins / 2); i += kH2Threads) bins[i] = 0;
    __syncthreads();
    const int warps = (int) gridDim.x * (kH2Threads / 32), tiles = n_out / 32;
    for (int tile = warp * (int) gridDim.x + (int) blockIdx.x; tile < tiles; tile += warps) {
        const uint4* p = w + (size_t) tile * (kH2Tile / 16) + lane;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        const uint4 ds = p[40 * 32];
        uint4 q[5];
#pragma unroll
        for (int k = 0; k < 5; ++k) q[k] = p[k * 32];
        for (int s = 0; s < 8; ++s) {
            uint4 next[5];   // the super-block after this one, asked for before this one is worked on
            if (s < 7)
#pragma unroll
                for (int k = 0; k < 5; ++k) next[k] = p[(5 * (s + 1) + k) * 32];
            const float d = h2_half(ds, s);
#pragma unroll
            for (int h = 0; h < 4; ++h)          // 16 bytes of high bits: four blocks' values 0-15 or 16-31
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int b = 4 * (h >> 1) + i, e = h & 1;
                    const uint4 hi = h2_high(q[h], 2 * i);
                    const float f = d * (float) h2_byte(q[4], 2 * b + e);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const int k = c * 128 + 16 * s + 2 * b + e;
                        const float2 a = coef[k];
                        acc[c] += f * (a.x * (float) h2_dot(hi, codes[k]) + a.y);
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
__device__ __forceinline__ float h2_exact(const uint4* tile, int row, const uint4* codes, const float* d8) {
    const int lane = threadIdx.x & 31, u = lane >> 1, h = lane & 1, c = u >> 2, hb = u & 3;
    const int s = 2 * c + (hb >> 1), n = hb & 1;
    const uint4* low = tile + 32 * kH2Words + row * 64 + 8 * s + 4 * n;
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
    // lanes 17, 19 .. 31 hold the eight warps' sums w0 .. w7: ((w0 + w4) + (w1 + w5)) + ((w2 + w6) + (w3 + w7))
    acc += __shfl_sync(0xffffffffu, acc, (lane + 8) & 31);
    acc += __shfl_sync(0xffffffffu, acc, (lane + 2) & 31);
    acc += __shfl_sync(0xffffffffu, acc, (lane + 4) & 31);
    return __shfl_sync(0xffffffffu, acc, 17);
}

__global__ void __launch_bounds__(kH2Threads)
head2_exact_kernel(const uint4* __restrict__ w, const H2Block* __restrict__ x, float* __restrict__ y, int n_out, int nc,
                   const float* __restrict__ bias, int want, uint32_t* count) { STRATA_PDL_ENTRY();
    __shared__ uint4 codes[kHead2MaxCols * 128];
    __shared__ float d8[kHead2MaxCols * 64];
    __shared__ int from[kHead2MaxCols];
    __shared__ uint32_t last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < nc * 64; i += kH2Threads) {
        const H2Block& b = x[i];
        d8[i] = __half2float(b.d.x);
        for (int h = 0; h < 2; ++h) codes[2 * i + h] = make_uint4(b.v[4 * h], b.v[4 * h + 1], b.v[4 * h + 2], b.v[4 * h + 3]);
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
        const uint4* p = w + (size_t) tile * (kH2Tile / 16);
        const float add = bias != nullptr ? bias[tile * 32 + lane] : 0.0f;
        for (int c = 0; c < nc; ++c) {
            float* out = y + (size_t) c * n_out + tile * 32;
            const bool keep = h2_bin(out[lane] + add) >= from[c];
            if (!keep) out[lane] = __int_as_float((int) 0xff800000);
            for (uint32_t m = __ballot_sync(0xffffffffu, keep); m != 0; m &= m - 1) {
                const int row = __ffs((int) m) - 1;
                const float v = h2_exact(p, row, codes + c * 128, d8 + c * 64);
                if (lane == row) out[row] = v;
            }
        }
    }
}

// a block a token: what the words without a score would have changed
__global__ void __launch_bounds__(1024)
head2_check_kernel(const float* __restrict__ y, const float* __restrict__ exact, int n_out, const float* __restrict__ bias,
                   unsigned long long* out) { STRATA_PDL_ENTRY();
    __shared__ float top;
    __shared__ int bits, over;
    __shared__ float lane_top[32];
    const int tid = threadIdx.x, lane = tid & 31;
    if (tid == 0) { bits = 0; over = 0; }
    y += (size_t) blockIdx.x * n_out;
    exact += (size_t) blockIdx.x * n_out;
    const float none = __int_as_float((int) 0xff800000);
    float lost = none;   // the best score of a word the first pass dropped
    int other = 0;
    for (int v = tid; v < n_out; v += 1024) {
        const float e = exact[v];
        if (y[v] == none) lost = fmaxf(lost, e + (bias != nullptr ? bias[v] : 0.0f));
        else other += __float_as_int(e) != __float_as_int(y[v]);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) lost = fmaxf(lost, __shfl_xor_sync(0xffffffffu, lost, d));
    if (lane == 0) lane_top[tid >> 5] = lost;
    __syncthreads();
    if (tid < 32) {
        lost = lane_top[tid];
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) lost = fmaxf(lost, __shfl_xor_sync(0xffffffffu, lost, d));
        if (tid == 0) top = lost;
    }
    __syncthreads();
    int better = 0;
    for (int v = tid; v < n_out; v += 1024) better += exact[v] + (bias != nullptr ? bias[v] : 0.0f) > top;
    atomicAdd(&bits, other);
    atomicAdd(&over, better);
    __syncthreads();
    if (tid == 0) {
        atomicAdd(&out[0], 1ull);
        atomicAdd(&out[1], (unsigned long long) bits);
        atomicAdd(&out[2], (unsigned long long) (over < 1));
        atomicAdd(&out[3], (unsigned long long) (over < 64));
        int b = 0;
        while (b < 19 && over >= (1 << b)) ++b;
        atomicAdd(&out[4 + b], 1ull);
    }
}

}  // namespace
}  // namespace strata::kernels
