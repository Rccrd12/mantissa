// dense_tiles.cuh - a prompt's rows through the matrices every token takes (the mixers', the shared expert's, the dense
// layers'), on the tensor cores (launched by expert_kernels.cu, declared in expert_kernels.hpp).
//
// expert_tiles.cuh's tile, whose sums are integers over 128 columns with one scale on either side: here a row's 128 weights
// are brought to one scale first, as int8, while they go to the registers.  A format whose groups of 32 or 16 have scales of
// their own (Q4_K, Q5_0, Q6_K) loses at most half a 127th of the row's largest weight there, far below its own rounding.  MMQ
// turned the sums to floats at every scale, and read a matrix again for every 128 rows with nothing else to do meanwhile.
//
// tests/nemochonk_trunk_kernels_test.cpp runs every kernel here on the CPU.
#pragma once

#include "expert_tiles.cuh"

namespace nemo {

// w's weight codes to int8: four unsigned codes under 16 (or 32) in w's bytes, each times a / 256 plus b / 256.  ab: a and b,
// 16 bits each (b with the half that rounds)
__device__ __forceinline__ uint32_t tile_codes(uint32_t w, int a, uint32_t b2) {
    const uint32_t e = (w & 0x00FF00FFu) * (uint32_t) a + b2, o = ((w >> 8) & 0x00FF00FFu) * (uint32_t) a + b2;
    return __byte_perm(e, o, 0x7351u);   // (the bytes 1 and 3 of each.  A sum below zero takes 1 from the one above it, a 256th)
}
// a group's codes c are worth s * c + o: as tile_codes' a and b for a row whose scale is 1 / inv
__device__ __forceinline__ uint32_t tile_ab(float s, float o, float inv) {
    const int a = __float2int_rn(s * inv * 256.0f), b = __float2int_rn(o * inv * 256.0f) + 128;
    return ((uint32_t) a & 0xFFFFu) | (uint32_t) b << 16;
}

// A format's half of the tile: load(k) starts step k's reads of row tid (128 of its weights), put(k) has them in the shared
// memory with the row's scale, get(k) gives the lane its 32 weights of four rows, 8 apart
struct TileQ4 {
    static constexpr int TYPE = 12, BYTES = 2 * TILE_OUT * (64 + 16 + 4);
    static __host__ __device__ size_t row_bytes(int K) { return (size_t) (K >> 8) * 144; }
    uint4 *q, *g;   // [2][4][TILE_OUT]: 32 weights' low or high halves; [2][TILE_OUT]: tile_ab of the four groups
    float* d;       // [2][TILE_OUT]
    int tid;
    uint4 hd, nq[4];
    __device__ __forceinline__ TileQ4(uint4* mem, int tid)
        : q(mem), g(mem + 2 * 4 * TILE_OUT), d(reinterpret_cast<float*>(mem + 2 * 5 * TILE_OUT)), tid(tid) {}
    __device__ __forceinline__ void load(const uint8_t* row, int k) {
        const uint8_t* p = row + (size_t) (k >> 1) * 144;
        if (!(k & 1)) hd = ldw16(p);
#pragma unroll
        for (int i = 0; i < 4; ++i) nq[i] = ldw16(p + 16 + (k & 1) * 64 + 16 * i);
    }
    __device__ __forceinline__ void put(int k) const {
        const int at = (k & 1) * TILE_OUT + tid;
#pragma unroll
        for (int i = 0; i < 4; ++i) q[(k & 1) * 4 * TILE_OUT + i * TILE_OUT + tid] = nq[i];
        const uint32_t sc = k & 1 ? (hd.w & 0x0F0F0F0Fu) | ((hd.y >> 2) & 0x30303030u) : hd.y & 0x3F3F3F3Fu;
        const uint32_t mn = k & 1 ? ((hd.w >> 4) & 0x0F0F0F0Fu) | ((hd.z >> 2) & 0x30303030u) : hd.z & 0x3F3F3F3Fu;
        const float ds = half_lo(hd.x), dm = half_hi(hd.x);
        float s[4], o[4], top = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] = ds * (float) ((sc >> (8 * i)) & 0xFFu);
            o[i] = -dm * (float) ((mn >> (8 * i)) & 0xFFu);
            top = fmaxf(top, fmaxf(fabsf(o[i]), fabsf(fmaf(s[i], 15.0f, o[i]))));
        }
        const float inv = top > 0.0f ? 127.0f / top : 0.0f;
        g[at] = uint4{tile_ab(s[0], o[0], inv), tile_ab(s[1], o[1], inv), tile_ab(s[2], o[2], inv), tile_ab(s[3], o[3], inv)};
        d[at] = top * (1.0f / 127.0f);
    }
    __device__ __forceinline__ void get(int k, uint32_t (&a)[2][4][4], float (&da)[2][2]) const {
        const int lane = tid & 31, lid = lane & 3, row = (tid >> 5) * 32 + (lane >> 2);
        const uint4* qs = q + (k & 1) * 4 * TILE_OUT + (lid >> 1) * 2 * TILE_OUT + row;
        const uint32_t* gs = reinterpret_cast<const uint32_t*>(g + (k & 1) * TILE_OUT + row) + lid;
        const float* ds = d + (k & 1) * TILE_OUT + row;
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // (the group lid: 32 bytes hold two, one in either half of the bytes)
            const uint4 l = qs[8 * i], h = qs[8 * i + TILE_OUT];
            const uint32_t w[8] = {l.x, l.y, l.z, l.w, h.x, h.y, h.z, h.w}, ab = gs[4 * 8 * i];
            const int m = (int) (int16_t) (ab & 0xFFFFu), sh = (lid & 1) * 4;
            const uint32_t b2 = __byte_perm(ab, 0u, 0x3232u);
            da[i >> 1][i & 1] = ds[8 * i];
#pragma unroll
            for (int j = 0; j < 8; ++j) a[i >> 1][j >> 1][(j & 1) * 2 + (i & 1)] = tile_codes((w[j] >> sh) & 0x0F0F0F0Fu, m, b2);
        }
    }
};

// Up to DENSE_TILES matrices with the same K and the same rows of x: a block has TILE_OUT outputs of one of them for TILE_ROWS
// rows, the blocks of the same outputs next to each other (they read the same weights, at the same time)
struct DenseMat { const unsigned char* w; float* y; int N, end; };   // (end: the parts of TILE_OUT outputs up to its last)
struct DenseSet { DenseMat m[DENSE_TILES]; };
template <class F>
__global__ void __launch_bounds__(TILE_WARPS * 32, 1) k_dense_tiles(DenseSet set, const int8_t* __restrict__ q, const float* __restrict__ s,
                                                                    int K, int T) {
    TRUNK_SHARED(all);
    const int tid = threadIdx.x, tiles = (T + TILE_ROWS - 1) / TILE_ROWS, tile = blockIdx.x % tiles, unit = blockIdx.x / tiles;
    int i = 0;
    while (unit >= set.m[i].end) ++i;
    const DenseMat m = set.m[i];
    const int part = unit - (i > 0 ? set.m[i - 1].end : 0), r0 = tile * TILE_ROWS, n = min(TILE_ROWS, T - r0), KB = K >> 7;
    const uint8_t* row = m.w + (size_t) (part * TILE_OUT + tid) * F::row_bytes(K);
    F f(all, tid);
    TileX<false> x(all + F::BYTES / 16, tid, nullptr, r0, n);
    f.load(row, 0);
    x.load(q, s, K, 0);
    float acc[TILE_NJ][2][4];
#pragma unroll
    for (int t = 0; t < TILE_NJ; ++t)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[t][c >> 2][c & 3] = 0.0f;
#pragma unroll 1
    for (int k = 0; k < KB; ++k) {
        f.put(k);
        x.put(k);
        __syncthreads();
        if (k + 1 < KB) {   // (on their way meanwhile)
            f.load(row, k + 1);
            x.load(q, s, K, k + 1);
        }
        uint32_t a[2][4][4];
        float da[2][2];
        f.get(k, a, da);
        x.add(k, a, da, acc);
    }
    tile_write(m.y + (size_t) r0 * m.N + part * TILE_OUT, m.N, tid, n, acc);
}

}  // namespace nemo
