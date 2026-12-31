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
// memory with the row's scale, get(k) gives the lane its 32 weights of four rows, 8 apart.  TAB: the words of trunk_iq_tables
// it wants before its own memory, from T0 on (iq_tiles.cuh)
// Q4_K (144 bytes for 256 weights) and Q5_K (176, 32 of them the fifth bits)
template <bool Q5>
struct TileQ45 {
    static constexpr int TAB = 0, T0 = 0, ROWS = TILE_ROWS, TYPE = Q5 ? 13 : 12, BLOCK = Q5 ? 176 : 144, TOP = Q5 ? 31 : 15, BYTES = 2 * TILE_OUT * (64 + 16 + 4 + (Q5 ? 32 : 0));
    static __host__ __device__ size_t row_bytes(int K) { return (size_t) (K >> 8) * BLOCK; }
    uint4 *q, *g;   // [2][4][TILE_OUT]: 32 weights' low or high halves; [2][TILE_OUT]: tile_ab of the four groups
    uint4* h;       // [2][2][TILE_OUT]: a block's fifth bits, for two steps
    float* d;       // [2][TILE_OUT]
    int tid;
    uint4 hd, nq[4], nh[Q5 ? 2 : 1];
    __device__ __forceinline__ TileQ45(uint4* mem, int tid)
        : q(mem), g(mem + 2 * 4 * TILE_OUT), h(mem + 2 * 5 * TILE_OUT), d(reinterpret_cast<float*>(mem + 2 * (Q5 ? 7 : 5) * TILE_OUT)), tid(tid) {}
    __device__ __forceinline__ void load(const uint8_t* row, int k) {
        const uint8_t* p = row + (size_t) (k >> 1) * BLOCK;
        if (!(k & 1)) {
            hd = ldw16(p);
            if constexpr (Q5) {
                nh[0] = ldw16(p + 16);
                nh[1] = ldw16(p + 32);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) nq[i] = ldw16(p + (Q5 ? 48 : 16) + (k & 1) * 64 + 16 * i);
    }
    __device__ __forceinline__ void put(int k, const uint8_t*) const {
        const int at = (k & 1) * TILE_OUT + tid;
#pragma unroll
        for (int i = 0; i < 4; ++i) q[(k & 1) * 4 * TILE_OUT + i * TILE_OUT + tid] = nq[i];
        if constexpr (Q5)
            if (!(k & 1)) {
                h[(k & 2) * TILE_OUT + tid] = nh[0];
                h[(k & 2) * TILE_OUT + TILE_OUT + tid] = nh[1];
            }
        const uint32_t sc = k & 1 ? (hd.w & 0x0F0F0F0Fu) | ((hd.y >> 2) & 0x30303030u) : hd.y & 0x3F3F3F3Fu;
        const uint32_t mn = k & 1 ? ((hd.w >> 4) & 0x0F0F0F0Fu) | ((hd.z >> 2) & 0x30303030u) : hd.z & 0x3F3F3F3Fu;
        const float ds = half_lo(hd.x), dm = half_hi(hd.x);
        float s[4], o[4], top = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] = ds * (float) ((sc >> (8 * i)) & 0xFFu);
            o[i] = -dm * (float) ((mn >> (8 * i)) & 0xFFu);
            top = fmaxf(top, fmaxf(fabsf(o[i]), fabsf(fmaf(s[i], (float) TOP, o[i]))));
        }
        const float inv = top > 0.0f ? 127.0f / top : 0.0f;
        g[at] = uint4{tile_ab(s[0], o[0], inv), tile_ab(s[1], o[1], inv), tile_ab(s[2], o[2], inv), tile_ab(s[3], o[3], inv)};
        d[at] = top * (1.0f / 127.0f);
    }
    __device__ __forceinline__ void get(int k, uint32_t (&a)[2][4][4], float (&da)[2][2]) const {
        const int lane = tid & 31, lid = lane & 3, row = (tid >> 5) * 32 + (lane >> 2);
        const uint4* qs = q + (k & 1) * 4 * TILE_OUT + (lid >> 1) * 2 * TILE_OUT + row;
        const uint4* hs = h + (k & 2) * TILE_OUT + row;
        const uint32_t* gs = reinterpret_cast<const uint32_t*>(g + (k & 1) * TILE_OUT + row) + lid;
        const float* ds = d + (k & 1) * TILE_OUT + row;
        const int sh = (lid & 1) * 4, bit = (k & 1) * 4 + lid;   // (the group lid: 32 bytes hold two, one in either half of the bytes)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t ab = gs[4 * 8 * i], b2 = __byte_perm(ab, 0u, 0x3232u);
            const int m = (int) (int16_t) (ab & 0xFFFFu);
            da[i >> 1][i & 1] = ds[8 * i];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint4 l = qs[8 * i + c * TILE_OUT];
                const uint32_t w[4] = {l.x, l.y, l.z, l.w};
                uint32_t up[4] = {0u, 0u, 0u, 0u};
                if constexpr (Q5) {
                    const uint4 f = hs[8 * i + c * TILE_OUT];
                    up[0] = ((f.x >> bit) & 0x01010101u) << 4;
                    up[1] = ((f.y >> bit) & 0x01010101u) << 4;
                    up[2] = ((f.z >> bit) & 0x01010101u) << 4;
                    up[3] = ((f.w >> bit) & 0x01010101u) << 4;
                }
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    a[i >> 1][c * 2 + (j >> 1)][(j & 1) * 2 + (i & 1)] = tile_codes(((w[j] >> sh) & 0x0F0F0F0Fu) | up[j], m, b2);
            }
        }
    }
};
using TileQ4 = TileQ45<false>;
using TileQ5 = TileQ45<true>;

// the pieces that hold n bytes from p on
template <int N> __device__ __forceinline__ void tile_pieces(const uint8_t* p, int n, uint4 (&to)[N]) {
    const uintptr_t at = reinterpret_cast<uintptr_t>(p) & ~(uintptr_t) 15;
#pragma unroll
    for (int i = 0; i < N; ++i)
        if (at + 16 * i < reinterpret_cast<uintptr_t>(p) + n) to[i] = ldw16(reinterpret_cast<const uint8_t*>(at + 16 * i));
}
// and their words from p on
template <int N, int M> __device__ __forceinline__ void tile_words(const uint4 (&v)[N], uint32_t p, uint32_t (&to)[M]) {
    uint32_t w[4 * N];
#pragma unroll
    for (int i = 0; i < N; ++i) { w[4 * i] = v[i].x; w[4 * i + 1] = v[i].y; w[4 * i + 2] = v[i].z; w[4 * i + 3] = v[i].w; }
#pragma unroll
    for (int i = 0; i < M + 2; ++i) w[i] = p & 8u && i + 2 < 4 * N ? w[i + 2] : w[i];
#pragma unroll
    for (int i = 0; i < M + 1; ++i) w[i] = p & 4u && i + 1 < 4 * N ? w[i + 1] : w[i];
    const uint32_t sk = p & 2u;
#pragma unroll
    for (int i = 0; i < M; ++i) to[i] = i + 1 < 4 * N ? join(w[i], w[i + 1], sk) : w[i];
}

// Q6_K (210 bytes for 256 weights: four bits each, two more, 16 scales, the half they share), at any even address: ten pieces
// of 16 bytes a step where Q4_K has five, so half the rows of x
struct TileQ6 {
    static constexpr int TAB = 0, T0 = 0, ROWS = TILE_ROWS / 2, TYPE = 14, BYTES = 2 * TILE_OUT * (64 + 32 + 32 + 4);
    static __host__ __device__ size_t row_bytes(int K) { return (size_t) (K >> 8) * 210; }
    uint4 *q, *g;   // [2][6][TILE_OUT]: the low bits, then the high; [2][2][TILE_OUT]: tile_ab of the eight groups of 16
    float* d;       // [2][TILE_OUT]
    int tid;
    uint4 nl[5], nh[3], ns[2];
    __device__ __forceinline__ TileQ6(uint4* mem, int tid)
        : q(mem), g(mem + 2 * 6 * TILE_OUT), d(reinterpret_cast<float*>(mem + 2 * 8 * TILE_OUT)), tid(tid) {}
    __device__ __forceinline__ void load(const uint8_t* row, int k) {
        const uint8_t* p = row + (size_t) (k >> 1) * 210;
        tile_pieces(p + (k & 1) * 64, 64, nl);
        tile_pieces(p + 128 + (k & 1) * 32, 32, nh);
        tile_pieces(p + 192, 18, ns);
    }
    __device__ __forceinline__ void put(int k, const uint8_t* row) const {
        const uint32_t p = (uint32_t) (reinterpret_cast<uintptr_t>(row) & 15) + (uint32_t) (k >> 1) * 210u;
        const int to = (k & 1) * 6 * TILE_OUT + tid;
        uint32_t l[16], u[8], sd[5];
        tile_words(nl, p, l);   // (64 and 128 bytes further on are at the same place in 16)
        tile_words(nh, p, u);
        tile_words(ns, p, sd);
#pragma unroll
        for (int i = 0; i < 4; ++i) q[to + i * TILE_OUT] = uint4{l[4 * i], l[4 * i + 1], l[4 * i + 2], l[4 * i + 3]};
#pragma unroll
        for (int i = 0; i < 2; ++i) q[to + (4 + i) * TILE_OUT] = uint4{u[4 * i], u[4 * i + 1], u[4 * i + 2], u[4 * i + 3]};
        const uint32_t sc[2] = {k & 1 ? sd[2] : sd[0], k & 1 ? sd[3] : sd[1]};
        const float ds = half_lo(sd[4]);
        float s[8], top = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] = ds * scale8(sc[i >> 2], 8 * (i & 3));
            top = fmaxf(top, fabsf(s[i]));
        }
        top *= 32.0f;
        const float inv = top > 0.0f ? 127.0f / top : 0.0f;
        uint32_t ab[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) ab[i] = tile_ab(s[i], -32.0f * s[i], inv);
        uint4* gs = g + (k & 1) * 2 * TILE_OUT + tid;   // (a group of 32's two, in the same word of either)
        gs[0] = uint4{ab[0], ab[2], ab[4], ab[6]};
        gs[TILE_OUT] = uint4{ab[1], ab[3], ab[5], ab[7]};
        d[(k & 1) * TILE_OUT + tid] = top * (1.0f / 127.0f);
    }
    __device__ __forceinline__ void get(int k, uint32_t (&a)[2][4][4], float (&da)[2][2]) const {
        const int lane = tid & 31, lid = lane & 3, row = (tid >> 5) * 32 + (lane >> 2);
        const uint4 *us = q + ((k & 1) * 6 + 4) * TILE_OUT + row, *qs = q + ((k & 1) * 6 + (lid & 1) * 2) * TILE_OUT + row;
        const uint32_t* gs = reinterpret_cast<const uint32_t*>(g + (k & 1) * 2 * TILE_OUT + row) + lid;
        const float* ds = d + (k & 1) * TILE_OUT + row;
        const int sh = (lid >> 1) * 4, bit = 2 * lid;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            da[i >> 1][i & 1] = ds[8 * i];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t ab = gs[4 * (8 * i + c * TILE_OUT)], b2 = __byte_perm(ab, 0u, 0x3232u);
                const int m = (int) (int16_t) (ab & 0xFFFFu);
                const uint4 l = qs[8 * i + c * TILE_OUT], u = us[8 * i + c * TILE_OUT];
                const uint32_t w[4] = {l.x, l.y, l.z, l.w}, v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    a[i >> 1][c * 2 + (j >> 1)][(j & 1) * 2 + (i & 1)] =
                        tile_codes(((w[j] >> sh) & 0x0F0F0F0Fu) | ((v[j] >> bit) & 0x03030303u) << 4, m, b2);
            }
        }
    }
};

// Q8_0 (34 bytes for 32 weights: the scale they share, then a byte each): nine pieces or ten a step, so half the rows of x too.
// The weights (-127 to 127) are at the row's scale already in the shared memory
struct TileQ8 {
    static constexpr int TAB = 0, T0 = 0, ROWS = TILE_ROWS / 2, TYPE = 8, BYTES = 2 * TILE_OUT * (128 + 4);
    static __host__ __device__ size_t row_bytes(int K) { return (size_t) (K >> 5) * 34; }
    uint4* q;   // [2][8][TILE_OUT]
    float* d;   // [2][TILE_OUT]
    int tid;
    uint4 nq[10];
    __device__ __forceinline__ TileQ8(uint4* mem, int tid) : q(mem), d(reinterpret_cast<float*>(mem + 2 * 8 * TILE_OUT)), tid(tid) {}
    __device__ __forceinline__ void load(const uint8_t* row, int k) { tile_pieces(row + (size_t) k * 136, 136, nq); }
    __device__ __forceinline__ void put(int k, const uint8_t* row) const {
        uint32_t w[34];
        tile_words(nq, (uint32_t) (reinterpret_cast<uintptr_t>(row) & 15) + (uint32_t) k * 136u, w);
        const float s[4] = {half_lo(w[0]), half_hi(w[8]), half_lo(w[17]), half_hi(w[25])};
        const float top = fmaxf(fmaxf(fabsf(s[0]), fabsf(s[1])), fmaxf(fabsf(s[2]), fabsf(s[3]))), inv = top > 0.0f ? 1.0f / top : 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t ab = tile_ab(s[i], -128.0f * s[i], inv), b2 = __byte_perm(ab, 0u, 0x3232u);
            const int m = (int) (int16_t) (ab & 0xFFFFu), at = 8 * i + (i + 1) / 2;   // (34 i + 2 bytes in: half a word further for 0 and 2)
            uint32_t v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = tile_codes((i & 1 ? w[at + j] : join(w[at + j], w[at + j + 1], 2u)) ^ 0x80808080u, m, b2);
#pragma unroll
            for (int c = 0; c < 2; ++c)
                q[((k & 1) * 8 + 2 * i + c) * TILE_OUT + tid] = uint4{v[4 * c], v[4 * c + 1], v[4 * c + 2], v[4 * c + 3]};
        }
        d[(k & 1) * TILE_OUT + tid] = top;
    }
    __device__ __forceinline__ void get(int k, uint32_t (&a)[2][4][4], float (&da)[2][2]) const {
        const int lane = tid & 31, lid = lane & 3, row = (tid >> 5) * 32 + (lane >> 2);
        const uint4* qs = q + ((k & 1) * 8 + 2 * lid) * TILE_OUT + row;
        const float* ds = d + (k & 1) * TILE_OUT + row;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            da[i >> 1][i & 1] = ds[8 * i];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint4 l = qs[8 * i + c * TILE_OUT];
                const uint32_t w[4] = {l.x, l.y, l.z, l.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) a[i >> 1][c * 2 + (j >> 1)][(j & 1) * 2 + (i & 1)] = w[j];
            }
        }
    }
};

// Up to DENSE_TILES matrices with the same K and the same rows of x: a block has TILE_OUT outputs of one of them for F::ROWS
// rows, the blocks of the same outputs next to each other (they read the same weights, at the same time)
struct DenseMat { const unsigned char* w; float* y; int N, end; };   // (end: the parts of TILE_OUT outputs up to its last)
struct DenseSet { DenseMat m[DENSE_TILES]; };
template <class F> constexpr int DENSE_TILE_BYTES = F::TAB * 4 + F::BYTES + tile_x_bytes(F::ROWS);   // (the shared memory)
template <class F>
__global__ void __launch_bounds__(TILE_WARPS * 32, 1) k_dense_tiles(DenseSet set, const int8_t* __restrict__ q, const float* __restrict__ s,
                                                                    const uint32_t* __restrict__ iq, int K, int T) {
    constexpr int ROWS = F::ROWS;
    TRUNK_SHARED(all);
    const int tid = threadIdx.x, tiles = (T + ROWS - 1) / ROWS, tile = blockIdx.x % tiles, unit = blockIdx.x / tiles;
    if constexpr (F::TAB > 0) {
#pragma unroll 1
        for (int j = tid; j < F::TAB / 4; j += TILE_WARPS * 32) all[j] = reinterpret_cast<const uint4*>(iq + F::T0)[j];
    }
    int i = 0;
    while (unit >= set.m[i].end) ++i;
    const DenseMat m = set.m[i];
    const int part = unit - (i > 0 ? set.m[i - 1].end : 0), r0 = tile * ROWS, n = min(ROWS, T - r0), KB = K >> 7;
    const uint8_t* row = m.w + (size_t) (part * TILE_OUT + tid) * F::row_bytes(K);
    F f(all, tid);
    TileX<false, ROWS> x(all + (F::TAB * 4 + F::BYTES) / 16, tid, nullptr, r0, n);
    f.load(row, 0);
    x.load(q, s, K, 0);
    TileSums<ROWS> acc;
#pragma unroll
    for (int t = 0; t < ROWS / 8; ++t)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[t][c >> 2][c & 3] = 0.0f;
#pragma unroll 1
    for (int k = 0; k < KB; ++k) {
        f.put(k, row);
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
    tile_write<ROWS>(m.y + (size_t) r0 * m.N + part * TILE_OUT, m.N, tid, n, acc);
}

}  // namespace nemo
