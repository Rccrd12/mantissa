// iq_tiles.cuh - a prompt's rows through IQ1_S to IQ2_S experts, and IQ1_M matrices of every token, on the tensor cores
// (launched by expert_kernels.cu, declared in expert_kernels.hpp).
//
// expert_tiles.cuh's tile with dense_tiles.cuh's way with scales: every 32 or 16 of a row's 128 weights have one, up to 31
// times one another, and are brought to the largest one's as int8.  With one scale a weight has six values at most, worked
// out once: a permutation puts them where the grid's nibbles say (trunk_iq.cuh's tables).  A weight moves by half a 127th of
// the largest value the row's 128 could have, or less.
//
// Every loop under an `if constexpr` is in braces here: without them, where the condition is false, nvcc 13.5 drops the next
// `#pragma unroll` loop too, with no warning (the largest scale stayed 0, and every IQ2 expert's rows came out as noise).
//
// tests/nemochonk_trunk_kernels_test.cpp runs every kernel here on the CPU.
#pragma once

#include "dense_tiles.cuh"
#include "trunk_iq.cuh"

namespace nemo {

// The first three values of a scale s (as 2 s + 1), lowest byte first, as int8 with the 128 weights' largest scale `top`:
// 8, 25, 43, or IQ1's -7, 1, 9 (trunk_iq.cuh, TrunkIq::decode).  None of them is 0
template <bool ONE> __device__ __forceinline__ uint32_t tile_iq_values(uint32_t s, uint32_t top) {
    const float r = (float) (2 * s + 1) / (float) (2 * top + 1) * (ONE ? 127.0f / 9.0f : 127.0f / 43.0f);
    const auto of = [&](float v) { return (uint32_t) (int) (v * r + 0.5f); };
    return ONE ? ((0u - of(7.0f)) & 255u) | of(1.0f) << 8 | of(9.0f) << 16 : of(8.0f) | of(25.0f) << 8 | of(43.0f) << 16;
}
// the other three: the same with a minus (IQ1: the last one first)
template <bool ONE> __device__ __forceinline__ uint32_t tile_iq_minus(uint32_t v) {
    if constexpr (ONE) v = __byte_perm(v, 0u, 0x3012u);
    return (v ^ 0x00FFFFFFu) + 0x00010101u;
}

// A format's half of the tile, as in dense_tiles.cuh
template <int T> struct TileIq {
    using F = TrunkIq<T>;
    static_assert(F::XXS || F::XS || F::S2 || F::ONE);
    // a row's 128 weights in the shared memory: PIECES of codes (and signs), VALUES of tile_iq_values, whose last bytes have
    // what else there is of a group's codes; a scale
    static constexpr int ROWS = TILE_ROWS, TYPE = T, PIECES = F::ONE ? 1 : 2, VALUES = F::XXS ? 1 : 2,
                         BYTES = 2 * TILE_OUT * (16 * PIECES + 16 * VALUES + 4);
    static constexpr int T0 = F::T0, TAB = F::TAB;   // (the words of trunk_iq_tables it reads)
    static constexpr int CODES = F::M1 ? 0 : 2;      // (where a block's start)
    static __host__ __device__ constexpr size_t row_bytes(int K) { return F::row_bytes(K); }
    const uint32_t* tb;
    uint4 *q, *g;   // [2][PIECES][TILE_OUT]; [2][VALUES][TILE_OUT]
    float* d;       // [2][TILE_OUT]
    int tid;
    uint4 nq[F::WIDE ? 3 : 2], ns[F::S2 ? 2 : 1];
    uint32_t ne[4], hd[F::M1 ? 4 : 1];
    __device__ __forceinline__ TileIq(const uint4* table, uint4* mem, int tid)
        : tb(reinterpret_cast<const uint32_t*>(table)), q(mem), g(mem + 2 * PIECES * TILE_OUT),
          d(reinterpret_cast<float*>(mem + 2 * (PIECES + VALUES) * TILE_OUT)), tid(tid) {}
    __device__ __forceinline__ TileIq(uint4* mem, int tid) : TileIq(mem, mem + TAB / 4, tid) {}   // (dense_tiles.cuh: the table, then the rest)
    __device__ __forceinline__ void load(const uint8_t* row, int k) {
        const int h = k & 1;
        const uint8_t* p = row + (size_t) (k >> 1) * F::BYTES;
        if (!h) {
#pragma unroll
            for (int i = 0; i < (F::M1 ? 4 : 1); ++i) hd[i] = ldw2(p + (F::M1 ? 48 : 0) + 2 * i);
        }
        tile_pieces(p + CODES + h * (F::WIDE ? 32 : 16), F::WIDE ? 32 : 16, nq);
        if constexpr (F::S2) tile_pieces(p + 34 + h * 16, 16, ns);
        if constexpr (!F::XXS) {
#pragma unroll
            for (int i = 0; i < (F::XS ? 2 : 4); ++i)
                ne[i] = ldw2(p + (F::ONE ? CODES + 32 + h * 8 : 66 + h * 4 + (i >> 1) * 8) + (F::ONE ? i : i & 1) * 2);
        }
    }
    __device__ __forceinline__ void put(int k, const uint8_t* row) const {
        const int h = k & 1;
        const uint32_t p = (uint32_t) (reinterpret_cast<uintptr_t>(row) & 15) + (uint32_t) (k >> 1) * F::BYTES + CODES;
        uint4* to = q + h * PIECES * TILE_OUT + tid;
        uint32_t s[4 * VALUES], up[4 * VALUES], top = 0u;   // (up: what goes above the values)
#pragma unroll
        for (int i = 0; i < 4 * VALUES; ++i) up[i] = 0u;
        if constexpr (F::WIDE) {
            uint32_t w[8];
            tile_words(nq, p, w);   // (32 bytes further on are at the same place in 16)
            to[0] = uint4{w[0], w[1], w[2], w[3]};
            to[TILE_OUT] = uint4{w[4], w[5], w[6], w[7]};
            if constexpr (F::XXS) {
#pragma unroll
                for (int i = 0; i < 4; ++i) s[i] = w[2 * i + 1] >> 28;
            }
        } else {
            uint32_t w[4];
            tile_words(nq, p, w);
            to[0] = uint4{w[0], w[1], w[2], w[3]};
            if constexpr (F::S2) {
                tile_words(ns, p, w);
                to[TILE_OUT] = uint4{w[0], w[1], w[2], w[3]};
            }
        }
        if constexpr (F::XS || F::S2) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t e = ne[(F::S2 ? 2 : 0) + (i >> 1)] >> (8 * (i & 1));
                s[2 * i] = e & 15u;
                s[2 * i + 1] = (e >> 4) & 15u;
                if constexpr (F::S2) up[2 * i] = ne[i >> 1] >> (8 * (i & 1));
            }
        }
        if constexpr (F::ONE) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (F::M1) {
                    const uint32_t e = hd[2 * h + (i >> 1)] >> (6 * (i & 1));
                    s[2 * i] = e & 7u;
                    s[2 * i + 1] = (e >> 3) & 7u;
                } else {
                    s[2 * i] = s[2 * i + 1] = (ne[i] >> 12) & 7u;
                }
                up[2 * i] = ne[i];
                up[2 * i + 1] = ne[i] >> 8;
            }
        }
#pragma unroll
        for (int i = 0; i < 4 * VALUES; ++i) top = max(top, s[i]);
#pragma unroll
        for (int i = 0; i < 4 * VALUES; ++i) s[i] = tile_iq_values<F::ONE>(s[i], top) | up[i] << 24;
#pragma unroll
        for (int i = 0; i < VALUES; ++i)
            g[(h * VALUES + i) * TILE_OUT + tid] = uint4{s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]};
        uint32_t half = hd[0];
        if constexpr (F::M1) half = hd[0] >> 12 | (hd[1] >> 12) << 4 | (hd[2] >> 12) << 8 | (hd[3] >> 12) << 12;
        d[h * TILE_OUT + tid] = half_lo(half) * (float) (2 * top + 1) * ((F::ONE ? 9.0f : 43.0f) / (8.0f * 127.0f));
    }
    __device__ __forceinline__ void get(int k, uint32_t (&a)[2][4][4], float (&da)[2][2]) const {
        const int h = k & 1, lane = tid & 31, lid = lane & 3, row = (tid >> 5) * 32 + (lane >> 2);   // (the group lid, of four rows)
        const uint4* qs = q + h * PIECES * TILE_OUT + row;
        const uint32_t* gs = reinterpret_cast<const uint32_t*>(g + h * VALUES * TILE_OUT + row);
        const float* ds = d + h * TILE_OUT + row;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t v[2], c0, c1 = 0u, n[4];
            if constexpr (VALUES == 2) {
                const uint2 z = *reinterpret_cast<const uint2*>(gs + 4 * (8 * i + (lid >> 1) * TILE_OUT) + 2 * (lid & 1));
                v[0] = z.x;
                v[1] = z.y;
            } else {
                v[0] = v[1] = gs[4 * 8 * i + lid];
            }
            if constexpr (F::WIDE) {
                const uint2 z = reinterpret_cast<const uint2*>(qs + 8 * i + (lid >> 1) * TILE_OUT)[lid & 1];
                c0 = z.x;
                c1 = z.y;
            } else {
                c0 = reinterpret_cast<const uint32_t*>(qs + 8 * i)[lid];
                if constexpr (F::S2) c1 = reinterpret_cast<const uint32_t*>(qs + 8 * i + TILE_OUT)[lid];
            }
            typename F::Raw r{};
            if constexpr (F::S2) r.f = v[0] >> 24;
            if constexpr (F::ONE) r.e = v[0] >> 24 | (v[1] >> 24) << 8;
            F::nibbles(r, c0, c1, c1, tb, n);
            da[i >> 1][i & 1] = ds[8 * i];
            const uint32_t m[2] = {tile_iq_minus<F::ONE>(v[0]), tile_iq_minus<F::ONE>(v[1])};
#pragma unroll
            for (int j = 0; j < 8; ++j)   // (eight weights a code, four a word)
                a[i >> 1][j >> 1][(j & 1) * 2 + (i & 1)] = __byte_perm(v[j >> 2], m[j >> 2], j & 1 ? n[j >> 1] >> 16 : n[j >> 1]);
        }
    }
};

// k_expert_tiles for F's experts, which no rotation follows.  iq: trunk_iq_tables
template <class F> constexpr int IQ_TILE_BYTES = F::TAB * 4 + F::BYTES + tile_x_bytes(TILE_ROWS);   // (the shared memory)
template <class F, int K, int N, bool ACT>
__global__ void __launch_bounds__(TILE_WARPS * 32, 1) k_expert_iq_tiles(TileSet set, const int8_t* __restrict__ q, const float* __restrict__ s,
                                                                        const int* __restrict__ pick, const uint32_t* __restrict__ iq,
                                                                        void* __restrict__ out, float* __restrict__ out_s) {
    static_assert(K % 256 == 0 && N % TILE_OUT == 0 && F::ROWS == TILE_ROWS);
    constexpr int KB = K / 128, PARTS = N / TILE_OUT;
    TRUNK_SHARED(all);
    const int tid = threadIdx.x;
#pragma unroll 1
    for (int i = tid; i < F::TAB / 4; i += TILE_WARPS * 32) all[i] = reinterpret_cast<const uint4*>(iq + F::T0)[i];
    const TileUnit u = set.u[blockIdx.x / PARTS];
    const int part = blockIdx.x % PARTS;
    const uint8_t* row = set.w[u.e] + (size_t) (part * TILE_OUT + tid) * F::row_bytes(K);
    F f(all, all + F::TAB / 4, tid);
    TileX<true, TILE_ROWS> x(all + (F::TAB * 4 + F::BYTES) / 16, tid, pick, u.r0, u.n);
    f.load(row, 0);
    x.load(q, s, K, 0);
    TileSums<TILE_ROWS> acc;
#pragma unroll
    for (int t = 0; t < TILE_ROWS / 8; ++t)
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
    if constexpr (ACT) tile_write_act((int8_t*) out, out_s, nullptr, N, part, u.r0, u.n, tid, x.x, acc);
    else tile_write<TILE_ROWS>((float*) out + (size_t) u.r0 * N + part * TILE_OUT, N, tid, u.n, acc);
}

}  // namespace nemo
