// expert_kernels.cuh - a written token's experts on the GPU, and those few of a prompt's tokens picked: the products with
// their two matrices, and the activation between them, a prompt's others' too (launched by expert_kernels.cu, declared in expert_kernels.hpp).
//
// mmvq_experts_at_kernel (src/kernels/cuda/iq_kernels.cu) has a block for every four rows of every expert, the absent ones
// too, and looks the codes up through the L1 cache.  Here the blocks are a few a multiprocessor, each with its format's
// table in shared memory, and share out the rows of the experts that are there; a lane always has its next weights on
// their way.  The idea and the shape of the first product (four rows a warp) are the C2-Lite fork of Strata's
// (https://github.com/Makdok/strata-c2-lite, engine/src/nemochonk/ncx/ncx_c2_experts.cu at 4501476, MIT, Copyright (c) 2026
// Niko1221 and the Strata contributors); IQ1_S to IQ3_S are decoded as in trunk_iq.cuh.  Written here: Gyro's trellis types,
// their rotation, the walk over the experts.
//
// tests/nemochonk_trunk_kernels_test.cpp runs every kernel here on the CPU.
#pragma once

#include "expert_kernels.hpp"
#include "trunk_iq.cuh"
#include "../../include/strata/kernels/tq_types.hpp"
#include "../../third_party/strata_fused/src/kernels/cuda/tq_lut_i8.cuh"

namespace nemo {

constexpr int EXPERT_PICKS = 16;   // (the most experts a row has)
constexpr int EXPERT_ROWS = 4;     // (the most rows k_expert_union takes)

// ---- the formats.  A lane has a group of a block: 32 weights of 256 (IQ), 16 of 128 (the trellis), eight lanes a block

template <int TYPE> struct ExpertIq {
    using F = TrunkIq<TYPE>;
    static constexpr int BLOCK = 256, BYTES = F::BYTES, TAB = F::TAB, T0 = F::T0;
    static constexpr bool TRELLIS = false;
    struct Raw { typename F::Raw r; uint32_t sk; };
    using Dec = typename F::Dec;
    using Xv = typename F::Xv;
    struct Place {};
    static __device__ __forceinline__ Place place(int) { return {}; }
    static __device__ __forceinline__ void load(const uint8_t* p, int ib, const Place&, Raw& r) {
        r.sk = F::skew_of(p, ib);
        F::load(F::at(p, ib, r.sk), 0, r.r);
    }
    static __device__ __forceinline__ void decode(const Raw& r, int ib, const Place&, const uint32_t* tb, Dec& d) {
        F::decode(r.r, ib, r.sk, tb, d);
    }
    static __device__ __forceinline__ void loadx(const int8_t* q, const float2* s, int b, int ib, Xv& v) {
        const int4* c = reinterpret_cast<const int4*>(q + b * 256 + ib * 32);
        v.a = c[0];
        v.b = c[1];
        v.d = s[b * 8 + ib].x;
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) { return F::dot(d, v, acc); }
};

// Gyro's TQ2_T and TQK4 .. TQK7: a block's half, then a circular stream of 32 steps of K bits.  A step's 15-bit state gives
// four weights through a hash into a table of 2048 pairs (src/kernels/cuda/tq_lane.cuh)
template <int TYPE> struct ExpertTq {
    static constexpr int K = strata::kernels::tq_bits(TYPE), NW = 2 * K;   // (NW: the stream's 16-bit words)
    static_assert(strata::kernels::tq_steps(TYPE) == 32);
    static constexpr int BLOCK = 128, BYTES = (int) strata::kernels::tq_block_bytes(TYPE), TAB = 1024, T0 = 0;
    static constexpr bool TRELLIS = true;
    struct Raw { uint32_t lo, hi, d; };   // the lane's bits, the last step's lowest
    struct Dec { uint32_t w[4]; float s; };
    struct Xv { int4 a; float d; };
    struct Place { int o[4], sh; };       // where a lane's words are in a block, and its first bit there
    static __device__ __forceinline__ Place place(int ib) {
        Place p;
        if constexpr (K == 8) {   // (a step's state: the byte before it, then its own)
            p.o[0] = 2 + 4 * ib;
            p.o[1] = p.o[0] + 2;
            p.o[2] = 2 + ((4 * ib + 31) & 31);
            p.o[3] = 0;
            p.sh = 0;
        } else {
            const int bit = (28 - 4 * ib) * K;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int w = (bit >> 4) + j;
                p.o[j] = 2 + 2 * (w < NW ? w : w - NW);
            }
            p.sh = bit & 15;
        }
        return p;
    }
    static __device__ __forceinline__ void load(const uint8_t* p, int, const Place& at, Raw& r) {
        r.d = ldw2(p);
        if constexpr (K == 8) {
            r.lo = ldw2(p + at.o[0]) | ldw2(p + at.o[1]) << 16;
            r.hi = ldw1(p + at.o[2]);
        } else {
            r.lo = ldw2(p + at.o[0]) | ldw2(p + at.o[1]) << 16;
            r.hi = ldw2(p + at.o[2]) | ldw2(p + at.o[3]) << 16;
        }
    }
    static __device__ __forceinline__ void decode(const Raw& r, int, const Place& at, const uint32_t* tb, Dec& d) {
        uint32_t st[4];
        if constexpr (K == 8) {
            st[0] = r.hi << 8 | (r.lo & 0xFFu);
            st[1] = __byte_perm(r.lo, 0u, 0x4401u);
            st[2] = __byte_perm(r.lo, 0u, 0x4412u);
            st[3] = __byte_perm(r.lo, 0u, 0x4423u);
        } else {
            const uint64_t v = ((uint64_t) r.hi << 32 | r.lo) >> at.sh;
#pragma unroll
            for (int j = 0; j < 4; ++j) st[j] = (uint32_t) (v >> ((3 - j) * K));
        }
        const uint16_t* t = reinterpret_cast<const uint16_t*>(tb);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t x = (st[j] & 0x7FFFu) * 0x9E3779B1u;
            d.w[j] = (uint32_t) t[x >> 21] | (uint32_t) t[(x >> 10) & 2047u] << 16;
        }
        d.s = half_lo(r.d) * TQ_LUT_I8_SCALE;
    }
    static __device__ __forceinline__ void loadx(const int8_t* q, const float2* s, int b, int ib, Xv& v) {
        v.a = *reinterpret_cast<const int4*>(q + b * 128 + ib * 16);
        v.d = s[b * 4 + (ib >> 1)].x;
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        return fmaf(dot16({d.w[0], d.w[1], d.w[2], d.w[3]}, v.a), d.s * v.d, acc);
    }
};

// MXFP4 (ggml's 39): 32 weights a power of two and 32 codes of 4 bits, 17 bytes, the low halves first.  Four of them are a
// block here, 68 bytes: a lane has eight codes' bytes of one, wherever they start, so weights 0-7 and 16-23 or the others
struct ExpertMx {
    static constexpr int BLOCK = 128, BYTES = 68, TAB = 0, T0 = 0;
    static constexpr bool TRELLIS = false;
    struct Raw { uint32_t a, b, c, e; };
    struct Dec { uint32_t w[4]; float s; };
    struct Xv { int4 a; float d; };
    struct Place { int o, last, sh, e; };   // where a lane's words are in a block (the last one twice where two hold it all)
    static __device__ __forceinline__ Place place(int ib) {
        const int e = 17 * (ib >> 1), at = e + 1 + 8 * (ib & 1), sh = (at & 3) * 8;
        return {at & ~3, (at & ~3) + (sh ? 8 : 4), sh, e};
    }
    static __device__ __forceinline__ void load(const uint8_t* p, int, const Place& at, Raw& r) {
        r.a = ldw4(p + at.o);
        r.b = ldw4(p + at.o + 4);
        r.c = ldw4(p + at.last);
        r.e = ldw1(p + at.e);
    }
    // the values of four codes, twice what they stand for (their scale is half): 0 1 2 3 4 6 8 12 and those below 0
    static __device__ __forceinline__ uint32_t four(uint32_t c) {
        uint32_t i = c & 0x07070707u;
        i = (i | i >> 4) & 0x00770077u;
        i = (i | i >> 8) & 0x7777u;
        const uint32_t v = __byte_perm(0x03020100u, 0x0C080604u, i), n = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, i);
        const uint32_t below = (c >> 3 & 0x01010101u) * 255u;
        return (n & below) | (v & ~below);
    }
    static __device__ __forceinline__ void decode(const Raw& r, int, const Place& at, const uint32_t*, Dec& d) {
        const uint32_t lo = (uint32_t) (((uint64_t) r.b << 32 | r.a) >> at.sh), hi = (uint32_t) (((uint64_t) r.c << 32 | r.b) >> at.sh);
        d.w[0] = four(lo);
        d.w[1] = four(hi);
        d.w[2] = four(lo >> 4);
        d.w[3] = four(hi >> 4);
        d.s = __uint_as_float(r.e < 2u ? 0x00200000u << r.e : (r.e - 1u) << 23);
    }
    static __device__ __forceinline__ void loadx(const int8_t* q, const float2* s, int b, int ib, Xv& v) {
        const int2* c = reinterpret_cast<const int2*>(q + b * 128 + (ib >> 1) * 32) + (ib & 1);
        const int2 lo = c[0], hi = c[2];
        v.a = {lo.x, lo.y, hi.x, hi.y};
        v.d = s[b * 4 + (ib >> 1)].x;
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        return fmaf(dot16({d.w[0], d.w[1], d.w[2], d.w[3]}, v.a), d.s * v.d, acc);
    }
};

// the table of a format, words of it: the trellis' is in the program, the others' is iq_tables()'s
template <class F> __device__ __forceinline__ uint4 expert_table(const uint32_t* iq, int i) {
    if constexpr (F::TRELLIS) return reinterpret_cast<const uint4*>(tq_lut_i8)[i];
    else return reinterpret_cast<const uint4*>(iq + F::T0)[i];
}

// the experts of a row that the GPU has, in the block's shared memory
struct ExpertList { const uint8_t* w[EXPERT_PICKS]; int e[EXPERT_PICKS]; };

// y[t][e] = x w^T for the experts e of each row t (blocks (b, t)): w at at[t * used + e] + off, nothing done for nullptr.  x:
// row t's codes and scales, or with OWN the row t * used + e.  K: the columns, KEEP: few enough for a lane to keep its
// activations in registers.  R: the rows a warp takes at a time, 4 (eight lanes each) or 1.  P: the steps on their way.
// early: `at` and the experts were written before the kernel just before this one, which may still be running: the weights
// set out for the L2 meanwhile
template <class F, int K, int R, int P, int W, bool OWN>
__global__ void __launch_bounds__(W * 32) k_expert_rows(const unsigned char* const* __restrict__ at, size_t off, int used,
                                                        const int8_t* __restrict__ q, const float2* __restrict__ s,
                                                        const uint32_t* __restrict__ iq, int N, float* __restrict__ y, int early) {
    static_assert(R == 4 || R == 1);
    constexpr int PER = R == 4 ? 1 : 4, STEPS = K / (F::BLOCK * PER);   // (a step: a block a row, or four of the one row)
    static_assert(STEPS % P == 0);
    constexpr bool KEEP = !OWN && STEPS <= 6;
    constexpr size_t RB = (size_t) (K / F::BLOCK) * F::BYTES;
    if (!early) pdl_enter();
    TRUNK_SHARED(all);
    __shared__ ExpertList l;
    __shared__ int n;
    const int tid = threadIdx.x, lane = tid & 31, ib = lane & 7, r = R == 4 ? lane >> 3 : 0, b0 = R == 4 ? 0 : lane >> 3;
    const int t = blockIdx.y;
    if (tid < 32) {
        const unsigned char* w = tid < used ? at[t * used + tid] : nullptr;
        const uint32_t here = __ballot_sync(0xffffffffu, w != nullptr);
        if (w) {
            const int i = __popc(here & ((1u << lane) - 1u));
            l.w[i] = w + off;
            l.e[i] = tid;
        }
        if (tid == 0) n = __popc(here);
    }
#pragma unroll 1
    for (int i = tid; i < F::TAB / 4; i += W * 32) all[i] = expert_table<F>(iq, i);
    __syncthreads();
    const uint32_t* tb = reinterpret_cast<const uint32_t*>(all);
    const int per = N / R, units = n * per, hop = gridDim.x * W;
    int v = blockIdx.x * W + (tid >> 5);
    const typename F::Place pl = F::place(ib);
    const auto row = [&](int u) { return l.w[u / per] + (size_t) (uint32_t) (u % per * R + r) * RB + b0 * F::BYTES; };
    typename F::Raw raw[P];
    const uint8_t* p = nullptr;
    if (v < units) {
        p = row(v);
#pragma unroll
        for (int u = 0; u < P; ++u) F::load(p + u * PER * F::BYTES, ib, pl, raw[u]);
    }
    if (early) {
#pragma unroll 1
        for (int u = v; u < units; u += hop) ahead(l.w[u / per] + (size_t) (uint32_t) (u % per * R) * RB, R * RB, lane, 32);
        pdl_enter();
    }
    typename F::Xv kept[KEEP ? STEPS : 1];
    if constexpr (KEEP) {
#pragma unroll
        for (int c = 0; c < STEPS; ++c) F::loadx(q + (size_t) t * K, s + (size_t) t * (K / 32), c * PER + b0, ib, kept[c]);
    }
#pragma unroll 1
    while (v < units) {
        const int e = l.e[v / per], first = v % per * R, xr = t * used + e;
        const int8_t* xq = q + (size_t) xr * K;
        const float2* xs = s + (size_t) xr * (K / 32);
        const uint8_t* np = v + hop < units ? row(v + hop) : nullptr;
        float acc = 0.0f;
#pragma unroll (KEEP ? 6 : 1)
        for (int c0 = 0; c0 < STEPS; c0 += P) {
            const uint8_t* more = c0 + P < STEPS ? p + (size_t) ((c0 + P) * PER * F::BYTES) : np;
#pragma unroll
            for (int u = 0; u < P; ++u) {
                typename F::Dec d;
                F::decode(raw[u], ib, pl, tb, d);
                if (more) F::load(more + u * PER * F::BYTES, ib, pl, raw[u]);
                if constexpr (KEEP) {
                    acc = F::dot(d, kept[c0 + u], acc);
                } else {
                    typename F::Xv x;
                    F::loadx(xq, xs, (c0 + u) * PER + b0, ib, x);
                    acc = F::dot(d, x, acc);
                }
            }
        }
#pragma unroll
        for (int o = R == 4 ? 4 : 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if ((R == 4 ? ib : lane) == 0) y[(size_t) xr * N + first + r] = acc;
        v += hop;
        p = np;
    }
}

// k_expert_rows' products with the experts of all the rows in one walk (blocks b alone, rows at most EXPERT_ROWS): the same
// bits, the weights of an expert that several rows picked (the same pointer) read and decoded once for them
struct ExpertUnion {
    const uint8_t* w[EXPERT_ROWS * EXPERT_PICKS];
    short to[EXPERT_ROWS * EXPERT_PICKS][EXPERT_ROWS];   // an expert's picks, t * used + e, its rows[] first ones
    short rows[EXPERT_ROWS * EXPERT_PICKS], lead[EXPERT_ROWS * EXPERT_PICKS];
};
template <class F, int K, int R, int P, int W, bool OWN>
__global__ void __launch_bounds__(W * 32) k_expert_union(const unsigned char* const* __restrict__ at, size_t off, int used, int rows,
                                                         const int8_t* __restrict__ q, const float2* __restrict__ s,
                                                         const uint32_t* __restrict__ iq, int N, float* __restrict__ y) {
    static_assert(R == 4 || R == 1);
    static_assert(W * 32 >= EXPERT_ROWS * EXPERT_PICKS);
    constexpr int PER = R == 4 ? 1 : 4, STEPS = K / (F::BLOCK * PER);
    static_assert(STEPS % P == 0);
    constexpr size_t RB = (size_t) (K / F::BLOCK) * F::BYTES;
    TRUNK_SHARED(all);
    __shared__ const unsigned char* here[EXPERT_ROWS * EXPERT_PICKS];
    __shared__ ExpertUnion l;
    __shared__ int n;
    const int tid = threadIdx.x, lane = tid & 31, ib = lane & 7, r = R == 4 ? lane >> 3 : 0, b0 = R == 4 ? 0 : lane >> 3, np = rows * used;
    if (tid < np) here[tid] = at[tid];
#pragma unroll 1
    for (int i = tid; i < F::TAB / 4; i += W * 32) all[i] = expert_table<F>(iq, i);
    __syncthreads();
    if (tid < np) {   // (whether this pick is its expert's first)
        const unsigned char* w = here[tid];
        int lead = w != nullptr;
#pragma unroll 1
        for (int p = 0; p < tid; ++p) lead &= here[p] != w;
        l.lead[tid] = (short) lead;
    }
    __syncthreads();
    if (tid < np && (l.lead[tid] || tid == 0)) {
        int i = 0, all_n = 0, k = 0;
#pragma unroll 1
        for (int p = 0; p < np; ++p) {
            i += p < tid && l.lead[p];
            all_n += l.lead[p];
        }
        if (l.lead[tid]) {
#pragma unroll 1
            for (int p = tid; p < np; ++p)
                if (here[p] == here[tid] && k < EXPERT_ROWS) l.to[i][k++] = (short) p;
            l.w[i] = here[tid] + off;
            l.rows[i] = (short) k;
        }
        if (tid == 0) n = all_n;
    }
    __syncthreads();
    const uint32_t* tb = reinterpret_cast<const uint32_t*>(all);
    const int per = N / R, units = n * per, hop = gridDim.x * W;
    int v = blockIdx.x * W + (tid >> 5);
    const typename F::Place pl = F::place(ib);
    const auto row = [&](int u) { return l.w[u / per] + (size_t) (uint32_t) (u % per * R + r) * RB + b0 * F::BYTES; };
    typename F::Raw raw[P];
    const uint8_t* p = nullptr;
    if (v < units) {
        p = row(v);
#pragma unroll
        for (int u = 0; u < P; ++u) F::load(p + u * PER * F::BYTES, ib, pl, raw[u]);
    }
#pragma unroll 1
    while (v < units) {
        const int e = v / per, nr = l.rows[e];
        const uint8_t* np = v + hop < units ? row(v + hop) : nullptr;
        int x32[EXPERT_ROWS];   // (each row's place in s: 32 of them are its place in q)
        float acc[EXPERT_ROWS];
#pragma unroll
        for (int j = 0; j < EXPERT_ROWS; ++j) {
            x32[j] = j < nr ? (OWN ? l.to[e][j] : l.to[e][j] / used) * (K / 32) : 0;
            acc[j] = 0.0f;
        }
#pragma unroll 1
        for (int c0 = 0; c0 < STEPS; c0 += P) {
            const uint8_t* more = c0 + P < STEPS ? p + (size_t) ((c0 + P) * PER * F::BYTES) : np;
#pragma unroll
            for (int u = 0; u < P; ++u) {
                typename F::Dec d;
                F::decode(raw[u], ib, pl, tb, d);
                if (more) F::load(more + u * PER * F::BYTES, ib, pl, raw[u]);
#pragma unroll
                for (int j = 0; j < EXPERT_ROWS; ++j) {
                    if (j >= nr) break;
                    typename F::Xv x;
                    F::loadx(q + (size_t) x32[j] * 32, s + x32[j], (c0 + u) * PER + b0, ib, x);
                    acc[j] = F::dot(d, x, acc[j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < EXPERT_ROWS; ++j) {
            if (j >= nr) break;
            float a = acc[j];
#pragma unroll
            for (int o = R == 4 ? 4 : 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if ((R == 4 ? ib : lane) == 0) y[(size_t) l.to[e][j] * N + v % per * R + r] = a;
        }
        v += hop;
        p = np;
    }
}

// A few rows of a prompt with each of several experts: y [set.first[n]][N], expert i's rows set.first[i] .. set.first[i + 1] - 1
// (1 to EXPERT_COLS of them), row r being x w^T of x's row pick[r] (of row r for nullptr) and the matrix at set.w[i].  An
// expert's weights are read and decoded once for all its rows.  F, K, R, P, W: k_expert_rows', and so are a row's bits
struct ExpertSet { const unsigned char* w[EXPERT_SET]; int first[EXPERT_SET + 1], n; };
template <class F, int K, int R, int P, int W>
__global__ void __launch_bounds__(W * 32) k_expert_cols(ExpertSet set, const int8_t* __restrict__ q, const float2* __restrict__ s,
                                                        const int* __restrict__ pick, const uint32_t* __restrict__ iq, int N,
                                                        float* __restrict__ y) {
    static_assert(R == 4 || R == 1);
    constexpr int PER = R == 4 ? 1 : 4, STEPS = K / (F::BLOCK * PER);
    static_assert(STEPS % P == 0);
    constexpr size_t RB = (size_t) (K / F::BLOCK) * F::BYTES;
    TRUNK_SHARED(all);
    const int tid = threadIdx.x, lane = tid & 31, ib = lane & 7, r = R == 4 ? lane >> 3 : 0, b0 = R == 4 ? 0 : lane >> 3;
#pragma unroll 1
    for (int i = tid; i < F::TAB / 4; i += W * 32) all[i] = expert_table<F>(iq, i);
    __syncthreads();
    const uint32_t* tb = reinterpret_cast<const uint32_t*>(all);
    const int per = N / R, units = set.n * per, hop = gridDim.x * W;
    int v = blockIdx.x * W + (tid >> 5);
    const typename F::Place pl = F::place(ib);
    const auto row = [&](int u) { return set.w[u / per] + (size_t) (uint32_t) (u % per * R + r) * RB + b0 * F::BYTES; };
    typename F::Raw raw[P];
    const uint8_t* p = nullptr;
    if (v < units) {
        p = row(v);
#pragma unroll
        for (int u = 0; u < P; ++u) F::load(p + u * PER * F::BYTES, ib, pl, raw[u]);
    }
#pragma unroll 1
    while (v < units) {
        const int e = v / per, r0 = set.first[e], nr = set.first[e + 1] - r0;
        const uint8_t* np = v + hop < units ? row(v + hop) : nullptr;
        int x32[EXPERT_COLS];   // (each row's place in s: 32 of them are its place in q)
        float acc[EXPERT_COLS];
#pragma unroll
        for (int j = 0; j < EXPERT_COLS; ++j) {
            x32[j] = j < nr ? (pick ? pick[r0 + j] : r0 + j) * (K / 32) : 0;
            acc[j] = 0.0f;
        }
#pragma unroll 1
        for (int c0 = 0; c0 < STEPS; c0 += P) {
            const uint8_t* more = c0 + P < STEPS ? p + (size_t) ((c0 + P) * PER * F::BYTES) : np;
#pragma unroll
            for (int u = 0; u < P; ++u) {
                typename F::Dec d;
                F::decode(raw[u], ib, pl, tb, d);
                if (more) F::load(more + u * PER * F::BYTES, ib, pl, raw[u]);
#pragma unroll
                for (int j = 0; j < EXPERT_COLS; ++j) {
                    if (j >= nr) break;
                    typename F::Xv x;
                    F::loadx(q + (size_t) x32[j] * 32, s + x32[j], (c0 + u) * PER + b0, ib, x);
                    acc[j] = F::dot(d, x, acc[j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < EXPERT_COLS; ++j) {
            if (j >= nr) break;
            float a = acc[j];
#pragma unroll
            for (int o = R == 4 ? 4 : 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if ((R == 4 ? ib : lane) == 0) y[(size_t) (r0 + j) * N + v % per * R + r] = a;
        }
        v += hop;
        p = np;
    }
}

// Matrices of a trellis type or MXFP4 written out as Q8_0, the same int8 weights: set.n of them of per * 512 weights, the i-th from
// set.w[i] to y + i * stride.  A warp has 512 weights, four blocks and 16 of Q8_0's: a pair of those is 17
// words, a half in the first one's low bytes and in the ninth's high ones.  The warp puts its 136 words together in shared
// memory and stores them side by side
constexpr int Q8_WORDS = 136;
struct ExpertQ8 { const unsigned char* w[EXPERT_Q8]; int n; };
template <class F, int W>
__global__ void __launch_bounds__(W * 32) k_expert_q8(ExpertQ8 set, uint8_t* __restrict__ y, size_t stride, int per) {
    static_assert(F::BLOCK == 128);
    TRUNK_SHARED(all);
    const int tid = threadIdx.x, lane = tid & 31, ib = lane & 7, k = lane & 3, hop = gridDim.x * W, units = set.n * per;
#pragma unroll 1
    for (int i = tid; i < F::TAB / 4; i += W * 32) all[i] = expert_table<F>(nullptr, i);
    __syncthreads();
    const uint32_t* tb = reinterpret_cast<const uint32_t*>(all);
    const uint4* line = all + F::TAB / 4 + (tid >> 5) * (Q8_WORDS / 4);
    uint32_t* out = reinterpret_cast<uint32_t*>(all + F::TAB / 4 + (tid >> 5) * (Q8_WORDS / 4)) + (lane >> 2) * 17 + k * 4 + (k >> 1);
    const typename F::Place pl = F::place(ib);
    typename F::Raw raw;
    int v = blockIdx.x * W + (tid >> 5), e = v / per, u = v - e * per;
    const auto load = [&] { F::load(set.w[e] + (size_t) (uint32_t) (4 * u + (lane >> 3)) * F::BYTES, ib, pl, raw); };
    if (v < units) load();
#pragma unroll 1
    while (v < units) {
        uint4* to = reinterpret_cast<uint4*>(y + (size_t) e * stride) + (size_t) (uint32_t) u * (Q8_WORDS / 4);
        typename F::Dec d;
        F::decode(raw, ib, pl, tb, d);
        v += hop;
        e = v / per;
        u = v - e * per;
        if (v < units) load();   // (the next ones, on their way meanwhile)
        const __half h = __float2half(d.s);
        const uint32_t s = *reinterpret_cast<const unsigned short*>(&h);
        uint32_t next = s;   // (the pair's second half)
        if constexpr (!F::TRELLIS) {   // (a lane has a quarter of each half of 32 weights, and those a half of their own)
            const uint32_t a = __shfl_xor_sync(0xffffffffu, lane & 1 ? d.w[0] : d.w[2], 1), b = __shfl_xor_sync(0xffffffffu, lane & 1 ? d.w[1] : d.w[3], 1);
            d.w[lane & 1 ? 0 : 2] = a;
            d.w[lane & 1 ? 1 : 3] = b;
            next = __shfl_down_sync(0xffffffffu, s, 1);
        }
        const uint32_t before = __shfl_up_sync(0xffffffffu, d.w[3], 1);
        if (k >= 2) {
#pragma unroll
            for (int j = 0; j < 4; ++j) out[j] = d.w[j];
        } else {
            out[0] = (k ? before >> 16 : s) | d.w[0] << 16;
#pragma unroll
            for (int j = 1; j < 4; ++j) out[j] = d.w[j - 1] >> 16 | d.w[j] << 16;
            if (k) out[4] = d.w[3] >> 16 | next << 16;
        }
        __syncwarp();
        to[lane] = line[lane];
        if (lane < 2) to[32 + lane] = line[32 + lane];
        __syncwarp();
    }
}

// set.n pieces of `words` 16-byte words read from the pinned RAM (from: as the GPU addresses it) to the VRAM, a warp 512
// bytes in a row, a thread's next N reads on their way together, as k_tok_fetch's (token_kernels.cuh)
struct FetchSet { const uint4* from[FETCH_SET]; uint4* to[FETCH_SET]; int n; };
template <int N>
__global__ void __launch_bounds__(1024) k_fetch(FetchSet set, int words) {
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x, step = gridDim.x * blockDim.x;
#pragma unroll 1
    for (int j = 0; j < set.n; ++j) {
        const uint4* f = set.from[j];
        uint4* to = set.to[j];
#pragma unroll 1
        for (int i = i0; i < words; i += N * step) {
            uint4 v[N];
#pragma unroll
            for (int k = 0; k < N; ++k)
                if (i + k * step < words) v[k] = f[i + k * step];
#pragma unroll
            for (int k = 0; k < N; ++k)
                if (i + k * step < words) to[i + k * step] = v[k];
        }
    }
}

// The first product's rows x [rows][F] through (16 tanh(max(x, 0) / 16))^2, rotated where the next matrix is stored so
// (signs: src/kernels/cuda/tq_lane.cuh), and rounded as k_trunk_quant does (the pairs' sums aren't made: 0).  Rows whose
// expert isn't there are left alone (at: nullptr, they all are there).  A warp has 128 values
__global__ void __launch_bounds__(256) k_expert_hidden(const unsigned char* const* __restrict__ at, const float* __restrict__ x,
                                                       const float* __restrict__ signs, int8_t* __restrict__ q,
                                                       float2* __restrict__ s, int F, int rows) {
    pdl_enter();
    const int lane = threadIdx.x & 31, i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), per = F >> 7, r = i / per;
    if (r >= rows || (at && at[r] == nullptr)) return;
    const int c = i % per * 128;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float h = 16.0f * tanhf(x[(size_t) i * 128 + 32 * j + lane] * (1.0f / 16.0f));
        v[j] = h > 0.0f ? h * h : 0.0f;
        if (signs) v[j] *= signs[c + 32 * j + lane];
    }
    if (signs) {
#pragma unroll
        for (int h = 1; h < 32; h <<= 1)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float o = __shfl_xor_sync(0xffffffffu, v[j], h);
                v[j] = lane & h ? o - v[j] : v[j] + o;
            }
        const float a = v[0] + v[1], b = v[0] - v[1], e = v[2] + v[3], d = v[2] - v[3], k = 0.08838834764831845f;   // 1 / sqrt(128)
        v[0] = (a + e) * k;
        v[1] = (b + d) * k;
        v[2] = (a - e) * k;
        v[3] = (b - d) * k;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float am = fabsf(v[j]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float d = am > 0.0f ? am * (1.0f / 127.0f) : 0.0f, inv = am > 0.0f ? 127.0f / am : 0.0f;
        q[(size_t) i * 128 + 32 * j + lane] = (int8_t) max(-127, min(127, __float2int_rn(v[j] * inv)));
        if (lane == 0) s[(size_t) i * 4 + j] = float2{d, 0.0f};
    }
}

// An MMQ product's rounded input (llama.cpp's block_q8_1_mmq, ggml-cuda mmq.cuh, MIT): 128 values and what each 32 of them
// are to be multiplied by, with SUMS as a half beside their sum's
struct MmqBlock {
    uint32_t d[4];
    int8_t q[128];
};
static_assert(sizeof(MmqBlock) == 144);

// The first product's rows x [rows][F] through the experts' activation, rotated where the next matrix is stored so, and
// rounded for MMQ, in one launch: apart, each step wrote the rows out for the next one to read, more than a prompt's L2
// holds.  The bits of k_relu2, rotate128 and quantize_mmq_q8_1.  A warp has 128 values, a lane four side by side; y: a row's
// blocks `rows` apart
template <bool SUMS>
__global__ void __launch_bounds__(256) k_hidden_mmq(const float* __restrict__ x, const float* __restrict__ signs,
                                                    MmqBlock* __restrict__ y, int F, int rows) {
    const int lane = threadIdx.x & 31, i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), per = F >> 7, r = i / per, c = i % per;
    if (r >= rows) return;
    const float4 in = *(const float4*) (x + (size_t) i * 128 + lane * 4);
    float v[4] = {in.x, in.y, in.z, in.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float h = fmaxf(16.0f * tanhf(v[j] * (1.0f / 16.0f)), 0.0f);
        v[j] = h * h;
    }
    if (signs) {
        const float4 g = *(const float4*) (signs + c * 128 + lane * 4);
        const float w[4] = {v[0] * g.x, v[1] * g.y, v[2] * g.z, v[3] * g.w};
        const float a = w[0] + w[1], b = w[0] - w[1], e = w[2] + w[3], d = w[2] - w[3];
        v[0] = a + e; v[1] = b + d; v[2] = a - e; v[3] = b - d;
#pragma unroll
        for (int h = 1; h < 32; h <<= 1)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float o = __shfl_xor_sync(0xffffffffu, v[j], h);
                v[j] = lane & h ? o - v[j] : v[j] + o;
            }
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= 0.08838834764831845f;   // 1 / sqrt(128)
    }
    // (eight lanes have the 32 values of a scale)
    float top = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))), sum = v[0] + v[1] + v[2] + v[3];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        if (SUMS) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float inv = top > 0.0f ? 127.0f / top : 0.0f, d = top > 0.0f ? 1.0f / inv : 0.0f;
    uint32_t q = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) q |= ((uint32_t) (int) roundf(v[j] * inv) & 255u) << (8 * j);
    MmqBlock* to = y + (size_t) c * rows + r;
    *(uint32_t*) (to->q + lane * 4) = q;
    if ((lane & 7) == 0)
        to->d[lane >> 3] = SUMS ? (uint32_t) __half_as_ushort(__float2half(d)) | (uint32_t) __half_as_ushort(__float2half(sum)) << 16
                                : __float_as_uint(d);
}

}  // namespace nemo
