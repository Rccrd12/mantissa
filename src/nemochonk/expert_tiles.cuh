// expert_tiles.cuh - a prompt's rows through the trellis experts on the tensor cores (launched by expert_kernels.cu,
// declared in expert_kernels.hpp).
//
// llama.cpp's MMQ, which takes the other formats' experts, has no kernel for Gyro's trellis types: their matrices were
// written out as Q8_0 first, five times their size, and MMQ read that back once for every 128 rows.  At those sizes a prompt's
// time was the VRAM's.  Here the weights go from the stream to the registers mma.sync reads: which 32 of a block's 128 columns
// an instruction sums is free as long as both sides agree, so a lane has eight steps of the trellis in a row, and the four
// instructions of a block add up as integers, one scale a block on either side.  The first product hands out its rows
// activated, rotated and rounded: as floats, written out for the next kernels, they were four times as much memory again.
//
// tests/nemochonk_trunk_kernels_test.cpp runs every kernel here on the CPU.
#pragma once

#include "expert_kernels.cuh"

namespace nemo {

// a [16][32] times b [8][32] of int8, added to c [16][8]: the lane's part of each as mma.sync has them, a's rows lane / 4 and
// 8 more, b's row lane / 4, words lane % 4 and 4 more; c's rows as a's, columns lane % 4 * 2 and the next
#if defined(NEMO_ON_CPU)
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) { cpu_mma_s8(c, a, b0, b1); }
#else
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;   // (expert_tiles_supported: never launched there)
#endif
}
#endif

// ExpertTq's formats, eight steps in a row a lane: 32 weights of a block, the lanes 0-3 of a row all 128
template <class F> struct TileTq {
    static constexpr int K = F::K, NW = F::NW;
    struct Raw { uint32_t a, b, c; };   // the steps' bits, the last one's lowest; c: the rest, and the scale above it
    struct Place { int o[5], sh; };
    static __device__ __forceinline__ Place place(int lid) {
        Place p;
        if constexpr (K == 8) {   // (a step's state: the byte before it, then its own)
#pragma unroll
            for (int j = 0; j < 4; ++j) p.o[j] = 2 + 8 * lid + 2 * j;
            p.o[4] = 2 + ((8 * lid + 31) & 31);
            p.sh = 0;
        } else {
            const int bit = (24 - 8 * lid) * K;
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const int w = (bit >> 4) + j;
                p.o[j] = 2 + 2 * (w < NW ? w : w - NW);
            }
            p.sh = bit & 15;
        }
        return p;
    }
    // (p: the block, in the shared memory)
    static __device__ __forceinline__ void load(const uint8_t* p, const Place& at, Raw& r) {
        const auto w = [&](int o) { return (uint32_t) *reinterpret_cast<const uint16_t*>(p + o); };
        r.a = w(at.o[0]) | w(at.o[1]) << 16;
        r.b = w(at.o[2]) | (K == 4 ? 0u : w(at.o[3]) << 16);
        r.c = (K == 8 ? (uint32_t) p[at.o[4]] : K == 7 ? w(at.o[4]) : 0u) | w(0) << 16;
    }
    // w[i]: step i's four weights; the scale
    static __device__ __forceinline__ float decode(const Raw& r, const Place& at, const uint32_t* tb, uint32_t (&w)[8]) {
        const uint16_t* t = reinterpret_cast<const uint16_t*>(tb);
        uint64_t v = (uint64_t) r.b << 32 | r.a;
        if constexpr (K == 7) {   // (sh: 0 or 8)
            v >>= at.sh;
            v |= (uint64_t) ((r.c & 0xFFFFu) << (16 - at.sh)) << 48;
        } else if constexpr (K != 8) {
            v >>= at.sh;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t st;
            if constexpr (K == 8) {
                const uint32_t own = (uint32_t) (v >> (8 * i)) & 0xFFu, before = i == 0 ? r.c & 0xFFu : (uint32_t) (v >> (8 * i - 8)) & 0xFFu;
                st = before << 8 | own;
            } else {
                st = (uint32_t) (v >> ((7 - i) * K));
            }
            const uint32_t x = (st & 0x7FFFu) * 0x9E3779B1u;
            w[i] = (uint32_t) t[x >> 21] | (uint32_t) t[(x >> 10) & 2047u] << 16;
        }
        return half_hi(r.c) * TQ_LUT_I8_SCALE;
    }
};

// 128 floats, four side by side a lane, through the experts' activation and the next matrix's rotation (signs: k_hidden_mmq's),
// then as int8: the lane's four, and the scale of them all
__device__ __forceinline__ uint32_t tile_round(const float (&v)[4], float& d) {
    float top = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    const float inv = top > 0.0f ? 127.0f / top : 0.0f;
    d = top * (1.0f / 127.0f);
    uint32_t q = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) q |= ((uint32_t) __float2int_rn(v[j] * inv) & 255u) << (8 * j);
    return q;
}
__device__ __forceinline__ void tile_act(float (&v)[4], const float* signs, int lane) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float h = fmaxf(16.0f * tanhf(v[j] * (1.0f / 16.0f)), 0.0f);
        v[j] = h * h;
    }
    if (!signs) return;
    const float4 g = *(const float4*) (signs + lane * 4);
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

// x [rows][n] (n a multiple of 128) as k_expert_tiles reads it: int8, a scale every 128
__global__ void __launch_bounds__(256) k_tile_quant(const float* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ s, int blocks) {
    const int lane = threadIdx.x & 31, i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= blocks) return;
    const float4 in = *(const float4*) (x + (size_t) i * 128 + lane * 4);
    const float v[4] = {in.x, in.y, in.z, in.w};
    float d;
    *(uint32_t*) (q + (size_t) i * 128 + lane * 4) = tile_round(v, d);
    if (lane == 0) s[i] = d;
}

// The products of up to TILE_ROWS rows of x with TILE_OUT rows of an expert's matrix [N][K], a block: a warp has 32 of the
// matrix's, and every row of x.  Unit i is rows u[i].r0 .. + n of those the launch makes, matrix w[u[i].e], and row r of them
// is x's row pick[r] (r itself for nullptr).  ACT: out is int8 [rows][N] and out_s [rows][N / 128], the products activated,
// rotated by signs [N] and rounded; else out is float [rows][N]
constexpr int TILE_ROWS = 128, TILE_OUT = 256, TILE_WARPS = TILE_OUT / 32;
struct TileUnit { int e, r0, n; };
struct TileSet { const unsigned char* w[EXPERT_TILES]; TileUnit u[EXPERT_TILE_UNITS]; };
template <class F, int K, int N, bool ACT>
__global__ void __launch_bounds__(TILE_WARPS * 32, 1) k_expert_tiles(TileSet set, const int8_t* __restrict__ q, const float* __restrict__ s,
                                                                     const int* __restrict__ pick, const float* __restrict__ signs,
                                                                     void* __restrict__ out, float* __restrict__ out_s) {
    using T = TileTq<F>;
    static_assert(F::BLOCK == 128 && N % TILE_OUT == 0);
    constexpr int KB = K / 128, PARTS = N / TILE_OUT, NJ = TILE_ROWS / 8, WIDE = TILE_ROWS * 8;   // (WIDE: 16 bytes each, a step's rows)
    static_assert(F::BYTES <= 34 && KB * F::BYTES * 8 % 16 == 0);   // (a block and what is before it in its first 16 bytes: 48)
    constexpr size_t RB = (size_t) KB * F::BYTES;
    constexpr int ONE = 0x4B400000;   // 12582912.0f, whose last bits count ones: a sum added to it is a float already
    TRUNK_SHARED(all);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, lid = lane & 3, odd = gid & 1;
#pragma unroll 1
    for (int i = tid; i < F::TAB / 4; i += TILE_WARPS * 32) all[i] = expert_table<F>(nullptr, i);
    const uint32_t* tb = reinterpret_cast<const uint32_t*>(all);
    uint4* x = all + F::TAB / 4;                          // [2][TILE_ROWS][8]: this step's and the next one's
    uint4* bits = x + 2 * WIDE;                           // [2][TILE_OUT][3]: the matrix's blocks
    float* xs = reinterpret_cast<float*>(bits + 2 * TILE_OUT * 3);   // [2][TILE_ROWS]
    const TileUnit u = set.u[blockIdx.x / PARTS];
    const int part = blockIdx.x % PARTS;
    const uint8_t* w = set.w[u.e] + (size_t) (part * TILE_OUT) * RB;
    const uint32_t first = (uint32_t) (reinterpret_cast<uintptr_t>(w) & 15) + gid * (uint32_t) RB;   // (the lane's rows: gid, 8, 16 and 24 more)
    const typename T::Place pl = T::place(lid);

    // the rows a thread copies to the shared memory: 16 bytes of rows tid / 8 and every 32nd after it, a scale of row tid
    const auto row = [&](int r) { return r >= u.n ? -1 : pick ? pick[u.r0 + r] : u.r0 + r; };
    const int at[4] = {row(tid >> 3), row((tid >> 3) + 32), row((tid >> 3) + 64), row((tid >> 3) + 96)};
    const int at_s = tid < TILE_ROWS ? row(tid) : -1;
    uint4 nx[4], nw[3];
    float ns = 0.0f;
    const auto load = [&](int k) {   // (and of the matrix three pieces of 16 bytes in 768)
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            const int i = tid + m * TILE_WARPS * 32;
            const uintptr_t p = reinterpret_cast<uintptr_t>(w) + (size_t) (i / 3) * RB + (size_t) (k * F::BYTES), from = (p & ~(uintptr_t) 15) + i % 3 * 16;
            if (from < p + F::BYTES) nw[m] = ldw16(reinterpret_cast<const uint8_t*>(from));
        }
#pragma unroll
        for (int m = 0; m < 4; ++m)
            if (at[m] >= 0) nx[m] = *(const uint4*) (q + (size_t) at[m] * K + (size_t) (k * 128 + (tid & 7) * 16));
        if (at_s >= 0) ns = s[(size_t) at_s * KB + k];
    };
    load(0);

    float acc[NJ][2][4];   // (rows of x eight at a time, of the matrix sixteen)
#pragma unroll
    for (int t = 0; t < NJ; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i >> 2][i & 3] = 0.0f;

#pragma unroll 1
    for (int k = 0; k < KB; ++k) {
        uint4* now = x + (k & 1) * WIDE;
        float* nows = xs + (k & 1) * TILE_ROWS;
        // (a row's halves of 16 bytes change places in every other row: a warp's reads below then find all the memory's banks)
#pragma unroll
        for (int m = 0; m < 4; ++m)
            if (at[m] >= 0) now[(tid >> 3) * 8 + m * 256 + ((tid & 7) ^ (tid >> 3 & 1))] = nx[m];
        if (at_s >= 0) nows[tid] = ns;
        uint4* nowb = bits + (k & 1) * TILE_OUT * 3;
#pragma unroll
        for (int m = 0; m < 3; ++m) nowb[tid + m * TILE_WARPS * 32] = nw[m];
        __syncthreads();
        if (k + 1 < KB) load(k + 1);   // (on their way meanwhile)
        const uint8_t* b8 = reinterpret_cast<const uint8_t*>(nowb + (warp * 32 + gid) * 3) + ((first + k * F::BYTES) & 15);
        uint32_t a[2][4][4];   // [16 rows][instruction][word]
        float da[2][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t v[8];
            typename T::Raw raw;
            T::load(b8 + i * 8 * 48, pl, raw);
            da[i >> 1][i & 1] = T::decode(raw, pl, tb, v);
#pragma unroll
            for (int j = 0; j < 8; ++j) a[i >> 1][j & 3][(j >> 2) * 2 + (i & 1)] = v[j];
        }
#pragma unroll
        for (int t = 0; t < NJ; ++t) {
            if (t * 8 >= u.n) break;
            const uint4* b = now + (t * 8 + gid) * 8 + 2 * lid;
            const uint4 b0 = b[odd], b1 = b[odd ^ 1];
            const uint32_t v0[4] = {b0.x, b0.y, b0.z, b0.w}, v1[4] = {b1.x, b1.y, b1.z, b1.w};
            const float2 db = *(const float2*) (nows + t * 8 + 2 * lid);
            int c[2][4] = {{ONE, ONE, ONE, ONE}, {ONE, ONE, ONE, ONE}};
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 2; ++i) mma_s8(c[i], a[i][j], v0[j], v1[j]);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int l = 0; l < 4; ++l)
                    acc[t][i][l] = fmaf(__int_as_float(c[i][l]) - 12582912.0f, da[i][l >> 1] * (l & 1 ? db.y : db.x), acc[t][i][l]);
        }
    }

    if constexpr (!ACT) {
        float* y = (float*) out + (size_t) u.r0 * N + part * TILE_OUT + warp * 32 + gid;
#pragma unroll
        for (int t = 0; t < NJ; ++t)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int r = t * 8 + 2 * lid + c;
                if (r >= u.n) continue;
#pragma unroll
                for (int i = 0; i < 4; ++i) y[(size_t) r * N + 8 * i] = acc[t][i >> 1][(i & 1) * 2 + c];
            }
    } else {
        // 32 rows of x at a time through the shared memory [32][TILE_OUT], then a warp has 128 values of one of them
        // (the values' places moved by a row's number, as above)
        float* f = reinterpret_cast<float*>(x);
        const auto shift = [](int r) { return (r >> 1 & 3) << 3; };
#pragma unroll
        for (int c0 = 0; c0 < NJ; c0 += 4) {
            if (c0 * 8 >= u.n) break;
            __syncthreads();
#pragma unroll
            for (int t = 0; t < 4; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = t * 8 + 2 * lid + (i & 1);
                    f[r * TILE_OUT + ((warp * 32 + (i >> 1) * 8 + gid) ^ shift(r))] = acc[c0 + t][i >> 2][i & 3];
                }
            __syncthreads();
#pragma unroll 1
            for (int p = warp; p < 64; p += TILE_WARPS) {
                const int r = p >> 1, c = (p & 1) * 128, to = c0 * 8 + r;
                if (to >= u.n) break;
                const float4 in = *(const float4*) (f + r * TILE_OUT + ((c + lane * 4) ^ shift(r)));
                float v[4] = {in.x, in.y, in.z, in.w}, d;
                tile_act(v, signs ? signs + part * TILE_OUT + c : nullptr, lane);
                const uint32_t z = tile_round(v, d);
                *(uint32_t*) ((int8_t*) out + (size_t) (u.r0 + to) * N + part * TILE_OUT + c + lane * 4) = z;
                if (lane == 0) out_s[(size_t) (u.r0 + to) * (N / 128) + part * 2 + (p & 1)] = d;
            }
        }
    }
}

}  // namespace nemo
