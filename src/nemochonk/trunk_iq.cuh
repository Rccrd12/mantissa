// trunk_iq.cuh - trunk_kernels.cuh's products for the matrices in IQ1_S to IQ3_S, the trunk of the smallest files.
//
// A code of these formats is an index into a grid.  Random reads of the grids through the L1 cache, which the weights go
// through as well, cost more than twice what they cost in a block's shared memory, so a block copies the table of its format
// there once and works through many rows: the grid has a fixed number of blocks a multiprocessor, whose warps take the rows
// of one matrix or of several in turn.  The activations are copied there too.  P steps of weights are always on their way.
//
// From the C2-Lite fork of Strata, as trunk_kernels.cuh (ncx_c2_trunk.cu: IQX, block_ring, k_fixed and the shapes of the
// blocks, measured by its author on an RTX 5060).  Written here: the tables made on the host (iq_tables.cpp), the walk over
// several matrices of one format, F32 rows out.
#pragma once

#include "trunk_kernels.cuh"

namespace nemo {

// Where each format's tables start (iq_tables.cpp makes them), in words.
//   IQ_S3, IQ_X3   four weights with their signs: code | signs << 8 | the code's ninth bit << 12
//   the others     eight nibbles, the selectors of a byte permutation over the format's values, weight 0 first: bits 0 and 1
//                  the magnitude, bit 2 the sign (IQ_ONE: which of the two deltas, bit 11 of the index)
//   IQ_SIGN8, 7    the sign bits of such nibbles from eight signs, or from seven and their parity
enum : int { IQ_S3 = 0, IQ_X3 = 8192, IQ_ONE = IQ_X3 + 4096, IQ_S2 = IQ_ONE + 4096, IQ_SIGN8 = IQ_S2 + 1024,
             IQ_XS = IQ_SIGN8 + 256, IQ_SIGN7 = IQ_XS + 512, IQ_XXS = IQ_SIGN7 + 128, IQ_WORDS = IQ_XXS + 256 };

__device__ __forceinline__ uint32_t look(const uint32_t* tb, int o, uint32_t at) {   // (at: 4 times the index)
    return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(tb + o) + at);
}
// four times seven signs in the low 28 bits of v (whatever is above) -> a byte each, whose bit 7 makes the count of its
// minus signs even
__device__ __forceinline__ uint32_t signs_of_28(uint32_t v) {
    v += v & 0xFFFFFF80u;   // (each addition moves the fields above a boundary up by one bit)
    v += v & 0xFFFF8000u;
    v += v & 0xFF800000u;
    uint32_t p = v ^ (v << 4);
    p ^= p << 2;
    return v ^ ((p ^ (p << 1)) & 0x80808080u);   // (the parity takes in what was in bit 7: it goes away)
}

// the activations in a block's shared memory: for each step of 32 groups, the first 16 codes of every group, then the last 16
struct SharedX {
    const int4* q;
    const float* d;
    int steps;   // (of 1024 values a row)
};
__host__ __device__ inline size_t shared_x_bytes(int M, int K) { return (size_t) M * ((K + 1023) >> 10) * (1024 + 128); }

// A format, one lane and one step of 1024 weights (4 blocks): the lane has a group of 32
template <int TYPE> struct TrunkIq {
    static constexpr bool XXS = TYPE == 16, XS = TYPE == 17, S2 = TYPE == 22, X3 = TYPE == 18, S3 = TYPE == 21, S1 = TYPE == 19,
                          M1 = TYPE == 29;
    static_assert(XXS || XS || S2 || X3 || S3 || S1 || M1);
    static constexpr bool ONE = S1 || M1;                 // weights -1, 0, 1 and a delta
    static constexpr bool TWO = XS || S2 || M1;           // a scale for 16 weights instead of 32
    static constexpr bool WIDE = XXS || XS || X3 || S3;   // 8 bytes of codes a group instead of 4
    static constexpr int BYTES = XXS ? 66 : XS ? 74 : S2 ? 82 : X3 ? 98 : S3 ? 110 : S1 ? 50 : 56, CH = 1024, STEP = 4 * BYTES;
    // the part of the tables it needs: TAB words from T0
    static constexpr int T0 = S3 ? IQ_S3 : X3 ? IQ_X3 : ONE ? IQ_ONE : S2 ? IQ_S2 : XS ? IQ_XS : IQ_SIGN7,
                         TAB = S3 ? 8192 : X3 || ONE ? 4096 : S2 ? 1280 : XS ? 640 : 384;
    struct At { const uint8_t *c, *t, *s, *s1, *f, *e, *d; };   // where the lane's fields are in a step
    struct Raw { uint32_t c0, c1, c2, s0, s1, e, f, d; };
    struct Dec { uint4 a, b; float s0, s1; };
    struct Xv { int4 a, b; float d; };
    static __host__ __device__ constexpr size_t row_bytes(int K) { return (size_t) (K >> 8) * BYTES; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 3) * 256 < K; }

    // The fields read as words start 0 or 2 bytes after a multiple of 4, all of a block's the same way, from a step to the
    // next too, and in one matrix from a row to the next when K is a multiple of 512
    static __device__ __forceinline__ uint32_t skew_of(const uint8_t* row, int lane) { return skew(row + (lane >> 3) * BYTES + (M1 ? 0 : 2)); }
    static __device__ __forceinline__ At at(const uint8_t* p, int lane, uint32_t sk) {
        const uint32_t ib = lane & 7, b = (lane >> 3) * BYTES;
        At a{};
        a.c = p + (b + (M1 ? 0u : 2u) + (WIDE ? 8u : 4u) * ib) - sk;
        if constexpr (XXS) a.t = p + (b + 2u + 4u + sk + 8u * ib);   // (the last word when there is one more, else the second again)
        a.d = M1 ? p + (b + 48u) - sk : p + b;
        if constexpr (M1) a.t = p + (b + 48u + 4u + sk);
        if constexpr (ONE) a.e = p + (b + (M1 ? 32u : 34u) + 2u * ib);
        if constexpr (XS) a.e = p + (b + 66u + ib);
        if constexpr (X3 || S2 || S3) a.s = p + (b + (X3 ? 66u : S2 ? 34u : 74u) + 4u * ib) - sk;
        if constexpr (X3) a.s1 = p + (b + 66u + 4u * ib + sk);
        if constexpr (S2 || S3) {
            a.f = p + (b + 66u + ib);
            a.e = p + (b + (S2 ? 74u + ib : 106u + (ib >> 1)));
        }
        return a;
    }
    static __device__ __forceinline__ void load(const At& a, size_t o, Raw& r) {   // (o: from a's step to the one to load)
        r.c0 = ldw4(a.c + o);
        r.c1 = ldw4(a.c + o + 4);
        if constexpr (WIDE) r.c2 = ldw4(XXS ? a.t + o : a.c + o + 8);
        if constexpr (X3 || S2 || S3) {
            r.s0 = ldw4(a.s + o);
            r.s1 = ldw4(X3 ? a.s1 + o : a.s + o + 4);
        }
        if constexpr (ONE) r.e = ldw2(a.e + o);
        if constexpr (XS || S2 || S3) r.e = ldw1(a.e + o);
        if constexpr (S2 || S3) r.f = ldw1(a.f + o);
        if constexpr (M1) {
            r.s0 = ldw4(a.d + o);
            r.s1 = ldw4(a.d + o + 4);
            r.d = ldw4(a.t + o);
        } else {
            r.d = ldw2(a.d + o);
        }
    }
    // d (2 s + 1) / 8 (IQ1, IQ2), / 4 (IQ3_XXS) or / 1, exact and with no conversion: 2 s + 1 goes below a float's leading bit
    static __device__ __forceinline__ float scale(float d, uint32_t s) {
        constexpr uint32_t E = S3 ? 0x4B000001u : X3 ? 0x4A000001u : 0x49800001u;
        return d * (__uint_as_float(s * 2u + E) - (S3 ? 8388608.0f : X3 ? 2097152.0f : 1048576.0f));
    }
    // a group's weights as nibbles (IQ_WORDS above), eight a word, from its codes g0 and g1 and signs sg, and r's e and f
    static __device__ __forceinline__ void nibbles(const Raw& r, uint32_t g0, [[maybe_unused]] uint32_t g1, [[maybe_unused]] uint32_t sg,
                                                   const uint32_t* tb, uint32_t (&n)[4]) {
        if constexpr (XXS) {
            n[0] = look(tb, IQ_XXS - T0, (g0 << 2) & 0x3FCu) | look(tb, IQ_SIGN7 - T0, (g1 << 2) & 0x1FCu);
            n[1] = look(tb, IQ_XXS - T0, (g0 >> 6) & 0x3FCu) | look(tb, IQ_SIGN7 - T0, (g1 >> 5) & 0x1FCu);
            n[2] = look(tb, IQ_XXS - T0, (g0 >> 14) & 0x3FCu) | look(tb, IQ_SIGN7 - T0, (g1 >> 12) & 0x1FCu);
            n[3] = look(tb, IQ_XXS - T0, (g0 >> 22) & 0x3FCu) | look(tb, IQ_SIGN7 - T0, (g1 >> 19) & 0x1FCu);
        } else if constexpr (XS) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t c = h ? g1 : g0, i = (c << 2) & 0x07FC07FCu, j = (c >> 7) & 0x01FC01FCu;
                n[2 * h] = look(tb, IQ_XS - T0, i & 0xFFFFu) | look(tb, IQ_SIGN7 - T0, j & 0xFFFFu);
                n[2 * h + 1] = look(tb, IQ_XS - T0, i >> 16) | look(tb, IQ_SIGN7 - T0, j >> 16);
            }
        } else {   // two indexes a word: a byte of code each, and above it the bits kept apart (a product puts two fields in place)
            uint32_t i0 = __byte_perm(g0, 0u, 0x4140u) << 2, i1 = __byte_perm(g0, 0u, 0x4342u) << 2;
            if constexpr (S2) {
                i0 |= (r.f * 0x01000400u) & 0x0C000C00u;
                i1 |= (r.f * 0x00100040u) & 0x0C000C00u;
                n[0] = look(tb, IQ_S2 - T0, i0 & 0xFFFFu) | look(tb, IQ_SIGN8 - T0, (sg << 2) & 0x3FCu);
                n[1] = look(tb, IQ_S2 - T0, i0 >> 16) | look(tb, IQ_SIGN8 - T0, (sg >> 6) & 0x3FCu);
                n[2] = look(tb, IQ_S2 - T0, i1 & 0xFFFFu) | look(tb, IQ_SIGN8 - T0, (sg >> 14) & 0x3FCu);
                n[3] = look(tb, IQ_S2 - T0, i1 >> 16) | look(tb, IQ_SIGN8 - T0, (sg >> 22) & 0x3FCu);
            } else {
                if constexpr (M1) {
                    i0 |= ((r.e & 0x00FFu) * 0x00400400u) & 0x3C003C00u;
                    i1 |= ((r.e & 0xFF00u) * 0x00004004u) & 0x3C003C00u;
                } else {
                    const uint32_t neg = (r.e >> 15) * 0x20002000u;
                    i0 |= (((r.e & 0x003Fu) * 0x00800400u) & 0x1C001C00u) | neg;
                    i1 |= (((r.e & 0x0FC0u) * 0x00020010u) & 0x1C001C00u) | neg;
                }
                n[0] = look(tb, 0, i0 & 0xFFFFu);
                n[1] = look(tb, 0, i0 >> 16);
                n[2] = look(tb, 0, i1 & 0xFFFFu);
                n[3] = look(tb, 0, i1 >> 16);
            }
        }
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, uint32_t sk, const uint32_t* tb, Dec& v) {
        [[maybe_unused]] const uint32_t ib = lane & 7;
        const uint32_t g0 = join(r.c0, r.c1, sk);
        [[maybe_unused]] uint32_t g1 = 0, sg = 0;
        if constexpr (WIDE) g1 = join(r.c1, r.c2, sk);
        if constexpr (X3 || S2 || S3) sg = join(r.s0, r.s1, sk);
        uint32_t w[8];
        if constexpr (X3 || S3) {
            const float d = half_lo(r.d);
            if constexpr (X3) v.s0 = v.s1 = scale(d, sg >> 28);
            else v.s0 = v.s1 = scale(d, (r.e >> (4 * (ib & 1))) & 15u);
            const uint32_t s = X3 ? signs_of_28(sg) : sg;
            uint32_t na = s & 0x0F0F0F0Fu, nb = (s >> 4) & 0x0F0F0F0Fu;   // the signs of the even words, of the odd ones
            if constexpr (S3) {
                na |= ((r.f & 0x55u) * 0x00410410u) & 0x10101010u;
                nb |= ((r.f & 0xAAu) * 0x00208208u) & 0x10101010u;
            }
            const uint32_t i0 = __byte_perm(g0, na, 0x5240u) << 2, i1 = __byte_perm(g0, nb, 0x5341u) << 2,
                           i2 = __byte_perm(g1, na, 0x7260u) << 2, i3 = __byte_perm(g1, nb, 0x7361u) << 2;
            w[0] = look(tb, 0, i0 & 0xFFFFu);
            w[1] = look(tb, 0, i1 & 0xFFFFu);
            w[2] = look(tb, 0, i0 >> 16);
            w[3] = look(tb, 0, i1 >> 16);
            w[4] = look(tb, 0, i2 & 0xFFFFu);
            w[5] = look(tb, 0, i3 & 0xFFFFu);
            w[6] = look(tb, 0, i2 >> 16);
            w[7] = look(tb, 0, i3 >> 16);
        } else {
            uint32_t n[4];
            if constexpr (M1) {   // the block's scale is shared out over its last four words, above the scales of 16 weights
                const uint32_t x = join(r.s0, r.s1, sk), y = join(r.s1, r.d, sk), s = ((ib & 4) ? y : x) >> (8 * (ib & 2) + 6 * (ib & 1));
                const float d = half_lo(((x >> 12) & 0xFu) | ((x >> 24) & 0xF0u) | ((y >> 4) & 0xF00u) | ((y >> 16) & 0xF000u));
                v.s0 = scale(d, s & 7u);
                v.s1 = scale(d, (s >> 3) & 7u);
            } else {
                const float d = half_lo(r.d);
                if constexpr (S1) v.s0 = scale(d, (r.e >> 12) & 7u);
                else if constexpr (XXS) v.s0 = scale(d, g1 >> 28);
                else v.s0 = scale(d, r.e & 15u);
                if constexpr (TWO) v.s1 = scale(d, r.e >> 4);
                else v.s1 = v.s0;
            }
            nibbles(r, g0, g1, sg, tb, n);
            // 8 v - 7 | 8 v - 9 for v = 0, 1, 2; or 8, 25, 43 | -8, -25, -43
            constexpr uint32_t A = ONE ? 0x110901F9u : 0x002B1908u, B = ONE ? 0x0F07FFF7u : 0x00D5E7F8u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                w[2 * k] = __byte_perm(A, B, n[k]);
                w[2 * k + 1] = __byte_perm(A, B, n[k] >> 16);
            }
        }
        v.a = {w[0], w[1], w[2], w[3]};
        v.b = {w[4], w[5], w[6], w[7]};
    }
    static __device__ __forceinline__ void loadx(const SharedX& x, int m, int c, int lane, Xv& v) {
        const int s = m * x.steps + c;
        v.d = (x.d + lane)[s * 32];
        v.a = (x.q + lane)[s * 64];
        v.b = (x.q + lane)[s * 64 + 32];
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        if constexpr (TWO) {
            acc = fmaf(dot16(d.a, v.a), d.s0 * v.d, acc);
            return fmaf(dot16(d.b, v.b), d.s1 * v.d, acc);
        } else {   // (32 products at once: 251,968 at most, for IQ3_XXS)
            int i = __dp4a((int) d.a.x, v.a.x, DOT0);
            i = __dp4a((int) d.a.y, v.a.y, i);
            i = __dp4a((int) d.a.z, v.a.z, i);
            i = __dp4a((int) d.a.w, v.a.w, i);
            i = __dp4a((int) d.b.x, v.b.x, i);
            i = __dp4a((int) d.b.y, v.b.y, i);
            i = __dp4a((int) d.b.z, v.b.z, i);
            i = __dp4a((int) d.b.w, v.b.w, i);
            return fmaf(dot_f(i), d.s0 * v.d, acc);
        }
    }
};

// The groups of R rows of g's matrices, one matrix after another (TrunkPart::end: how many groups it has): the ones a warp
// takes are `step` apart.  KC: K where the compiler may know it, else 0.  NC: the most rows of activations, M of them
template <class F, int KC, int NC, int R, int P, class Ready>
__device__ __forceinline__ void iq_rows(const TrunkParts& g, int at, int step, const SharedX& x, int K, int M, const uint32_t* tb,
                                        bool early, Ready&& ready) {
    constexpr bool WHOLE = KC && KC % (F::CH * P) == 0, SAME_SKEW = KC && KC % 512 == 0;
    if (KC) K = KC;
    const int lane = threadIdx.x & 31, steps = (K + F::CH * P - 1) / (F::CH * P) * P;
    const size_t rb = F::row_bytes(K);
    typename F::Raw rw[P][R];
    uint32_t sk[R], nk[R];
    const auto find = [&](int& i, int& n) {   // the matrix i that has group n of it and the ones after it
#pragma unroll 1
        while (n >= g.p[i].end) {
            n -= g.p[i].end;
            if (++i >= g.n) return false;
        }
        return true;
    };
    const auto skews = [&](const uint8_t* p, uint32_t (&k)[R]) {
#pragma unroll
        for (int r = 0; r < R; ++r) k[r] = SAME_SKEW && r ? k[0] : F::skew_of(p + (size_t) r * rb, lane);
    };
    const auto request = [&](const uint8_t* p, const uint32_t (&k)[R], int c0, int u) {
        if (!WHOLE && !F::on(c0 + u, lane, K)) return;
        const uint8_t* q = p + (size_t) c0 * F::STEP;
        if constexpr (SAME_SKEW) {
            const typename F::At a = F::at(q, lane, k[0]);
#pragma unroll
            for (int r = 0; r < R; ++r) F::load(a, (size_t) r * rb + (size_t) u * F::STEP, rw[u][r]);
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) F::load(F::at(q + (size_t) r * rb, lane, k[r]), (size_t) u * F::STEP, rw[u][r]);
        }
    };
    int i = 0;
    bool some = find(i, at);
    const uint8_t* p = nullptr;
    if (some) {
        p = g.p[i].raw + (size_t) (at * R) * rb;
        skews(p, sk);
#pragma unroll
        for (int u = 0; u < P; ++u) request(p, sk, 0, u);
        if (early) {   // (all the groups of this warp: three or four for the widest matrices)
            int k = i, n = at;
#pragma unroll 1
            do ahead(g.p[k].raw + (size_t) (n * R) * rb, (size_t) R * rb, lane, 32);
            while (n += step, find(k, n));
        }
    }
    ready();
#pragma unroll 1
    while (some) {
        float acc[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < NC; ++m) acc[r][m] = 0.0f;
        int j = i, then = at + step;
        const bool more = find(j, then);
        const uint8_t* np = nullptr;
        if (more) {
            np = g.p[j].raw + (size_t) (then * R) * rb;
            skews(np, nk);
        }
#pragma unroll 1
        for (int c0 = 0; c0 < steps; c0 += P) {
            const bool last = c0 + P >= steps;
#pragma unroll
            for (int u = 0; u < P; ++u) {
                const bool on = WHOLE || F::on(c0 + u, lane, K);
                typename F::Dec dec[R];
                if (on) {
#pragma unroll
                    for (int r = 0; r < R; ++r) F::decode(rw[u][r], lane, sk[r], tb, dec[r]);
                }
                if (!last) request(p, sk, c0 + P, u);
                else if (more) request(np, nk, 0, u);
                if (on) {
#pragma unroll
                    for (int m = 0; m < NC; ++m) {
                        if (NC > 2 && m > NC / 2 && m >= M) break;   // (NC / 2 < M <= NC)
                        typename F::Xv v;
                        F::loadx(x, m, c0 + u, lane, v);
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][m] = F::dot(dec[r], v, acc[r][m]);
                    }
                }
            }
        }
        constexpr int S = lane_shift<NC>();
        float* y = g.p[i].y;
        const int N = g.p[i].N, m = lane >> S;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v = warp_sums<NC>(acc[r], lane);
            if (m < M && (lane & ((1 << S) - 1)) == 0) y[(size_t) m * N + at * R + r] = v;
        }
        i = j;
        at = then;
        p = np;
        some = more;
#pragma unroll
        for (int r = 0; r < R; ++r) sk[r] = nk[r];
    }
}

// PER blocks a multiprocessor; tab: the format's part of the tables
template <class F, int KC, int NC, int R, int W, int P, int PER>
__global__ void __launch_bounds__(W * 32, PER) k_trunk_iq(const TrunkX a, const uint32_t* __restrict__ tab, int M,
                                                          const __grid_constant__ TrunkParts g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
    constexpr int STEPS = P == 4 ? 2 : P;   // (the compiler needs more registers for these cards: four steps wouldn't fit)
#else
    constexpr int STEPS = P;
#endif
    TRUNK_SHARED(all);
    const int tid = threadIdx.x, nt = W * 32, K = KC ? KC : a.K, st = (K + 1023) >> 10;
    uint32_t* tb = reinterpret_cast<uint32_t*>(all);
    int4* q = reinterpret_cast<int4*>(tb + F::TAB);
    float* d = reinterpret_cast<float*>(q + M * st * 64);
    iq_rows<F, KC, NC, R, STEPS>(g, blockIdx.x * W + (tid >> 5), gridDim.x * W, SharedX{q, d, st}, K, M, tb, a.early != 0, [&] {
#pragma unroll 1
        for (int i = tid; i < F::TAB / 4; i += nt) reinterpret_cast<uint4*>(tb)[i] = reinterpret_cast<const uint4*>(tab)[i];
        pdl_enter();   // (the activations come from an earlier kernel; the weights and the tables don't)
        const int e = K >> 4;
#pragma unroll 1
        for (int i = tid; i < M * e; i += nt) {
            const int m = i / e, j = i - m * e;
            q[(m * st + (j >> 6)) * 64 + (j & 1) * 32 + ((j >> 1) & 31)] = a.q16(m, 16 * j);
        }
#pragma unroll 1
        for (int i = tid; i < M * (e >> 1); i += nt) {
            const int m = i / (e >> 1), j = i - m * (e >> 1);
            d[m * st * 32 + j] = a.d1(m, j);
        }
        __syncthreads();
    });
}

// the shape of the blocks: among the ones that keep everything in registers for compute capabilities 8.6, 8.9 and 12.0
struct IqShape { int R, W, P, PER; };
constexpr IqShape iq_shape(int KC, int NC) {
    if (NC == 1) return KC == 3072 ? IqShape{1, 32, 3, 1} : KC == 4096 ? IqShape{1, 28, 4, 1} : IqShape{1, 24, 3, 1};
    return KC == 4096 ? IqShape{2, 16, 1, 1} : KC == 3072 ? IqShape{2, 16, 3, 1} : IqShape{2, 12, 3, 1};
}

}  // namespace nemo
