// head_passes.cuh - the vocabulary's matrix read in two passes (gemma4_main.cu's head_lay and head_mv).
//
// It is the largest matrix of a pass: 784 MB for Gemma 4 26B's, in Q8_0, of whose 262,144 scores the sampler looks at 64.
// A first pass reads the two high bits of each weight and the scales, 80 bytes of 256 weights' 272 (Q6_K: 82 of 210;
// Q5_K: 80 of 176; Q4_0, an MTP drafter's: 80 of 144), and scores every word roughly, the low bits taken as their mean.  The best `want` words of each token
// then get their score from all of the bits, with native_mmvq's float operations in its order, so its bits.  As
// src/kernels/cuda/head2.cu does for Qwen4's, here for a matrix of any width.
//
// head_passes_test.cpp runs the kernels on the CPU.
#pragma once

#include <cstdint>

namespace g4hd {

constexpr int ROWS = 32, WORDS = 5, COLS = 8;
constexpr int BINS = 1024;                 // a rough score's bin: eight a unit, from -64 on
constexpr int COUNTS = COLS * BINS + 1;    // what the passes share: each column's words a bin, and the blocks done with them;
                                           // 0 between two calls
struct Q81 { __half2 ds; uint32_t q[8]; };   // native_quantize_q8_1's block: d (and d times the codes' sum), 32 codes

// The matrix is laid out again for it, in the same bytes, a tile of 32 rows of `nsb` blocks (256 weights) at a time.  First
// what the first pass reads, a word (16 bytes) of every row side by side, five a block: four of high bits (byte k of word
// 2 n + h: weight 16 h + k of the groups of 32 4 n .. 4 n + 3, two bits each) and one of scales; for Q6_K then every row's
// half of a block, side by side.  Then the rows' low bits, a row after another.
struct Q8 {        // Q8_0; a code is the weight + 128
    static constexpr int TYPE = 8, BYTES = 272, LOW = 12, HALVES = 0;
    static constexpr float HIGH = 64.0f, REST = -96.5f;     // a weight: 64 high + low - 128, low as 31.5
    static __host__ __device__ int code(const uint8_t* b, int g, int i) { return b[34 * g + 2 + i] ^ 0x80; }
    static constexpr int SHIFT = 6;
    static __host__ __device__ int scales(const uint8_t* b, int k) { return b[34 * (k >> 1) + (k & 1)]; }   // (eight halves)
    static __host__ __device__ int low(const uint8_t* b, int k) {   // the four low bits, two groups a byte; then two more, as the high ones
        if (k < 128) return (code(b, 2 * (k >> 5), k & 31) & 15) | (code(b, 2 * (k >> 5) + 1, k & 31) & 15) << 4;
        const int n = (k >> 5) & 1, i = k & 31;
        int v = 0;
        for (int j = 0; j < 4; ++j) v |= ((code(b, 4 * n + j, i) >> 4) & 3) << (2 * j);
        return v;
    }
};
struct Q5 {        // Q5_K
    static constexpr int TYPE = 13, BYTES = 176, LOW = 6, HALVES = 0;
    static constexpr float HIGH = 8.0f, REST = 3.5f;
    static __host__ __device__ int code(const uint8_t* b, int g, int i) {
        return ((b[48 + 32 * (g >> 1) + i] >> (4 * (g & 1))) & 15) | ((b[16 + i] >> g) & 1) << 4;
    }
    static constexpr int SHIFT = 3;
    static __host__ __device__ int scales(const uint8_t* b, int k) { return b[k]; }
    static __host__ __device__ int low(const uint8_t* b, int k) {   // two bits, as the high ones; then the third, eight groups a byte
        const int i = k & 31;
        int v = 0;
        if (k < 64) for (int j = 0; j < 4; ++j) v |= (code(b, 4 * (k >> 5) + j, i) & 3) << (2 * j);
        else for (int g = 0; g < 8; ++g) v |= ((code(b, g, i) >> 2) & 1) << g;
        return v;
    }
};
struct Q6 {        // Q6_K: its bits are already apart
    static constexpr int TYPE = 14, BYTES = 210, LOW = 8, HALVES = 1;
    static constexpr float HIGH = 16.0f, REST = -24.5f;     // 16 high + low - 32, low as 7.5
    static __host__ __device__ int scales(const uint8_t* b, int k) { return b[192 + k]; }
    static __host__ __device__ int low(const uint8_t* b, int k) { return b[k]; }
};
struct Q4 {        // Q4_0; a code is the weight + 8
    static constexpr int TYPE = 2, BYTES = 144, LOW = 4, HALVES = 0;
    static constexpr float HIGH = 4.0f, REST = -6.5f;
    static __host__ __device__ int code(const uint8_t* b, int g, int i) { return (b[18 * g + 2 + (i & 15)] >> (4 * (i >> 4))) & 15; }
    static constexpr int SHIFT = 2;
    static __host__ __device__ int scales(const uint8_t* b, int k) { return b[18 * (k >> 1) + (k & 1)]; }   // (eight halves)
    static __host__ __device__ int low(const uint8_t* b, int k) {   // two bits, as the high ones
        int v = 0;
        for (int j = 0; j < 4; ++j) v |= (code(b, 4 * (k >> 5) + j, k & 31) & 3) << (2 * j);
        return v;
    }
};
template <class F> __host__ __device__ constexpr size_t tile_bytes(int nsb) { return (size_t) ROWS * nsb * F::BYTES; }
// byte k of the high bits' four words
template <class F> __host__ __device__ int high(const uint8_t* b, int k) {
    if constexpr (F::HALVES) return b[128 + k];
    else {
        int v = 0;
        for (int j = 0; j < 4; ++j) v |= (F::code(b, 4 * (k >> 5) + j, k & 31) >> F::SHIFT) << (2 * j);
        return v;
    }
}

// a block a tile, in place
template <class F>
__global__ void __launch_bounds__(256) k_lay(const uint4* src, uint4* dst, int nsb) {
    HEAD_SHARED(raw);
    const int words = (int) (tile_bytes<F>(nsb) / 16);
    const size_t at = (size_t) blockIdx.x * words;
    for (int i = threadIdx.x; i < words; i += blockDim.x) raw[i] = src[at + i];
    __syncthreads();
    const uint8_t* rows = reinterpret_cast<const uint8_t*>(raw);
    const int first = WORDS * nsb * ROWS, halves = F::HALVES ? 4 * nsb : 0;   // (the parts, in words)
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
        uint32_t u[4] = {0, 0, 0, 0};
        for (int k = 0; k < 16; ++k) {
            int v;
            if (i < first) {
                const int w = i / ROWS;
                const uint8_t* b = rows + (size_t) (i % ROWS * nsb + w / WORDS) * F::BYTES;
                v = w % WORDS < 4 ? high<F>(b, 16 * (w % WORDS) + k) : F::scales(b, k);
            } else if (i < first + halves) {
                const int h = i - first;             // (eight rows a word)
                v = rows[(size_t) ((8 * (h % 4) + k / 2) * nsb + h / 4) * F::BYTES + 208 + (k & 1)];
            } else {
                const int l = i - first - halves;    // (the blocks a row after another)
                v = F::low(rows + (size_t) (l / F::LOW) * F::BYTES, 16 * (l % F::LOW) + k);
            }
            u[k >> 2] |= (uint32_t) v << (8 * (k & 3));
        }
        dst[at + i] = {u[0], u[1], u[2], u[3]};
    }
}

__device__ __forceinline__ int dot16(const uint4& a, const uint4& b) {
    return __dp4a((int) a.x, (int) b.x, __dp4a((int) a.y, (int) b.y, __dp4a((int) a.z, (int) b.z, __dp4a((int) a.w, (int) b.w, 0))));
}
__device__ __forceinline__ uint32_t word_of(const uint4& w, int i) { return i < 2 ? (i == 0 ? w.x : w.y) : (i == 2 ? w.z : w.w); }
__device__ __forceinline__ float half_of(const uint4& w, int i) {
    return __half2float(__ushort_as_half((unsigned short) (word_of(w, i >> 1) >> (16 * (i & 1)))));
}
__device__ __forceinline__ int bin_of(float v) {
    const float b = (v + 64.0f) * 8.0f;
    return b >= (float) BINS ? BINS - 1 : b > 0.0f ? (int) b : 0;   // (a NaN: 0)
}
// Q5_K's 6-bit scale and min of group g
__device__ __forceinline__ void scale_min(const uint4& w, int g, int& sc, int& mn) {
    const int sh = 8 * (g & 3);
    if (g < 4) { sc = (int) (w.y >> sh) & 63; mn = (int) (w.z >> sh) & 63; return; }
    sc = (int) ((w.w >> sh) & 15u) | (int) ((w.y >> (sh + 6)) & 3u) << 4;
    mn = (int) ((w.w >> (sh + 4)) & 15u) | (int) ((w.z >> (sh + 6)) & 3u) << 4;
}

// ---- the first pass: a lane a row, a warp a tile
constexpr size_t rough_shared(int nc, int nsb) { return (size_t) nc * (nsb * 16 * 24 + BINS * 2); }
template <class F, int NC>
__global__ void __launch_bounds__(256)
k_rough(const uint4* __restrict__ w, const Q81* __restrict__ x, int nsb, int N, float* __restrict__ y, uint32_t* __restrict__ count) {
    STRATA_PDL_ENTRY();
    HEAD_SHARED(codes);                                               // [NC][G]
    const int G = nsb * 16;                                           // (the sixteens of a row)
    float2* coef = reinterpret_cast<float2*>(codes + NC * G);         // [NC][G]: d, d times the codes' sum
    uint32_t* bins = reinterpret_cast<uint32_t*>(coef + NC * G);      // [NC][BINS], 16 bits a bin
    const int tid = threadIdx.x, lane = tid & 31;
    const uint4 one = {0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u};
    for (int i = tid; i < NC * G; i += 256) {
        const Q81& b = x[i >> 1];
        const int h = 4 * (i & 1);
        const uint4 v = {b.q[h], b.q[h + 1], b.q[h + 2], b.q[h + 3]};
        const float d = __half2float(b.ds.x);
        codes[i] = v;
        coef[i] = {d, d * (float) dot16(one, v)};
    }
    for (int i = tid; i < NC * (BINS / 2); i += 256) bins[i] = 0;
    __syncthreads();
    const int tiles = N / ROWS, hop = gridDim.x * 8, step = (int) (tile_bytes<F>(nsb) / 16);
    for (int t = blockIdx.x * 8 + (tid >> 5); t < tiles; t += hop) {
        const uint4* p = w + (size_t) t * step + lane;
        const __half* halves = reinterpret_cast<const __half*>(w + (size_t) t * step + WORDS * nsb * ROWS) + lane;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        uint4 q[WORDS];
#pragma unroll
        for (int k = 0; k < WORDS; ++k) q[k] = p[k * ROWS];
        for (int b = 0; b < nsb; ++b) {
            uint4 next[WORDS] = {};     // the block after this one, asked for before this one is worked on
            if (b + 1 < nsb)
#pragma unroll
                for (int k = 0; k < WORDS; ++k) next[k] = p[(WORDS * (b + 1) + k) * ROWS];
            const float ds = F::HALVES ? __half2float(halves[b * ROWS]) : 0.0f;
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = 4 * n + j, at = 16 * b + 2 * g, sh = 2 * j;
                    const auto bits = [&](const uint4& v) {
                        return uint4{(v.x >> sh) & 0x03030303u, (v.y >> sh) & 0x03030303u, (v.z >> sh) & 0x03030303u, (v.w >> sh) & 0x03030303u};
                    };
                    const uint4 h0 = bits(q[2 * n]), h1 = bits(q[2 * n + 1]);
                    if constexpr (F::HALVES) {        // (a scale a sixteen)
                        const uint32_t s = word_of(q[4], g >> 1) >> (16 * (g & 1));
                        const float f0 = ds * (float) (int8_t) s, f1 = ds * (float) (int8_t) (s >> 8);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const int i = c * G + at;
                            acc[c] = fmaf(f0 * coef[i].x, F::HIGH * (float) dot16(h0, codes[i]), fmaf(f0 * F::REST, coef[i].y, acc[c]));
                            acc[c] = fmaf(f1 * coef[i + 1].x, F::HIGH * (float) dot16(h1, codes[i + 1]), fmaf(f1 * F::REST, coef[i + 1].y, acc[c]));
                        }
                    } else {
                        float f, rest;
                        if constexpr (F::TYPE == 8 || F::TYPE == 2) { f = half_of(q[4], g); rest = F::REST * f; }
                        else {
                            int sc, mn;
                            scale_min(q[4], g, sc, mn);
                            f = half_of(q[4], 0) * (float) sc;
                            rest = F::REST * f - half_of(q[4], 1) * (float) mn;
                        }
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const int i = c * G + at;
                            acc[c] = fmaf(f * coef[i].x, F::HIGH * (float) (dot16(h0, codes[i]) + dot16(h1, codes[i + 1])),
                                          fmaf(rest, coef[i].y + coef[i + 1].y, acc[c]));
                        }
                    }
                }
#pragma unroll
            for (int k = 0; k < WORDS; ++k) q[k] = next[k];
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            y[(size_t) c * N + t * ROWS + lane] = acc[c];
            const int b = bin_of(acc[c]);
            atomicAdd(&bins[c * (BINS / 2) + (b >> 1)], 1u << (16 * (b & 1)));
        }
    }
    __syncthreads();
    for (int i = tid; i < NC * BINS; i += 256)
        if (const uint32_t n = (bins[i >> 1] >> (16 * (i & 1))) & 0xffffu) atomicAdd(&count[i], n);
}

// ---- the exact score of a row by a warp.  native_mmvq's 128 threads, lane l doing 32 w + l for w = 0 .. 3: what a thread
// reads of a block, and its float operations
struct Low { const uint4 *high, *low; const __half* halves; };   // a row's parts: `high` ROWS words apart
__device__ __forceinline__ uint2 pair_of(const uint4* p, int i) { return reinterpret_cast<const uint2*>(p)[i]; }
template <class F> struct Exact;
template <> struct Exact<Q8> {     // lane l: weights 8 (l % 4) .. + 7 of block b's group l / 4
    static constexpr int A_LANE = 1;   // blocks a warp has at a time
    uint32_t v0, v1;
    float d;
    int g, k;
    __device__ __forceinline__ void load(const Low& r, int b, int lane) {
        g = lane >> 2;
        k = lane & 3;
        const int w = 2 * (g >> 2) + (k >> 1), sh = 2 * (g & 3);
        const uint2 hi = pair_of(r.high + (WORDS * b + w) * ROWS, k & 1);
        const uint2 nib = pair_of(r.low + Q8::LOW * b + 2 * (g >> 1), k), mid = pair_of(r.low + Q8::LOW * b + 8 + w, k & 1);
        const auto all = [&](uint32_t h, uint32_t n, uint32_t m) {
            return (((h >> sh) & 0x03030303u) << 6 | ((m >> sh) & 0x03030303u) << 4 | ((n >> (4 * (g & 1))) & 0x0f0f0f0fu)) ^ 0x80808080u;
        };
        v0 = all(hi.x, nib.x, mid.x);
        v1 = all(hi.y, nib.y, mid.y);
        d = __half2float(reinterpret_cast<const __half*>(r.high + (WORDS * b + 4) * ROWS)[g]);
    }
    __device__ __forceinline__ float add(const uint32_t* q, const float* d8, float acc) const {   // q, d8: block b's
        const int sum = __dp4a((int) v1, (int) q[8 * g + 2 * k + 1], __dp4a((int) v0, (int) q[8 * g + 2 * k], 0));
        return fmaf(d * d8[g], (float) sum, acc);
    }
};
template <> struct Exact<Q6> {     // lane l: weights 4 (l % 8) .. + 3 of two groups
    static constexpr int A_LANE = 1;
    uint32_t v[2];
    int sc[2], g, k;
    float d;
    __device__ __forceinline__ void load(const Low& r, int b, int lane) {
        g = 4 * (lane >> 4) + ((lane >> 3) & 1);
        k = lane & 7;
        const uint32_t vl = reinterpret_cast<const uint32_t*>(r.low + Q6::LOW * b)[lane];
        const uint32_t vh = reinterpret_cast<const uint32_t*>(r.high + (WORDS * b + 2 * (lane >> 4) + (k >> 2)) * ROWS)[k & 3] >> (2 * (g & 3));
        const int8_t* s = reinterpret_cast<const int8_t*>(r.high + (WORDS * b + 4) * ROWS) + 2 * g + (k >> 2);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            v[i] = ((((vl >> (4 * i)) & 0x0f0f0f0fu) | ((vh >> (4 * i)) << 4 & 0x30303030u) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            sc[i] = s[4 * i];
        }
        d = __half2float(r.halves[b * ROWS]);
    }
    __device__ __forceinline__ float add(const uint32_t* q, const float* d8, float acc) const {
        const float a = d8[g] * (float) (__dp4a((int) v[0], (int) q[8 * g + k], 0) * sc[0]);
        return fmaf(d, fmaf(d8[g + 2], (float) (__dp4a((int) v[1], (int) q[8 * (g + 2) + k], 0) * sc[1]), a), acc);
    }
};
template <> struct Exact<Q5> {     // lane l: weights 4 (l % 4) .. + 3 and 16 more of two groups, lanes 16 .. 31 the next block's
    static constexpr int A_LANE = 2;
    uint32_t v[2][2];
    int sc[2], mn[2], g, k;
    float d, m;
    __device__ __forceinline__ void load(const Low& r, int b, int lane) {
        g = 2 * ((lane >> 2) & 3);
        k = lane & 3;
        const uint4* hi = r.high + (WORDS * b + 2 * (g >> 2)) * ROWS;
        const uint4* lo = r.low + Q5::LOW * b;
        const uint4 s = r.high[(WORDS * b + 4) * ROWS];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t a = reinterpret_cast<const uint32_t*>(hi + h * ROWS)[k], two = reinterpret_cast<const uint32_t*>(lo + 2 * (g >> 2) + h)[k],
                           one = reinterpret_cast<const uint32_t*>(lo + 4 + h)[k];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int sh = 2 * ((g & 3) + i);
                v[i][h] = ((a >> sh) & 0x03030303u) << 3 | ((one >> (g + i)) & 0x01010101u) << 2 | ((two >> sh) & 0x03030303u);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) scale_min(s, g + i, sc[i], mn[i]);
        d = half_of(s, 0);
        m = half_of(s, 1);
    }
    __device__ __forceinline__ float add(const uint32_t* q, const float* d8, float acc) const {
        float sd = 0.0f, sm = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u0 = (int) q[8 * (g + i) + k], u1 = (int) q[8 * (g + i) + 4 + k];
            sd = fmaf(d8[g + i], (float) (__dp4a((int) v[i][0], u0, __dp4a((int) v[i][1], u1, 0)) * sc[i]), sd);
            sm = fmaf(d8[g + i], (float) (__dp4a(0x01010101, u0, __dp4a(0x01010101, u1, 0)) * mn[i]), sm);
        }
        return acc + fmaf(d, sd, -(m * sm));
    }
};

template <> struct Exact<Q4> {     // lane l: weights 8 (l % 2) .. + 7 and 16 more of group (l % 16) / 2, lanes 16 .. 31 the next block's
    static constexpr int A_LANE = 2;
    uint32_t v[2][2];
    int g, k;
    float d;
    __device__ __forceinline__ void load(const Low& r, int b, int lane) {
        g = lane >> 1;
        k = lane & 1;
        const int n = 2 * (g >> 2), sh = 2 * (g & 3);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint2 hi = pair_of(r.high + (WORDS * b + n + h) * ROWS, k), lo = pair_of(r.low + Q4::LOW * b + n + h, k);
            v[0][h] = ((hi.x >> sh) & 0x03030303u) << 2 | ((lo.x >> sh) & 0x03030303u);
            v[1][h] = ((hi.y >> sh) & 0x03030303u) << 2 | ((lo.y >> sh) & 0x03030303u);
        }
        d = __half2float(reinterpret_cast<const __half*>(r.high + (WORDS * b + 4) * ROWS)[g]);
    }
    __device__ __forceinline__ float add(const uint32_t* q, const float* d8, float acc) const {   // (d8[.. + past]: the sums)
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i)
            sum = __dp4a((int) v[i][1], (int) q[8 * g + 2 * k + i + 4], __dp4a((int) v[i][0], (int) q[8 * g + 2 * k + i], sum));
        return fmaf(d, fmaf((float) sum, d8[g], -(4.0f * d8[g + past])), acc);
    }
    int past = 0;   // (how far after its d a group's sum is)
};

__device__ __forceinline__ uint32_t sum_up(uint32_t v) {   // lane l: the sum of v over the lanes l .. 31
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t u = __shfl_down_sync(0xffffffffu, v, o);
        if ((threadIdx.x & 31) + o < 32) v += u;
    }
    return v;
}

// The second pass over the first one's y: of each column the words of the bins that `want` of them reach (all of them where
// want is N), and what they share a row with, get their exact score; the others get -inf, or keep the rough one (`keep`)
template <class F> __host__ __device__ constexpr bool sums() { return F::TYPE == 2; }   // (whether it reads the activations' sums)
template <class F> constexpr size_t exact_shared(int nc, int nsb) { return (size_t) nc * nsb * (16 * 16 + (sums<F>() ? 16 : 8) * 4); }
template <class F, int NC>
__global__ void __launch_bounds__(256)
k_exact(const uint4* __restrict__ w, const Q81* __restrict__ x, int nsb, int N, int want, bool keep, float* __restrict__ y, uint32_t* count) {
    STRATA_PDL_ENTRY();
    HEAD_SHARED(codes);                                               // [NC][nsb][8 groups][8 words]
    float* d8 = reinterpret_cast<float*>(codes + NC * nsb * 16);      // [NC][nsb][8], and the sums the same
    __shared__ int from[COLS];
    __shared__ int last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < NC * nsb * 16; i += 256) {
        const Q81& b = x[i >> 1];
        const int h = 4 * (i & 1);
        codes[i] = {b.q[h], b.q[h + 1], b.q[h + 2], b.q[h + 3]};
        if (h == 0) d8[i >> 1] = __half2float(b.ds.x);
        if constexpr (sums<F>()) if (h == 0) d8[(i >> 1) + NC * nsb * 8] = __half2float(b.ds.y);
    }
    if (warp < NC) {   // the highest bin that `want` words reach
        const uint32_t* col = count + warp * BINS;
        uint32_t v = 0;
        for (int k = 0; k < BINS / 32; ++k) v += col[lane * (BINS / 32) + k];
        v = sum_up(v);
        const int g = max(__popc(__ballot_sync(0xffffffffu, v >= (uint32_t) want)) - 1, 0);
        const uint32_t above = __shfl_down_sync(0xffffffffu, v, 1);
        uint32_t all = lane == g && g < 31 ? above : 0u;             // (what the groups above g have, in every lane)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) all += __shfl_xor_sync(0xffffffffu, all, o);
        const uint32_t in = sum_up(col[g * 32 + lane]);
        const int b = g * 32 + max(__popc(__ballot_sync(0xffffffffu, all + in >= (uint32_t) want)) - 1, 0);
        if (lane == 0) from[warp] = want >= N ? 0 : b;
    }
    __syncthreads();
    if (tid == 0) last = atomicAdd(count + COLS * BINS, 1u) + 1u == (uint32_t) gridDim.x;
    __syncthreads();
    if (last) {   // (every block has read them)
        for (int i = tid; i < NC * BINS; i += 256) count[i] = 0;
        if (tid == 0) count[COLS * BINS] = 0;
    }
    const int tiles = N / ROWS, hop = gridDim.x * 8, step = (int) (tile_bytes<F>(nsb) / 16);
    for (int t = blockIdx.x * 8 + warp; t < tiles; t += hop) {
        bool in = false;
#pragma unroll
        for (int c = 0; c < NC; ++c) in = in || bin_of(y[(size_t) c * N + t * ROWS + lane]) >= from[c];
        if (!in && !keep)
#pragma unroll
            for (int c = 0; c < NC; ++c) y[(size_t) c * N + t * ROWS + lane] = -INFINITY;
        const uint4* p = w + (size_t) t * step;
        const uint4* rest = p + WORDS * nsb * ROWS;
        for (uint32_t some = __ballot_sync(0xffffffffu, in); some != 0; some &= some - 1) {
            const int row = __popc((some & (0u - some)) - 1u);
            const Low r = {p + row, rest + (F::HALVES ? 4 * nsb : 0) + row * (F::LOW * nsb), reinterpret_cast<const __half*>(rest) + row};
            float sum[NC][4];        // native_mmvq's four warps
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int k = 0; k < 4; ++k) sum[c][k] = 0.0f;
            for (int b0 = 0; b0 < nsb; b0 += 4 * Exact<F>::A_LANE)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int b = b0 + k * Exact<F>::A_LANE + (Exact<F>::A_LANE == 2 ? lane >> 4 : 0);
                    if (b >= nsb) continue;
                    Exact<F> e;
                    if constexpr (sums<F>()) e.past = NC * nsb * 8;
                    e.load(r, b, Exact<F>::A_LANE == 2 ? lane & 15 : lane);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        sum[c][k] = e.add(reinterpret_cast<const uint32_t*>(codes + (c * nsb + b) * 16), d8 + (c * nsb + b) * 8, sum[c][k]);
                }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float v = ((sum[c][0] + sum[c][1]) + sum[c][2]) + sum[c][3];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) y[(size_t) c * N + t * ROWS + row] = v;
            }
        }
    }
}

// Row *tok of a Q8_0 matrix laid out so, times sc (k_embed_q8_0's)
__global__ void k_embed(const uint4* __restrict__ w, int nsb, const int* __restrict__ tok, int n, float sc, float* __restrict__ out) {
    const int row = *tok % ROWS;
    const uint4* p = w + (size_t) (*tok / ROWS) * (tile_bytes<Q8>(nsb) / 16);
    const uint8_t* low = reinterpret_cast<const uint8_t*>(p + WORDS * nsb * ROWS + row * (Q8::LOW * nsb));
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int b = i / 256, g = i / 32 % 8, o = i % 32, k = 32 * (g >> 2) + o, sh = 2 * (g & 3);
        const auto at = [&](int word) { return reinterpret_cast<const uint8_t*>(p + (WORDS * b + word) * ROWS + row); };
        const int hi = at(k >> 4)[k & 15] >> sh & 3, mid = low[(16 * Q8::LOW) * b + 128 + k] >> sh & 3;
        const int nib = low[(16 * Q8::LOW) * b + 32 * (g >> 1) + o] >> (4 * (g & 1)) & 15;
        const float v = __half2float(reinterpret_cast<const __half*>(at(4))[g]) * (float) ((hi << 6 | mid << 4 | nib) - 128);
        out[i] = v * sc;
    }
}

#if defined(__CUDACC__)
// ---- the launches
template <class K> bool shared_ok(K* kernel, size_t bytes) {   // whether a block of it may have so much shared memory
    const bool ok = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) == cudaSuccess;
    if (!ok) cudaGetLastError();
    return ok;
}
template <class F, int NC = COLS> bool shared_ok(int nsb) {    // ... and of the passes' kernels for up to NC columns
    if constexpr (NC == 0) return true;
    else return shared_ok(k_rough<F, NC>, rough_shared(NC, nsb)) && shared_ok(k_exact<F, NC>, exact_shared<F>(NC, nsb)) && shared_ok<F, NC - 1>(nsb);
}
// The matrix laid out in place; false where the card has not the shared memory for it
template <class F> bool lay(const void* w, int nsb, int tiles, cudaStream_t s) {
    const size_t smem = tile_bytes<F>(nsb);
    if (!shared_ok(k_lay<F>, smem) || !shared_ok<F>(nsb)) return false;
    k_lay<F><<<tiles, 256, smem, s>>>((const uint4*) w, (uint4*) w, nsb);
    return cudaGetLastError() == cudaSuccess;
}
template <class K> dim3 blocks(K* kernel, size_t smem, int N) {   // as many as the card holds at once
    int occ = 0, dev = 0, sms = 1;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, 256, smem) != cudaSuccess) cudaGetLastError();
    return dim3((unsigned) std::min(std::max(occ, 1) * sms, (N / ROWS + 7) / 8));
}
// N scores for each of nc rows of q8_1 blocks (native_quantize_q8_1's); count: COUNTS words, 0 before the first call
template <class F, int NC = COLS>
void logits(const void* w, const void* x, int nsb, int N, int nc, int want, bool keep, float* y, uint32_t* count, cudaStream_t s) {
    if constexpr (NC > 1)
        if (nc < NC) return logits<F, NC - 1>(w, x, nsb, N, nc, want, keep, y, count, s);
    const size_t a = rough_shared(NC, nsb), b = exact_shared<F>(NC, nsb);
    strata::kernels::pdl::launch(k_rough<F, NC>, blocks(k_rough<F, NC>, a, N), dim3(256), a, s, (const uint4*) w, (const Q81*) x, nsb, N, y, count);
    strata::kernels::pdl::launch(k_exact<F, NC>, blocks(k_exact<F, NC>, b, N), dim3(256), b, s, (const uint4*) w, (const Q81*) x, nsb, N, want, keep, y,
                                 count);
}
#endif

}  // namespace g4hd
