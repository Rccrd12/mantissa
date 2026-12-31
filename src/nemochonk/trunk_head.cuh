// trunk_head.cuh - the vocabulary's matrix (Q6_K or Q5_K) read in two passes (launched by trunk_kernels.cu, see trunk_head
// there).
//
// It is the largest matrix of a token, 661 MB in Q6_K for 262,144 words of which the sampler looks at 64.  A first pass reads
// the two high bits of each weight and the scales, 82 bytes of a block's 210 (Q5_K: 80 of 176), and scores every word roughly,
// the low bits taken as their mean.  The best `want` of a row get their score from all of the bits, the same float operations
// as k_trunk with TrunkQ6Laid or TrunkQ45<true>, so the same bits; the others get -inf.  The idea is this repository's own, from
// Qwen4's head; mantissa-nemochonk --score-from says what the first pass misses of a text's best words.
//
// tests/nemochonk_trunk_kernels_test.cpp runs the kernels on the CPU.
#pragma once

#include "trunk_kernels.cuh"

namespace nemo {

// The matrix laid out for it, HEAD_ROWS rows of nsb blocks (a tile) at a time.  First what the first pass reads, a word (16
// bytes) of every row side by side: of each block four words with the two high bits (byte k of word 2 n + h: of the weights
// 16 h + k in the groups 4 n .. 4 n + 3 of 32) and one of scales, then what else a row has.  Then the rows' low bits, a row after
// another
constexpr int HEAD_ROWS = 32, HEAD_BLOCK = 5;
struct HeadQ6 {
    using T = TrunkQ6Laid;
    static constexpr int TYPE = 14, BYTES = 210, LOW = 8;                                   // (LOW: words of a block's low bits)
    static constexpr float HIGH = 16.0f, REST = -24.5f;                                     // a weight: 16 high + low - 32, low as 7.5
    static __host__ __device__ constexpr int more(int nsb) { return (nsb + 7) / 8; }        // the halves, eight a word
    static void lay(const uint8_t* p, uint8_t* high, uint8_t* low) {                        // a block's words
        std::memcpy(high, p + 128, 80);
        std::memcpy(low, p, 128);
    }
    static void lay_more(const uint8_t* p, int b, uint8_t* more) { std::memcpy(more + (b % 8) * 2, p + 208, 2); }
    static __device__ __forceinline__ float half_of(const uint4* more, int b) {
        const uint4& h = more[b >> 3];
        const uint32_t w = (b & 4) ? ((b & 2) ? h.w : h.z) : ((b & 2) ? h.y : h.x);
        return (b & 1) ? half_hi(w) : half_lo(w);
    }
    // the scale of the weights 16 h .. 16 h + 15 of group g, and what their sum counts besides (nothing)
    static __device__ __forceinline__ float scale(const uint4& w, float ds, int g, int h, float& less) {
        less = 0.0f;
        return ds * scale8(g < 4 ? (g < 2 ? w.x : w.y) : (g < 6 ? w.z : w.w), 16 * (g & 1) + 8 * h);
    }
    // what lane `lane` reads in T's step s of a row: at(k) is the row's word k of the first pass, low its low bits
    template <int NSB, class At> static __device__ __forceinline__ bool load(const At& at, const uint8_t* low, int s, int lane, T::Raw& r) {
        const int b = s * 8 + (lane >> 2), n = (lane >> 1) & 1, hf = lane & 1;
        if (b >= NSB) return false;
        r.a = ldw16(low + (LOW * b + 4 * n + hf) * 16);
        r.b = ldw16(low + (LOW * b + 4 * n + hf + 2) * 16);
        r.h = ldw16(at(HEAD_BLOCK * b + 2 * n + hf));
        r.sc = ldw8(at(HEAD_BLOCK * b + 4) + 8 * n);
        r.d = ldw2(at(HEAD_BLOCK * NSB + (b >> 3)) + 2 * (b & 7));
        return true;
    }
};
// (Q5_K's low bits: four words with two bits of each weight, as the high ones, then the third, byte k of word h having the
// weights' 16 h + k of the eight groups)
struct HeadQ5 {
    using T = TrunkQ45<true>;
    static constexpr int TYPE = 13, BYTES = 176, LOW = 6;
    static constexpr float HIGH = 8.0f, REST = 3.5f;                                        // 8 high + low, low as 3.5
    static __host__ __device__ constexpr int more(int) { return 0; }
    static void lay(const uint8_t* p, uint8_t* high, uint8_t* low) {
        std::memset(high, 0, 64);
        std::memcpy(high + 64, p, 16);
        std::memset(low, 0, 96);
        for (int g = 0; g < 8; ++g)
            for (int i = 0; i < 32; ++i) {
                const int code = (p[48 + 32 * (g >> 1) + i] >> (4 * (g & 1)) & 15) | (p[16 + i] >> g & 1) << 4;
                const int at = 16 * (2 * (g >> 2) + (i >> 4)) + (i & 15), sh = 2 * (g & 3);
                high[at] |= (uint8_t) ((code >> 3) << sh);
                low[at] |= (uint8_t) ((code & 3) << sh);
                low[64 + i] |= (uint8_t) ((code >> 2 & 1) << g);
            }
    }
    static void lay_more(const uint8_t*, int, uint8_t*) {}
    static __device__ __forceinline__ float half_of(const uint4*, int) { return 0.0f; }
    static __device__ __forceinline__ float scale(const uint4& w, float, int g, int, float& less) {
        const int sh = 8 * (g & 3);
        const uint32_t sc = g < 4 ? (w.y >> sh) & 63u : ((w.w >> sh) & 15u) | ((w.y >> (sh + 6)) & 3u) << 4;
        const uint32_t mn = g < 4 ? (w.z >> sh) & 63u : ((w.w >> (sh + 4)) & 15u) | ((w.z >> (sh + 6)) & 3u) << 4;
        less = half_hi(w.x) * (float) mn;
        return half_lo(w.x) * (float) sc;
    }
    template <int NSB, class At> static __device__ __forceinline__ bool load(const At& at, const uint8_t* low, int s, int lane, T::Raw& r) {
        const int b = s * 4 + (lane >> 3), g = lane & 3, hf = (lane >> 2) & 1, w = 2 * (g >> 1) + hf;   // (the groups 2 g and 2 g + 1)
        if (b >= NSB) return false;
        r.hd = ldw16(at(HEAD_BLOCK * b + 4));
        const uint4 h = ldw16(at(HEAD_BLOCK * b + w)), two = ldw16(low + (LOW * b + w) * 16), one = ldw16(low + (LOW * b + 4 + hf) * 16);
        const auto back = [&](uint32_t hw, uint32_t tw, uint32_t ow, uint32_t& hi, uint32_t& lo) {   // to the file's bits
            hw >>= 4 * (g & 1);
            tw >>= 4 * (g & 1);
            ow >>= 2 * g;
            hi = (((hw >> 1) & 0x01010101u) | ((hw >> 2) & 0x02020202u)) << (2 * g);
            lo = (tw & 0x03030303u) | (ow & 0x01010101u) << 2 | (hw & 0x01010101u) << 3 |
                 (tw & 0x0C0C0C0Cu) << 2 | (ow & 0x02020202u) << 5 | (hw & 0x04040404u) << 5;
        };
        back(h.x, two.x, one.x, r.hi.x, r.lo.x);
        back(h.y, two.y, one.y, r.hi.y, r.lo.y);
        back(h.z, two.z, one.z, r.hi.z, r.lo.z);
        back(h.w, two.w, one.w, r.hi.w, r.lo.w);
        return true;
    }
};
template <class F> __host__ __device__ constexpr int head_first(int nsb) { return HEAD_BLOCK * nsb + F::more(nsb); }                   // words of a row
template <class F> __host__ __device__ constexpr size_t head_tile(int nsb) { return (size_t) HEAD_ROWS * (head_first<F>(nsb) + F::LOW * nsb); }   // and of a tile
// tile t of the matrix at src, in the file's order (or its row r the file's words[r]), to its place in dst
template <class F> static void lay_head_tile(const uint8_t* src, int nsb, size_t t, uint8_t* dst, const int* words = nullptr) {
    uint8_t* o = dst + t * head_tile<F>(nsb) * 16;
    uint8_t high[HEAD_BLOCK * 16], more[64];
    for (int r = 0; r < HEAD_ROWS; ++r) {
        const auto put = [&](int k, const uint8_t* w) { std::memcpy(o + ((size_t) k * HEAD_ROWS + r) * 16, w, 16); };
        std::memset(more, 0, sizeof more);
        const size_t from = t * HEAD_ROWS + r;
        const uint8_t* p = src + (words ? (size_t) words[from] : from) * nsb * F::BYTES;
        for (int b = 0; b < nsb; ++b, p += F::BYTES) {
            F::lay(p, high, o + ((size_t) head_first<F>(nsb) * HEAD_ROWS + (size_t) (r * nsb + b) * F::LOW) * 16);
            for (int k = 0; k < HEAD_BLOCK; ++k) put(HEAD_BLOCK * b + k, high + 16 * k);
            F::lay_more(p, b, more + b / 8 * 16);
        }
        for (int k = 0; k < F::more(nsb); ++k) put(HEAD_BLOCK * nsb + k, more + 16 * k);
    }
}

// a row's scores from the matrix's order to the vocabulary's
__global__ void k_head_words(const float* __restrict__ from, const int* __restrict__ words, float* __restrict__ to, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) to[(size_t) blockIdx.y * n + words[i]] = from[(size_t) blockIdx.y * n + i];
}

constexpr int HEAD_BINS = 1024;                  // a score's bin: eight a unit, from -64 on
constexpr int HEAD_COUNTS = TRUNK_ROWS * HEAD_BINS + 1;   // the counts the passes share, and the blocks done with them; 0 between two calls
__device__ __forceinline__ int head_bin(float v) {
    const float b = (v + 64.0f) * 8.0f;
    return b >= (float) HEAD_BINS ? HEAD_BINS - 1 : b > 0.0f ? (int) b : 0;   // (a NaN: 0)
}
__host__ __device__ constexpr size_t head_shared(int NC, int K) { return (size_t) NC * (K / 16 * 24 + HEAD_BINS * 2); }

// The first pass: a lane a row, a warp a tile.  Sixteen weights that share a scale are scale * d * (HIGH dot(high, x) + REST sum(x))
template <class F, int NC, int NSB>
__global__ void __launch_bounds__(256) k_head_rough(const TrunkX x, const uint8_t* raw, int N, float* y, uint32_t* count) {
    constexpr int G = NSB * 16;                  // (the sixteens of a row)
    TRUNK_SHARED(codes);                         // [NC][G]
    float2* coef = reinterpret_cast<float2*>(codes + NC * G);
    uint32_t* bins = reinterpret_cast<uint32_t*>(coef + NC * G);   // 16 bits a bin
    const int tid = threadIdx.x, lane = tid & 31;
#pragma unroll 1
    for (int i = tid; i < NC * HEAD_BINS / 2; i += 256) bins[i] = 0;
    if (const int t = blockIdx.x * 8 + (tid >> 5); x.early && t < N / HEAD_ROWS)   // (three of a tile's twelve blocks)
        ahead(raw + (size_t) t * head_tile<F>(NSB) * 16, 3 * HEAD_BLOCK * HEAD_ROWS * 16, lane, 32);
    pdl_enter();
#pragma unroll 1
    for (int i = tid; i < NC * G; i += 256) {
        const int4 v = reinterpret_cast<const int4*>(x.q)[i];
        const float d = x.s[i >> 1].x;
        constexpr int ONE = 0x01010101;
        codes[i] = {(uint32_t) v.x, (uint32_t) v.y, (uint32_t) v.z, (uint32_t) v.w};
        coef[i] = {d, d * (float) __dp4a(v.x, ONE, __dp4a(v.y, ONE, __dp4a(v.z, ONE, __dp4a(v.w, ONE, 0))))};
    }
    __syncthreads();
    const int tiles = N / HEAD_ROWS, hop = gridDim.x * 8;
#pragma unroll 1
    for (int t = blockIdx.x * 8 + (tid >> 5); t < tiles; t += hop) {
        const uint8_t* p = raw + ((size_t) t * head_tile<F>(NSB) + lane) * 16;
        const auto word = [&](int k) { return ldw16(p + (size_t) k * (HEAD_ROWS * 16)); };
        uint4 more[F::more(NSB) + 1], w[HEAD_BLOCK];
#pragma unroll
        for (int k = 0; k < F::more(NSB); ++k) more[k] = word(HEAD_BLOCK * NSB + k);
#pragma unroll
        for (int k = 0; k < HEAD_BLOCK; ++k) w[k] = word(k);
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NSB; ++b) {
            uint4 next[HEAD_BLOCK] = {};   // (asked for before this block is worked on)
            if (b + 1 < NSB)
#pragma unroll
                for (int k = 0; k < HEAD_BLOCK; ++k) next[k] = word(HEAD_BLOCK * (b + 1) + k);
            const float ds = F::half_of(more, b);
#pragma unroll
            for (int k = 0; k < 4; ++k) {        // (the weights 0-15 or 16-31 of four groups of 32)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int g = 16 * b + 8 * (k >> 1) + 2 * j + (k & 1);
                    float less;
                    const float f = F::scale(w[4], ds, 4 * (k >> 1) + j, k & 1, less), fh = F::HIGH * f, fs = F::REST * f - less;
                    const uint4 h = {(w[k].x >> (2 * j)) & 0x03030303u, (w[k].y >> (2 * j)) & 0x03030303u,
                                     (w[k].z >> (2 * j)) & 0x03030303u, (w[k].w >> (2 * j)) & 0x03030303u};
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const uint4 v = codes[c * G + g];
                        const float2 a = coef[c * G + g];
                        acc[c] = fmaf(fh * a.x, dot16(h, {(int) v.x, (int) v.y, (int) v.z, (int) v.w}), fmaf(fs, a.y, acc[c]));
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < HEAD_BLOCK; ++k) w[k] = next[k];
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            y[(size_t) c * N + t * HEAD_ROWS + lane] = acc[c];
            const int b = head_bin(acc[c]);
            atomicAdd(&bins[c * (HEAD_BINS / 2) + (b >> 1)], 1u << (16 * (b & 1)));
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int i = tid; i < NC * HEAD_BINS; i += 256)
        if (const uint32_t n = (bins[i >> 1] >> (16 * (i & 1))) & 0xFFFFu) atomicAdd(&count[i], n);
}

// lane l: the sum of v over the lanes l .. 31
__device__ __forceinline__ uint32_t sum_up(uint32_t v) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t u = __shfl_down_sync(0xffffffffu, v, o);
        if ((threadIdx.x & 31) + o < 32) v += u;
    }
    return v;
}

// The second pass over the first one's y: a warp a tile again, then a row of it at a time
template <class F, int NC, int NSB>
__global__ void __launch_bounds__(256) k_head_exact(const TrunkX x, const uint8_t* raw, int N, int want, float* y, uint32_t* count) {
    pdl_wait();   // (and no trigger: the counts are the next call's too)
    __shared__ int from[TRUNK_ROWS];
    __shared__ int last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (warp < NC) {   // the highest bin that `want` words reach
        const uint32_t* col = count + warp * HEAD_BINS;
        uint32_t v = 0;
#pragma unroll 4
        for (int k = 0; k < HEAD_BINS / 32; ++k) v += col[lane * (HEAD_BINS / 32) + k];
        v = sum_up(v);
        const int g = max(__popc(__ballot_sync(0xffffffffu, v >= (uint32_t) want)) - 1, 0);
        const uint32_t above = __shfl_down_sync(0xffffffffu, v, 1);
        uint32_t all = 0;                        // (what the groups above g have, in every lane)
        if (lane == g && g < 31) all = above;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) all += __shfl_xor_sync(0xffffffffu, all, o);
        const uint32_t in = sum_up(col[g * 32 + lane]);
        const int b = g * 32 + max(__popc(__ballot_sync(0xffffffffu, all + in >= (uint32_t) want)) - 1, 0);
        if (lane == 0) from[warp] = want >= N ? 0 : b;
    }
    __syncthreads();
    if (tid == 0) last = atomicAdd(count + TRUNK_ROWS * HEAD_BINS, 1u) + 1u == (uint32_t) gridDim.x;
    __syncthreads();
    if (last) {   // (every block has read them)
#pragma unroll 1
        for (int i = tid; i < NC * HEAD_BINS; i += 256) count[i] = 0;
        if (tid == 0) count[TRUNK_ROWS * HEAD_BINS] = 0;
    }
    using T = typename F::T;
    const int tiles = N / HEAD_ROWS, hop = gridDim.x * 8;
#pragma unroll 1
    for (int t = blockIdx.x * 8 + warp; t < tiles; t += hop) {
        uint32_t keep[NC], some = 0;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float* o = y + (size_t) c * N + t * HEAD_ROWS + lane;
            const bool k = head_bin(*o) >= from[c];
            if (!k) *o = -INFINITY;
            keep[c] = __ballot_sync(0xffffffffu, k);
            some |= keep[c];
        }
        const uint8_t* p = raw + (size_t) t * head_tile<F>(NSB) * 16;
#pragma unroll 1
        for (; some != 0; some &= some - 1) {
            const int row = __popc((some & (0u - some)) - 1u);
            float acc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
            const uint8_t* low = p + ((size_t) head_first<F>(NSB) * HEAD_ROWS + (size_t) row * (F::LOW * NSB)) * 16;
            const auto at = [&](int k) { return p + ((size_t) k * HEAD_ROWS + row) * 16; };
#pragma unroll
            for (int s = 0; s < (NSB * 256 + T::CH - 1) / T::CH; ++s) {
                typename T::Raw r;
                if (!F::template load<NSB>(at, low, s, lane, r)) break;
                typename T::Dec d;
                T::decode(r, lane, d);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    typename T::Xv v;
                    T::loadx(x, c, s, lane, v);
                    acc[c] = T::dot(d, v, acc[c]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float v = acc[c];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0 && (keep[c] >> row & 1u)) y[(size_t) c * N + t * HEAD_ROWS + row] = v;
            }
        }
    }
}

}  // namespace nemo
