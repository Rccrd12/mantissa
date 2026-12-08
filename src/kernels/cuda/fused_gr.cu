// src/kernels/cuda/fused_gr.cu - see include/strata/kernels/fused_gr.hpp.
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace strata::kernels {
namespace {

// The widths are template parameters <N, LR> (n_embd, hc_lr): <2560, 320> for Qwen3.8-Flash-Next, <2048, 256> for
// Qwen4 35B-A3B.  `fused_gr_supported` lists the instances; the constants below derive from them per kernel.
constexpr int HC = 4;           // streams
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int UP_COLS = 32;                      // columns d per `up` block (x 4 streams = 128 rows)
template <int N> constexpr int D_OF = N * HC;    // 10240 at N = 2560
template <int LR> constexpr int DOWN_BLOCKS_OF = LR / WARPS;   // 40 blocks of 8 rows at LR = 320; one more for the inject rows
// hc_lr rows are read as uint4 chunks of 8 by one warp: one chunk per lane, plus a second set for LR > 256
template <int LR> constexpr bool LR_OK = LR % 8 == 0 && LR >= 256 && LR <= 512 && LR % WARPS == 0;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// 8 bf16 packed in a uint4 against 8 floats.
__device__ __forceinline__ float dot8(const uint4 w, const float* x) {
    float acc = 0.0f;
    const uint32_t v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc = fmaf(__uint_as_float(v[j] << 16), x[2 * j], acc);
        acc = fmaf(__uint_as_float(v[j] & 0xffff0000u), x[2 * j + 1], acc);
    }
    return acc;
}

// ---- the weight forms.  Every kernel reads a weight row as CHUNKS of 8 consecutive elements (chunk j holds
// elements 8j..8j+7), one chunk per lane per step, and only the chunk's load and its dot change with the form:
//   WBf16 - 8 bf16 in one uint4 (the pack's BF16 tensors, and the --compat-bf16 conversion of a quantized file)
//   WQ8   - the GGUF's own Q8_0 blocks (34 bytes: an fp16 scale, then 32 int8), served by NativeDense under
//           MANTISSA_HC_NATIVE=1.  A block holds chunks 4b..4b+3; the block size is not a multiple of 4 bytes,
//           so the codes are read as 16-bit halves.  A warp's 32 chunks are 8 whole consecutive blocks
//           (272 contiguous bytes), so the loads stay coalesced.  The values are the file's exactly, 1.06 bytes
//           per weight instead of 2, and no BF16 rounding of a dequantized Q8_0 value in between.
// The order of the sums is the same for both (one chunk at a time, lanes in the same order), so the multi-token
// kernels stay bitwise equal to the single-token ones for either form.
struct WBf16 {
    using C = uint4;
    __host__ __device__ static constexpr int row_u16(int n) { return n; }
    __device__ __forceinline__ static C load(const uint16_t* row, int j) {
        return __ldg(reinterpret_cast<const uint4*>(row) + j);
    }
    __device__ __forceinline__ static float dot(const C& w, const float* x) { return dot8(w, x); }
    __device__ __forceinline__ static C zero() { return make_uint4(0, 0, 0, 0); }
    // the chunk's 8 values as floats, once for all the tokens of a window (see `F`)
    __device__ __forceinline__ static void expand(const C& w, float* f) {
        const uint32_t v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            f[2 * j] = __uint_as_float(v[j] << 16);
            f[2 * j + 1] = __uint_as_float(v[j] & 0xffff0000u);
        }
    }
    __device__ __forceinline__ static float scale(const C&) { return 1.0f; }
    static constexpr bool kScaled = false;
};
struct WQ8 {
    struct C { float d; uint32_t a, b; };
    __host__ __device__ static constexpr int row_u16(int n) { return n / 32 * 17; }   // 34 bytes per 32 weights
    __device__ __forceinline__ static C load(const uint16_t* row, int j) {
        const uint16_t* blk = row + (j >> 2) * 17;
        const uint16_t* q = blk + 1 + (j & 3) * 4;
        C c;
        c.d = __half2float(__ushort_as_half(__ldg(blk)));
        c.a = (uint32_t) __ldg(q) | ((uint32_t) __ldg(q + 1) << 16);
        c.b = (uint32_t) __ldg(q + 2) | ((uint32_t) __ldg(q + 3) << 16);
        return c;
    }
    // The 8 codes as floats, exactly: the code's byte with its sign bit flipped (0..255, the code + 128) goes in
    // the low byte of 2^23's bits, and 2^23 + 128 taken off leaves the code.  A byte permute and an add, full rate,
    // where (float) (int8_t) is an I2F at a quarter of it - and the same value, so the same sums.
    __device__ __forceinline__ static void expand(const C& w, float* f) {
        const uint32_t a = w.a ^ 0x80808080u, b = w.b ^ 0x80808080u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            f[k] = __uint_as_float(__byte_perm(a, 0x4B00u, 0x5440u | k)) - 8388736.0f;
            f[4 + k] = __uint_as_float(__byte_perm(b, 0x4B00u, 0x5440u | k)) - 8388736.0f;
        }
    }
    __device__ __forceinline__ static float scale(const C& w) { return w.d; }
    static constexpr bool kScaled = true;
    __device__ __forceinline__ static float dot(const C& w, const float* x) {
        float f[8];
        expand(w, f);
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc = fmaf(f[k], x[k], acc);
        return acc * w.d;
    }
    __device__ __forceinline__ static C zero() { return C{0.0f, 0u, 0u}; }
};

// A chunk expanded once and dotted with each token's 8 values: the dot of `P::dot` step for step (the fmas in the
// element order, then the scale), so the same bits.  The token's 8 values are two float4s, `lo4` (elements 0..3) and
// `hi4` (4..7): the multi-token kernels keep them in two halves of shared memory, so a warp's 32 float4 loads are
// 512 consecutive bytes (one chunk of 8 floats a lane, 32 bytes apart, is a 2-way bank conflict on each load).
template <class P>
__device__ __forceinline__ float dot_f(const float* f, float sc, const float4 lo4, const float4 hi4) {
    float acc = 0.0f;
    acc = fmaf(f[0], lo4.x, acc); acc = fmaf(f[1], lo4.y, acc); acc = fmaf(f[2], lo4.z, acc); acc = fmaf(f[3], lo4.w, acc);
    acc = fmaf(f[4], hi4.x, acc); acc = fmaf(f[5], hi4.y, acc); acc = fmaf(f[6], hi4.z, acc); acc = fmaf(f[7], hi4.w, acc);
    return P::kScaled ? acc * sc : acc;
}

template <int N, int LR, class P>
__global__ void __launch_bounds__(THREADS) gr_down_kernel(FusedGrArgs a) {
    STRATA_PDL_ENTRY();
    constexpr int D = D_OF<N>;
    constexpr int DOWN_BLOCKS = DOWN_BLOCKS_OF<LR>;
    __shared__ __align__(16) float xn[D];
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    // 1. R' * w_norm into shared memory, and the per-stream sums of squares of R'.
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        if (blockIdx.x == 0) a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
    __syncthreads();
    // 2. one warp per output row: 10240 bf16 = 1280 chunks of 8, 40 per lane.
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    if (inject_block && (a.w_inject == nullptr || warp >= HC)) return;
    const uint16_t* wrow = (inject_block ? a.w_inject : a.w_down) + (size_t) row * P::row_u16(D);
    float acc = 0.0f;
#pragma unroll 4
    for (int j = lane; j < D / 8; j += 32) acc += P::dot(P::load(wrow, j), xn + j * 8);
    acc = warp_sum(acc);
    if (lane != 0) return;
    if (inject_block) {
        a.inject_out[row] = acc;
    } else {
        const float x = acc / (float) HC;
        a.lo[row] = x / (1.0f + __expf(-x));
    }
}

template <int N, int LR, class P>
__global__ void __launch_bounds__(THREADS) gr_up_kernel(FusedGrArgs a) {
    STRATA_PDL_ENTRY();
    __shared__ __align__(16) float lo[LR];
    __shared__ float g[HC][UP_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP_COLS;
    for (int k = t; k < LR; k += THREADS) lo[k] = a.lo[k];
    __syncthreads();
    // 128 rows (4 streams x 32 columns), 16 per warp: 320 bf16 = 40 chunks of 8.
    for (int r = warp; r < HC * UP_COLS; r += WARPS) {
        const int c = r / UP_COLS, dd = r - c * UP_COLS, i = c * N + d0 + dd;
        const uint16_t* wr = a.w_up + (size_t) i * P::row_u16(LR);
        float acc = P::dot(P::load(wr, lane), lo + lane * 8);
        if (lane < LR / 8 - 32) acc += P::dot(P::load(wr, 32 + lane), lo + (32 + lane) * 8);
        acc = warp_sum(acc);
        if (lane == 0) {
            float rv = a.R[i];
            if (a.apply) {
                rv = fmaf(a.bo_prev[d0 + dd], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                a.R_out[i] = rv;                       // this block owns column d0+dd of every stream
            }
            const float x = rv * a.w_norm[i] * a.rs[c];
            g[c][dd] = x * sigmoidf_(acc);
        }
    }
    __syncthreads();
    if (t < UP_COLS) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[c][t];
        a.mixed[d0 + t] = s / (float) HC;
    }
}

// ================================ plan v0.3 P6: T tokens, one weight read ================================
struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
    float* xn;
    int T;
};

// Step 1 of `gr_down_kernel`, one block per token, same threads and reduction order: rs[t] and xn[t] to global.
template <int N>
__global__ void __launch_bounds__(THREADS) gr_norm_multi_kernel(GrMulti m) {
    STRATA_PDL_ENTRY();
    constexpr int D = D_OF<N>;
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
}

// gr_norm_multi_kernel with a block per (token, stream): where N is a multiple of THREADS * 4, thread t's float4s of
// stream c are exactly the ones it added into ss[c] there, in the same order, and the block's warp and part sums are
// the same steps - so the same rs and xn bits, from 4 times the blocks (a window's T blocks left most SMs idle).
template <int N>
__global__ void __launch_bounds__(THREADS) gr_norm_split_kernel(GrMulti m) {
    STRATA_PDL_ENTRY();
    static_assert(N % (THREADS * 4) == 0, "gr_norm_split_kernel: a stream is whole steps of the block");
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    const int tok = blockIdx.x / HC, c = blockIdx.x % HC;
    const FusedGrArgs& a = m.a[tok];
    float* xn = m.xn + (size_t) tok * D_OF<N>;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss = 0.0f;
    for (int i = c * N + t * 4; i < (c + 1) * N; i += THREADS * 4) {
        const int d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        ss += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int w = 0; w < WARPS; ++w) sum += part[w];
        s_rs = rsqrtf(sum / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    __syncthreads();
    for (int i = c * N + t; i < (c + 1) * N; i += THREADS) xn[i] *= s_rs;
}

// MANTISSA_HC_NORM_SPLIT=0: the norm a block per token again (A/B runs)
inline bool norm_split() {
    static const bool on = [] { const char* e = std::getenv("MANTISSA_HC_NORM_SPLIT"); return !(e && e[0] == '0'); }();
    return on;
}

template <int N> constexpr int TILE_OF = N;       // xn floats per token staged at a time: 320 chunks of 8, 10 per lane at 2560
// the tile must divide D = 4 N and hold whole uint4 chunks for every lane (TQ = TILE / 8 / 32 per lane)
template <int N> constexpr bool TILE_OK = D_OF<N> % TILE_OF<N> == 0 && TILE_OF<N> % 256 == 0;

// Step 2 of `gr_down_kernel` for T tokens.  One warp per row (so each lane accumulates the same chunks in the
// same order as the single-token kernel); per tile the lane's 10 weight chunks are loaded BEFORE the activation
// tile is staged, so the DRAM and L2 traffic are in flight together.
template <int N, int LR, class P>
__global__ void __launch_bounds__(THREADS) gr_down_multi_kernel(GrMulti m) {
    STRATA_PDL_ENTRY();
    constexpr int D = D_OF<N>;
    constexpr int DOWN_BLOCKS = DOWN_BLOCKS_OF<LR>;
    constexpr int TILE = TILE_OF<N>;
    constexpr int TQ = TILE / 8 / 32;      // uint4 weight chunks per lane per tile
    static_assert(TILE_OK<N>, "fused_gr: the tile must divide 4 * n_embd");
    extern __shared__ __align__(16) float tile[];   // [T][TILE]
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * P::row_u16(D);
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
    for (int base = 0; base < D; base += TILE) {
        typename P::C wv[TQ];
        if (active) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) wv[q] = P::load(wrow, base / 8 + lane + 32 * q);
        }
        __syncthreads();                                   // the previous tile is consumed
        const float4* src4 = reinterpret_cast<const float4*>(m.xn);
        float4* tile4 = reinterpret_cast<float4*>(tile);
        for (int i = t; i < T * (TILE / 4); i += THREADS) {
            const int k = i / (TILE / 4), off = i - k * (TILE / 4);
            tile4[i] = src4[((size_t) k * D + base) / 4 + off];
        }
        __syncthreads();
        if (!active) continue;
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < kFusedGrMaxT; ++k)
                if (k < T) acc[k] += P::dot(wv[q], tile + k * TILE + j * 8);
        }
    }
    if (!active) return;
    float s[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

// gr_down_multi_kernel with the activation tiles double-buffered: 1024 floats a token per tile, the next tile copied
// in (cp.async, sm_80+) while this one is used.  A lane's chunks come in the same order (lane + 32 q over the whole
// row, the tiles only cut it in other places), so the same sums bit for bit; the same 8 KB of shared memory a token.
constexpr int DB_TILE = 1024;
__device__ __forceinline__ void cp16(float* dst, const float* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
#else
    *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
#endif
}
__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_wait_1() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}

// TT > 0: the kernel built for a window of exactly TT tokens (m.T == TT), so every `k < T` test is settled when it is
// compiled and the T dots of a chunk are straight-line code the scheduler can interleave; with the test left to the
// run, each token's dot sat behind its own branch and ran after the one before (the fixed-latency stalls Nsight
// Compute showed).  TT = 0: T from m.T (MANTISSA_HC_STATIC_T=0).  The same sums either way.
template <int N, int LR, class P, int TT>
__global__ void __launch_bounds__(THREADS) gr_down_db_kernel(GrMulti m) {
    STRATA_PDL_ENTRY();
    constexpr int D = D_OF<N>;
    constexpr int DOWN_BLOCKS = DOWN_BLOCKS_OF<LR>;
    constexpr int TQ = DB_TILE / 8 / 32;   // uint4 weight chunks per lane per tile
    constexpr int NTILE = D / DB_TILE;
    static_assert(D % DB_TILE == 0, "fused_gr: the double-buffered tile must divide 4 * n_embd");
    extern __shared__ __align__(16) float tile[];   // [2][T][DB_TILE]
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = TT ? TT : m.T;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * P::row_u16(D);
    auto stage = [&](int it) {
        float* dst = tile + (size_t) (it & 1) * T * DB_TILE;
        const int base = it * DB_TILE;
        for (int i = t; i < T * (DB_TILE / 4); i += THREADS) {
            const int k = i / (DB_TILE / 4), off = i - k * (DB_TILE / 4);
            // float4 `off` is half (off & 1) of chunk off / 2: halves 0 first, then halves 1 (see `dot_f`)
            cp16(dst + k * DB_TILE + (off & 1) * (DB_TILE / 2) + (off >> 1) * 4, m.xn + (size_t) k * D + base + off * 4);
        }
        cp_commit();
    };
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
    stage(0);
    for (int it = 0; it < NTILE; ++it) {
        typename P::C wv[TQ];
        if (active) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) wv[q] = P::load(wrow, it * DB_TILE / 8 + lane + 32 * q);
        }
        if (it + 1 < NTILE) stage(it + 1);
        else cp_commit();                                  // (an empty group: wait_group 1 then waits for this tile)
        cp_wait_1();
        __syncthreads();                                   // tile it is in for every thread
        const float* cur = tile + (size_t) (it & 1) * T * DB_TILE;
        if (active) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) {
                const int j = lane + 32 * q;     // the chunk within this tile
                float f[8];
                P::expand(wv[q], f);
                const float sc = P::scale(wv[q]);
#pragma unroll
                for (int k = 0; k < kFusedGrMaxT; ++k) {
                    if (k < T) {
                        const float* x = cur + k * DB_TILE;
                        acc[k] += dot_f<P>(f, sc, reinterpret_cast<const float4*>(x)[j],
                                           reinterpret_cast<const float4*>(x + DB_TILE / 2)[j]);
                    }
                }
            }
        }
        __syncthreads();                                   // tile it is consumed before tile it + 2 lands in its buffer
    }
    if (!active) return;
    float s[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

// MANTISSA_HC_PF=1 (screening): gr_down_db_kernel with the NEXT tile's weight chunks loaded before this tile's dots,
// so a warp has two tiles of its row in flight instead of one (33 blocks on the card: the DRAM queue was short).  The
// same chunks in the same order into the same sums, so the same bits.
template <int N, int LR, class P, int TT>
__global__ void __launch_bounds__(THREADS) gr_down_pf_kernel(GrMulti m) {
    STRATA_PDL_ENTRY();
    constexpr int D = D_OF<N>;
    constexpr int DOWN_BLOCKS = DOWN_BLOCKS_OF<LR>;
    constexpr int TQ = DB_TILE / 8 / 32;
    constexpr int NTILE = D / DB_TILE;
    static_assert(D % DB_TILE == 0, "fused_gr: the double-buffered tile must divide 4 * n_embd");
    extern __shared__ __align__(16) float tile[];   // [2][T][DB_TILE]
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = TT ? TT : m.T;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * P::row_u16(D);
    auto stage = [&](int it) {
        float* dst = tile + (size_t) (it & 1) * T * DB_TILE;
        const int base = it * DB_TILE;
        for (int i = t; i < T * (DB_TILE / 4); i += THREADS) {
            const int k = i / (DB_TILE / 4), off = i - k * (DB_TILE / 4);
            cp16(dst + k * DB_TILE + (off & 1) * (DB_TILE / 2) + (off >> 1) * 4, m.xn + (size_t) k * D + base + off * 4);
        }
        cp_commit();
    };
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
    typename P::C cur[TQ], nxt[TQ];
    if (active) {
#pragma unroll
        for (int q = 0; q < TQ; ++q) cur[q] = P::load(wrow, lane + 32 * q);
    }
    stage(0);
    for (int it = 0; it < NTILE; ++it) {
        if (active && it + 1 < NTILE) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) nxt[q] = P::load(wrow, (it + 1) * DB_TILE / 8 + lane + 32 * q);
        }
        if (it + 1 < NTILE) stage(it + 1);
        else cp_commit();
        cp_wait_1();
        __syncthreads();
        const float* buf = tile + (size_t) (it & 1) * T * DB_TILE;
        if (active) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) {
                const int j = lane + 32 * q;
                float f[8];
                P::expand(cur[q], f);
                const float sc = P::scale(cur[q]);
#pragma unroll
                for (int k = 0; k < kFusedGrMaxT; ++k) {
                    if (k < T) {
                        const float* x = buf + k * DB_TILE;
                        acc[k] += dot_f<P>(f, sc, reinterpret_cast<const float4*>(x)[j],
                                           reinterpret_cast<const float4*>(x + DB_TILE / 2)[j]);
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < TQ; ++q) cur[q] = nxt[q];
        }
        __syncthreads();
    }
    if (!active) return;
    float s[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

// MANTISSA_HC_PF=1 (screening): the down and up steps with more of their weights in flight (gr_down_pf_kernel,
// gr_up_pf_kernel); the same bits.  Off by default until it is measured.
inline bool hc_pf() {
    static const bool on = [] { const char* e = std::getenv("MANTISSA_HC_PF"); return e && e[0] == '1'; }();
    return on;
}

// MANTISSA_HC_DOWN_DB=0: the down step's tiles one at a time again (A/B runs)
inline bool down_db() {
    static const bool on = [] { const char* e = std::getenv("MANTISSA_HC_DOWN_DB"); return !(e && e[0] == '0'); }();
    return on;
}

constexpr int UPM_COLS = 16;                      // columns per block (x 4 streams = 64 rows, 8 per warp)
template <int N> constexpr int UPM_BLOCKS_OF = N / UPM_COLS;   // 160 at N = 2560

// `gr_up_kernel` for T tokens: each row of w_up read once; the T dots reduced by xor so every lane holds every
// sum, and lane k runs token k's epilogue - the T epilogues in parallel instead of one after another.
template <int N, int LR, class P>
__global__ void __launch_bounds__(THREADS) gr_up_multi_kernel(GrMulti m) {
    STRATA_PDL_ENTRY();
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    // lo in two halves: element e of chunk e / 8 at (e % 8 / 4) * LR / 2 + e / 8 * 4 + e % 4 (see `dot_f`)
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, e = i % LR;
        lo[k][((e >> 2) & 1) * (LR / 2) + (e >> 3) * 4 + (e & 3)] = m.a[k].lo[e];
    }
    __syncthreads();
    for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint16_t* wr = m.a[0].w_up + (size_t) i * P::row_u16(LR);
        const typename P::C wa = P::load(wr, lane);
        const typename P::C wb = lane < LR / 8 - 32 ? P::load(wr, 32 + lane) : P::zero();
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float fa[8], fb[8];
        P::expand(wa, fa);
        P::expand(wb, fb);
        const float sa = P::scale(wa), sb = P::scale(wb);
        const bool two = lane < LR / 8 - 32;
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            const float4* l4 = reinterpret_cast<const float4*>(lo[k]);
            float acc = dot_f<P>(fa, sa, l4[lane], l4[LR / 8 + lane]);
            if (two) acc += dot_f<P>(fb, sb, l4[32 + lane], l4[LR / 8 + 32 + lane]);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

// The T sums of a warp at once: v[k] is this lane's part of token k (0 for k >= T).  The xor tree of `warp_sum`, the
// same pairs at the same levels (a lane and its partner add the same two numbers, and a + b is b + a), but at each of
// the first three levels a lane passes on the half of its tokens its partner keeps: 4 + 2 + 1 + 1 + 1 shuffles for 8
// sums instead of 8 x 5.  Token (lane >> 2) & 7's sum ends in this lane.
static_assert(kFusedGrMaxT == 8, "warp_sum8: a window of at most 8 tokens");
__device__ __forceinline__ float warp_sum8(const float* v, int lane) {
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
    float u[4], w[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float keep = b4 ? v[i + 4] : v[i], send = b4 ? v[i] : v[i + 4];
        u[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float keep = b3 ? u[i + 2] : u[i], send = b3 ? u[i] : u[i + 2];
        w[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    float x = (b2 ? w[1] : w[0]) + __shfl_xor_sync(0xffffffffu, b2 ? w[0] : w[1], 4);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x;
}

// `gr_up_multi_kernel` with the window's activations in registers: a lane's chunk of lo is the same for every row,
// so each lane loads its 8 values of each token once (64 registers) instead of once a row from shared memory, and the
// 8 sums go through `warp_sum8`.  4 warps a block and 16 rows a warp keep the 128 blocks in one wave at 4 blocks an
// SM.  The same chunk order, the same dots and the same tree, so the same bits.  MANTISSA_HC_UP_REG=0: the other one.
constexpr int UPR_THREADS = 128;
constexpr int UPR_WARPS = UPR_THREADS / 32;
template <int N, int LR, class P, int TT>   // TT: as in gr_down_db_kernel
__global__ void __launch_bounds__(UPR_THREADS, 4) gr_up_reg_kernel(GrMulti m) {
    STRATA_PDL_ENTRY();
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = TT ? TT : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    for (int i = t; i < T * LR; i += UPR_THREADS) {
        const int k = i / LR, e = i % LR;
        lo[k][((e >> 2) & 1) * (LR / 2) + (e >> 3) * 4 + (e & 3)] = m.a[k].lo[e];
    }
    __syncthreads();
    float4 xl[kFusedGrMaxT], xh[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        const float4* l4 = reinterpret_cast<const float4*>(lo[k]);
        xl[k] = k < T ? l4[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        xh[k] = k < T ? l4[LR / 8 + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const bool two = lane < LR / 8 - 32;
    for (int r = warp; r < HC * UPM_COLS; r += UPR_WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint16_t* wr = m.a[0].w_up + (size_t) i * P::row_u16(LR);
        const typename P::C wa = P::load(wr, lane);
        const typename P::C wb = two ? P::load(wr, 32 + lane) : P::zero();
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float fa[8];
        P::expand(wa, fa);
        const float sa = P::scale(wa);
        float v[kFusedGrMaxT];
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) v[k] = k < T ? dot_f<P>(fa, sa, xl[k], xh[k]) : 0.0f;
        if (LR / 8 > 32 && two) {
            float fb[8];
            P::expand(wb, fb);
            const float sb = P::scale(wb);
#pragma unroll
            for (int k = 0; k < kFusedGrMaxT; ++k) {
                if (k >= T) continue;
                const float4* l4 = reinterpret_cast<const float4*>(lo[k]);
                v[k] += dot_f<P>(fb, sb, l4[32 + lane], l4[LR / 8 + 32 + lane]);
            }
        }
        const float red = warp_sum8(v, lane);
        const float mine = __shfl_sync(0xffffffffu, red, (lane & 7) << 2);
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += UPR_THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

// MANTISSA_HC_PF=1 (screening), Q8_0 weights and hc_lr 256 (Qwen4): gr_up_reg_kernel with the block's 64 weight rows
// (4 streams x 16 columns, four contiguous runs of 16 rows) copied into shared memory with cp.async as soon as the
// block starts, all at once, instead of one 272-byte row a warp at a time behind the dots and shuffles of the row
// before; the window's activations come straight from `lo` into registers (the same values the staged copy gave).
// The same chunks, dots and tree, so the same bits.
constexpr int UPF_ROW_BYTES = 256 / 32 * 34;     // a Q8_0 row of 256
static_assert(UPF_ROW_BYTES % 16 == 0, "gr_up_pf_kernel: rows of whole 16-byte pieces");
template <int N, int TT>
__global__ void __launch_bounds__(UPR_THREADS, 4) gr_up_pf_kernel(GrMulti m) {
    STRATA_PDL_ENTRY();
    constexpr int LR = 256;
    constexpr int PIECES = UPM_COLS * UPF_ROW_BYTES / 16;     // 16-byte pieces of one stream's run of rows
    __shared__ __align__(16) uint16_t wsh[HC * UPM_COLS * UPF_ROW_BYTES / 2];
    __shared__ float g[kFusedGrMaxT][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = TT ? TT : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    {
        const char* src = reinterpret_cast<const char*>(m.a[0].w_up);
        char* dst = reinterpret_cast<char*>(wsh);
        for (int i = t; i < HC * PIECES; i += UPR_THREADS) {
            const int c = i / PIECES, p = i - c * PIECES;
            cp16(reinterpret_cast<float*>(dst + (size_t) (c * PIECES + p) * 16),
                 reinterpret_cast<const float*>(src + ((size_t) (c * N + d0) * UPF_ROW_BYTES + (size_t) p * 16)));
        }
        cp_commit();
    }
    float4 xl[kFusedGrMaxT], xh[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        xl[k] = xh[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (k < T) {
            const float4* l4 = reinterpret_cast<const float4*>(m.a[k].lo);
            xl[k] = l4[2 * lane];       // elements 8 lane .. 8 lane + 3
            xh[k] = l4[2 * lane + 1];   // elements 8 lane + 4 .. 8 lane + 7
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
    __syncthreads();
    for (int r = warp; r < HC * UPM_COLS; r += UPR_WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        // WQ8::load from shared memory: chunk `lane` of the row (block lane / 4, codes (lane % 4) * 8 ..)
        const uint16_t* blk = wsh + (size_t) r * (UPF_ROW_BYTES / 2) + (lane >> 2) * 17;
        const uint16_t* q = blk + 1 + (lane & 3) * 4;
        WQ8::C wa;
        wa.d = __half2float(__ushort_as_half(blk[0]));
        wa.a = (uint32_t) q[0] | ((uint32_t) q[1] << 16);
        wa.b = (uint32_t) q[2] | ((uint32_t) q[3] << 16);
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float fa[8];
        WQ8::expand(wa, fa);
        const float sa = WQ8::scale(wa);
        float v[kFusedGrMaxT];
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) v[k] = k < T ? dot_f<WQ8>(fa, sa, xl[k], xh[k]) : 0.0f;
        const float red = warp_sum8(v, lane);
        const float mine = __shfl_sync(0xffffffffu, red, (lane & 7) << 2);
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += UPR_THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

inline bool static_t() {
    static const bool on = [] { const char* e = std::getenv("MANTISSA_HC_STATIC_T"); return !(e && e[0] == '0'); }();
    return on;
}
// the TT instances of a kernel, 0 (T from the arguments) and 1..kFusedGrMaxT, by a T known only at the run
#define STRATA_HC_FOR_T(T, F) \
    switch (static_t() ? (T) : 0) { \
    case 1: F(1); break; case 2: F(2); break; case 3: F(3); break; case 4: F(4); break; \
    case 5: F(5); break; case 6: F(6); break; case 7: F(7); break; case 8: F(8); break; \
    default: F(0); break; \
    }
static_assert(kFusedGrMaxT == 8, "STRATA_HC_FOR_T: one case a window size");

inline bool up_reg() {
    static const bool on = [] { const char* e = std::getenv("MANTISSA_HC_UP_REG"); return !(e && e[0] == '0'); }();
    return on;
}

template <int N, int LR, class P>
void read_multi_impl(GrMulti& m, const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                     unsigned long long* stamp_buf, int stamp_i0) {
    static_assert(LR_OK<LR> && TILE_OK<N>, "fused_gr: unsupported (n_embd, hc_lr) instance");
    static_assert(D_OF<N> % 32 == 0 && LR % 32 == 0 && TILE_OF<N> % 32 == 0, "fused_gr: Q8_0 rows are whole blocks");
    cudaStream_t st = (cudaStream_t) stream;
    m.xn = xn_scratch;
    m.T = n_tok;
    if constexpr (N % (THREADS * 4) == 0) {
        if (norm_split()) strata::kernels::pdl::launch(gr_norm_split_kernel<N>, n_tok * HC, THREADS, 0, st, m);
        else strata::kernels::pdl::launch(gr_norm_multi_kernel<N>, n_tok, THREADS, 0, st, m);
    } else {
        strata::kernels::pdl::launch(gr_norm_multi_kernel<N>, n_tok, THREADS, 0, st, m);
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
    // the shared-memory opt-in is a per-DEVICE setting: once per device, not once per process (a layer split
    // runs this kernel on two cards)
    static bool attr[64] = {};
    static int chunk[64] = {};   // Turing port: tokens the down kernel may carry in one launch on this card
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !attr[dev]) {
        // at most what the card allows (Turing: 64 KB - enough for windows of up to 6 tokens)
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        int want = (int) (kFusedGrMaxT * TILE_OF<N> * sizeof(float));
        if (optin > 0 && want > optin) want = optin;
        cudaFuncSetAttribute(gr_down_multi_kernel<N, LR, P>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
#define STRATA_HC_DB_ATTR(TT) cudaFuncSetAttribute(gr_down_db_kernel<N, LR, P, TT>, cudaFuncAttributeMaxDynamicSharedMemorySize, want)
        for (int tt = 0; tt <= kFusedGrMaxT; ++tt) { STRATA_HC_FOR_T(tt, STRATA_HC_DB_ATTR) }
#undef STRATA_HC_DB_ATTR
#define STRATA_HC_PF_ATTR(TT) cudaFuncSetAttribute(gr_down_pf_kernel<N, LR, P, TT>, cudaFuncAttributeMaxDynamicSharedMemorySize, want)
        for (int tt = 0; tt <= kFusedGrMaxT; ++tt) { STRATA_HC_FOR_T(tt, STRATA_HC_PF_ATTR) }
#undef STRATA_HC_PF_ATTR
        cudaGetLastError();      // drop any error the attempt left behind
        // Turing port: the down kernel stages n_tok*TILE floats of dynamic shared memory - 80 KB at the full
        // 8 tokens.  A card whose opt-in is below that (Turing: 64 KB, so 7+ tokens fail to launch as
        // "invalid argument") processes the tokens in slices that fit; a card that reports no opt-in gets what
        // fits the 48 KB default (4 tokens of the CUDA tile).  The down kernel's
        // outputs (lo, inject_out) are strictly per-token, so the chunk boundaries are safe, and the up kernel
        // below still sees every token of the batch in one launch.
        const int capacity = (optin > 0 ? optin : 48 * 1024) / (int) (TILE_OF<N> * sizeof(float));
        chunk[dev] = capacity < 1 ? 1 : (capacity > kFusedGrMaxT ? kFusedGrMaxT : capacity);
        attr[dev] = true;
    }
    const int chunk_tok = (dev >= 0 && dev < 64 && chunk[dev]) ? chunk[dev] : kFusedGrMaxT;
    static_assert(2 * DB_TILE == TILE_OF<2048>, "the double-buffered tiles take the old tile's bytes");
    if (chunk_tok >= n_tok && D_OF<N> % DB_TILE == 0 && 2 * DB_TILE <= TILE_OF<N> && down_db() && hc_pf()) {
#define STRATA_HC_PF(TT) strata::kernels::pdl::launch(gr_down_pf_kernel<N, LR, P, TT>, DOWN_BLOCKS_OF<LR> + 1, THREADS, (size_t) n_tok * 2 * DB_TILE * sizeof(float), st, m)
        STRATA_HC_FOR_T(n_tok, STRATA_HC_PF)
#undef STRATA_HC_PF
    } else if (chunk_tok >= n_tok && D_OF<N> % DB_TILE == 0 && 2 * DB_TILE <= TILE_OF<N> && down_db()) {
#define STRATA_HC_DB(TT) strata::kernels::pdl::launch(gr_down_db_kernel<N, LR, P, TT>, DOWN_BLOCKS_OF<LR> + 1, THREADS, (size_t) n_tok * 2 * DB_TILE * sizeof(float), st, m)
        STRATA_HC_FOR_T(n_tok, STRATA_HC_DB)
#undef STRATA_HC_DB
    } else if (chunk_tok >= n_tok) {
        strata::kernels::pdl::launch(gr_down_multi_kernel<N, LR, P>, DOWN_BLOCKS_OF<LR> + 1, THREADS, (size_t) n_tok * TILE_OF<N> * sizeof(float), st, m);
    } else {
        for (int c0 = 0; c0 < n_tok; c0 += chunk_tok) {
            const int ct = n_tok - c0 < chunk_tok ? n_tok - c0 : chunk_tok;
            GrMulti c{};
            c.xn = xn_scratch + (size_t) c0 * D_OF<N>;
            c.T = ct;
            for (int k = 0; k < ct; ++k) c.a[k] = a[c0 + k];
            strata::kernels::pdl::launch(gr_down_multi_kernel<N, LR, P>, DOWN_BLOCKS_OF<LR> + 1, THREADS, (size_t) ct * TILE_OF<N> * sizeof(float), st, c);
        }
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
#define STRATA_HC_UP(TT) strata::kernels::pdl::launch(gr_up_reg_kernel<N, LR, P, TT>, UPM_BLOCKS_OF<N>, UPR_THREADS, 0, st, m)
    if constexpr (LR == 256 && std::is_same<P, WQ8>::value) {
        bool aligned = ((uintptr_t) a[0].w_up & 15) == 0;   // cp.async takes 16-byte pieces, lo is read as float4s
        for (int k = 0; k < n_tok; ++k) aligned = aligned && ((uintptr_t) a[k].lo & 15) == 0;
        if (up_reg() && hc_pf() && aligned) {
#define STRATA_HC_UPF(TT) strata::kernels::pdl::launch(gr_up_pf_kernel<N, TT>, UPM_BLOCKS_OF<N>, UPR_THREADS, 0, st, m)
            STRATA_HC_FOR_T(n_tok, STRATA_HC_UPF)
#undef STRATA_HC_UPF
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
                std::exit(1);
            }
            return;
        }
    }
    if (up_reg()) {
        STRATA_HC_FOR_T(n_tok, STRATA_HC_UP)
    } else {
        strata::kernels::pdl::launch(gr_up_multi_kernel<N, LR, P>, UPM_BLOCKS_OF<N>, THREADS, 0, st, m);
    }
#undef STRATA_HC_UP
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

template <int N, int LR, class P>
void launch_single(const FusedGrArgs& a, cudaStream_t st) {
    strata::kernels::pdl::launch(gr_down_kernel<N, LR, P>, DOWN_BLOCKS_OF<LR> + 1, THREADS, 0, st, a);
    strata::kernels::pdl::launch(gr_up_kernel<N, LR, P>, N / UP_COLS, THREADS, 0, st, a);
}

}  // namespace

void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments\n");
        std::exit(1);
    }
    GrMulti m;
    const int n_embd = a[0].n_embd, hc_lr = a[0].hc_lr;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !x.w_down || !x.w_up || !x.lo || !x.rs || !x.mixed || (x.w_inject && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm || x.n_embd != n_embd || x.hc_lr != hc_lr ||
            x.q8 != a[0].q8) {
            std::fprintf(stderr, "fused_gr_read_multi: invalid arguments for token %d\n", t);
            std::exit(1);
        }
    }
    const bool q8 = a[0].q8;
    if (n_embd == 2560 && hc_lr == 320) {
        if (q8) read_multi_impl<2560, 320, WQ8>(m, a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
        else read_multi_impl<2560, 320, WBf16>(m, a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    } else if (n_embd == 2048 && hc_lr == 256) {
        if (q8) read_multi_impl<2048, 256, WQ8>(m, a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
        else read_multi_impl<2048, 256, WBf16>(m, a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    } else {
        std::fprintf(stderr, "fused_gr_read_multi: no kernel for n_embd %d, hc_lr %d\n", n_embd, hc_lr);
        std::exit(1);
    }
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return hc == HC && ((n_embd == 2560 && hc_lr == 320) || (n_embd == 2048 && hc_lr == 256));
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (!a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out)) {
        std::fprintf(stderr, "fused_gr_read: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    if (a.n_embd == 2560 && a.hc_lr == 320) {
        if (a.q8) launch_single<2560, 320, WQ8>(a, st);
        else launch_single<2560, 320, WBf16>(a, st);
    } else if (a.n_embd == 2048 && a.hc_lr == 256) {
        if (a.q8) launch_single<2048, 256, WQ8>(a, st);
        else launch_single<2048, 256, WBf16>(a, st);
    } else {
        std::fprintf(stderr, "fused_gr_read: no kernel for n_embd %d, hc_lr %d\n", a.n_embd, a.hc_lr);
        std::exit(1);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels
