// src/kernels/cuda/fused_gr.cu - see include/strata/kernels/fused_gr.hpp.
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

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

template <int N, int LR>
__global__ void __launch_bounds__(THREADS) gr_down_kernel(FusedGrArgs a) {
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
    const uint16_t* wrow = (inject_block ? a.w_inject : a.w_down) + (size_t) row * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    // One dot per stream, then the four summed in stream order: the order the multi-token path's split blocks
    // (one per stream, `gr_down_split_kernel`) produce, so both paths stay bitwise equal.
    constexpr int CH = N / 8;   // uint4 chunks per stream
    float acc = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        float part_c = 0.0f;
#pragma unroll 4
        for (int j = c * CH + lane; j < (c + 1) * CH; j += 32) part_c += dot8(__ldg(w4 + j), xn + j * 8);
        part_c = warp_sum(part_c);
        acc = c == 0 ? part_c : acc + part_c;
    }
    if (lane != 0) return;
    if (inject_block) {
        a.inject_out[row] = acc;
    } else {
        const float x = acc / (float) HC;
        a.lo[row] = x / (1.0f + __expf(-x));
    }
}

template <int N, int LR>
__global__ void __launch_bounds__(THREADS) gr_up_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float lo[LR];
    __shared__ float g[HC][UP_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP_COLS;
    for (int k = t; k < LR; k += THREADS) lo[k] = a.lo[k];
    __syncthreads();
    // 128 rows (4 streams x 32 columns), 16 per warp: 320 bf16 = 40 chunks of 8.
    for (int r = warp; r < HC * UP_COLS; r += WARPS) {
        const int c = r / UP_COLS, dd = r - c * UP_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(a.w_up + (size_t) i * LR);
        float acc = dot8(__ldg(w4 + lane), lo + lane * 8);
        if (lane < LR / 8 - 32) acc += dot8(__ldg(w4 + 32 + lane), lo + (32 + lane) * 8);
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

#if defined(__HIPCC__)
template <int N> constexpr int TILE_OF = N / 2;   // 1280 at N = 2560: an eight-token tile fits gfx1100's 64 KiB LDS limit
#else
template <int N> constexpr int TILE_OF = N;       // xn floats per token staged at a time: 320 chunks of 8, 10 per lane at 2560
#endif
// the tile must divide D = 4 N and hold whole uint4 chunks for every lane (TQ = TILE / 8 / 32 per lane)
template <int N> constexpr bool TILE_OK = D_OF<N> % TILE_OF<N> == 0 && TILE_OF<N> % 256 == 0;

// Decode's verify window, Nsight on Qwen4 35B-A3B (8 GB laptop, T = 2): gr_norm_multi ran 2 blocks and
// gr_down_multi 33, ~27 us together per read for 4 MB of weights - latency, not bandwidth.  Here the down/inject
// rows are split by stream as well: block (g, c) takes rows g*8.. of stream c only, so the grid is 4x wider and
// each block needs only its own stream's RMS (computed in the block, with the single-token kernel's partition and
// order - no separate norm kernel).  Each block writes its stream's partial dot per token to the xn scratch:
//   xn[k*D + c*LR + row] (down)   xn[k*D + HC*LR + c*HC + row] (inject)
// and `gr_up_multi_kernel` adds the four partials in stream order (the single-token kernel's order), applies the
// SiLU, and writes lo and inject_out.  Weights still read once for all T tokens.
template <int N, int LR>
__global__ void __launch_bounds__(THREADS) gr_down_split_kernel(GrMulti m) {
    constexpr int D = D_OF<N>;
    constexpr int DOWN_BLOCKS = DOWN_BLOCKS_OF<LR>;
    constexpr int TILE = TILE_OF<N>;
    constexpr int TQ = TILE / 8 / 32;      // uint4 weight chunks per lane per tile
    static_assert(N % TILE == 0 && TILE % 256 == 0, "fused_gr: the split tile must divide n_embd");
    extern __shared__ __align__(16) float tile[];   // [T][TILE]
    __shared__ float part[WARPS][kFusedGrMaxT];
    __shared__ float s_rs[kFusedGrMaxT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c = blockIdx.y, T = m.T;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    if (inject_block && m.a[0].w_inject == nullptr) return;   // uniform over the block
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && warp >= HC);
    // 1. this stream's sum of squares of R' per token: thread t takes the float4s at i = t*4 + 1024 m inside the
    //    stream, ascending - exactly its share of stream c in the single-token kernel's loop over D.
    const int lo_i = c * N, hi_i = lo_i + N;
    int i0 = t * 4;
    if (i0 < lo_i) i0 += ((lo_i - i0 + THREADS * 4 - 1) / (THREADS * 4)) * (THREADS * 4);
    for (int k = 0; k < T; ++k) {
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        float ss = 0.0f;
        for (int i = i0; i < hi_i; i += THREADS * 4) {
            float4 r = *reinterpret_cast<const float4*>(a.R + i);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (i - lo_i));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            ss += sq;
        }
        const float v = warp_sum(ss);
        if (lane == 0) part[warp][k] = v;
    }
    __syncthreads();
    if (t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + m.a[t].eps);
        if (blockIdx.x == 0) m.a[t].rs[c] = s_rs[t];
    }
    __syncthreads();
    // 2. the dots over this stream, tile by tile: the lane's weight chunks are loaded before the tile is staged
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D + lo_i;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
    for (int base = 0; base < N; base += TILE) {
        uint4 wv[TQ];
        if (active) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) wv[q] = __ldg(w4 + base / 8 + lane + 32 * q);
        }
        __syncthreads();                                   // the previous tile is consumed
        for (int i = t; i < T * (TILE / 4); i += THREADS) {
            const int k = i / (TILE / 4), off = i - k * (TILE / 4);
            const FusedGrArgs& a = m.a[k];
            const int gi = lo_i + base + off * 4;
            float4 r = *reinterpret_cast<const float4*>(a.R + gi);
            if (a.apply) {
                const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (gi - lo_i));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + gi);
            // (r * w_norm) rounded, then * rs: the single-token kernel's two steps
            float4 x = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            const float sr = s_rs[k];
            x.x *= sr; x.y *= sr; x.z *= sr; x.w *= sr;
            reinterpret_cast<float4*>(tile)[i] = x;
        }
        __syncthreads();
        if (!active) continue;
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < kFusedGrMaxT; ++k)
                if (k < T) acc[k] += dot8(wv[q], tile + k * TILE + j * 8);
        }
    }
    if (!active) return;
    float s[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T || lane != k) continue;
        float* P = m.xn + (size_t) k * D;
        if (inject_block) P[HC * LR + c * HC + row] = s[k];
        else P[c * LR + row] = s[k];
    }
}

constexpr int UPM_COLS = 16;                      // columns per block (x 4 streams = 64 rows, 8 per warp)
template <int N> constexpr int UPM_BLOCKS_OF = N / UPM_COLS;   // 160 at N = 2560

// `gr_up_kernel` for T tokens: each row of w_up read once; the T dots reduced by xor so every lane holds every
// sum, and lane k runs token k's epilogue - the T epilogues in parallel instead of one after another.
template <int N, int LR>
__global__ void __launch_bounds__(THREADS) gr_up_multi_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    // lo (and inject_out) from the split down kernel's per-stream partials, summed in stream order
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i % LR;
        const float* P = m.xn + (size_t) k * D_OF<N>;
        float sum = P[r];
#pragma unroll
        for (int c = 1; c < HC; ++c) sum = sum + P[c * LR + r];
        const float x = sum / (float) HC;
        const float v = x / (1.0f + __expf(-x));
        lo[k][r] = v;
        if (blockIdx.x == 0) m.a[k].lo[r] = v;
    }
    if (blockIdx.x == 0 && m.a[0].w_inject != nullptr) {
        for (int i = t; i < T * HC; i += THREADS) {
            const int k = i / HC, r = i % HC;
            const float* P = m.xn + (size_t) k * D_OF<N> + HC * LR;
            float sum = P[r];
#pragma unroll
            for (int c = 1; c < HC; ++c) sum = sum + P[c * HC + r];
            m.a[k].inject_out[r] = sum;
        }
    }
    __syncthreads();
    for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const uint4 wa = __ldg(w4 + lane);
        const uint4 wb = lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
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
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            float acc = dot8(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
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

template <int N, int LR>
void read_multi_impl(GrMulti& m, const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                     unsigned long long* stamp_buf, int stamp_i0) {
    static_assert(LR_OK<LR> && TILE_OK<N>, "fused_gr: unsupported (n_embd, hc_lr) instance");
    cudaStream_t st = (cudaStream_t) stream;
    m.xn = xn_scratch;
    m.T = n_tok;
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);   // (the norm is inside the split down kernel now)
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
        // (less the split down kernel's static shared memory, ~0.3 KB)
        if (optin > 0 && want > optin - 1024) want = optin - 1024;
        cudaFuncSetAttribute(gr_down_split_kernel<N, LR>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        cudaGetLastError();      // drop any error the attempt left behind
        // Turing port: the down kernel stages n_tok*TILE floats of dynamic shared memory - 80 KB at the full
        // 8 tokens.  A card whose opt-in is below that (Turing: 64 KB, so 7+ tokens fail to launch as
        // "invalid argument") processes the tokens in slices that fit; a card that reports no opt-in gets what
        // fits the 48 KB default (4 tokens of the CUDA tile; all 8 of HIP's smaller tile).  The down kernel's
        // outputs (lo, inject_out) are strictly per-token, so the chunk boundaries are safe, and the up kernel
        // below still sees every token of the batch in one launch.
        const int capacity = ((optin > 0 ? optin : 48 * 1024) - 1024) / (int) (TILE_OF<N> * sizeof(float));
        chunk[dev] = capacity < 1 ? 1 : (capacity > kFusedGrMaxT ? kFusedGrMaxT : capacity);
        attr[dev] = true;
    }
    const int chunk_tok = (dev >= 0 && dev < 64 && chunk[dev]) ? chunk[dev] : kFusedGrMaxT;
    if (chunk_tok >= n_tok) {
        gr_down_split_kernel<N, LR><<<dim3(DOWN_BLOCKS_OF<LR> + 1, HC), THREADS, (size_t) n_tok * TILE_OF<N> * sizeof(float), st>>>(m);
    } else {
        for (int c0 = 0; c0 < n_tok; c0 += chunk_tok) {
            const int ct = n_tok - c0 < chunk_tok ? n_tok - c0 : chunk_tok;
            GrMulti c{};
            c.xn = xn_scratch + (size_t) c0 * D_OF<N>;
            c.T = ct;
            for (int k = 0; k < ct; ++k) c.a[k] = a[c0 + k];
            gr_down_split_kernel<N, LR><<<dim3(DOWN_BLOCKS_OF<LR> + 1, HC), THREADS, (size_t) ct * TILE_OF<N> * sizeof(float), st>>>(c);
        }
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
    gr_up_multi_kernel<N, LR><<<UPM_BLOCKS_OF<N>, THREADS, 0, st>>>(m);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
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
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm || x.n_embd != n_embd || x.hc_lr != hc_lr) {
            std::fprintf(stderr, "fused_gr_read_multi: invalid arguments for token %d\n", t);
            std::exit(1);
        }
    }
    if (n_embd == 2560 && hc_lr == 320)
        read_multi_impl<2560, 320>(m, a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    else if (n_embd == 2048 && hc_lr == 256)
        read_multi_impl<2048, 256>(m, a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    else {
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
        gr_down_kernel<2560, 320><<<DOWN_BLOCKS_OF<320> + 1, THREADS, 0, st>>>(a);
        gr_up_kernel<2560, 320><<<2560 / UP_COLS, THREADS, 0, st>>>(a);
    } else if (a.n_embd == 2048 && a.hc_lr == 256) {
        gr_down_kernel<2048, 256><<<DOWN_BLOCKS_OF<256> + 1, THREADS, 0, st>>>(a);
        gr_up_kernel<2048, 256><<<2048 / UP_COLS, THREADS, 0, st>>>(a);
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
