// src/kernels/cuda/dflash2.cu - see include/strata/kernels/dflash2.hpp.
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels::dflash2 {
namespace {

constexpr int HD = 128;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "mantissa dflash2: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

// block (row t, head j): j < nh a query head, else key head j - nh (and its value head copied); 128 threads, one a dim
__global__ void qk_prepare_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                  const float* __restrict__ q_norm, const float* __restrict__ k_norm, float eps,
                                  float theta, int64_t pos0, int nh, int nkv, int head0, float* __restrict__ q_out,
                                  __half* __restrict__ kc, __half* __restrict__ vc, int64_t cap,
                                  const int32_t* __restrict__ pos_dev) {
    STRATA_PDL_ENTRY();
    if (pos_dev != nullptr) pos0 += *pos_dev;
    __shared__ float red[4];
    __shared__ float row[HD];
    const int t = blockIdx.x, j = blockIdx.y + head0, d = threadIdx.x;
    const bool is_q = j < nh;
    const int kh = j - nh;
    const float* src = is_q ? q + ((size_t) t * nh + j) * HD : k + ((size_t) t * nkv + kh) * HD;
    const float x = src[d];
    float ss = warp_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    ss = red[0] + red[1] + red[2] + red[3];
    const float scale = rsqrtf(ss / (float) HD + eps);
    row[d] = x * scale * (is_q ? q_norm[d] : k_norm[d]);
    __syncthreads();
    const int i = d < HD / 2 ? d : d - HD / 2;
    const float inv = powf(theta, -2.0f * (float) i / (float) HD);
    float sn, cs;
    sincosf((float) (pos0 + t) * inv, &sn, &cs);
    const float a = row[i], b = row[i + HD / 2];
    const float y = d < HD / 2 ? a * cs - b * sn : b * cs + a * sn;
    if (is_q) {
        q_out[((size_t) t * nh + j) * HD + d] = y;
    } else {
        const int64_t cell = (pos0 + t) % cap;
        kc[((size_t) cell * nkv + kh) * HD + d] = __float2half_rn(y);
        vc[((size_t) cell * nkv + kh) * HD + d] = __float2half_rn(v[((size_t) t * nkv + kh) * HD + d]);
    }
}

// Split over the window (flash-decoding): block (row t, query head h, split sp) scores keys [sp * kSplit, +kSplit) of
// the row's range, a warp a key, then keeps its max, its sum of exponentials and its weighted values; the combine below
// merges the splits.  128 threads, one a dim.
constexpr int kSplit = 256;
constexpr int kPart = HD + 2;   // a split's partial: m, z, then HD weighted values

__global__ void window_attn_part_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                        const __half* __restrict__ vc, int64_t pos0, int T, int nh, int nkv,
                                        int64_t window, int64_t cap, bool causal, float* __restrict__ part,
                                        const int32_t* __restrict__ pos_dev) {
    STRATA_PDL_ENTRY();
    __shared__ float sc[kSplit];
    __shared__ float red[4];
    if (pos_dev != nullptr) pos0 += *pos_dev;
    const int t = blockIdx.x, h = blockIdx.y, sp = blockIdx.z, S = gridDim.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kh = h / (nh / nkv);
    const int64_t hi = causal ? pos0 + t + 1 : pos0 + T;
    const int64_t lo = max(pos_dev != nullptr ? (int64_t) pos_dev[1] : (int64_t) 0, pos0 + t - window + 1);
    const int64_t c0 = lo + (int64_t) sp * kSplit;
    const int n = (int) max((int64_t) 0, min((int64_t) kSplit, hi - c0));
    float* out = part + (((size_t) t * nh + h) * S + sp) * kPart;
    if (n == 0) {
        if (tid == 0) { out[0] = -INFINITY; out[1] = 0.0f; }
        out[2 + tid] = 0.0f;
        return;
    }
    const float* qr = q + ((size_t) t * nh + h) * HD;
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = qr[lane * 4 + i];
    const float scale = rsqrtf((float) HD);
    for (int c = warp; c < n; c += 4) {
        const int64_t cell = (c0 + c) % cap;
        const __half* kr = kc + ((size_t) cell * nkv + kh) * HD + lane * 4;
        const float2 k01 = __half22float2(*(const __half2*) kr), k23 = __half22float2(*(const __half2*) (kr + 2));
        float s = qv[0] * k01.x + qv[1] * k01.y + qv[2] * k23.x + qv[3] * k23.y;
        s = warp_sum(s);
        if (lane == 0) sc[c] = s * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int c = tid; c < n; c += blockDim.x) m = fmaxf(m, sc[c]);
    m = warp_max(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float z = 0.0f;
    for (int c = tid; c < n; c += blockDim.x) {
        const float e = __expf(sc[c] - m);
        sc[c] = e;
        z += e;
    }
    z = warp_sum(z);
    if (lane == 0) red[warp] = z;
    __syncthreads();
    z = red[0] + red[1] + red[2] + red[3];
    float acc = 0.0f;
    for (int c = 0; c < n; ++c) {
        const int64_t cell = (c0 + c) % cap;
        acc += sc[c] * __half2float(vc[((size_t) cell * nkv + kh) * HD + tid]);
    }
    if (tid == 0) { out[0] = m; out[1] = z; }
    out[2 + tid] = acc;
}

// The same partials from one block per (split of kSplitG keys, key head): the split's keys and values are read once
// into shared memory for every query that shares the key head (the block's T rows x nh / nkv query heads), where the
// kernel above read them once per row and query head (64 times on Qwen4's drafter: 8 rows, 8 query heads a key head)
// and worked out each key's ring cell with a 64-bit modulo.  A warp a query; a lane four dims.  Rows have their own
// ranges (a causal block, the window's start): keys outside a row's range score -inf.  T * nh / nkv <= kGqaMaxQ.
constexpr int kSplitG = 64;
constexpr int kGqaMaxQ = 96;   // (shared memory: 16 KB of keys, 24 KB of scores)
constexpr int kGqaThreads = 256;

__global__ void __launch_bounds__(kGqaThreads)
window_attn_gqa_kernel(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
                       int64_t pos0, int T, int nh, int nkv, int64_t window, int64_t cap, bool causal,
                       float* __restrict__ part, const int32_t* __restrict__ pos_dev) {
    STRATA_PDL_ENTRY();
    __shared__ __align__(16) __half kv[kSplitG * HD];   // the split's keys, then its values
    __shared__ float sc[kGqaMaxQ * kSplitG];           // scores, then their exponentials
    __shared__ int64_t cell_of[kSplitG];
    if (pos_dev != nullptr) pos0 += *pos_dev;
    const int sp = blockIdx.x, S = gridDim.x, kh = blockIdx.y;
    const int G = nh / nkv, Q = T * G;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, W = kGqaThreads / 32;
    const int64_t minpos = pos_dev != nullptr ? (int64_t) pos_dev[1] : (int64_t) 0;
    const int64_t lo0 = max(minpos, pos0 - window + 1);   // row 0's start: the earliest of the rows'
    const int64_t c0 = lo0 + (int64_t) sp * kSplitG;
    const int n = (int) max((int64_t) 0, min((int64_t) kSplitG, pos0 + T - c0));
    if (n == 0) {
        for (int i = warp; i < Q; i += W) {
            const int t = i / G, h = kh * G + i % G;
            float* out = part + (((size_t) t * nh + h) * S + sp) * kPart;
            if (lane == 0) { out[0] = -INFINITY; out[1] = 0.0f; }
#pragma unroll
            for (int d = 0; d < 4; ++d) out[2 + lane * 4 + d] = 0.0f;
        }
        return;
    }
    if (tid < kSplitG) cell_of[tid] = (c0 + tid) % cap;
    __syncthreads();
    constexpr int kRowU4 = HD / 8;   // a key row: 16 loads of 8 halves
    auto load = [&](const __half* src) {
        for (int i = tid; i < kSplitG * kRowU4; i += kGqaThreads) {
            const int j = i / kRowU4, w = i - j * kRowU4;
            uint4 x = make_uint4(0u, 0u, 0u, 0u);
            if (j < n) x = ((const uint4*) (src + ((size_t) cell_of[j] * nkv + kh) * HD))[w];
            ((uint4*) kv)[i] = x;
        }
    };
    load(kc);
    __syncthreads();
    const float scale = rsqrtf((float) HD);
    for (int i = warp; i < Q; i += W) {
        const int t = i / G, h = kh * G + i % G;
        const float4 qv = *(const float4*) (q + ((size_t) t * nh + h) * HD + lane * 4);
        const int64_t hi = causal ? pos0 + t + 1 : pos0 + T;
        const int64_t lo = max(minpos, pos0 + t - window + 1);
        float* row = sc + (size_t) i * kSplitG;
        for (int j = 0; j < n; ++j) {
            const __half2* kr = (const __half2*) (kv + (size_t) j * HD + lane * 4);
            const float2 k01 = __half22float2(kr[0]), k23 = __half22float2(kr[1]);
            float x = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
            x = warp_sum(x);
            const int64_t p = c0 + j;
            if (lane == 0) row[j] = (p >= lo && p < hi) ? x * scale : -INFINITY;
        }
    }
    __syncthreads();
    load(vc);
    __syncthreads();
    for (int i = warp; i < Q; i += W) {
        const int t = i / G, h = kh * G + i % G;
        float* row = sc + (size_t) i * kSplitG;
        float m = -INFINITY;
        for (int j = lane; j < n; j += 32) m = fmaxf(m, row[j]);
        m = warp_max(m);
        float* out = part + (((size_t) t * nh + h) * S + sp) * kPart;
        if (m == -INFINITY) {   // no key of this split in the row's range
            if (lane == 0) { out[0] = -INFINITY; out[1] = 0.0f; }
#pragma unroll
            for (int d = 0; d < 4; ++d) out[2 + lane * 4 + d] = 0.0f;
            continue;
        }
        float z = 0.0f;
        for (int j = lane; j < n; j += 32) {
            const float e = __expf(row[j] - m);   // (-inf: 0)
            row[j] = e;
            z += e;
        }
        z = warp_sum(z);
        __syncwarp();
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float e = row[j];
            const __half2* vr = (const __half2*) (kv + (size_t) j * HD + lane * 4);
            const float2 v01 = __half22float2(vr[0]), v23 = __half22float2(vr[1]);
            a0 += e * v01.x; a1 += e * v01.y; a2 += e * v23.x; a3 += e * v23.y;
        }
        if (lane == 0) { out[0] = m; out[1] = z; }
        out[2 + lane * 4 + 0] = a0;
        out[2 + lane * 4 + 1] = a1;
        out[2 + lane * 4 + 2] = a2;
        out[2 + lane * 4 + 3] = a3;
        __syncwarp();
    }
}

__global__ void window_attn_combine_kernel(const float* __restrict__ part, int nh, int S, float* __restrict__ out) {
    STRATA_PDL_ENTRY();
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* p = part + ((size_t) t * nh + h) * S * kPart;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, p[(size_t) s * kPart]);
    float Z = 0.0f, acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        const float ms = p[(size_t) s * kPart];
        if (ms == -INFINITY) continue;
        const float w = __expf(ms - M);
        Z += p[(size_t) s * kPart + 1] * w;
        acc += p[(size_t) s * kPart + 2 + d] * w;
    }
    out[((size_t) t * nh + h) * HD + d] = Z > 0.0f ? acc / Z : 0.0f;
}

__global__ void dyn_conv2_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int64_t ld_dyn,
                                 const float* __restrict__ base, float* __restrict__ out, int64_t T, int64_t H, int group) {
    STRATA_PDL_ENTRY();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * H) return;
    const int64_t t = i / H, c = i % H;
    const int64_t groups = H / group;
    const float* dr = dyn + t * ld_dyn;
    float acc = (base[c] + dr[c / group]) * x[i];
    if (t > 0) acc += (base[H + c] + dr[groups + c / group]) * x[i - H];
    out[i] = acc;
}

// one block per (row, 256 dims): the mean over the hc streams of R's row, with the pending write bo * 2 sigmoid(inj / hc)
__global__ void tap_mean_kernel(const float* __restrict__ R, int64_t R_ld, const float* __restrict__ bo, int64_t bo_ld,
                                const float* __restrict__ inj, int64_t inj_ld, float* __restrict__ out, int64_t out_ld,
                                int64_t n_embd, int hc) {
    STRATA_PDL_ENTRY();
    const int64_t r = blockIdx.y, d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    const float* Rr = R + r * R_ld;
    float acc = 0.0f, w = 0.0f;
    for (int c = 0; c < hc; ++c) {
        acc += Rr[(int64_t) c * n_embd + d];
        if (bo != nullptr) w += 2.0f / (1.0f + __expf(-inj[r * inj_ld + c] / (float) hc));
    }
    if (bo != nullptr) acc += bo[r * bo_ld + d] * w;
    out[r * out_ld + d] = acc / (float) hc;
}

__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, int64_t n) {
    STRATA_PDL_ENTRY();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = g[i];
    h[i] = a / (1.0f + __expf(-a)) * u[i];
}

constexpr int TOPK_THREADS = 512;

// block a row: its max and log-sum-exp, then `top` rounds of the best column not yet taken
__global__ void topk_kernel(const float* __restrict__ logits, int ld, const int32_t* __restrict__ map, int top,
                            int32_t* __restrict__ ids, float* __restrict__ lp, const int32_t* __restrict__ cols_dev) {
    STRATA_PDL_ENTRY();
    const int cols = cols_dev != nullptr ? min(ld, *cols_dev) : ld;
    __shared__ float rv[TOPK_THREADS / 32];
    __shared__ int ri[TOPK_THREADS / 32];
    __shared__ int taken[32];
    __shared__ float stat[2];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, W = TOPK_THREADS / 32;
    const float* row = logits + (size_t) r * ld;
    float m = -INFINITY;
    for (int c = tid; c < cols; c += TOPK_THREADS) m = fmaxf(m, row[c]);
    m = warp_max(m);
    if (lane == 0) rv[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float x = rv[0];
        for (int w = 1; w < W; ++w) x = fmaxf(x, rv[w]);
        stat[0] = x;
    }
    __syncthreads();
    m = stat[0];
    float z = 0.0f;
    for (int c = tid; c < cols; c += TOPK_THREADS) z += __expf(row[c] - m);
    z = warp_sum(z);
    __syncthreads();
    if (lane == 0) rv[warp] = z;
    __syncthreads();
    if (tid == 0) {
        float x = 0.0f;
        for (int w = 0; w < W; ++w) x += rv[w];
        stat[1] = m + logf(x);
    }
    __syncthreads();
    const float lse = stat[1];
    for (int k = 0; k < top; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int c = tid; c < cols; c += TOPK_THREADS) {
            const float x = row[c];
            if (x > bv || (x == bv && c < bi)) {
                bool used = false;
                for (int j = 0; j < k; ++j) used |= taken[j] == c;
                if (!used) { bv = x; bi = c; }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { rv[warp] = bv; ri[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v0 = rv[0];
            int i0 = ri[0];
            for (int w = 1; w < W; ++w)
                if (rv[w] > v0 || (rv[w] == v0 && ri[w] < i0)) { v0 = rv[w]; i0 = ri[w]; }
            taken[k] = i0;
            const bool ok = i0 >= 0 && i0 < cols && v0 > -INFINITY;
            ids[(size_t) r * top + k] = ok ? (map ? map[i0] : i0) : -1;
            lp[(size_t) r * top + k] = ok ? v0 - lse : -INFINITY;
        }
        __syncthreads();
    }
}

// one block of `rank` threads walks the positions (after Basalt's candidate_path_kernel, greedy)
__global__ void candidate_path_kernel(const int32_t* __restrict__ cand_ids, const float* __restrict__ cand_lp, int top,
                                      const float* __restrict__ h, const uint16_t* __restrict__ pred,
                                      const uint16_t* __restrict__ succ, int rank, const int32_t* __restrict__ anchor,
                                      int n, int32_t* __restrict__ ids, float* __restrict__ conf) {
    STRATA_PDL_ENTRY();
    extern __shared__ float ph[];   // [rank]
    __shared__ float score[32];
    __shared__ int32_t prev_s;
    const int r = threadIdx.x, lane = r & 31, warp = r >> 5, warps = blockDim.x >> 5;
    if (r == 0) prev_s = *anchor;
    __syncthreads();
    for (int p = 0; p < n; ++p) {
        const int32_t* ci = cand_ids + (size_t) p * top;
        const float* cl = cand_lp + (size_t) p * top;
        ph[r] = prev_s >= 0 ? bf16f(pred[(size_t) prev_s * rank + r]) * h[(size_t) p * rank + r] : 0.0f;
        __syncthreads();
        for (int k = warp; k < top; k += warps) {
            const int32_t cand = ci[k];
            float v = 0.0f;
            if (cand >= 0)
                for (int i = lane; i < rank; i += 32) v += ph[i] * bf16f(succ[(size_t) cand * rank + i]);
            v = warp_sum(v);
            if (lane == 0) score[k] = cand >= 0 ? cl[k] + v : -INFINITY;
        }
        __syncthreads();
        if (r == 0) {
            int best = -1;
            float best_s = -INFINITY;
            for (int k = 0; k < top; ++k)
                if (ci[k] >= 0 && !isnan(score[k]) && (best < 0 || score[k] > best_s)) { best = k; best_s = score[k]; }
            if (best < 0) {
                ids[p] = 0;
                conf[p] = 0.0f;
                prev_s = -1;
            } else {
                float z = 0.0f;
                if (isfinite(best_s)) {
                    for (int k = 0; k < top; ++k)
                        if (score[k] > -INFINITY) z += expf(score[k] - best_s);
                } else {
                    z = 1.0f;
                }
                ids[p] = ci[best];
                conf[p] = z > 0.0f ? 1.0f / z : 0.0f;
                prev_s = ci[best];
            }
        }
        __syncthreads();
    }
}

unsigned blocks_for(int64_t n, int threads) { return (unsigned) ((n + threads - 1) / threads); }

}  // namespace

void qk_prepare(const float* q, const float* k, const float* v, const float* q_norm, const float* k_norm, float eps,
                float theta, int64_t pos0, int T, int nh, int nkv, float* q_out, uint16_t* kc, uint16_t* vc, int64_t cap,
                void* stream, const int32_t* pos_dev) {
    if (T <= 0) return;
    const int head0 = q != nullptr ? 0 : nh;
    const dim3 grid((unsigned) T, (unsigned) (nh + nkv - head0));
    strata::kernels::pdl::launch(qk_prepare_kernel, grid, HD, 0, (cudaStream_t) stream, q, k, v, q_norm, k_norm, eps, theta, pos0, nh, nkv, head0,
                                                               q_out, (__half*) kc, (__half*) vc, cap, pos_dev);
    check("qk_prepare");
}

int64_t window_attn_scratch_floats(int T, int nh, int64_t window) {
    const int S = (int) ((window + T + kSplitG - 1) / kSplitG);   // (the shared-key kernel's splits: the most)
    return (int64_t) T * nh * S * kPart;
}

namespace {
// MANTISSA_DFLASH2_ATTN=1: the drafter's attention a block per run of 64 keys for every row and head sharing it;
// off (a block per row and query head, as before) until it is measured on a GPU
bool gqa_attn_on() {
    static const bool on = [] { const char* v = std::getenv("MANTISSA_DFLASH2_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
}  // namespace

void window_attn(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t pos0, int T, int nh, int nkv,
                 int64_t window, int64_t cap, bool causal, float* out, float* scratch, void* stream,
                 const int32_t* pos_dev) {
    if (T <= 0) return;
    if (gqa_attn_on() && nkv > 0 && nh % nkv == 0 && T * (nh / nkv) <= kGqaMaxQ) {
        const int S = (int) ((window + T + kSplitG - 1) / kSplitG);
        strata::kernels::pdl::launch(window_attn_gqa_kernel, dim3((unsigned) S, (unsigned) nkv), kGqaThreads, 0, (cudaStream_t) stream, q, (const __half*) kc, (const __half*) vc, pos0, T, nh, nkv, window, cap, causal, scratch, pos_dev);
        check("window_attn");
        strata::kernels::pdl::launch(window_attn_combine_kernel, dim3((unsigned) T, (unsigned) nh), HD, 0, (cudaStream_t) stream, scratch, nh, S, out);
        check("window_attn combine");
        return;
    }
    const int S = (int) ((window + T + kSplit - 1) / kSplit);
    strata::kernels::pdl::launch(window_attn_part_kernel, dim3((unsigned) T, (unsigned) nh, (unsigned) S), HD, 0, (cudaStream_t) stream, q, (const __half*) kc, (const __half*) vc, pos0, T, nh, nkv, window, cap, causal, scratch, pos_dev);
    check("window_attn");
    strata::kernels::pdl::launch(window_attn_combine_kernel, dim3((unsigned) T, (unsigned) nh), HD, 0, (cudaStream_t) stream, scratch, nh, S, out);
    check("window_attn combine");
}

void dyn_conv2(const float* x, const float* dyn, int64_t ld_dyn, const float* base, float* out, int64_t T, int64_t H,
               int group, void* stream) {
    if (T <= 0) return;
    strata::kernels::pdl::launch(dyn_conv2_kernel, blocks_for(T * H, 256), 256, 0, (cudaStream_t) stream, x, dyn, ld_dyn, base, out, T, H, group);
    check("dyn_conv2");
}

void tap_mean(const float* R, int64_t R_ld, const float* bo, int64_t bo_ld, const float* inj, int64_t inj_ld, float* out,
              int64_t out_ld, int rows, int64_t n_embd, int hc, void* stream) {
    if (rows <= 0 || n_embd <= 0 || hc <= 0) return;
    strata::kernels::pdl::launch(tap_mean_kernel, dim3(blocks_for(n_embd, 256), (unsigned) rows), 256, 0, (cudaStream_t) stream, R,
                                 R_ld, bo, bo_ld, inj, inj_ld, out, out_ld, n_embd, hc);
    check("tap_mean");
}

void swiglu(const float* g, const float* u, float* h, int64_t n, void* stream) {
    if (n <= 0) return;
    strata::kernels::pdl::launch(swiglu_kernel, blocks_for(n, 256), 256, 0, (cudaStream_t) stream, g, u, h, n);
    check("swiglu");
}

void topk_logprobs(const float* logits, int rows, int cols, const int32_t* map, int top, int32_t* ids, float* lp,
                   void* stream, const int32_t* cols_dev) {
    if (rows <= 0) return;
    if (top < 1 || top > 32) {
        std::fprintf(stderr, "mantissa dflash2: %d candidates a row (at most 32)\n", top);
        std::exit(1);
    }
    strata::kernels::pdl::launch(topk_kernel, (unsigned) rows, TOPK_THREADS, 0, (cudaStream_t) stream, logits, cols, map, top, ids, lp, cols_dev);
    check("topk_logprobs");
}

void candidate_path(const int32_t* cand_ids, const float* cand_lp, int top, const float* h, const uint16_t* pred,
                    const uint16_t* succ, int rank, const int32_t* anchor, int n, int32_t* ids, float* conf, void* stream) {
    if (n <= 0) return;
    if (top < 1 || top > 32 || rank < 32 || rank % 32 || rank > 1024) {
        std::fprintf(stderr, "mantissa dflash2: candidate_path with %d candidates of rank %d\n", top, rank);
        std::exit(1);
    }
    strata::kernels::pdl::launch(candidate_path_kernel, 1, rank, (size_t) rank * sizeof(float), (cudaStream_t) stream, cand_ids, cand_lp, top, h, pred, succ, rank, anchor, n, ids, conf);
    check("candidate_path");
}

}  // namespace strata::kernels::dflash2
